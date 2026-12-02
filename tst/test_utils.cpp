/**
 * @file test_utils.cpp
 * @brief Implementation of tst/test_utils.hpp
 */

#include "test_utils.hpp"

#include <test_kernels.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <sstream>
#include <thread>

namespace HFFT {

void cufft_check(cufftResult err, const char *expr, const char *file, int line, const char *func)
{
    if (CUFFT_SUCCESS != err) {
        cv::error(cv::Error::GpuApiCallError, std::string(expr) + " failed: cufftResult " + std::to_string(int(err)),
                  func, file, line);
    }
}

stat_t statistics(std::vector<double> values)
{
    stat_t s;
    s.count = static_cast<int>(values.size());
    if (values.empty()) {
        return s;
    }
    std::sort(values.begin(), values.end());
    s.min = values.front();
    const auto n = values.size();
    s.median = n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
    s.avg = std::accumulate(values.begin(), values.end(), 0.0) / n;
    auto sq = 0.0;
    for (const auto v : values) {
        sq += (v - s.avg) * (v - s.avg);
    }
    s.std = std::sqrt(sq / n);
    return s;
}

stat_t time_calls(const std::function<void()> &call, cudaStream_t stream, int warm_ups, int warm_up_ms, int iterations,
                  int cool_down_ms)
{
    auto mhz_cool = 0.0;
    if (0 < cool_down_ms) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::this_thread::sleep_for(std::chrono::milliseconds(cool_down_ms));
        mhz_cool = sm_clock_mhz(stream);
    }
    for (auto i = 0; i < warm_ups; ++i) {
        call();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (0 < warm_up_ms) {
        const auto start = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(warm_up_ms)) {
            call();
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    std::vector<double> ms;
    ms.reserve(iterations);
    for (auto i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaEventRecord(begin, stream));
        call();
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        auto t = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&t, begin, end));
        ms.push_back(t);
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    auto stats = statistics(ms);
    if (0 < cool_down_ms) {
        stats.mhz_cool = mhz_cool;
        stats.mhz_hot = sm_clock_mhz(stream);
    }
    return stats;
}

int kernels_per_call(const std::function<void()> &call, cudaStream_t stream)
{
    cudaGraph_t graph = nullptr;
    if (!CUDA_WARN(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal))) {
        return -1;
    }
    call();
    if (!CUDA_WARN(cudaStreamEndCapture(stream, &graph)) || nullptr == graph) {
        cudaGetLastError();
        return -1;
    }
    auto count = size_t{0};
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    auto kernels = 0;
    for (auto node : nodes) {
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        kernels += cudaGraphNodeTypeKernel == type;
    }
    cudaGraphDestroy(graph);
    return kernels;
}

options_t::options_t(const char *description)
{
    m_parser.setApplicationDescription(description);
    m_parser.addHelpOption();
}

options_t &options_t::add(const char *name, const char *description, int default_value)
{
    return add(name, description, std::to_string(default_value));
}

options_t &options_t::add(const char *name, const char *description, const std::string &default_value)
{
    QCommandLineOption option(name, QString("%1 (default %2)").arg(description, default_value.c_str()), "value",
                              QString::fromStdString(default_value));
    m_parser.addOption(option);
    m_options.push_back(option);
    return *this;
}

void options_t::parse(const QCoreApplication &app)
{
    m_parser.process(app);
}

const QCommandLineOption &options_t::find(const char *name) const
{
    for (const auto &option : m_options) {
        if (option.names().contains(name)) {
            return option;
        }
    }
    CV_Error(cv::Error::StsBadArg, std::string("unknown option ") + name);
}

int options_t::get_int(const char *name) const
{
    auto ok = false;
    const auto text = m_parser.value(find(name));
    const auto value = text.toInt(&ok);
    if (!ok) {
        CV_Error(cv::Error::StsBadArg, "--" + std::string(name) + "=" + text.toStdString() + ": not an integer");
    }
    return value;
}

long long options_t::get_long(const char *name) const
{
    auto ok = false;
    const auto text = m_parser.value(find(name));
    const auto value = text.toLongLong(&ok);
    if (!ok) {
        CV_Error(cv::Error::StsBadArg, "--" + std::string(name) + "=" + text.toStdString() + ": not an integer");
    }
    return value;
}

std::string options_t::get_string(const char *name) const
{
    return m_parser.value(find(name)).toStdString();
}

std::vector<long long> options_t::get_list(const char *name) const
{
    std::vector<long long> out;
    std::stringstream list(get_string(name));
    for (std::string item; std::getline(list, item, ',');) {
        if (!item.empty()) {
            out.push_back(std::stoll(item));
        }
    }
    return out;
}

} // namespace HFFT
