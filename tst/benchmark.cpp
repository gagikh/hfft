/**
 * @file benchmark.cpp
 * @brief cuFFT baseline: time, bandwidth, kernels per transform and accuracy of batched 1D C2C FFTs
 *
 * The number to beat for our kernel. For every size N (a power of two) the batch is points / N
 * signals, so every size moves the same amount of data. Per size and type it measures:
 *   - time per transform (min / median of --iterations calls, after warm-up);
 *   - achieved bandwidth: (input + output bytes) / time, and the same for a device-to-device copy
 *     of the same bytes (cudaMemcpyAsync), which is the practical roofline of a one-pass FFT;
 *   - kernels per transform (one call captured into a CUDA graph): more than one means cuFFT
 *     passes over DRAM more than once, which is where a one-pass kernel can win;
 *   - accuracy: relative L2 error of the first --ref-signals signals against cuFFT Z2Z (double) of
 *     the same input, and the floor (the double result rounded to the output type).
 * Types: c16f (CUDA_C_16F, half2: the case we target) and c32f (CUFFT_C2C, float2: for comparison).
 *
 *     ./bin/test_benchmark [--sizes=256,4096] [--points=134217728] [--results=<dir>]
 *
 * Writes <results>/cufft_baseline.csv (results.hpp) and prints the same table.
 */

#include <common.hpp>
#include <test_kernels.hpp>

#include "results.hpp"
#include "test_utils.hpp"

#include <QCoreApplication>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cufft.h>
#include <cufftXt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace HFFT {

namespace {

int warm_ups = 3;
int warm_up_ms = 300;
int iterations = 20;
long long points = 1LL << 27;   ///< complex values per batch (input), whatever N
int ref_signals = 64;           ///< signals checked against Z2Z

/// Device memory of count values of T, freed by the destructor
template <typename T>
struct device_buffer_t
{
    T *ptr = nullptr;
    explicit device_buffer_t(size_t count) { CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T))); }
    ~device_buffer_t() { cudaFree(ptr); }
    device_buffer_t(const device_buffer_t &) = delete;
    device_buffer_t &operator=(const device_buffer_t &) = delete;
};

/// One line of the result table
struct row_t
{
    std::string type;
    long long n = 0;
    long long batch = 0;
    stat_t ms;
    double gbps = 0;        ///< (in + out) bytes / median time
    double copy_gbps = 0;   ///< the same bytes through cudaMemcpyAsync (device to device)
    int kernels = 0;
    size_t workspace = 0;
    double error = 0;       ///< relative L2 error against Z2Z
    double floor = 0;       ///< Z2Z rounded to the output type, against Z2Z
};

/// Relative L2 error of a against b
double rel_error(const std::vector<double2> &a, const std::vector<double2> &b)
{
    auto num = 0.0;
    auto den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto dr = a[i].x - b[i].x;
        const auto di = a[i].y - b[i].y;
        num += dr * dr + di * di;
        den += b[i].x * b[i].x + b[i].y * b[i].y;
    }
    return 0 < den ? std::sqrt(num / den) : 0.0;
}

/// cuFFT Z2Z (double) of the first `checked` signals of `in`, on the GPU; the reference
/// (no variable is called `signals`: Qt defines it as a macro)
std::vector<double2> reference(const half2 *in, long long n, int checked, cudaStream_t stream)
{
    const auto count = size_t(n) * checked;
    device_buffer_t<double2> data(count);
    convert(in, data.ptr, count, stream);
    cufftHandle plan = 0;
    CUFFT_CHECK(cufftPlan1d(&plan, static_cast<int>(n), CUFFT_Z2Z, checked));
    CUFFT_CHECK(cufftSetStream(plan, stream));
    auto *z = reinterpret_cast<cufftDoubleComplex *>(data.ptr);
    CUFFT_CHECK(cufftExecZ2Z(plan, z, z, CUFFT_FORWARD));
    std::vector<double2> host(count);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), data.ptr, count * sizeof(double2), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cufftDestroy(plan);
    return host;
}

/// Error of the first ref.size() values of `out` (device, half2 or float2) against ref, and the floor
template <typename T>
void accuracy(const T *out, const std::vector<double2> &ref, cudaStream_t stream, row_t &row)
{
    std::vector<T> host(ref.size());
    CUDA_CHECK(cudaMemcpyAsync(host.data(), out, ref.size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<double2> got(ref.size());
    std::vector<double2> rounded(ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        if constexpr (std::is_same<T, half2>::value) {
            got[i] = {__half2float(host[i].x), __half2float(host[i].y)};
            rounded[i] = {__half2float(__float2half(float(ref[i].x))), __half2float(__float2half(float(ref[i].y)))};
        } else {
            got[i] = {host[i].x, host[i].y};
            rounded[i] = {double(float(ref[i].x)), double(float(ref[i].y))};
        }
    }
    row.error = rel_error(got, ref);
    row.floor = rel_error(rounded, ref);
}

/// Bandwidth of a device-to-device copy of `bytes` (read + write), cached per size
double copy_gbps(void *to, const void *from, size_t bytes, cudaStream_t stream)
{
    static std::map<size_t, double> cache;
    const auto it = cache.find(bytes);
    if (it != cache.end()) {
        return it->second;
    }
    const auto t = time_calls([&] { CUDA_CHECK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, stream)); },
                              stream, warm_ups, warm_up_ms, iterations);
    const auto gbps = 2.0 * bytes / (t.median * 1e-3) / 1e9;
    cache[bytes] = gbps;
    return gbps;
}

/// Times one cuFFT plan (already made, set to stream) with exec(); fills the timing columns of row
void measure(row_t &row, const std::function<void()> &exec, size_t bytes_in, cudaStream_t stream)
{
    row.kernels = kernels_per_call(exec, stream);
    row.ms = time_calls(exec, stream, warm_ups, warm_up_ms, iterations);
    row.gbps = 2.0 * bytes_in / (row.ms.median * 1e-3) / 1e9;
}

row_t run_c16f(const half2 *in, half2 *out, long long n, long long batch, const std::vector<double2> &ref,
               cudaStream_t stream)
{
    row_t row;
    row.type = "c16f";
    row.n = n;
    row.batch = batch;
    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));
    long long dims[1] = {n};
    CUFFT_CHECK(cufftXtMakePlanMany(plan, 1, dims, nullptr, 1, n, CUDA_C_16F, nullptr, 1, n, CUDA_C_16F, batch,
                                    &row.workspace, CUDA_C_16F));
    CUFFT_CHECK(cufftSetStream(plan, stream));
    const auto exec = [&] { CUFFT_CHECK(cufftXtExec(plan, const_cast<half2 *>(in), out, CUFFT_FORWARD)); };
    const auto bytes = size_t(n) * batch * sizeof(half2);
    measure(row, exec, bytes, stream);
    row.copy_gbps = copy_gbps(out, in, bytes, stream);
    exec();
    accuracy(out, ref, stream, row);
    cufftDestroy(plan);
    return row;
}

row_t run_c32f(const float2 *in, float2 *out, long long n, long long batch, const std::vector<double2> &ref,
               cudaStream_t stream)
{
    row_t row;
    row.type = "c32f";
    row.n = n;
    row.batch = batch;
    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));
    long long dims[1] = {n};
    CUFFT_CHECK(cufftXtMakePlanMany(plan, 1, dims, nullptr, 1, n, CUDA_C_32F, nullptr, 1, n, CUDA_C_32F, batch,
                                    &row.workspace, CUDA_C_32F));
    CUFFT_CHECK(cufftSetStream(plan, stream));
    const auto exec = [&] { CUFFT_CHECK(cufftXtExec(plan, const_cast<float2 *>(in), out, CUFFT_FORWARD)); };
    const auto bytes = size_t(n) * batch * sizeof(float2);
    measure(row, exec, bytes, stream);
    row.copy_gbps = copy_gbps(out, in, bytes, stream);
    exec();
    accuracy(out, ref, stream, row);
    cufftDestroy(plan);
    return row;
}

std::string fmt(double v, int precision, bool scientific = false)
{
    std::ostringstream ss;
    if (scientific) {
        ss << std::scientific;
    } else {
        ss << std::fixed;
    }
    ss << std::setprecision(precision) << v;
    return ss.str();
}

} // namespace

int run(const std::vector<long long> &sizes, const std::vector<std::string> &types)
{
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto want16 = std::find(types.begin(), types.end(), "c16f") != types.end();
    const auto want32 = std::find(types.begin(), types.end(), "c32f") != types.end();

    // one input for every size: the same random values, so every N sees the same data
    device_buffer_t<half2> in16(points);
    device_buffer_t<half2> out16(want16 ? points : 1);
    fill_random(in16.ptr, points, 2026u, stream);
    std::unique_ptr<device_buffer_t<float2>> in32;
    std::unique_ptr<device_buffer_t<float2>> out32;
    if (want32) {
        in32 = std::make_unique<device_buffer_t<float2>>(points);
        out32 = std::make_unique<device_buffer_t<float2>>(points);
        convert(in16.ptr, in32->ptr, points, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto peak = peak_dram_gbps();
    std::vector<row_t> rows;
    std::cout << "type      N        batch   ms(min)  ms(med)   GB/s  copy GB/s  %copy  %peak  kernels  "
                 "workspace MB  rel.error  floor\n";
    for (const long long n : sizes) {
        if (2 > n || 0 != (n & (n - 1)) || n > points) {
            std::cerr << "skip: N = " << n << " (power of two up to --points)" << std::endl;
            continue;
        }
        const long long batch = points / n;
        const auto checked = static_cast<int>(std::min<long long>(ref_signals, batch));
        const auto ref = reference(in16.ptr, n, checked, stream);
        if (want16) {
            rows.push_back(run_c16f(in16.ptr, out16.ptr, n, batch, ref, stream));
        }
        if (want32) {
            rows.push_back(run_c32f(in32->ptr, out32->ptr, n, batch, ref, stream));
        }
        for (size_t i = rows.size() - (want16 + want32); i < rows.size(); ++i) {
            const auto &r = rows[i];
            std::printf("%-5s %8lld %10lld %8.4f %8.4f %7.0f %9.0f %6.1f %6.1f %8d %12.1f %10.2e %8.2e\n",
                        r.type.c_str(), r.n, r.batch, r.ms.min, r.ms.median, r.gbps, r.copy_gbps,
                        100.0 * r.gbps / r.copy_gbps, 0 < peak ? 100.0 * r.gbps / peak : 0.0, r.kernels,
                        r.workspace / 1048576.0, r.error, r.floor);
            std::fflush(stdout);
        }
    }

    std::vector<std::vector<std::string>> table;
    for (const auto &r : rows) {
        table.push_back({r.type, std::to_string(r.n), std::to_string(r.batch), fmt(r.ms.min, 5), fmt(r.ms.median, 5),
                         fmt(r.ms.avg, 5), fmt(r.ms.std, 5), fmt(r.gbps, 1), fmt(r.copy_gbps, 1),
                         std::to_string(r.kernels), std::to_string(r.workspace), fmt(r.error, 3, true),
                         fmt(r.floor, 3, true)});
    }
    const auto path = write_table("cufft_baseline", "cuFFT batched 1D C2C, forward, out of place",
                                  {"type", "N", "batch", "ms_min", "ms_median", "ms_avg", "ms_std", "gbps",
                                   "copy_gbps", "kernels", "workspace_bytes", "rel_error", "floor"},
                                  table,
                                  {{"points", std::to_string(points)},
                                   {"peak_dram_gbps", fmt(peak, 1)},
                                   {"warm_ups", std::to_string(warm_ups)},
                                   {"warm_up_ms", std::to_string(warm_up_ms)},
                                   {"iterations", std::to_string(iterations)},
                                   {"ref_signals", std::to_string(ref_signals)}});
    std::cout << "results: " << path << std::endl;
    cudaStreamDestroy(stream);
    return 0;
}

} // namespace HFFT

int main(int argc, char *argv[])
{
    HFFT::print_build_config(std::cerr);
    HFFT::device_name = HFFT::report_device_capabilities();
    QCoreApplication app(argc, argv);
    HFFT::options_t options("cuFFT baseline: time, bandwidth, kernels per transform and accuracy of batched 1D "
                            "C2C FFTs (half and float); results as CSV");
    options.add("sizes", "comma separated N (powers of two)",
                std::string("256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576"))
        .add("points", "complex values per batch, every N (batch = points / N)", std::to_string(HFFT::points))
        .add("types", "comma separated: c16f (half), c32f (float)", std::string("c16f,c32f"))
        .add("ref-signals", "signals checked against cuFFT Z2Z", HFFT::ref_signals)
        .add("warm-ups", "untimed runs before measuring", HFFT::warm_ups)
        .add("warm-up-ms", "then keep running for at least this many ms before measuring (0: off)", HFFT::warm_up_ms)
        .add("iterations", "timed runs", HFFT::iterations)
        .add("results", "folder of the result CSV files", HFFT::results_dir);
    options.parse(app);

    HFFT::points = options.get_long("points");
    HFFT::ref_signals = options.get_int("ref-signals");
    HFFT::warm_ups = options.get_int("warm-ups");
    HFFT::warm_up_ms = options.get_int("warm-up-ms");
    HFFT::iterations = options.get_int("iterations");
    HFFT::results_dir = options.get_string("results");
    std::vector<std::string> types;
    {
        std::stringstream list(options.get_string("types"));
        for (std::string item; std::getline(list, item, ',');) {
            if (item != "c16f" && item != "c32f") {
                std::cerr << "--types: c16f or c32f, got " << item << std::endl;
                return 1;
            }
            types.push_back(item);
        }
    }
    try {
        return HFFT::run(options.get_list("sizes"), types);
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
