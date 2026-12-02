/**
 * @file results.cpp
 * @brief Implementation of tst/results.hpp
 */

#include "results.hpp"

#include <cuda_runtime_api.h>

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace HFFT {

std::string results_dir = "results";
std::string device_name = "unknown";

namespace {

/// Start of this run (first result written): the same in every file of the run
const std::string &run_id()
{
    static const std::string id = [] {
        const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm tm{};
#if defined(_WIN32)
        localtime_s(&tm, &now);
#else
        localtime_r(&now, &tm);
#endif
        std::ostringstream ss;
        ss << std::put_time(&tm, "%Y-%m-%d_%H-%M-%S");
        return ss.str();
    }();
    return id;
}

} // namespace

std::string write_table(const std::string &name,
                        const std::string &title,
                        const std::vector<std::string> &columns,
                        const std::vector<std::vector<std::string>> &rows,
                        const std::map<std::string, std::string> &extra_keys)
{
    std::filesystem::create_directories(results_dir);
    const auto path = (std::filesystem::path(results_dir) / (name + ".csv")).string();
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out) {
        std::cerr << "cannot write " << path << std::endl;
        return path;
    }
    out << "# kind: table\n"
        << "# title: " << title << "\n"
        << "# device: " << device_name << "\n";
    cudaDeviceProp prop{};
    if (cudaSuccess == cudaGetDeviceProperties(&prop, 0)) {
        out << "# compute_capability: " << prop.major << "." << prop.minor << "\n"
            << "# sms: " << prop.multiProcessorCount << "\n"
            << "# l2_bytes: " << prop.l2CacheSize << "\n";
    }
    auto runtime = 0;
    auto driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    out << "# cuda_runtime: " << runtime << "\n"
        << "# cuda_driver: " << driver << "\n"
        << "# run: " << run_id() << "\n";
    for (const auto &[key, value] : extra_keys) {
        out << "# " << key << ": " << value << "\n";
    }
    for (size_t i = 0; i < columns.size(); ++i) {
        out << (i ? "," : "") << columns[i];
    }
    out << "\n";
    for (const auto &row : rows) {
        for (size_t i = 0; i < row.size(); ++i) {
            out << (i ? "," : "") << row[i];
        }
        out << "\n";
    }
    return path;
}

} // namespace HFFT
