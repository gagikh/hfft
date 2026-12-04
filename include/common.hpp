/**
 * @file common.hpp
 * @brief Shared host utilities: CUDA error checks, device and build reporting
 *
 *  - HFFT::error_t, HFFT_ERROR: the library's exception (a std::runtime_error with file:line);
 *  - CUDA_CHECK / CUDA_WARN: error checks of CUDA runtime calls (HFFT::error_t);
 *  - print_build_config(): the CMake options the library was built with, first in every main();
 *  - report_device_capabilities(): the GPU, its memory system and the CUDA versions.
 *
 * Implementation: src/common.cpp.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <iostream>
#include <map>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <string>

/// Stringifies a macro value (HFFT_BUILD_CONFIG, HFFT_CUDA_ARCH come from CMake without quotes)
#define HFFT_STRINGIFY_(x) #x
#define HFFT_STRINGIFY(x) HFFT_STRINGIFY_(x)

namespace HFFT {

/// The exception every hfft call throws: what() is "<message> (<function> at <file>:<line>)"
class error_t : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/// Throws error_t with @p message and where it was raised
[[noreturn]] inline void raise_error(const std::string &message, const char *file, int line, const char *func)
{
    throw error_t(message + " (" + func + " at " + file + ":" + std::to_string(line) + ")");
}

} // namespace HFFT

/// Throws HFFT::error_t with @p message, at this file:line
#define HFFT_ERROR(message) HFFT::raise_error((message), __FILE__, __LINE__, __func__)

/// Message of a failed CUDA call: the call, the error name and its description
inline std::string hfft_cuda_error_message(cudaError_t err, const char *expr)
{
    return std::string(expr) + " failed: " + cudaGetErrorName(err) + " (" + cudaGetErrorString(err) + ")";
}

/** @brief Implementation of CUDA_CHECK: throws HFFT::error_t at file:line in func
 *  unless err == cudaSuccess */
inline void hfft_cuda_check(cudaError_t err, const char *expr, const char *file, const int line, const char *func)
{
    if (cudaSuccess != err) {
        HFFT::raise_error(hfft_cuda_error_message(err, expr), file, line, func);
    }
}

/** @brief Implementation of CUDA_WARN: logs the error to std::cerr; returns err == cudaSuccess */
inline bool hfft_cuda_warn(cudaError_t err, const char *expr, const char *file, const int line)
{
    if (cudaSuccess != err) {
        std::cerr << hfft_cuda_error_message(err, expr) << " at " << file << ":" << line << std::endl;
        return false;
    }
    return true;
}

// #expr turns the call into the message text
/// Throws (HFFT::error_t) when the CUDA call @p expr does not return cudaSuccess
#define CUDA_CHECK(expr) hfft_cuda_check((expr), #expr, __FILE__, __LINE__, __func__)
/// Prints a warning when the CUDA call @p expr does not return cudaSuccess, and goes on
#define CUDA_WARN(expr) hfft_cuda_warn((expr), #expr, __FILE__, __LINE__)

namespace HFFT {

/**
 * @brief setup(device) once per device (the current one), its result cached. Kernel attributes and
 *        SM counts are per device, so a process that uses several GPUs gets each one's own values.
 *        Each call site passes its own lambda type and so has its own cache.
 */
template <typename F>
int once_per_device(F setup)
{
    static std::mutex mutex;
    static std::map<int, int> values;
    auto device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = values.find(device);
    if (values.end() != it) {
        return it->second;
    }
    return values[device] = setup(device);
}

/**
 * @brief Checks the arguments of a forward(): batch >= 0, in and out 16 B aligned (TMA), and the
 *        input and output arrays (batch x points half2 each) not overlapping (out of place only)
 * @throws error_t naming @p who and the argument
 */
inline void check_forward_args(const char *who, const void *in, const void *out, int batch, int points)
{
    if (0 > batch) {
        HFFT_ERROR(std::string(who) + ": batch " + std::to_string(batch) + " < 0");
    }
    if (0 == batch) {
        return;
    }
    if (nullptr == in || nullptr == out) {
        HFFT_ERROR(std::string(who) + ": null pointer");
    }
    if ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & 15) {
        HFFT_ERROR(std::string(who) + ": in and out must be 16 B aligned (TMA)");
    }
    const auto bytes = uintptr_t(batch) * uintptr_t(points) * 4;
    const auto a = reinterpret_cast<uintptr_t>(in);
    const auto b = reinterpret_cast<uintptr_t>(out);
    if (a < b + bytes && b < a + bytes) {
        HFFT_ERROR(std::string(who) + ": in and out overlap; the transform is out of place only");
    }
}

/**
 * @brief Prints the GPU (device 0) and the CUDA versions to std::cerr
 * @return The device name, for the result files
 */
std::string report_device_capabilities();

/**
 * @brief Print the build configuration the library was compiled with (the CMake options); called
 *        first in the main() of every GPU test
 * @param out Stream to print to
 */
void print_build_config(std::ostream &out);

/**
 * @brief Peak DRAM bandwidth of device 0 in GB/s, from the memory clock and bus width
 *        (2 transfers per clock); 0 if the attributes are not available
 */
double peak_dram_gbps();

} // namespace HFFT
