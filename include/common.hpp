/**
 * @file common.hpp
 * @brief Shared host utilities: CUDA error checks, device and build reporting
 *
 *  - CUDA_CHECK / CUDA_WARN: error checks of CUDA runtime calls (cv::Exception, GpuApiCallError);
 *  - print_build_config(): the CMake options the library was built with, first in every main();
 *  - report_device_capabilities(): the GPU, its memory system and the CUDA versions.
 *
 * Implementation: src/common.cpp.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <opencv2/core.hpp>

#include <iostream>
#include <ostream>
#include <string>

/// Stringifies a macro value (HFFT_BUILD_CONFIG, HFFT_CUDA_ARCH come from CMake without quotes)
#define HFFT_STRINGIFY_(x) #x
#define HFFT_STRINGIFY(x) HFFT_STRINGIFY_(x)

/// Message of a failed CUDA call: the call, the error name and its description
inline std::string hfft_cuda_error_message(cudaError_t err, const char *expr)
{
    return std::string(expr) + " failed: " + cudaGetErrorName(err) + " (" + cudaGetErrorString(err) + ")";
}

/** @brief Implementation of CUDA_CHECK: throws cv::Exception (GpuApiCallError) at file:line in func
 *  unless err == cudaSuccess */
inline void hfft_cuda_check(cudaError_t err, const char *expr, const char *file, const int line, const char *func)
{
    if (cudaSuccess != err) {
        cv::error(cv::Error::GpuApiCallError, hfft_cuda_error_message(err, expr), func, file, line);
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

// #expr turns the call into the message text; CV_Func is OpenCV's portable __func__
/// Throws (cv::Exception) when the CUDA call @p expr does not return cudaSuccess
#define CUDA_CHECK(expr) hfft_cuda_check((expr), #expr, __FILE__, __LINE__, CV_Func)
/// Prints a warning when the CUDA call @p expr does not return cudaSuccess, and goes on
#define CUDA_WARN(expr) hfft_cuda_warn((expr), #expr, __FILE__, __LINE__)

namespace HFFT {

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
