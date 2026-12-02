/**
 * @file test_kernels.hpp
 * @brief Small device helpers for the tests and benchmarks: random signals, type conversions and
 *        the SM clock on the GPU (src/test_kernels.cu)
 *
 * Signals are interleaved complex numbers: half2 / float2 / double2 = {re, im}, the layouts of
 * cuFFT's CUDA_C_16F, CUFFT_C2C and CUFFT_Z2Z. Random values come from a counter-based hash of
 * (seed, index), so the same seed gives the same signal on any GPU and in any batch size.
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <vector_types.h>

#include <cstddef>

namespace HFFT {

/// data[i] = (re, im) uniform in [-1, 1), rounded to half, for i < count
void fill_random(half2 *data, size_t count, unsigned seed, cudaStream_t stream);

/// to[i] = from[i] (exact: every half is a float)
void convert(const half2 *from, float2 *to, size_t count, cudaStream_t stream);

/// to[i] = from[i] (exact)
void convert(const half2 *from, double2 *to, size_t count, cudaStream_t stream);

/// to[i] = from[i] (exact)
void convert(const float2 *from, double2 *to, size_t count, cudaStream_t stream);

/**
 * @brief The SM clock now, in MHz: one thread spins for about @p us microseconds and divides the
 *        clock64 cycles by the %globaltimer nanoseconds (synchronous; the SMs share one clock)
 */
double sm_clock_mhz(cudaStream_t stream, int us = 2000);

} // namespace HFFT
