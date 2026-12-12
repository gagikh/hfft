/**
 * @file cufftdx_runner.hpp
 * @brief cuFFTDx (MathDx) as a baseline in the tests (HFFT_CUFFTDX builds): one batched forward C2C FFT
 *        in half precision, interleaved half2 in and out, as cuFFT's CUDA_C_16F and ours
 *
 * cuFFTDx is a device library: the FFT runs inside a kernel, one FFT per thread block (or several).
 * The kernel here does no more than the FFT: load from global memory, execute, store. In half
 * precision cuFFTDx computes two FFTs at once in __half2 lanes (RRII: the real parts of the two
 * signals in one __half2, the imaginary parts in the other), so the kernel pairs signals 2 p, 2 p + 1
 * and converts from and to the interleaved layout in registers. The block shape (elements per thread,
 * FFTs per block) is cuFFTDx's suggested one.
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <string>

namespace HFFT_TEST {

/// The sizes compiled in (powers of two cuFFTDx supports as a block FFT in half precision on sm_90)
bool cufftdx_supported(int n);

/// out[b] = FFT(in[b]), b < batch (even), n points each (asynchronous). Throws on an unsupported n.
void cufftdx_forward(int n, const half2 *in, half2 *out, int batch, cudaStream_t stream);

/// "cuFFTDx x.y.z, EPT e, FPB f, threads t x u, shared memory s B" for the log
std::string cufftdx_describe(int n);

} // namespace HFFT_TEST
