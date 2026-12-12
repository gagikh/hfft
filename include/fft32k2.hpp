/**
 * @file fft32k2.hpp
 * @brief The N = 32768 FFT in two passes without a cluster (src/fft32k2_wgmma.cu): the comparison the
 *        review asked for; fft32k_t (one pass, a cluster of 2 CTAs) is the library's 32768-point FFT
 *
 * Forward, unnormalized (exp(-2 pi i k n / N), as cuFFT), interleaved complex halves (half2,
 * cuFFT's CUDA_C_16F), signals contiguous. Decimation in time, n = 2 m + r (fft64k_t's scheme with 2
 * in place of 4):
 *     F_r = FFT16384(x[2 m + r])                                            (pass 1)
 *     X[k' + 16384 b] = F_0[k'] + (-1)^b W32768^k' F_1[k']                  (pass 2)
 * Pass 1 is fft64k_t's pass 1 with another gather: item w = 2 s + r is F_r of signal s; its radix 4
 * needs z[n' + 4096 n3] = x[2 n' + 8192 n3 + r], so the front streams the signal's 2 halves (64 KB
 * each, n3 = 2 h, 2 h + 1 in half h) through the 2 slots. The 2 items of a signal run at the same
 * time on neighbouring SMs (DRAM reads the signal once, L2 serves it twice). F_r goes to a scratch
 * buffer; pass 2 streams it: 2 x 16 B in, 2 x 16 B out per thread.
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

namespace HFFT {

class fft32k2_t
{
public:
    static constexpr int N = 32768;
    static constexpr int BYTES = N * 4; ///< one signal (half2)

    /// group: signals per pass pair (> 0; scratch: group x 128 KB of device memory)
    explicit fft32k2_t(int group = 2048);
    ~fft32k2_t();
    fft32k2_t(const fft32k2_t &) = delete;
    fft32k2_t &operator=(const fft32k2_t &) = delete;

    /// True when the current device can run it (compute capability 9.0, sm_90a code in the build)
    static bool available(std::string &why);

    /// out[b] = FFT(in[b]), b < batch (asynchronous); in, out: batch x N half2, 16 B aligned, not
    /// overlapping. Throws error_t on a negative batch, misaligned or overlapping arrays.
    void forward(const half2 *in, half2 *out, int batch, cudaStream_t stream) const;

    /// Pass 1 alone: scratch[2 s + r] = F_r of signal s (16384 half2 each, natural order)
    static void pass1(const half2 *in, half2 *scratch, int batch, cudaStream_t stream);

    /// Pass 2 alone: out[s] = the combine of scratch[2 s], scratch[2 s + 1]
    static void pass2(const half2 *scratch, half2 *out, int batch, cudaStream_t stream);

private:
    half2 *m_scratch = nullptr;
    int m_group = 0;
};

} // namespace HFFT
