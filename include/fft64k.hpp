/**
 * @file fft64k.hpp
 * @brief The N = 65536 FFT as four 16K FFTs and a radix-4 combine, two kernels (src/fft64k_wgmma.cu)
 *
 * Forward, unnormalized (exp(-2 pi i k n / N), as cuFFT), interleaved complex halves (half2,
 * cuFFT's CUDA_C_16F), signals contiguous. Decimation in time, n = 4 m + r:
 *     F_r = FFT16384(x[4 m + r])                                            (pass 1)
 *     X[k' + 16384 b] = sum_r (-i)^(b r) W65536^(r k') F_r[k']               (pass 2)
 * Pass 1 is the 16K kernel (fft16k_t: its layouts, stages and store) with another front: item
 * w = 4 s + r is F_r of signal s; its radix 4 needs z[n' + 4096 n3] = x[4 n' + 16384 n3 + r], word r
 * of every 4 in quarter n3 of the signal, so the front streams the signal's 4 quarters (64 KB each)
 * through the 2 slots and accumulates the radix 4 in registers. The 4 items of a signal run at the
 * same time on 4 SMs: DRAM reads the signal once, L2 serves it 4 times. F_r goes to a scratch
 * buffer (64 KB, natural order). Pass 2 streams the scratch: 4 x 16 B in, 4 x 16 B out per thread.
 * The signals go in groups (`group` per pass pair, scratch: group x 256 KB). Small groups keep the
 * scratch in L2 between the passes but do not help, because pass 1 is not limited by DRAM: on the
 * H100 one group of 1024 signals gives 1150 GB/s, groups of 128 or 256 about 1060 (the paper,
 * "Keeping the scratch in L2"). The default, 1024, is the fast setting; a smaller group saves
 * device memory (256 MB of scratch at 1024).
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

namespace HFFT {

class fft64k_t
{
public:
    static constexpr int N = 65536;
    static constexpr int BYTES = N * 4; ///< one signal (half2)

    /// The clock stamps of a pass-1 timing run, per item (consumer thread 0)
    enum class phase_t {
        start = 0,      ///< before the first quarter
        front,          ///< the 4 quarters accumulated (the waits for their loads included)
        work_free,      ///< the previous item's store has read the work buffer, the front written
        front_sync,
        mma0,
        mma0_sync,
        write0,
        write0_sync,
        mma1,
        mma1_sync,
        write1,
        write1_sync,
        mma2,
        mma2_sync,
        write2,         ///< F_r written into the work buffer (store order)
        write2_sync,    ///< ... all consumers; the TMA store to the scratch issued
        count
    };

    /// group: signals per pass pair (> 0; scratch: group x 256 KB of device memory, 256 MB for the
    /// default 1024). Throws error_t for group <= 0 or when the scratch cannot be allocated.
    explicit fft64k_t(int group = 1024);
    ~fft64k_t();
    fft64k_t(const fft64k_t &) = delete;
    fft64k_t &operator=(const fft64k_t &) = delete;

    /// True when the current device can run it (compute capability 9.0, sm_90a code in the build)
    static bool available(std::string &why);

    /// out[b] = FFT(in[b]), b < batch (asynchronous); in, out: batch x N half2, 16 B aligned, not
    /// overlapping (out of place). Throws error_t on a negative batch, misaligned or overlapping arrays.
    void forward(const half2 *in, half2 *out, int batch, cudaStream_t stream) const;

    int group() const { return m_group; }

    /**
     * @brief Pass 1 alone: scratch[4 s + r] = F_r of signal s (16384 half2 each, natural order),
     *        s < batch (asynchronous); timing: nullptr or (device) 4 batch x phase_t::count stamps
     */
    static void pass1(const half2 *in, half2 *scratch, int batch, long long *timing, cudaStream_t stream);

    /// Pass 2 alone: out[s] = the combine of scratch[4 s .. 4 s + 3] (asynchronous)
    static void pass2(const half2 *scratch, half2 *out, int batch, cudaStream_t stream);

    /// The CTAs pass 1 runs (one per SM, at most 4 batch)
    static int grid(int batch);

private:
    half2 *m_scratch = nullptr;
    int m_group = 0;
};

} // namespace HFFT
