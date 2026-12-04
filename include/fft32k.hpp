/**
 * @file fft32k.hpp
 * @brief The N = 32768 FFT on Hopper tensor cores, a cluster of 2 CTAs per signal (src/fft32k_wgmma.cu)
 *
 * Forward, unnormalized (exp(-2 pi i k n / N), as cuFFT), interleaved complex halves (half2,
 * cuFFT's CUDA_C_16F), signals contiguous. The dataflow of py/dataflow32k.py (DESIGN32):
 * N = 8 x 4096, n = n' + 4096 n3. CTA c of a cluster loads the n' with bit 7 = c (all n3), does the
 * radix 8 over n3 with the twiddle W32768^(n' r) for them, keeps r = 4 c .. 4 c + 3 and writes
 * the other 4 r into the peer's work buffer (distributed shared memory); then each CTA runs the
 * four 4096-point FFTs of its r (the 3 radix-16 stages of fft16k_t, unchanged), stage 2 writes
 * X[r + 8 k'] into the slot of the CTA that stores that half of X, and each CTA TMA-stores its
 * contiguous half. Two remote mbarrier arrivals each way per signal (A after the front, B after
 * stage 2); see the kernel file.
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

namespace HFFT {

struct fft32k_t
{
    static constexpr int N = 32768;
    static constexpr int BYTES = N * 4;       ///< one signal (half2)
    static constexpr int CTA_BYTES = BYTES / 2; ///< one CTA's work buffer

    /// The clock stamps of a timing run, per signal and CTA (consumer thread 0)
    enum class phase_t {
        start = 0,      ///< before waiting for the signal's TMA load (its half)
        loaded,         ///< the load has landed
        front_local,    ///< radix 8 done, own outputs written (this thread)
        front_wait_b,   ///< the peer's B of the previous signal (its stage 2 done): may write into it
        front_remote,   ///< the peer's outputs written, consumer barrier; A sent
        wait_a,         ///< CTA 1: warpgroup 0 sends A (waits for its remote writes to land) and waits
                        ///< for the peer's; CTA 0: nothing (warpgroup 0's tiles are its own)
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
        write2,         ///< stage 2 written (local and remote slots, this thread)
        write2_sync,    ///< ... all consumers; B sent
        count
    };

    /// True when the current device can run it (compute capability 9.0, sm_90a code in the build)
    static bool available(std::string &why);

    /// out[b] = FFT(in[b]), b < batch (asynchronous); in, out: batch x N half2, 16 B aligned, not
    /// overlapping (out of place). Throws error_t on a negative batch, misaligned or overlapping arrays.
    /// Kernel attributes are set once per device, so it can be called on several GPUs.
    static void forward(const half2 *in, half2 *out, int batch, cudaStream_t stream);

    /**
     * @brief Runs the front only (radix 8, both CTAs, the exchange and sync A) and copies each CTA's
     *        work buffer (layout 0 of fft16k_t, r_lo = r - 4 c as its r) to dump + (2 b + c) x
     *        CTA_BYTES (synchronous); for the tests
     */
    static void debug_front(const half2 *in, int batch, uint8_t *dump, cudaStream_t stream);

    /// forward() with clock64 stamps: timing (device, batch x 2 x phase_t::count). Synchronous.
    static void timed(const half2 *in, half2 *out, int batch, long long *timing, cudaStream_t stream);

    /// The clusters a launch uses (min(batch, the clusters of 2 that fit on the device at once))
    static int clusters(int batch);
};

} // namespace HFFT
