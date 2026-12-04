/**
 * @file fft16k.hpp
 * @brief The N = 16384 FFT on Hopper tensor cores, persistent and warp specialized (src/fft16k_wgmma.cu)
 *
 * Forward, unnormalized (exp(-2 pi i k n / N), as cuFFT), interleaved complex halves (half2,
 * cuFFT's CUDA_C_16F), signals contiguous. A persistent grid (one CTA per SM): a producer warp
 * TMA-loads the signals into a ring of 2 slots, 2 consumer warpgroups transform them, with the
 * dataflow of py/dataflow16k.py (DESIGN):
 *
 *   load       TMA 3-dim box -> staging (64 KB, natural order, 128 B swizzle)
 *   radix 4    n = n' + 4096 n3:  y[r, n'] = W16384^(n' r) sum_n3 x[n' + 4096 n3] W4^(n3 r),
 *              f32, into the work buffer (planar f16: RE plane 32 KB, IM plane 32 KB), layout 0
 *   stage 0    rows (n0, n1, r), K = n2 -> K0, twiddle W256^(n1 K0),          -> layout 1
 *   stage 1    rows (K0, n0, r), K = n1 -> K1, twiddle W4096^(n0 (K0 + 16 K1)) -> layout 2
 *   stage 2    rows (K1, K0, r), K = n0 -> K2,  X[r + 4 (K0 + 16 K1 + 256 K2)] -> staging (store order)
 *   store      TMA 5-dim box -> natural order
 * Each stage is one GEMM of 1024 rows x 32 (re, im of 16 points) by the 32 x 32 real DFT16 matrix B:
 * 16 tiles of 64 rows, 8 per warpgroup (wgmma m64n32k16, A MN-major from shared memory, f32 D).
 *
 * The shared memory stores are the plan's (stmatrix.trans, st.b32, 8 B vectors), the twiddles are
 * made on the fly (a fast sine / cosine for a base, angle addition for the neighbours); see the
 * kernel file.
 *
 * The layouts (work buffer) as host functions, for the debug dump of the tests: a row has 10 bits
 * (digit0 = bits 0-3, digit1 = bits 4-7, r = bits 8-9), PERM[s][bit] = its slot, m0..m5 (0-5, row of
 * the tile) or t0..t3 (6-9, tile); element (row, a) of plane u is at
 *     u 32768 + t 2048 + (a / 8) 1024 + (a % 8) 128 + (((m / 8) ^ (a % 8)) 16) + (m % 8) 2.
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

namespace HFFT {

struct fft16k_t
{
    static constexpr int N = 16384;
    static constexpr int BYTES = N * 4;      ///< one signal (half2)
    static constexpr int PLANE = 32768;      ///< one plane of the work buffer
    static constexpr int PERM[3][10] = {{6, 7, 2, 3, 4, 5, 8, 9, 0, 1},
                                        {3, 4, 5, 6, 7, 8, 2, 9, 0, 1},
                                        {0, 3, 4, 5, 6, 7, 8, 9, 1, 2}};

    /// Where the debug run stops and dumps the work buffer
    enum class stop_t { none = 0, radix4 = 1, stage0 = 2, stage1 = 3 };

    /// True when the current device can run it (compute capability 9.0, sm_90a code in the build)
    static bool available(std::string &why);

    /// out[b] = FFT(in[b]), b < batch (asynchronous); in, out: batch x N half2, 16 B aligned, not
    /// overlapping (out of place). Throws error_t on a negative batch, misaligned or overlapping arrays.
    /// Kernel attributes are set once per device, so it can be called on several GPUs.
    static void forward(const half2 *in, half2 *out, int batch, cudaStream_t stream);

    /**
     * @brief Runs up to `stop` and copies each signal's work buffer (64 KB, layout of the next
     *        stage) to dump + b x BYTES (synchronous); for the tests
     */
    static void debug(const half2 *in, int batch, stop_t stop, uint8_t *dump, cudaStream_t stream);

    /// The clock stamps of a timing run, per signal (consumer thread 0, after each step)
    enum class phase_t {
        start = 0,      ///< before waiting for the signal's TMA load
        loaded,         ///< the load has landed
        radix4,         ///< radix 4 written (this thread)
        radix4_sync,    ///< ... all consumers (after releasing the previous slot)
        mma0,           ///< stage 0 wgmma done (this warpgroup)
        mma0_sync,      ///< ... both warpgroups
        write0,         ///< stage 0 written (this thread)
        write0_sync,
        mma1,
        mma1_sync,
        write1,
        write1_sync,
        mma2,
        mma2_sync,
        write2,         ///< stage 2 written into the slot (this thread)
        write2_sync,    ///< ... all consumers; the TMA store is issued next
        count
    };

    /**
     * @brief forward() with clock64 stamps: timing (device, batch x phase_t::count) gets the stamps
     *        of every signal (SM clock of the CTA that did it). Synchronous.
     */
    static void timed(const half2 *in, half2 *out, int batch, long long *timing, cudaStream_t stream);

    /// Byte offset of element (row, a) of plane u in layout s (see the file comment)
    static constexpr uint32_t work_offset(int s, int u, int row, int a)
    {
        auto m = 0u;
        auto t = 0u;
        for (auto i = 0; i < 10; ++i) {
            const auto bit = uint32_t(row >> i) & 1;
            const auto slot = PERM[s][i];
            if (6 > slot) {
                m |= bit << slot;
            } else {
                t |= bit << (slot - 6);
            }
        }
        const auto ka = uint32_t(a & 7);
        return uint32_t(u) * PLANE + (t << 11) + (uint32_t(a >> 3) << 10) + (ka << 7) + (((m >> 3) ^ ka) << 4)
               + ((m & 7) << 1);
    }
};

} // namespace HFFT
