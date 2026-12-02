/**
 * @file probe_tma.hpp
 * @brief Step 2 of the kernel plan: the TMA boxes of the N = 16384 kernel (src/probe_tma_wgmma.cu)
 *
 * One signal is 16384 complex halves = 16384 x 4 B = 64 KB, in the staging buffer as 512 lines of
 * 128 B (32 elements), 128 B swizzled: element i of the buffer's own order sits at
 *     line = sum_j bit(i, src[j]) << j   (j = 0..8; src lists the element-index bits 5..13)
 *     byte = line 128 + ((((i >> 2) & 7) ^ (line & 7)) 16) + (i & 3) 4
 * (py/dataflow16k.py, saddr()). Two orders, both from the plan's DESIGN:
 *   - load (src_in = 5, 6, ..., 13): natural order, one 3-dim box {32, 256, 2}: the lines in order;
 *   - store (src_out = 11, 12, 6, 7, 8, 9, 10, 5, 13): the order the last stage writes in without
 *     bank conflicts; one 5-dim box {32, 4, 32, 2, 2} puts it back in natural order in global:
 *       dim 0: bits 0-4 (contiguous)   dim 1: bits 11, 12 (stride 8 KB)   dim 2: bits 6-10 (256 B)
 *       dim 3: bit 5 (128 B)           dim 4: bit 13 and the signal index (32 KB)
 * The signal index shares dimension 4 with bit 13 (stride 32 KB): signal s is box coordinate 2 s,
 * so a batch of signals needs no sixth dimension.
 *
 * The probes move uint32 values (exact): tensor[s][k] = value(s, k) = (s << 16) | k.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace HFFT {

struct probe_tma_t
{
    static constexpr int N = 16384;        ///< elements (complex halves, 4 B) per signal
    static constexpr int BYTES = N * 4;    ///< one signal: 64 KB
    static constexpr int SRC_IN[9] = {5, 6, 7, 8, 9, 10, 11, 12, 13};
    static constexpr int SRC_OUT[9] = {11, 12, 6, 7, 8, 9, 10, 5, 13};

    /// The probe values
    static constexpr uint32_t value(int s, int k) { return (uint32_t(s) << 16) | uint32_t(k); }

    /// Byte offset of element i in a staging buffer of order src (see the file comment)
    static constexpr uint32_t staging_offset(const int (&src)[9], int i)
    {
        auto line = 0u;
        for (auto j = 0; j < 9; ++j) {
            line |= uint32_t((i >> src[j]) & 1) << j;
        }
        return (line << 7) + (((uint32_t(i >> 2) & 7) ^ (line & 7)) << 4) + (uint32_t(i & 3) << 2);
    }

    /**
     * @brief TMA-loads signal `signal` of `batch` signals at `tensor` (device, batch x N) with the
     *        load box into shared memory and copies the 64 KB staging buffer as it is to `dump`
     *        (device, N values). Synchronous.
     */
    static void load(const uint32_t *tensor, int batch, int signal, uint32_t *dump, cudaStream_t stream);

    /**
     * @brief Writes value(signal, k) into a staging buffer in the store order (at
     *        staging_offset(SRC_OUT, k)) and TMA-stores it with the 5-dim box into signal `signal`
     *        of `batch` signals at `tensor` (device). Synchronous.
     */
    static void store(uint32_t *tensor, int batch, int signal, cudaStream_t stream);

    /**
     * Store throughput (step 5, the 32K redesign): one CTA per SM streams TMA stores of a 64 KB
     * shared memory buffer into `tensor` (signals of 32768 elements, batch of them: 2 x batch
     * items of 64 KB; item w: signal w / 2, half / CTA d = w % 2). The output boxes:
     *   contiguous         the 16K kind: elements 16384 d .. + 16383 of the signal, 3-dim box {32, 256, 2}
     *   strided            the redesign (py/dataflow32k.py DESIGN32): X[r + 8 k'], r = 4 d .. 4 d + 3
     *                      (16 B rows every 32 B), box {4, 4, 32, 16, 2} of the view {8 (r), 4 (k' bits
     *                      9, 10), 32 (bits 4-8), 16 (bits 0-3), 2 x batch (bit 11 and the signal)},
     *                      no swizzle
     *   strided_swizzled   the same with the 128 B swizzle (the layout the stage 2 writes would use)
     *   global_contiguous  no TMA: 256 threads, st.global.v4 (16 B per lane), contiguous 64 KB
     *   global_strided     no TMA: st.global.v4 of the 16 B runs X[4 d + r_lo + 8 k'] (every 32 B;
     *                      the two halves d of a signal are neighbouring items, so neighbouring CTAs
     *                      fill the two halves of each 32 B sector at about the same time)
     * Asynchronous (time it with time_calls()).
     */
    enum class store_box_t { contiguous = 0, strided = 1, strided_swizzled = 2, global_contiguous = 3, global_strided = 4 };
    static void store_stream(store_box_t box, uint32_t *tensor, int batch, cudaStream_t stream);
};

} // namespace HFFT
