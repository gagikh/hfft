/**
 * @file probe_cluster.hpp
 * @brief Step 5 of the kernel plan: what the 2-CTA cluster of the N = 32768 kernel needs
 *        (py/dataflow32k.py), measured on the device (src/probe_cluster_wgmma.cu)
 *
 * Clusters of 2 CTAs (256 threads each), grid = 2 x clusters (one CTA per SM, as the kernel):
 *   write bandwidth: both CTAs of every cluster write 32 KB passes into the peer's shared memory
 *       (st.shared::cluster) or their own (st.shared), with the warp patterns of the kernel: 8 B per
 *       lane (the front, st.v2) or 4 B per lane (stage 2, st.b32), 256 B / 128 B per instruction,
 *       contiguous (free of bank conflicts). Bytes per SM clock and CTA.
 *       bulk: thread 0 of each CTA copies its 32 KB as two 16 KB cp.async.bulk.shared::cluster.
 *       shared::cta into the peer, completing on the peer's mbarrier (tx bytes), BULK_PASSES times;
 *       the time ends when this CTA's own mbarrier has all the peer's bytes (the 32K front's
 *       exchange done by the copy engine: no release drain).
 *   sync latency: the cluster sync of the kernel, ping-pong: the 256 threads sync (named barrier),
 *       thread 0 arrives on an mbarrier of the peer (release.cluster), all wait on their own
 *       (acquire.cluster); two mbarriers used alternately (as syncs A and B), so neither CTA can be
 *       two phases ahead. SM clocks per sync.
 *   remote tile: CTA 1 writes a 64 x 32 f16 wgmma A tile (MN-major, 128 B swizzle, the layout of
 *       probe_wgmma) into CTA 0's shared memory, the cluster sync, CTA 0 multiplies it (wgmma
 *       m64n32k16) by a local B; with the async-proxy fence on the writer (fence.proxy.async.
 *       shared::cluster before the arrival), on the reader (fence.proxy.async.shared::cta after the
 *       wait), both, or none. D = A B (64 x 32 f32).
 */

#pragma once

#include <cuda_runtime_api.h>

#include <string>

namespace HFFT {

struct probe_cluster_t
{
    enum class write_t { local_v2 = 0, remote_v2 = 1, local_b32 = 2, remote_b32 = 3, bulk = 4 };
    enum class fence_t { none = 0, writer = 1, reader = 2, both = 3 };

    static constexpr int PASSES = 64;         ///< 32 KB passes per CTA in a bandwidth run
    static constexpr int BULK_PASSES = 16;    ///< ... of the bulk copies (one mbarrier phase: < 1 MB of tx)
    static constexpr int PASS_BYTES = 32768;
    static constexpr int SYNCS = 1024;        ///< round trips in a latency run

    /// sm_90a code in the build and a device of compute capability 9.0 (probe_tile_t::available())
    static bool available(std::string &why);

    /// Median over the CTAs of the bytes per SM clock one CTA writes (PASSES x PASS_BYTES, the time
    /// includes the cluster barrier that makes the last writes visible). Synchronous.
    static double write_bytes_per_clock(write_t kind, int clusters);

    /// Median over the CTAs of the SM clocks per cluster sync (SYNCS round trips). Synchronous.
    static double sync_clocks(int clusters);

    /// D (device, 64 x 32 f32, row-major) = A (device, 64 x 32 f32, rounded to f16) times B
    /// (device, 32 x 32 f32, rounded to f16), A written by the peer CTA. Synchronous.
    static void remote_tile(const float *A, const float *B, float *D, fence_t fence);
};

} // namespace HFFT
