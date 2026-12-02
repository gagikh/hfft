/**
 * @file fft32k_wgmma.cu
 * @brief The N = 32768 FFT, a cluster of 2 CTAs per signal, persistent (include/fft32k.hpp)
 *
 * The dataflow, layouts and schedule of py/dataflow32k.py (DESIGN32, check_schedule()).
 * Grid: 2 x clusters CTAs, __cluster_dims__(2, 1, 1); cluster b does signals b, b + clusters, ...
 * Each CTA: 384 threads as fft16k (a producer warpgroup, setmaxnreg.dec 40; 2 consumer
 * warpgroups, 232), and the shared memory of fft16k (ring 2 x 64 KB, work 64 KB, B 4 KB), plus
 * the cluster mbarriers A and B.
 *
 * CTA d (cluster rank), signal i, slot s = i % 2:
 *   producer   waits empty[s], TMA-loads its half (n' bit 7 = d, all n3: a 5-dim box) into slot s
 *   front      radix 8 over n3 (two 4-point DFTs and the W8 butterflies) and W32768^(n' r) by
 *              recurrence from one fast sine / cosine; r = 4 d + r_lo into the own work buffer at
 *              once (st.shared.v2), the peer's 4 r kept in registers (32 per thread) until the
 *              peer's B of signal i - 1 has arrived (its stage 2 wgmma has read its work buffer),
 *              then st.shared::cluster.v2. Consumer 0 issues the TMA store of signal i - 1 right
 *              after that B wait (the peer's stage 2 writes into this slot are complete).
 *   A          consumer barrier, the first thread of warpgroup 1 - d arrives on the peer's A (the
 *              arrival waits for this CTA's remote writes to land); warpgroup d's tiles are its
 *              own front's (n' bit 7 = tile bit t3), it starts stage 0 at once; warpgroup 1 - d
 *              waits for the peer's A (acquire.cluster, then the async-proxy fence)
 *   stages     0, 1 as fft16k; consumer 0 releases slot s ^ 1 after stage 0's wgmma (the store of
 *              signal i - 1 has read it: bulk wait_group.read)
 *   stage 2    X[k], k = r_lo + 4 d + 8 k', into slot s of CTA k >> 14 (= the column block cb of the
 *              st.b32): st.shared or st.shared::cluster; consumer barrier, consumer 0 arrives on
 *              the peer's B
 * After the last signal consumer 0 waits for the last B and stores. Every CTA ends with a cluster
 * barrier (no CTA exits while its peer may still access its shared memory).
 * Writes to shared memory that the async proxy reads (wgmma, TMA store) are fenced: the writers'
 * own with fence.proxy.async before the consumer barrier, the peer's by the reader after its wait.
 *
 * Lives in hfft_wgmma (the *_wgmma.cu pattern): sm_90a code, no relocatable device code (setmaxnreg).
 * HFFT_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HFFT_NVRTC
#include <common.hpp>
#include <fft32k.hpp>
#include <probe_wgmma.hpp>
#include <tensor_map.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <string>
#endif

#include "fft_common.cuh"

namespace HFFT {

namespace {

constexpr int N = 32768;
constexpr int RING = 0;
constexpr int WORK = 2 * SLOT_BYTES;
constexpr int B_OFFSET = 3 * SLOT_BYTES;
constexpr int BAR_OFFSET = B_OFFSET + 4096;
constexpr int SMEM_BYTES = BAR_OFFSET + 64 + SWIZZLE_ATOM_BYTES; ///< + slack for the 1024 B alignment
constexpr int PHASES = 18;                                       ///< clock stamps per signal and CTA

#if HFFT_DEVICE_CODE

// ---------------------------------------------------------------- TMA (5-dim load, 4-dim store)

__device__ __forceinline__ void tma_load_5d(void *dst, const CUtensorMap *map, uint64_t *bar, int c0, int c1, int c2,
                                            int c3, int c4)
{
    asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(smem_u32(dst)),
                 "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(smem_u32(bar))
                 : "memory");
}

__device__ __forceinline__ void tma_store_4d(const CUtensorMap *map, uint32_t src, int c0, int c1, int c2, int c3)
{
    asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group"
                 " [%0, {%1, %2, %3, %4}], [%5];" ::"l"(reinterpret_cast<uint64_t>(map)),
                 "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(src)
                 : "memory");
}

// ---------------------------------------------------------------- index maps (all GF(2)-linear,
// so base ^ constant as in fft16k: see fft_common.cuh)

/// n' of CTA d's local index j (n' bits 0-6, 8-11; bit 7 = d)
__device__ __forceinline__ int nprime(int d, int j)
{
    return (j & 127) | (d << 7) | ((j >> 7) << 8);
}

/// Offset in the slot of local j = 4 (ctid + 256 jj) + e, n3 (natural order of the load box)
__device__ __forceinline__ uint32_t front_load(int ctid, int jj, int n3)
{
    return load_offset(uint32_t((ctid << 2) | (jj << 10) | (n3 << 11)));
}

/// Offset in a work buffer (layout 0, RE plane) of y[r_lo = 0][n'], n' of local j as above
__device__ __forceinline__ uint32_t front_store(int d, int ctid, int jj, int e)
{
    const auto n = nprime(d, (ctid << 2) | (jj << 10) | e);
    return work_offset<LAYOUT0>(0, n & 255, n >> 8);
}

/// Store order of the 4-dim store box (src_out = 12, 13, 7, 8, 9, 10, 11, 5, 6)
__device__ __forceinline__ uint32_t store_offset32(uint32_t i)
{
    const auto line = ((i >> 12) & 3) | (((i >> 7) & 31) << 2) | (((i >> 5) & 3) << 7);
    return (line << 7) + ((((i >> 2) & 7) ^ (line & 7)) << 4) + ((i & 3) << 2);
}

/// Stage 2, the st.b32 offset in the target slot of output c = 8 cb + 2 (lane % 4) + e of CTA d:
/// X[k], k = r_lo + 4 d + 8 (K0 + 16 K1 + 256 c), rows (K1, K0, r_lo); target CTA k >> 14 = cb
__device__ __forceinline__ uint32_t stage2_offset32(int d, int g, int warp, int lane, int j, int h, int cb, int e)
{
    const auto row = fragment_row<LAYOUT2>(g, warp, lane, j, h);
    const auto c = (cb << 3) | ((lane & 3) << 1) | e;
    const auto k = (row >> 8) | (d << 2) | ((((row >> 4) & 15) | ((row & 15) << 4) | (c << 8)) << 3);
    return store_offset32(uint32_t(k) & 16383);
}

// ---------------------------------------------------------------- the front

/// The 4-point DFT (W4 = -i): a[k] = sum x[m] (-i)^(m k)
__device__ __forceinline__ void dft4(cf_t (&a)[4], cf_t x0, cf_t x1, cf_t x2, cf_t x3)
{
    a[0] = {x0.re + x1.re + x2.re + x3.re, x0.im + x1.im + x2.im + x3.im};
    a[1] = {x0.re + x1.im - x2.re - x3.im, x0.im - x1.re - x2.im + x3.re};
    a[2] = {x0.re - x1.re + x2.re - x3.re, x0.im - x1.im + x2.im - x3.im};
    a[3] = {x0.re - x1.im - x2.re + x3.im, x0.im + x1.re - x2.im - x3.re};
}

/**
 * Radix 8 over n3 + the twiddle W32768^(n' r) for CTA d's 2048 n' (8 per thread: j = 4 (ctid +
 * 256 jj) + e): y[r] = E[r % 4] + W8^r O[r % 4] (E, O: the 4-point DFTs of the even / odd n3),
 * W8^(r + 4) = -W8^r. The own r (4 d ..) go to the own work buffer now; the peer's are packed into
 * `stash` (re of r_lo 0, 1 | 2, 3, im of 0, 1 | 2, 3 per n') for the remote writes.
 * Twiddles: one fast sine / cosine (W^n' of the first n'), then the recurrence (fft_common.cuh,
 * mul()): n' + 1 by W^1 (e), n' + 2048 by W^2048 (jj), W^(r n') = W^((r - 1) n') . W^n'.
 */
__device__ __forceinline__ void front(const uint8_t *slot, uint32_t work_addr, int d, int ctid,
                                      uint32_t (&stash)[8][4])
{
    const auto load_base = front_load(ctid, 0, 0);
    const auto store_base = front_store(d, ctid, 0, 0);
    constexpr float R2 = 0.70710678118654752f;
    const auto step = twiddle<15>(1);         // W^1: n' + 1
    const auto step_jj = twiddle<15>(2048);   // W^2048: n' + 2048 (the next jj)
    auto w_jj = twiddle<15>(nprime(d, ctid << 2)); // W^n' of jj = 0, e = 0
#pragma unroll
    for (auto jj = 0; jj < 2; ++jj) {
        uint4 q[8];
#pragma unroll
        for (auto n3 = 0; n3 < 8; ++n3) {
            q[n3] = *reinterpret_cast<const uint4 *>(slot + (load_base ^ front_load(0, jj, n3)));
        }
        auto w1 = w_jj; // W^n'
#pragma unroll
        for (auto e = 0; e < 4; ++e) {
            cf_t x[8];
#pragma unroll
            for (auto n3 = 0; n3 < 8; ++n3) {
                const auto word = (&q[n3].x)[e];
                const auto h = *reinterpret_cast<const half2 *>(&word);
                x[n3] = {__low2float(h), __high2float(h)};
            }
            cf_t ev[4];
            cf_t od[4];
            dft4(ev, x[0], x[2], x[4], x[6]);
            dft4(od, x[1], x[3], x[5], x[7]);
            // W8^r O[r]: W8 = (1 - i) / sqrt 2, W8^2 = -i, W8^3 = -(1 + i) / sqrt 2
            const cf_t o1 = {R2 * (od[1].re + od[1].im), R2 * (od[1].im - od[1].re)};
            const cf_t o2 = {od[2].im, -od[2].re};
            const cf_t o3 = {R2 * (od[3].im - od[3].re), -R2 * (od[3].re + od[3].im)};
            cf_t y[8];
            y[0] = {ev[0].re + od[0].re, ev[0].im + od[0].im};
            y[4] = {ev[0].re - od[0].re, ev[0].im - od[0].im};
            y[1] = {ev[1].re + o1.re, ev[1].im + o1.im};
            y[5] = {ev[1].re - o1.re, ev[1].im - o1.im};
            y[2] = {ev[2].re + o2.re, ev[2].im + o2.im};
            y[6] = {ev[2].re - o2.re, ev[2].im - o2.im};
            y[3] = {ev[3].re + o3.re, ev[3].im + o3.im};
            y[7] = {ev[3].re - o3.re, ev[3].im - o3.im};
            // W^(r n'), r = 1 .. 7, by the recurrence over r
            auto wr = w1;
#pragma unroll
            for (auto r = 1; r < 8; ++r) {
                y[r] = mul(y[r], wr);
                if (7 > r) {
                    wr = mul(wr, w1);
                }
            }
            // both CTAs' r (r_lo = 0 .. 3 contiguous per plane): 4 words each
            uint32_t p[2][4];
#pragma unroll
            for (auto t = 0; t < 2; ++t) {
                p[t][0] = pack_half2(y[4 * t].re, y[4 * t + 1].re);
                p[t][1] = pack_half2(y[4 * t + 2].re, y[4 * t + 3].re);
                p[t][2] = pack_half2(y[4 * t].im, y[4 * t + 1].im);
                p[t][3] = pack_half2(y[4 * t + 2].im, y[4 * t + 3].im);
            }
            const auto at = work_addr + (store_base ^ front_store(0, 0, jj, e));
            // own: t = d, the peer's: t = 1 - d (selects, no run-time array index)
            st_shared_v2(at, d ? p[1][0] : p[0][0], d ? p[1][1] : p[0][1]);
            st_shared_v2(at + PLANE, d ? p[1][2] : p[0][2], d ? p[1][3] : p[0][3]);
#pragma unroll
            for (auto k = 0; k < 4; ++k) {
                stash[(jj << 2) | e][k] = d ? p[0][k] : p[1][k];
            }
            if (3 > e) {
                w1 = mul(w1, step); // recurrence over e: W^(n' + 1) = W^n' . W^1
            }
        }
        if (0 == jj) {
            w_jj = mul(w_jj, step_jj); // recurrence over jj: W^(n' + 2048) = W^n' . W^2048
        }
    }
}

/// The peer's outputs of the front, into its work buffer (peer_work: shared::cluster address)
__device__ __forceinline__ void front_remote(uint32_t peer_work, int d, int ctid, const uint32_t (&stash)[8][4])
{
    const auto store_base = front_store(d, ctid, 0, 0);
#pragma unroll
    for (auto jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (auto e = 0; e < 4; ++e) {
            const auto at = peer_work + (store_base ^ front_store(0, 0, jj, e));
            const auto &v = stash[(jj << 2) | e];
            st_cluster_v2(at, v[0], v[1]);
            st_cluster_v2(at + PLANE, v[2], v[3]);
        }
    }
}

/// Stage 2: layout 2 -> slot s of CTA cb (own: st.shared, the peer's: st.shared::cluster)
__device__ __forceinline__ void stage2_32(float (&dd)[8][16], uint32_t slot_addr, uint32_t peer_slot, int d, int g,
                                          int warp, int lane)
{
    // as fft16k's stage 2: the addresses after the wgmma wait (they would spill next to the D)
    asm volatile("" : "+r"(g), "+r"(warp), "+r"(lane));
    const auto at_base = stage2_offset32(d, g, warp, lane, 0, 0, 0, 0);
#pragma unroll
    for (auto j = 0; j < 8; ++j) {
#pragma unroll
        for (auto h = 0; h < 2; ++h) {
#pragma unroll
            for (auto cb = 0; cb < 2; ++cb) {
#pragma unroll
                for (auto e = 0; e < 2; ++e) {
                    const auto i = (cb << 2) | (h << 1) | e;
                    const auto off = at_base ^ stage2_offset32(0, 0, 0, 0, j, h, cb, e);
                    const auto v = pack_half2(dd[j][i], dd[j][i + 8]);
                    if (cb == d) {
                        st_shared_b32(slot_addr + off, v);
                    } else {
                        st_cluster_b32(peer_slot + off, v);
                    }
                }
            }
        }
    }
}

#endif // HFFT_DEVICE_CODE

} // namespace

/// Persistent, clusters of 2: cluster b does signals b, b + gridDim.x / 2, ... < batch.
/// debug: dump the work buffers after the front and skip the stages (no store)
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(THREADS, 1)
    hfft_fft32k_kernel(const __grid_constant__ CUtensorMap map_in, const __grid_constant__ CUtensorMap map_out,
                       int batch, int debug, uint8_t *__restrict__ dump, long long *__restrict__ timing)
{
#if HFFT_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = aligned_smem(dyn_smem);
    auto *bars = reinterpret_cast<uint64_t *>(smem + BAR_OFFSET);
    auto *full = bars;       // [2] TMA bytes
    auto *empty = bars + 2;  // [2] one consumer arrival
    auto *bar_a = bars + 4;  // the peer's A (its front's writes into this CTA are complete)
    auto *bar_b = bars + 5;  // the peer's B (its stage 2 writes into this CTA are complete)
    const auto tid = int(threadIdx.x);
    const auto d = int(cluster_rank());
    const auto peer = uint32_t(d ^ 1);
    const auto cluster = int(blockIdx.x) >> 1;
    const auto clusters = int(gridDim.x) >> 1;

    if (0 == tid) {
        mbar_init(&full[0], 1);
        mbar_init(&full[1], 1);
        mbar_init(&empty[0], 1);
        mbar_init(&empty[1], 1);
        mbar_init(bar_a, 1);
        mbar_init(bar_b, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_barrier(); // both CTAs' barriers initialized before any remote arrival

    if (128 > tid) {
        // ---------------------------------------------------------------- producer
#if HFFT_SETMAXNREG
        setmaxnreg_dec<PRODUCER_REGS>();
#endif
        if (0 == tid) {
            for (auto i = 0;; ++i) {
                const auto signal = cluster + i * clusters;
                if (signal >= batch) {
                    break;
                }
                const auto s = i & 1;
                mbar_wait(&empty[s], ((i >> 1) & 1) ^ 1); // the first use of a slot passes at once
                mbar_arrive_expect_tx(&full[s], SLOT_BYTES);
                tma_load_5d(smem + RING + s * SLOT_BYTES, &map_in, &full[s], 0, 0, d, 0, signal << 3);
            }
        }
    } else {
        // ---------------------------------------------------------------- consumers
#if HFFT_SETMAXNREG
        setmaxnreg_inc<CONSUMER_REGS>();
#endif
        const auto ctid = tid - 128;
        const auto g = ctid >> 7;
        const auto warp = (ctid & 127) >> 5;
        const auto lane = ctid & 31;
        auto *work = smem + WORK;
        const auto work_addr = smem_u32(work);
        const auto peer_work = mapa(work_addr, peer);
        const auto b_addr = smem_u32(smem + B_OFFSET);
        const auto peer_a = mapa(smem_u32(bar_a), peer);
        const auto peer_b = mapa(smem_u32(bar_b), peer);

        build_b(smem + B_OFFSET, ctid);
        fence_proxy_async();
        consumer_sync();

        float dd[8][16];
        uint32_t stash[8][4];
        auto count = 0; // signals done
        for (auto i = 0;; ++i) {
            const auto signal = cluster + i * clusters;
            if (signal >= batch) {
                break;
            }
            count = i + 1;
            const auto s = i & 1;
            auto *slot = smem + RING + s * SLOT_BYTES;
            const auto slot_addr = smem_u32(slot);
            auto *stamps = nullptr != timing && 0 == ctid ? timing + (size_t(signal) * 2 + d) * PHASES : nullptr;
            const auto stamp = [stamps](int phase) {
                if (nullptr != stamps) {
                    stamps[phase] = clock64();
                }
            };
            stamp(0);
            mbar_wait(&full[s], (i >> 1) & 1);
            stamp(1);

            front(slot, work_addr, d, ctid, stash);
            stamp(2);
            if (0 < i) {
                // the peer's B of signal i - 1: its stage 2 wgmma has read its work buffer, and its
                // stage 2 writes into slot s ^ 1 of this CTA are complete
                mbar_wait_cluster(bar_b, uint32_t(i - 1) & 1);
                if (0 == ctid && !debug) {
                    fence_proxy_async(); // the peer's writes, then the TMA store (async proxy)
                    tma_store_4d(&map_out, smem_u32(smem + RING + (s ^ 1) * SLOT_BYTES), 0,
                                 (((signal - clusters) << 1) | d) << 2, 0, 0);
                    bulk_commit();
                }
            }
            stamp(3);
            front_remote(peer_work, d, ctid, stash);
            fence_proxy_async();
            consumer_sync();
            stamp(4);
            // A is sent by the first thread of warpgroup 1 - d, the one that waits for the peer's A
            // anyway: the arrival's release waits until this CTA's remote writes have landed in the
            // peer (~19 B / clock), and warpgroup d must not wait for that (wgmma needs all of it)
            if (((1 - d) << 7) == ctid) {
                mbar_arrive_remote(peer_a);
            }
            if (g != d) {
                // this warpgroup's tiles are the peer's front's
                mbar_wait_cluster(bar_a, uint32_t(i) & 1);
                fence_proxy_async();
            }
            stamp(5);
            if (debug) {
                consumer_sync();
                dump_work(work, dump + (size_t(signal) * 2 + d) * SLOT_BYTES, ctid);
                consumer_sync();
                if (0 == ctid) {
                    if (0 < i) {
                        mbar_arrive(&empty[s ^ 1]);
                    }
                    mbar_arrive_remote(peer_b);
                }
                continue;
            }

            stage_mma(dd, work_addr, b_addr, g);
            stamp(6);
            if (0 == ctid && 0 < i) {
                bulk_wait_read<0>();        // the store of signal i - 1 has read slot s ^ 1
                mbar_arrive(&empty[s ^ 1]); // the producer may load signal i + 1 there
            }
            consumer_sync(); // every tile read by both warpgroups: the work buffer may be overwritten
            stamp(7);
            stage0(dd, work_addr, g, warp, lane);
            stamp(8);
            fence_proxy_async();
            consumer_sync();
            stamp(9);

            stage_mma(dd, work_addr, b_addr, g);
            stamp(10);
            consumer_sync();
            stamp(11);
            stage1(dd, work_addr, g, warp, lane);
            stamp(12);
            fence_proxy_async();
            consumer_sync();
            stamp(13);

            stage_mma(dd, work_addr, b_addr, g);
            stamp(14);
            consumer_sync();
            stamp(15);
            stage2_32(dd, slot_addr, mapa(slot_addr, peer), d, g, warp, lane);
            stamp(16);
            fence_proxy_async();
            consumer_sync();
            stamp(17);
            if (0 == ctid) {
                mbar_arrive_remote(peer_b);
            }
        }
        if (0 < count) {
            // the last signal: the peer's B, then its store
            mbar_wait_cluster(bar_b, uint32_t(count - 1) & 1);
            if (0 == ctid) {
                if (!debug) {
                    fence_proxy_async();
                    const auto last = cluster + (count - 1) * clusters;
                    tma_store_4d(&map_out, smem_u32(smem + RING + ((count - 1) & 1) * SLOT_BYTES), 0,
                                 ((last << 1) | d) << 2, 0, 0);
                    bulk_commit();
                }
                bulk_wait<0>(); // the stores complete before the CTA ends
            }
        }
    }
    cluster_barrier(); // no CTA exits while its peer may still access its shared memory
#endif
}

#ifndef HFFT_NVRTC

namespace {

/// The load box (py/dataflow32k.py load_box()): 5 dims, half c = n' bit 7
CUtensorMap map_in(const half2 *in, int batch)
{
    const uint64_t dims[5] = {32, 4, 2, 16, 8 * uint64_t(batch)};
    const uint64_t strides[4] = {128, 512, 1024, 16384};
    const uint32_t box[5] = {32, 4, 1, 16, 8};
    return make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 5, in, dims, strides, box);
}

/// The store box (py/dataflow32k.py store_box()): 4 dims, the store order -> a contiguous half
CUtensorMap map_out(const half2 *out, int batch)
{
    const uint64_t dims[4] = {32, 4 * 2 * uint64_t(batch), 32, 4};
    const uint64_t strides[3] = {16384, 512, 128};
    const uint32_t box[4] = {32, 4, 32, 4};
    return make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, out, dims, strides, box);
}

/// Once per process: the shared memory opt-in, the register check of the handover, the clusters
/// that fit on the device at once (cudaOccupancyMaxActiveClusters)
int prepare()
{
    static const auto max_clusters = [] {
        CUDA_CHECK(cudaFuncSetAttribute(hfft_fft32k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
#if HFFT_SETMAXNREG
        cudaFuncAttributes attributes = {};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, hfft_fft32k_kernel));
        if (HANDOVER_REGS != attributes.numRegs) {
            CV_Error(cv::Error::StsInternal, "fft32k: the kernel has " + std::to_string(attributes.numRegs)
                                                 + " registers per thread, the register handover needs "
                                                 + std::to_string(HANDOVER_REGS));
        }
#endif
        auto device = 0;
        auto sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        cudaLaunchConfig_t config = {};
        config.gridDim = dim3(2 * (sms >> 1));
        config.blockDim = dim3(THREADS);
        config.dynamicSmemBytes = SMEM_BYTES;
        auto clusters = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveClusters(&clusters, hfft_fft32k_kernel, &config));
        return std::max(1, clusters);
    }();
    return max_clusters;
}

void launch(const half2 *in, half2 *out, int batch, int debug, uint8_t *dump, long long *timing, cudaStream_t stream)
{
    if (0 == batch) {
        return;
    }
    const auto clusters = std::min(batch, prepare());
    hfft_fft32k_kernel<<<2 * clusters, THREADS, SMEM_BYTES, stream>>>(map_in(in, batch), map_out(out, batch), batch,
                                                                      debug, dump, timing);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool fft32k_t::available(std::string &why)
{
    return probe_tile_t::available(why);
}

int fft32k_t::clusters(int batch)
{
    return std::min(batch, prepare());
}

void fft32k_t::forward(const half2 *in, half2 *out, int batch, cudaStream_t stream)
{
    launch(in, out, batch, 0, nullptr, nullptr, stream);
}

void fft32k_t::debug_front(const half2 *in, int batch, uint8_t *dump, cudaStream_t stream)
{
    // the output map needs a valid address: the dump (as large), never stored to
    launch(in, reinterpret_cast<half2 *>(dump), batch, 1, dump, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void fft32k_t::timed(const half2 *in, half2 *out, int batch, long long *timing, cudaStream_t stream)
{
    static_assert(PHASES == int(phase_t::count), "the phase list of fft32k_t");
    launch(in, out, batch, 0, nullptr, timing, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

#endif // HFFT_NVRTC

} // namespace HFFT
