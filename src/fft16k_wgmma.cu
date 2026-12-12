/**
 * @file fft16k_wgmma.cu
 * @brief Step 4: the N = 16384 FFT, persistent and warp specialized (include/fft16k.hpp)
 *
 * Grid: min(batch, SMs) CTAs; CTA b does signals b, b + gridDim.x, ... 384 threads, 3 warpgroups:
 *   warpgroup 0, the producer: one thread TMA-loads the signals into a ring of 2 slots (64 KB each);
 *       setmaxnreg.dec 40.
 *   warpgroups 1, 2, the consumers (256 threads, named barrier 1): the FFT of the signal in slot
 *       i % 2; warpgroup g owns tiles 8 g .. 8 g + 7 of every stage (8 x 16 f32 accumulators = 128
 *       registers); setmaxnreg.inc 232 (128 x 40 + 256 x 232 = 64512 <= 65536).
 * Shared memory (dynamic, aligned to 1024 B by hand):
 *   ring     0       2 x 64 KB  TMA in (natural order), then the output of the same signal (store order)
 *   work     128 KB  64 KB      planar f16: RE plane, IM plane (16 tiles x 2 KB each), in place
 *   B        192 KB  4 KB       DFT16 as a 32 x 32 real matrix, K-major 128 B swizzle
 *   mbarriers                   full[2] (TMA bytes), empty[2] (one consumer arrival)
 *
 * Signal i (slot s = i % 2): wait full[s]; radix 4 slot -> work; consumer 0 waits until the store of
 * signal i - 1 has read slot s ^ 1 (bulk wait_group.read) and releases it (empty[s ^ 1]), so the
 * producer loads signal i + 1 while stages 0-2 of signal i run; stage 2 writes the result into slot
 * s; consumer 0 issues its TMA store.
 *
 * A stage reads all 16 tiles (wgmma, async proxy), waits, syncs the consumers, then writes the next
 * layout over them (fence.proxy.async, sync). The stores of the plan (py/dataflow16k.py, DESIGN),
 * all free of bank conflicts there:
 *   radix 4   8 B per plane: r = 0 .. 3 of one n' (r is m0, m1 of layout 0)
 *   stage 0   stmatrix.x4.trans: for each tile and half h, the 4 8 x 8 matrices (Re, Im) x (c 0-7,
 *             8-15); each column c of 8 rows is 16 contiguous bytes in layout 1
 *   stage 1   st.b32: (c, c + 1) of one plane
 *   stage 2   st.b32: (re, im) of one output, store order of the 5-dim TMA box
 * Addresses: a base per thread and stage XOR a compile-time constant per element (see radix4_load()).
 * Twiddles on the fly in f32: __sincosf of the angle reduced to [-pi, pi] for a base, then angle
 * addition (complex products) for the neighbours: radix 4 W^(n' r) = (W^n')^r, n' + 1 = n' times W^1,
 * n' + 1024 = n' times W^1024;
 * stages: the four columns c = 2q, 2q + 1, 2q + 8, 2q + 9 of a thread from the base at 2q and the
 * steps for c + 1, c + 8.
 *
 * D fragment of m64n32k16: warp w of the warpgroup has rows 16 w .. 16 w + 15; register i:
 * row 16 w + lane / 4 + 8 ((i / 2) % 2), column 8 (i / 4) + 2 (lane % 4) + i % 2. Columns 0-15 are
 * Re of the 16 outputs c, 16-31 Im: register i (i < 8) holds Re(c), i + 8 Im(c) of the same c.
 *
 * Debug runs (stop > 0) dump the work buffer after radix 4 / stage 0 / stage 1 and skip the rest
 * of the signal (no store). Timing runs (timing != nullptr): consumer thread 0 writes clock64 at
 * the PHASES phase boundaries of every signal to timing[signal][phase] (fft16k_t::phase_t).
 *
 * Lives in hfft_wgmma (the *_wgmma.cu pattern): sm_90a code, no relocatable device code (setmaxnreg).
 * HFFT_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HFFT_NVRTC
#include <common.hpp>
#include <fft16k.hpp>
#include <probe_wgmma.hpp>
#include <tensor_map.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <string>
#endif

/// Ablation builds for the review (tst: fftAblation in a build with -DHFFT_ABLATION=v), all but 0
/// for the measurement only: 0 the kernel; 1 a ring of one slot (the next load waits for the store,
/// nothing overlaps the stages); 2 the slot released after stage 2 instead of after the front; 3 not
/// persistent (one CTA per signal); 4 stage 2 writes the slot in natural order and a 3-dim TMA box
/// stores it (instead of the store order and the 5-dim box); 5 the front's twiddles by __sincosf
/// for every element instead of the recurrences
#ifndef HFFT_ABLATION
#define HFFT_ABLATION 0
#endif
#if 4 == HFFT_ABLATION
#define HFFT_STAGE2_NATURAL 1
#endif

#include "fft_common.cuh"

namespace HFFT {

namespace {

constexpr int N = 16384;
constexpr int BYTES = N * 4;
constexpr int RING = 0;
constexpr int WORK = 2 * BYTES;
constexpr int B_OFFSET = 3 * BYTES;
constexpr int BAR_OFFSET = B_OFFSET + 4096;
constexpr int SMEM_BYTES = BAR_OFFSET + 64 + SWIZZLE_ATOM_BYTES; ///< + slack for the 1024 B alignment
constexpr int PHASES = 16;                                       ///< clock stamps per signal (timing runs)

/// The front's cost study (paper, Section 5.1; tst: fft16kPhases in a build with -DHFFT_FRONT_VARIANT=v):
/// 0 the front, 1 without the twiddles (wrong results), 2 loads, conversions and stores only (wrong results)
#ifndef HFFT_FRONT_VARIANT
#define HFFT_FRONT_VARIANT 0
#endif

#if HFFT_DEVICE_CODE

/// Offset in the slot of element n' + 4096 n3 (natural order): n' = 4 (ctid + 256 j) + e
__device__ __forceinline__ uint32_t radix4_load(int ctid, int j, int n3)
{
    return load_offset(uint32_t((ctid << 2) | (j << 10) | (n3 << 12)));
}

/// Offset in the work buffer (layout 0, RE plane) of y[r = 0][n'], n' = 4 (ctid + 256 j) + e
__device__ __forceinline__ uint32_t radix4_store(int ctid, int j, int e)
{
    const auto n = (ctid << 2) | (j << 10) | e;
    return work_offset<LAYOUT0>(0, n & 255, n >> 8);
}

/// Radix 4 over n3 + the twiddle W16384^(n' r), slot (natural order) -> work, layout 0
__device__ __forceinline__ void radix4(const uint8_t *slot, uint32_t work_addr, int ctid)
{
    const auto load_base = radix4_load(ctid, 0, 0);
    const auto store_base = radix4_store(ctid, 0, 0);
    // Twiddles W^(n' r), n' = 4 (ctid + 256 j) + e: one fast sine / cosine per thread (W^n' of
    // j = 0, e = 0), the rest by the recurrence W^(n alpha) = W^((n - 1) alpha) . W^alpha (mul()):
    //   over j:  W^(n' + 1024) = W^n' . W^1024   (w_j, 3 steps)
    //   over e:  W^(n' + 1)    = W^n' . W^1      (w1, 3 steps from w_j)
    //   over r:  W^(2 n') = W^n' . W^n',  W^(3 n') = W^(2 n') . W^n'
    const auto step = twiddle<14>(1);     // W^1: n' + 1
    const auto step_j = twiddle<14>(1024); // W^1024: n' + 1024 (the next j)
    auto w_j = twiddle<14>(ctid << 2);     // W^n' of j = 0, e = 0
#pragma unroll
    for (auto j = 0; j < 4; ++j) {
        uint4 q[4];
#pragma unroll
        for (auto n3 = 0; n3 < 4; ++n3) {
            q[n3] = *reinterpret_cast<const uint4 *>(slot + (load_base ^ radix4_load(0, j, n3)));
        }
        auto w1 = w_j; // W^n'
#pragma unroll
        for (auto e = 0; e < 4; ++e) {
            float xr[4];
            float xi[4];
#pragma unroll
            for (auto n3 = 0; n3 < 4; ++n3) {
                const auto word = (&q[n3].x)[e];
                const auto h = *reinterpret_cast<const half2 *>(&word);
                xr[n3] = __low2float(h);
                xi[n3] = __high2float(h);
            }
            // y[r] = sum x[n3] (-i)^(n3 r)
            cf_t y[4];
#if 2 == HFFT_FRONT_VARIANT
            for (auto r = 0; r < 4; ++r) {
                y[r] = {xr[r], xi[r]};
            }
#else
            y[0] = {xr[0] + xr[1] + xr[2] + xr[3], xi[0] + xi[1] + xi[2] + xi[3]};
            y[1] = {xr[0] + xi[1] - xr[2] - xi[3], xi[0] - xr[1] - xi[2] + xr[3]};
            y[2] = {xr[0] - xr[1] + xr[2] - xr[3], xi[0] - xi[1] + xi[2] - xi[3]};
            y[3] = {xr[0] - xi[1] - xr[2] + xi[3], xi[0] + xr[1] - xi[2] - xr[3]};
#endif
#if 0 == HFFT_FRONT_VARIANT && 5 == HFFT_ABLATION
            const auto n = (ctid << 2) | (j << 10) | e; // n': a sine / cosine for every W^(n' r)
            y[1] = mul(y[1], twiddle<14>(n));
            y[2] = mul(y[2], twiddle<14>(2 * n));
            y[3] = mul(y[3], twiddle<14>(3 * n));
#elif 0 == HFFT_FRONT_VARIANT
            const auto w2 = mul(w1, w1); // recurrence over r: W^(2 n') = W^n' . W^n'
            y[1] = mul(y[1], w1);        // apply W^n'
            y[2] = mul(y[2], w2);        // apply W^(2 n')
            y[3] = mul(y[3], mul(w2, w1)); // recurrence: W^(3 n') = W^(2 n') . W^n', applied
#endif
            // r = 0 .. 3 are m0, m1 of layout 0: 8 contiguous bytes per plane
            const auto at = work_addr + (store_base ^ radix4_store(0, j, e));
            st_shared_v2(at, pack_half2(y[0].re, y[1].re), pack_half2(y[2].re, y[3].re));
            st_shared_v2(at + PLANE, pack_half2(y[0].im, y[1].im), pack_half2(y[2].im, y[3].im));
            if (3 > e) {
                w1 = mul(w1, step); // recurrence over e: W^(n' + 1) = W^n' . W^1
            }
        }
        if (3 > j) {
            w_j = mul(w_j, step_j); // recurrence over j: W^(n' + 1024) = W^n' . W^1024
        }
    }
}

#if 4 == HFFT_ABLATION
__device__ __forceinline__ void tma_store_3d(const CUtensorMap *map, const void *src, int c0, int c1, int c2)
{
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group"
                 " [%0, {%1, %2, %3}], [%4];" ::"l"(reinterpret_cast<uint64_t>(map)),
                 "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(src))
                 : "memory");
}
#endif

#endif // HFFT_DEVICE_CODE

} // namespace

/// Persistent: CTA b does signals b, b + gridDim.x, ... < batch; stop > 0: debug run (dump)
extern "C" __global__ void __launch_bounds__(THREADS, 1)
    hfft_fft16k_kernel(const __grid_constant__ CUtensorMap map_in, const __grid_constant__ CUtensorMap map_out,
                       int batch, int stop, uint8_t *__restrict__ dump, long long *__restrict__ timing)
{
#if HFFT_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = aligned_smem(dyn_smem);
    auto *bars = reinterpret_cast<uint64_t *>(smem + BAR_OFFSET);
    auto *full = bars;      // [2]
    auto *empty = bars + 2; // [2]
    const auto tid = int(threadIdx.x);

    if (0 == tid) {
        mbar_init(&full[0], 1);
        mbar_init(&full[1], 1);
        mbar_init(&empty[0], 1);
        mbar_init(&empty[1], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (128 > tid) {
        // ---------------------------------------------------------------- producer
#if HFFT_SETMAXNREG
        setmaxnreg_dec<PRODUCER_REGS>();
#endif
        if (0 == tid) {
            for (auto i = 0;; ++i) {
                const auto signal = int(blockIdx.x) + i * int(gridDim.x);
                if (signal >= batch) {
                    break;
                }
#if 1 == HFFT_ABLATION
                const auto s = 0;   // one slot: use i of it
                const auto use = i;
#else
                const auto s = i & 1; // use i / 2 of slot s
                const auto use = i >> 1;
#endif
                mbar_wait(&empty[s], (use & 1) ^ 1); // the first use of a slot passes at once
                mbar_arrive_expect_tx(&full[s], BYTES);
                tma_load_3d(smem + RING + s * BYTES, &map_in, &full[s], 0, 0, signal << 1);
            }
        }
        return;
    }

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
    const auto b_addr = smem_u32(smem + B_OFFSET);

    build_b(smem + B_OFFSET, ctid);
    fence_proxy_async();
    consumer_sync();

    float d[8][16];
    for (auto i = 0;; ++i) {
        const auto signal = int(blockIdx.x) + i * int(gridDim.x);
        if (signal >= batch) {
            break;
        }
#if 1 == HFFT_ABLATION
        const auto s = 0;
        const auto use = i;
#else
        const auto s = i & 1;
        const auto use = i >> 1;
#endif
        auto *slot = smem + RING + s * BYTES;
        auto *stamps = nullptr != timing && 0 == ctid ? timing + size_t(signal) * PHASES : nullptr;
        const auto stamp = [stamps](int phase) {
            if (nullptr != stamps) {
                stamps[phase] = clock64();
            }
        };
        stamp(0);
        mbar_wait(&full[s], use & 1);
        stamp(1);

        radix4(slot, work_addr, ctid);
        stamp(2);
#if 1 != HFFT_ABLATION && 2 != HFFT_ABLATION
        if (0 == ctid && 0 < i) {
            bulk_wait_read<0>();    // the store of signal i - 1 has read slot s ^ 1
            mbar_arrive(&empty[s ^ 1]); // the producer may load signal i + 1 there
        }
#endif
        fence_proxy_async();
        consumer_sync();
        stamp(3);
        if (1 == stop) {
            dump_work(work, dump + size_t(signal) * BYTES, ctid);
            consumer_sync();
            continue;
        }

        stage_mma(d, work_addr, b_addr, g);
        stamp(4);
        consumer_sync(); // every tile read by both warpgroups: the work buffer may be overwritten
        stamp(5);
        stage0(d, work_addr, g, warp, lane);
        stamp(6);
        fence_proxy_async();
        consumer_sync();
        stamp(7);
        if (2 == stop) {
            dump_work(work, dump + size_t(signal) * BYTES, ctid);
            consumer_sync();
            continue;
        }

        stage_mma(d, work_addr, b_addr, g);
        stamp(8);
        consumer_sync();
        stamp(9);
        stage1(d, work_addr, g, warp, lane);
        stamp(10);
        fence_proxy_async();
        consumer_sync();
        stamp(11);
        if (3 == stop) {
            dump_work(work, dump + size_t(signal) * BYTES, ctid);
            consumer_sync();
            continue;
        }

        stage_mma(d, work_addr, b_addr, g);
        stamp(12);
        consumer_sync();
        stamp(13);
        stage2(d, smem_u32(slot), g, warp, lane);
        stamp(14);
        fence_proxy_async();
        consumer_sync();
        stamp(15);
        if (0 == ctid) {
#if 2 == HFFT_ABLATION
            if (0 < i) {
                bulk_wait_read<0>();    // late: the store of signal i - 1 has read slot s ^ 1
                mbar_arrive(&empty[s ^ 1]);
            }
#endif
#if 4 == HFFT_ABLATION
            tma_store_3d(&map_out, slot, 0, 0, signal << 1);
#else
            tma_store_5d(&map_out, slot, 0, 0, 0, 0, signal << 1);
#endif
            bulk_commit();
#if 1 == HFFT_ABLATION
            bulk_wait_read<0>();    // one slot: the next load waits until this store has read it
            mbar_arrive(&empty[0]);
#endif
        }
    }
    if (0 == ctid) {
        bulk_wait<0>(); // the last stores complete before the CTA ends
    }
#endif
}

#ifndef HFFT_NVRTC

namespace {

/// The load box (include/probe_tma.hpp): {32, 256, 2 x batch}, natural order
CUtensorMap map_in(const half2 *in, int batch)
{
    const uint64_t dims[3] = {32, 256, 2 * uint64_t(batch)};
    const uint64_t strides[2] = {128, 32768};
    const uint32_t box[3] = {32, 256, 2};
    return make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, in, dims, strides, box);
}

/// The store box (include/probe_tma.hpp): 5 dims, store order -> natural order
CUtensorMap map_out(const half2 *out, int batch)
{
#if 4 == HFFT_ABLATION
    return map_in(out, batch); // natural order in the slot: the load box
#endif
    const uint64_t dims[5] = {32, 4, 32, 2, 2 * uint64_t(batch)};
    const uint64_t strides[4] = {8192, 256, 128, 32768};
    const uint32_t box[5] = {32, 4, 32, 2, 2};
    return make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 5, out, dims, strides, box);
}

/// Once per device: the shared memory opt-in, the register check of the handover, the SM count
int prepare()
{
    return once_per_device([](int device) {
        CUDA_CHECK(cudaFuncSetAttribute(hfft_fft16k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
#if HFFT_SETMAXNREG
        cudaFuncAttributes attributes = {};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, hfft_fft16k_kernel));
        if (HANDOVER_REGS != attributes.numRegs) {
            HFFT_ERROR("fft16k: the kernel has " + std::to_string(attributes.numRegs)
                                                 + " registers per thread, the register handover needs "
                                                 + std::to_string(HANDOVER_REGS));
        }
#endif
        auto count = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        return count;
    });
}

void launch(const half2 *in, half2 *out, int batch, int stop, uint8_t *dump, long long *timing, cudaStream_t stream)
{
    if (0 == batch) {
        return;
    }
#if 3 == HFFT_ABLATION
    prepare();
    const auto grid = batch; // not persistent: one CTA per signal
#else
    const auto grid = std::min(batch, prepare());
#endif
    hfft_fft16k_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(map_in(in, batch), map_out(out, batch), batch, stop,
                                                              dump, timing);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool fft16k_t::available(std::string &why)
{
    return probe_tile_t::available(why);
}

void fft16k_t::forward(const half2 *in, half2 *out, int batch, cudaStream_t stream)
{
    check_forward_args("fft16k_t::forward", in, out, batch, N);
    launch(in, out, batch, 0, nullptr, nullptr, stream);
}

void fft16k_t::debug(const half2 *in, int batch, stop_t stop, uint8_t *dump, cudaStream_t stream)
{
    // the output map needs a valid address: the dump (same size per signal), never stored to
    launch(in, reinterpret_cast<half2 *>(dump), batch, int(stop), dump, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void fft16k_t::timed(const half2 *in, half2 *out, int batch, long long *timing, cudaStream_t stream)
{
    static_assert(PHASES == int(phase_t::count), "the phase list of fft16k_t");
    launch(in, out, batch, 0, nullptr, timing, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

#endif // HFFT_NVRTC

} // namespace HFFT
