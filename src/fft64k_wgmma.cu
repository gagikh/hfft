/**
 * @file fft64k_wgmma.cu
 * @brief The N = 65536 FFT: pass 1 (four 16K FFTs per signal, the 16K kernel with a streaming front)
 *        and pass 2 (the radix-4 combine) (include/fft64k.hpp)
 *
 * Pass 1, persistent, one CTA per SM, the warp roles and shared memory of fft16k (a producer
 * warpgroup, setmaxnreg.dec 40; 2 consumer warpgroups, 232; ring 2 x 64 KB, work 64 KB, B 4 KB).
 * Item w = blockIdx.x + i gridDim.x (w < 4 batch): F_r of signal s = w / 4, r = w % 4; the 4 items
 * of a signal are neighbouring CTAs, so they read the signal at the same time (L2 hits).
 *   producer   4 TMA loads per item, the signal's quarters n3 = 0 .. 3 (64 KB, the 16K load box),
 *              into the slots in turn (slot q % 2 of the CTA's q-th quarter)
 *   front      for each quarter: wait, read word r of every 4 (ld.shared.v4, one word used, no bank
 *              conflicts: py check in the commit message), accumulate the radix 4 over n3 in
 *              registers (16 n' x 4 outputs per thread, the (-i)^(n3 r') are swaps and signs),
 *              consumer barrier, release the slot. Then W16384^(n' r') (fft16k's recurrence) and the
 *              writes into layout 0 - after the previous item's TMA store has read the work buffer
 *              (by then long done: the front is all reads until here)
 *   stages     fft16k's 0, 1, 2; stage 2 writes F_r into the work buffer (fft16k's store order;
 *              the slots already hold the next item's quarters), consumer 0 TMA-stores it to the
 *              scratch with fft16k's 5-dim box (item w = its signal index there)
 * Pass 2: a plain streaming kernel; thread t: signal s = t / 4096, k' = 4 (t % 4096) .. + 3:
 * F_r[k'] for r = 0 .. 3 (ld.global.v4), a_r = W65536^(r k') F_r (one fast sine / cosine and the
 * recurrence: k' + 1 by W^1, r by W^((r - 1) k') W^k'), X[k' + 16384 b] = sum_r (-i)^(b r) a_r
 * (st.global.v4, 4 contiguous runs of 16 B per thread: coalesced over the warp).
 *
 * Lives in hfft_wgmma (the *_wgmma.cu pattern): sm_90a code, no relocatable device code (setmaxnreg).
 * HFFT_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HFFT_NVRTC
#include <common.hpp>
#include <fft64k.hpp>
#include <probe_wgmma.hpp>
#include <tensor_map.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <string>
#endif

#include "fft_common.cuh"

namespace HFFT {

namespace {

constexpr int N = 65536;
constexpr int RING = 0;
constexpr int WORK = 2 * SLOT_BYTES;
constexpr int B_OFFSET = 3 * SLOT_BYTES;
constexpr int BAR_OFFSET = B_OFFSET + 4096;
constexpr int SMEM_BYTES = BAR_OFFSET + 64 + SWIZZLE_ATOM_BYTES; ///< + slack for the 1024 B alignment
constexpr int PHASES = 16;                                       ///< clock stamps per item
constexpr int COMBINE_THREADS = 256;

#if HFFT_DEVICE_CODE

/// Offset in a quarter (natural order) of the 16 B holding x[4 n' .. 4 n' + 3], n' = 4 (ctid + 256 j) + e
__device__ __forceinline__ uint32_t front_load(int ctid, int j, int e)
{
    return load_offset(uint32_t((ctid << 4) | (j << 12) | (e << 2)));
}

/// Offset in the work buffer (layout 0, RE plane) of y[r' = 0][n'], n' = 4 (ctid + 256 j) + e (fft16k)
__device__ __forceinline__ uint32_t front_store(int ctid, int j, int e)
{
    const auto n = (ctid << 2) | (j << 10) | e;
    return work_offset<LAYOUT0>(0, n & 255, n >> 8);
}

/// a += z (-i)^k (k = 0 .. 3, a compile-time constant after unrolling)
__device__ __forceinline__ void add_rotated(cf_t &a, cf_t z, int k)
{
    switch (k & 3) {
    case 0:
        a.re += z.re;
        a.im += z.im;
        break;
    case 1: // -i z
        a.re += z.im;
        a.im -= z.re;
        break;
    case 2:
        a.re -= z.re;
        a.im -= z.im;
        break;
    default: // i z
        a.re -= z.im;
        a.im += z.re;
        break;
    }
}

/// Word r of a uint4 (r: the run-time item residue)
__device__ __forceinline__ uint32_t word_of(const uint4 &q, int r)
{
    return 0 == r ? q.x : (1 == r ? q.y : (2 == r ? q.z : q.w));
}

#endif // HFFT_DEVICE_CODE

} // namespace

/// Pass 1: items w = blockIdx.x + i gridDim.x < items (F_r of signal w / 4, r = w % 4) into scratch[w]
extern "C" __global__ void __launch_bounds__(THREADS, 1)
    hfft_fft64k_pass1_kernel(const __grid_constant__ CUtensorMap map_in, const __grid_constant__ CUtensorMap map_out,
                             int items, long long *__restrict__ timing)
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
            auto q = 0; // quarters loaded so far
            for (auto w = int(blockIdx.x); w < items; w += int(gridDim.x)) {
                const auto signal = w >> 2;
#pragma unroll 1
                for (auto n3 = 0; n3 < 4; ++n3, ++q) {
                    const auto s = q & 1;
                    mbar_wait(&empty[s], ((q >> 1) & 1) ^ 1); // the first use of a slot passes at once
                    mbar_arrive_expect_tx(&full[s], SLOT_BYTES);
                    tma_load_3d(smem + RING + s * SLOT_BYTES, &map_in, &full[s], 0, 0, (signal << 3) | (n3 << 1));
                }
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

    const auto load_base = front_load(ctid, 0, 0);
    const auto store_base = front_store(ctid, 0, 0);
    float dd[8][16];
    auto q = 0; // quarters consumed so far
    auto first = true;
    for (auto w = int(blockIdx.x); w < items; w += int(gridDim.x)) {
        const auto r = w & 3;
        auto *stamps = nullptr != timing && 0 == ctid ? timing + size_t(w) * PHASES : nullptr;
        const auto stamp = [stamps](int phase) {
            if (nullptr != stamps) {
                stamps[phase] = clock64();
            }
        };
        stamp(0);

        // ---- front: the radix 4 over n3 accumulated quarter by quarter: acc[j][e][r'] (f32)
        cf_t acc[4][4][4];
#pragma unroll
        for (auto j = 0; j < 4; ++j) {
#pragma unroll
            for (auto e = 0; e < 4; ++e) {
#pragma unroll
                for (auto rr = 0; rr < 4; ++rr) {
                    acc[j][e][rr] = {0.f, 0.f};
                }
            }
        }
#pragma unroll
        for (auto n3 = 0; n3 < 4; ++n3, ++q) {
            const auto s = q & 1;
            const auto *slot = smem + RING + s * SLOT_BYTES;
            mbar_wait(&full[s], (q >> 1) & 1);
#pragma unroll
            for (auto j = 0; j < 4; ++j) {
#pragma unroll
                for (auto e = 0; e < 4; ++e) {
                    const auto v = *reinterpret_cast<const uint4 *>(slot + (load_base ^ front_load(0, j, e)));
                    const auto word = word_of(v, r);
                    const auto h = *reinterpret_cast<const half2 *>(&word);
                    const cf_t z = {__low2float(h), __high2float(h)};
#pragma unroll
                    for (auto rr = 0; rr < 4; ++rr) {
                        add_rotated(acc[j][e][rr], z, n3 * rr); // z (-i)^(n3 r')
                    }
                }
            }
            consumer_sync(); // every thread has read the quarter
            if (0 == ctid) {
                mbar_arrive(&empty[s]); // the producer may load the next quarter there
            }
        }
        stamp(1);

        // ---- twiddles W16384^(n' r') (fft16k's recurrence), then layout 0
        if (!first && 0 == ctid) {
            bulk_wait_read<0>(); // the previous item's store has read the work buffer
        }
        if (!first) {
            consumer_sync();
        }
        first = false;
        {
            const auto step = twiddle<14>(1);
            const auto step_j = twiddle<14>(1024);
            auto w_j = twiddle<14>(ctid << 2);
#pragma unroll
            for (auto j = 0; j < 4; ++j) {
                auto w1 = w_j;
#pragma unroll
                for (auto e = 0; e < 4; ++e) {
                    auto *y = acc[j][e];
                    const auto w2 = mul(w1, w1);
                    y[1] = mul(y[1], w1);
                    y[2] = mul(y[2], w2);
                    y[3] = mul(y[3], mul(w2, w1));
                    const auto at = work_addr + (store_base ^ front_store(0, j, e));
                    st_shared_v2(at, pack_half2(y[0].re, y[1].re), pack_half2(y[2].re, y[3].re));
                    st_shared_v2(at + PLANE, pack_half2(y[0].im, y[1].im), pack_half2(y[2].im, y[3].im));
                    if (3 > e) {
                        w1 = mul(w1, step);
                    }
                }
                if (3 > j) {
                    w_j = mul(w_j, step_j);
                }
            }
        }
        stamp(2);
        fence_proxy_async();
        consumer_sync();
        stamp(3);

        // ---- fft16k's stages
        stage_mma(dd, work_addr, b_addr, g);
        stamp(4);
        consumer_sync();
        stamp(5);
        stage0(dd, work_addr, g, warp, lane);
        stamp(6);
        fence_proxy_async();
        consumer_sync();
        stamp(7);

        stage_mma(dd, work_addr, b_addr, g);
        stamp(8);
        consumer_sync();
        stamp(9);
        stage1(dd, work_addr, g, warp, lane);
        stamp(10);
        fence_proxy_async();
        consumer_sync();
        stamp(11);

        stage_mma(dd, work_addr, b_addr, g);
        stamp(12);
        consumer_sync(); // the work buffer has been read: stage 2 writes F_r over it
        stamp(13);
        stage2(dd, work_addr, g, warp, lane);
        stamp(14);
        fence_proxy_async();
        consumer_sync();
        if (0 == ctid) {
            tma_store_5d(&map_out, work, 0, 0, 0, 0, w << 1);
            bulk_commit();
        }
        stamp(15);
    }
    if (0 == ctid) {
        bulk_wait<0>(); // the stores complete before the CTA ends
    }
#endif
}

/// Pass 2: thread t of signals * 4096: X[k' + 16384 b] of k' = 4 (t % 4096) .. + 3, signal t / 4096
extern "C" __global__ void __launch_bounds__(COMBINE_THREADS)
    hfft_fft64k_pass2_kernel(const uint4 *__restrict__ scratch, uint4 *__restrict__ out, int batch)
{
#if HFFT_DEVICE_CODE
    const auto total = size_t(batch) << 12;
    for (auto t = size_t(blockIdx.x) * COMBINE_THREADS + threadIdx.x; t < total;
         t += size_t(gridDim.x) * COMBINE_THREADS) {
        const auto signal = t >> 12;
        const auto k4 = int(t & 4095); // k' = 4 k4 + e
        uint4 f[4];
#pragma unroll
        for (auto r = 0; r < 4; ++r) {
            f[r] = __ldcs(scratch + (((signal << 2) | r) << 12) + k4); // read once: evict first
        }
        uint32_t x[4][4]; // [b][e]
        auto w1 = twiddle<16>(k4 << 2); // W^k'
        const auto step = twiddle<16>(1);
#pragma unroll
        for (auto e = 0; e < 4; ++e) {
            cf_t a[4];
#pragma unroll
            for (auto r = 0; r < 4; ++r) {
                const auto word = (&f[r].x)[e];
                const auto h = *reinterpret_cast<const half2 *>(&word);
                a[r] = {__low2float(h), __high2float(h)};
            }
            // a_r W^(r k'): recurrence over r
            const auto w2 = mul(w1, w1);
            a[1] = mul(a[1], w1);
            a[2] = mul(a[2], w2);
            a[3] = mul(a[3], mul(w2, w1));
            // X_b = sum_r (-i)^(b r) a_r
            const cf_t x0 = {a[0].re + a[1].re + a[2].re + a[3].re, a[0].im + a[1].im + a[2].im + a[3].im};
            const cf_t x1 = {a[0].re + a[1].im - a[2].re - a[3].im, a[0].im - a[1].re - a[2].im + a[3].re};
            const cf_t x2 = {a[0].re - a[1].re + a[2].re - a[3].re, a[0].im - a[1].im + a[2].im - a[3].im};
            const cf_t x3 = {a[0].re - a[1].im - a[2].re + a[3].im, a[0].im + a[1].re - a[2].im - a[3].re};
            x[0][e] = pack_half2(x0.re, x0.im);
            x[1][e] = pack_half2(x1.re, x1.im);
            x[2][e] = pack_half2(x2.re, x2.im);
            x[3][e] = pack_half2(x3.re, x3.im);
            if (3 > e) {
                w1 = mul(w1, step); // recurrence over e: W^(k' + 1) = W^k' . W^1
            }
        }
#pragma unroll
        for (auto b = 0; b < 4; ++b) {
            out[(signal << 14) + (b << 12) + k4] = make_uint4(x[b][0], x[b][1], x[b][2], x[b][3]);
        }
    }
#endif
}

#ifndef HFFT_NVRTC

namespace {

/// The quarters: a signal of 65536 in 128 B lines {32, 256, 8 x batch}; quarter n3 of signal s is
/// the box {32, 256, 2} at (0, 0, 8 s + 2 n3) (fft16k's load box)
CUtensorMap map_in(const half2 *in, int batch)
{
    const uint64_t dims[3] = {32, 256, 8 * uint64_t(batch)};
    const uint64_t strides[2] = {128, 32768};
    const uint32_t box[3] = {32, 256, 2};
    return make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, in, dims, strides, box);
}

/// fft16k's store box on the scratch: items of 16384 (natural order)
CUtensorMap map_scratch(const half2 *scratch, int items)
{
    const uint64_t dims[5] = {32, 4, 32, 2, 2 * uint64_t(items)};
    const uint64_t strides[4] = {8192, 256, 128, 32768};
    const uint32_t box[5] = {32, 4, 32, 2, 2};
    return make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 5, scratch, dims, strides, box);
}

/// Once per device: the shared memory opt-in, the register check of the handover, the SM count
int sm_count()
{
    return once_per_device([](int device) {
        CUDA_CHECK(
            cudaFuncSetAttribute(hfft_fft64k_pass1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
#if HFFT_SETMAXNREG
        cudaFuncAttributes attributes = {};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, hfft_fft64k_pass1_kernel));
        if (HANDOVER_REGS != attributes.numRegs) {
            HFFT_ERROR("fft64k: pass 1 has " + std::to_string(attributes.numRegs)
                                                 + " registers per thread, the register handover needs "
                                                 + std::to_string(HANDOVER_REGS));
        }
#endif
        auto count = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        return count;
    });
}

} // namespace

fft64k_t::fft64k_t(int group) : m_group(group)
{
    if (0 >= group) {
        HFFT_ERROR("fft64k_t: group " + std::to_string(group) + " <= 0");
    }
    CUDA_CHECK(cudaMalloc(&m_scratch, size_t(m_group) * BYTES));
}

fft64k_t::~fft64k_t()
{
    cudaFree(m_scratch);
}

bool fft64k_t::available(std::string &why)
{
    return probe_tile_t::available(why);
}

int fft64k_t::grid(int batch)
{
    return std::min(4 * batch, sm_count());
}

void fft64k_t::pass1(const half2 *in, half2 *scratch, int batch, long long *timing, cudaStream_t stream)
{
    if (0 == batch) {
        return;
    }
    hfft_fft64k_pass1_kernel<<<grid(batch), THREADS, SMEM_BYTES, stream>>>(map_in(in, batch),
                                                                           map_scratch(scratch, 4 * batch),
                                                                           4 * batch, timing);
    CUDA_CHECK(cudaGetLastError());
}

void fft64k_t::pass2(const half2 *scratch, half2 *out, int batch, cudaStream_t stream)
{
    if (0 == batch) {
        return;
    }
    const auto threads = size_t(batch) << 12;
    const auto blocks = int(std::min<size_t>((threads + COMBINE_THREADS - 1) / COMBINE_THREADS, size_t(sm_count()) * 16));
    hfft_fft64k_pass2_kernel<<<blocks, COMBINE_THREADS, 0, stream>>>(reinterpret_cast<const uint4 *>(scratch),
                                                                     reinterpret_cast<uint4 *>(out), batch);
    CUDA_CHECK(cudaGetLastError());
}

void fft64k_t::forward(const half2 *in, half2 *out, int batch, cudaStream_t stream) const
{
    check_forward_args("fft64k_t::forward", in, out, batch, N);
    for (auto s = 0; s < batch; s += m_group) {
        const auto n = std::min(m_group, batch - s);
        pass1(in + size_t(s) * N, m_scratch, n, nullptr, stream);
        pass2(m_scratch, out + size_t(s) * N, n, stream);
    }
}

#endif // HFFT_NVRTC

} // namespace HFFT
