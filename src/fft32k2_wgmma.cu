/**
 * @file fft32k2_wgmma.cu
 * @brief The N = 32768 FFT in two passes without a cluster (include/fft32k2.hpp): pass 1, two 16K
 *        FFTs per signal (fft64k's pass 1 with a gather by 2), and pass 2, the radix-2 combine
 *
 * Built for the review's comparison with the cluster kernel (fft32k_t). Pass 1 is fft64k's pass 1
 * (persistent, one CTA per SM, the warp roles, ring, work buffer, stages and store of fft16k) with
 * these changes:
 *   items      w = 2 s + r (r = 0, 1): F_r of signal s; the 2 items of a signal are neighbouring CTAs
 *   producer   2 TMA loads per item, the signal's halves h = 0, 1 (64 KB, the 16K load box)
 *   front      z[n' + 4096 n3] = x[2 n' + 8192 n3 + r]: half h holds n3 = 2 h, 2 h + 1. Thread ctid,
 *              n' = 4 (ctid + 256 j) + e: x[2 n'] .. are the 16 B chunk of element 8 (ctid + 256 j)
 *              + 4 (e / 2) (+ 8192 for odd n3), word 2 (e % 2) + r. A quarter-warp reads 8 chunks
 *              32 B apart: two 128 B lines, chunk positions 0 2 4 6 and (after the swizzle of the next
 *              line) 1 3 5 7: no bank conflicts. The radix 4 over n3 accumulates in registers, as
 *              fft64k; a slot is released after both of its n3
 * Pass 2: thread t, signal s = t / 4096, k' = 4 (t % 4096) .. + 3: F_0[k'], F_1[k'] (16 B each),
 * a = W32768^k' F_1 (one fast sine / cosine, then k' + 1 by W^1), X[k'] = F_0 + a, X[k' + 16384] =
 * F_0 - a (16 B stores, coalesced over the warp).
 *
 * Lives in hfft_wgmma (the *_wgmma.cu pattern): sm_90a code, no relocatable device code (setmaxnreg).
 */

#ifndef HFFT_NVRTC
#include <common.hpp>
#include <fft32k2.hpp>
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
constexpr int COMBINE_THREADS = 256;

#if HFFT_DEVICE_CODE

/// Offset in a half (natural order) of the 16 B holding x[2 n'], n' = 4 (ctid + 256 j) + e, of n3 (its parity)
__device__ __forceinline__ uint32_t front_load(int ctid, int j, int e, int n3)
{
    return load_offset(uint32_t((ctid << 3) | (j << 11) | ((e >> 1) << 2) | ((n3 & 1) << 13)));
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

/// Word k (0 .. 3, run time) of a uint4
__device__ __forceinline__ uint32_t word_of(const uint4 &q, int k)
{
    return 0 == k ? q.x : (1 == k ? q.y : (2 == k ? q.z : q.w));
}

#endif // HFFT_DEVICE_CODE

} // namespace

/// Pass 1: items w = blockIdx.x + i gridDim.x < items (F_r of signal w / 2, r = w % 2) into scratch[w]
extern "C" __global__ void __launch_bounds__(THREADS, 1)
    hfft_fft32k2_pass1_kernel(const __grid_constant__ CUtensorMap map_in, const __grid_constant__ CUtensorMap map_out,
                              int items)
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
            auto q = 0; // halves loaded so far
            for (auto w = int(blockIdx.x); w < items; w += int(gridDim.x)) {
                const auto signal = w >> 1;
#pragma unroll 1
                for (auto h = 0; h < 2; ++h, ++q) {
                    const auto s = q & 1;
                    mbar_wait(&empty[s], ((q >> 1) & 1) ^ 1); // the first use of a slot passes at once
                    mbar_arrive_expect_tx(&full[s], SLOT_BYTES);
                    tma_load_3d(smem + RING + s * SLOT_BYTES, &map_in, &full[s], 0, 0, (signal << 2) | (h << 1));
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

    const auto load_base = front_load(ctid, 0, 0, 0);
    const auto store_base = front_store(ctid, 0, 0);
    float dd[8][16];
    auto q = 0; // halves consumed so far
    auto first = true;
    for (auto w = int(blockIdx.x); w < items; w += int(gridDim.x)) {
        const auto r = w & 1;

        // ---- front: the radix 4 over n3 accumulated half by half: acc[j][e][r'] (f32)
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
        for (auto h = 0; h < 2; ++h, ++q) {
            const auto s = q & 1;
            const auto *slot = smem + RING + s * SLOT_BYTES;
            mbar_wait(&full[s], (q >> 1) & 1);
#pragma unroll
            for (auto sub = 0; sub < 2; ++sub) {
                const auto n3 = 2 * h + sub;
#pragma unroll
                for (auto j = 0; j < 4; ++j) {
#pragma unroll
                    for (auto e = 0; e < 4; ++e) {
                        const auto v = *reinterpret_cast<const uint4 *>(slot + (load_base ^ front_load(0, j, e, n3)));
                        const auto word = word_of(v, ((e & 1) << 1) | r);
                        const auto hh = *reinterpret_cast<const half2 *>(&word);
                        const cf_t z = {__low2float(hh), __high2float(hh)};
#pragma unroll
                        for (auto rr = 0; rr < 4; ++rr) {
                            add_rotated(acc[j][e][rr], z, n3 * rr); // z (-i)^(n3 r')
                        }
                    }
                }
            }
            consumer_sync(); // every thread has read the half
            if (0 == ctid) {
                mbar_arrive(&empty[s]); // the producer may load the next half there
            }
        }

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
        fence_proxy_async();
        consumer_sync();

        // ---- fft16k's stages
        stage_mma(dd, work_addr, b_addr, g);
        consumer_sync();
        stage0(dd, work_addr, g, warp, lane);
        fence_proxy_async();
        consumer_sync();

        stage_mma(dd, work_addr, b_addr, g);
        consumer_sync();
        stage1(dd, work_addr, g, warp, lane);
        fence_proxy_async();
        consumer_sync();

        stage_mma(dd, work_addr, b_addr, g);
        consumer_sync(); // the work buffer has been read: stage 2 writes F_r over it
        stage2(dd, work_addr, g, warp, lane);
        fence_proxy_async();
        consumer_sync();
        if (0 == ctid) {
            tma_store_5d(&map_out, work, 0, 0, 0, 0, w << 1);
            bulk_commit();
        }
    }
    if (0 == ctid) {
        bulk_wait<0>(); // the stores complete before the CTA ends
    }
#endif
}

/// Pass 2: thread t of signals * 4096: X[k' + 16384 b] of k' = 4 (t % 4096) .. + 3, signal t / 4096
extern "C" __global__ void __launch_bounds__(COMBINE_THREADS)
    hfft_fft32k2_pass2_kernel(const uint4 *__restrict__ scratch, uint4 *__restrict__ out, int batch)
{
#if HFFT_DEVICE_CODE
    const auto total = size_t(batch) << 12;
    for (auto t = size_t(blockIdx.x) * COMBINE_THREADS + threadIdx.x; t < total;
         t += size_t(gridDim.x) * COMBINE_THREADS) {
        const auto signal = t >> 12;
        const auto k4 = int(t & 4095); // k' = 4 k4 + e
        const auto f0 = __ldcs(scratch + ((signal << 1) << 12) + k4); // read once: evict first
        const auto f1 = __ldcs(scratch + (((signal << 1) | 1) << 12) + k4);
        uint32_t x[2][4]; // [b][e]
        auto w1 = twiddle<15>(k4 << 2); // W^k'
        const auto step = twiddle<15>(1);
#pragma unroll
        for (auto e = 0; e < 4; ++e) {
            const auto u0 = (&f0.x)[e];
            const auto u1 = (&f1.x)[e];
            const auto h0 = *reinterpret_cast<const half2 *>(&u0);
            const auto h1 = *reinterpret_cast<const half2 *>(&u1);
            const cf_t a0 = {__low2float(h0), __high2float(h0)};
            const auto a1 = mul(cf_t{__low2float(h1), __high2float(h1)}, w1);
            x[0][e] = pack_half2(a0.re + a1.re, a0.im + a1.im);
            x[1][e] = pack_half2(a0.re - a1.re, a0.im - a1.im);
            if (3 > e) {
                w1 = mul(w1, step); // recurrence over e: W^(k' + 1) = W^k' . W^1
            }
        }
#pragma unroll
        for (auto b = 0; b < 2; ++b) {
            out[(signal << 13) + (b << 12) + k4] = make_uint4(x[b][0], x[b][1], x[b][2], x[b][3]);
        }
    }
#endif
}

#ifndef HFFT_NVRTC

namespace {

/// The halves: a signal of 32768 in 128 B lines {32, 256, 4 x batch}; half h of signal s is the box
/// {32, 256, 2} at (0, 0, 4 s + 2 h) (fft16k's load box)
CUtensorMap map_in(const half2 *in, int batch)
{
    const uint64_t dims[3] = {32, 256, 4 * uint64_t(batch)};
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
            cudaFuncSetAttribute(hfft_fft32k2_pass1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
#if HFFT_SETMAXNREG
        cudaFuncAttributes attributes = {};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, hfft_fft32k2_pass1_kernel));
        if (HANDOVER_REGS != attributes.numRegs) {
            HFFT_ERROR("fft32k2: pass 1 has " + std::to_string(attributes.numRegs)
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

fft32k2_t::fft32k2_t(int group) : m_group(group)
{
    if (0 >= group) {
        HFFT_ERROR("fft32k2_t: group " + std::to_string(group) + " <= 0");
    }
    CUDA_CHECK(cudaMalloc(&m_scratch, size_t(m_group) * BYTES));
}

fft32k2_t::~fft32k2_t()
{
    cudaFree(m_scratch);
}

bool fft32k2_t::available(std::string &why)
{
    return probe_tile_t::available(why);
}

void fft32k2_t::pass1(const half2 *in, half2 *scratch, int batch, cudaStream_t stream)
{
    if (0 == batch) {
        return;
    }
    const auto grid = std::min(2 * batch, sm_count());
    hfft_fft32k2_pass1_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(map_in(in, batch), map_scratch(scratch, 2 * batch),
                                                                    2 * batch);
    CUDA_CHECK(cudaGetLastError());
}

void fft32k2_t::pass2(const half2 *scratch, half2 *out, int batch, cudaStream_t stream)
{
    if (0 == batch) {
        return;
    }
    const auto threads = size_t(batch) << 12;
    const auto blocks = int(std::min<size_t>((threads + COMBINE_THREADS - 1) / COMBINE_THREADS, size_t(sm_count()) * 16));
    hfft_fft32k2_pass2_kernel<<<blocks, COMBINE_THREADS, 0, stream>>>(reinterpret_cast<const uint4 *>(scratch),
                                                                      reinterpret_cast<uint4 *>(out), batch);
    CUDA_CHECK(cudaGetLastError());
}

void fft32k2_t::forward(const half2 *in, half2 *out, int batch, cudaStream_t stream) const
{
    check_forward_args("fft32k2_t::forward", in, out, batch, N);
    for (auto s = 0; s < batch; s += m_group) {
        const auto n = std::min(m_group, batch - s);
        pass1(in + size_t(s) * N, m_scratch, n, stream);
        pass2(m_scratch, out + size_t(s) * N, n, stream);
    }
}

#endif // HFFT_NVRTC

} // namespace HFFT
