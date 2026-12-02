/**
 * @file probe_cluster_wgmma.cu
 * @brief Step 5 probe: distributed shared memory writes, the cluster sync and a wgmma tile written by
 *        the peer CTA (include/probe_cluster.hpp)
 *
 * Kernels with __cluster_dims__(2, 1, 1). Every kernel ends with barrier.cluster (all threads of
 * both CTAs): a CTA must not exit while the peer may still access its shared memory.
 *
 * Lives in hfft_wgmma (the *_wgmma.cu pattern): sm_90a code, no relocatable device code.
 * HFFT_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HFFT_NVRTC
#include <common.hpp>
#include <probe_cluster.hpp>
#include <probe_wgmma.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>
#endif

#include <cuda_fp16.h>

#ifdef HFFT_NVRTC
typedef unsigned int uint32_t; // NVRTC of the planning toolchain has no <cstdint>
typedef unsigned long long uint64_t;
typedef unsigned char uint8_t;
#else
#include <cstdint>
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HFFT_DEVICE_CODE 1 ///< this device pass may use clusters / wgmma
#else
#define HFFT_DEVICE_CODE 0 ///< host pass or not sm_90a: the kernels compile to stubs
#endif

namespace HFFT {

namespace {

constexpr int THREADS = 256;
constexpr int PASSES = 64;
constexpr int PASS_BYTES = 32768;
constexpr int SYNCS = 1024;
constexpr int BULK_PASSES = 16;
constexpr int SWIZZLE_ATOM_BYTES = 1024;
constexpr int BW_SMEM_BYTES = 2 * PASS_BYTES + SWIZZLE_ATOM_BYTES; ///< local target + remote target
constexpr int TILE_A = 0;                                         ///< 64 x 32 halfs, 2 x 2 KB atoms
constexpr int TILE_B = 4096;                                      ///< 32 x 32 halfs, K-major
constexpr int TILE_BAR = 8192;
constexpr int TILE_SMEM_BYTES = TILE_BAR + 16 + SWIZZLE_ATOM_BYTES;

#if HFFT_DEVICE_CODE

__device__ __forceinline__ uint32_t smem_u32(const void *p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t cluster_rank()
{
    uint32_t r = 0;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

/// The address of the same shared memory location in CTA `rank` of the cluster
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank)
{
    uint32_t r = 0;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

/// All threads of both CTAs (release / acquire at cluster scope)
__device__ __forceinline__ void cluster_barrier()
{
    asm volatile("barrier.cluster.arrive.release.aligned;\n"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void st_v2(uint32_t addr, uint32_t a, uint32_t b)
{
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};" ::"r"(addr), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void st_cluster_v2(uint32_t addr, uint32_t a, uint32_t b)
{
    asm volatile("st.shared::cluster.v2.b32 [%0], {%1, %2};" ::"r"(addr), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void st_b32(uint32_t addr, uint32_t a)
{
    asm volatile("st.shared.b32 [%0], %1;" ::"r"(addr), "r"(a) : "memory");
}
__device__ __forceinline__ void st_cluster_b32(uint32_t addr, uint32_t a)
{
    asm volatile("st.shared::cluster.b32 [%0], %1;" ::"r"(addr), "r"(a) : "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

/// One arrival on the mbarrier at shared::cluster address `remote` (the peer's), releasing this
/// thread's writes (and those ordered before it) at cluster scope
__device__ __forceinline__ void mbar_arrive_remote(uint32_t remote)
{
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote) : "memory");
}

/// Waits for the phase of parity `parity` of a local mbarrier, acquiring at cluster scope
__device__ __forceinline__ void mbar_wait_cluster(uint64_t *bar, uint32_t parity)
{
    auto done = 0u;
    do {
        asm volatile("{\n"
                     "  .reg .pred p;\n"
                     "  mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                     "  selp.u32 %0, 1, 0, p;\n"
                     "}\n"
                     : "=r"(done)
                     : "r"(smem_u32(bar)), "r"(parity)
                     : "memory");
    } while (!done);
}

__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;" ::"n"(THREADS) : "memory"); }

/// The kernel's cluster sync: all 256 threads, then thread 0 arrives at the peer, all wait here
__device__ __forceinline__ void cluster_sync(uint64_t *bar, uint32_t remote_bar, uint32_t parity, int tid)
{
    consumer_sync();
    if (0 == tid) {
        mbar_arrive_remote(remote_bar);
    }
    mbar_wait_cluster(bar, parity);
}

__device__ __forceinline__ uint8_t *aligned_smem(uint8_t *dyn)
{
    return dyn + ((SWIZZLE_ATOM_BYTES - (smem_u32(dyn) & (SWIZZLE_ATOM_BYTES - 1))) & (SWIZZLE_ATOM_BYTES - 1));
}

// ---------------------------------------------------------------- wgmma (as probe_wgmma.cu)

__device__ __forceinline__ uint64_t make_desc(uint32_t smem_addr, uint32_t lbo, uint32_t sbo)
{
    auto desc = uint64_t{0};
    desc |= static_cast<uint64_t>((smem_addr & 0x3FFFF) >> 4);
    desc |= static_cast<uint64_t>((lbo >> 4) & 0x3FFF) << 16;
    desc |= static_cast<uint64_t>((sbo >> 4) & 0x3FFF) << 32;
    desc |= 1ull << 62;
    return desc;
}

/// D += A . B, m64n32k16, A MN-major, B K-major
__device__ __forceinline__ void wgmma_mn(float (&d)[16], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile("{\n"
                 "  wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16\n"
                 "  {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15},\n"
                 "  %16, %17, 1, 1, 1, 1, 0;\n"
                 "}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
                   "+f"(d[15])
                 : "l"(desc_a), "l"(desc_b));
}

/// A MN-major (probe_wgmma.cu: a_mn_offset): element (m, k), K-step u = k / 16 at u x 2048
__device__ __forceinline__ uint32_t a_mn_offset(int m, int k)
{
    const auto u = uint32_t(k >> 4);
    const auto a = uint32_t(k & 15);
    const auto ka = a & 7;
    return (u << 11) + ((a >> 3) << 10) + (ka << 7) + (((uint32_t(m) >> 3) ^ ka) << 4) + ((uint32_t(m) & 7) << 1);
}

/// B K-major: element (k, n) at row n
__device__ __forceinline__ uint32_t k_major_offset(int row, int k)
{
    const auto r = row & 7;
    return ((row >> 3) << 10) + (r << 7) + ((((k << 1) >> 4) ^ r) << 4) + ((k << 1) & 15);
}

#endif // HFFT_DEVICE_CODE

} // namespace

/// Write bandwidth: kind 0 local v2, 1 remote v2, 2 local b32, 3 remote b32; clocks[blockIdx.x]
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(THREADS, 1)
    hfft_probe_cluster_write_kernel(int kind, long long *__restrict__ clocks)
{
#if HFFT_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    __shared__ __align__(8) uint64_t bar;
    auto *buf = aligned_smem(dyn_smem);
    const auto tid = int(threadIdx.x);
    const auto peer = cluster_rank() ^ 1;
    // local writes go to the first 32 KB, the peer's writes (into this CTA) to the second
    const auto local_base = smem_u32(buf);
    const auto remote_base = mapa(smem_u32(buf + PASS_BYTES), peer);
    const auto value = uint32_t(tid) * 0x9E3779B9u;
    if (4 == kind && 0 == tid) {
        // the peer's bulk copies complete here: one phase for all of them
        mbar_init(&bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(&bar)),
                     "r"(BULK_PASSES * PASS_BYTES)
                     : "memory");
    }
    cluster_barrier(); // both CTAs started (the peer's shared memory exists)
    const auto t0 = clock64();
    if (4 == kind) {
        if (0 == tid) {
            const auto remote_bar = mapa(smem_u32(&bar), peer);
#pragma unroll 1
            for (auto p = 0; p < BULK_PASSES; ++p) {
                for (auto half = 0; half < 2; ++half) {
                    const auto off = uint32_t(half * (PASS_BYTES >> 1));
                    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes"
                                 " [%0], [%1], %2, [%3];" ::"r"(remote_base + off),
                                 "r"(local_base + off), "r"(PASS_BYTES >> 1), "r"(remote_bar)
                                 : "memory");
                }
            }
        }
        mbar_wait_cluster(&bar, 0); // all the peer's bytes are here
        const auto t1 = clock64();
        if (0 == tid) {
            clocks[blockIdx.x] = t1 - t0;
        }
        cluster_barrier();
        return;
    }
#pragma unroll 1
    for (auto p = 0; p < PASSES; ++p) {
        if (0 == (kind & 2)) {
            // 8 B per lane: 256 B per warp instruction, 16 instructions per thread per pass
#pragma unroll
            for (auto it = 0; it < PASS_BYTES / (THREADS * 8); ++it) {
                const auto off = uint32_t((it * THREADS + tid) << 3);
                if (0 == (kind & 1)) {
                    st_v2(local_base + off, value + p, value ^ p);
                } else {
                    st_cluster_v2(remote_base + off, value + p, value ^ p);
                }
            }
        } else {
            // 4 B per lane: 128 B per warp instruction, 32 instructions per thread per pass
#pragma unroll
            for (auto it = 0; it < PASS_BYTES / (THREADS * 4); ++it) {
                const auto off = uint32_t((it * THREADS + tid) << 2);
                if (0 == (kind & 1)) {
                    st_b32(local_base + off, value + p);
                } else {
                    st_cluster_b32(remote_base + off, value + p);
                }
            }
        }
    }
    cluster_barrier(); // the writes are visible (released) in the peer
    const auto t1 = clock64();
    if (0 == tid) {
        clocks[blockIdx.x] = t1 - t0;
    }
#endif
}

/// Sync latency: SYNCS round trips of the kernel's cluster sync; clocks[blockIdx.x]
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(THREADS, 1)
    hfft_probe_cluster_sync_kernel(long long *__restrict__ clocks)
{
#if HFFT_DEVICE_CODE
    __shared__ __align__(8) uint64_t bars[2];
    const auto tid = int(threadIdx.x);
    const auto peer = cluster_rank() ^ 1;
    if (0 == tid) {
        mbar_init(&bars[0], 1);
        mbar_init(&bars[1], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_barrier(); // both CTAs' barriers initialized before the first remote arrival
    const uint32_t remote[2] = {mapa(smem_u32(&bars[0]), peer), mapa(smem_u32(&bars[1]), peer)};
    const auto t0 = clock64();
#pragma unroll 1
    for (auto i = 0; i < SYNCS; ++i) {
        const auto b = i & 1; // alternately, as syncs A and B of the kernel
        cluster_sync(&bars[b], remote[b], uint32_t(i >> 1) & 1, tid);
    }
    const auto t1 = clock64();
    if (0 == tid) {
        clocks[blockIdx.x] = t1 - t0;
    }
    cluster_barrier();
#endif
}

/// Remote tile: CTA 1 writes A into CTA 0, CTA 0 multiplies by B (fence variant `fence`)
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128, 1)
    hfft_probe_cluster_tile_kernel(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ D,
                                   int fence)
{
#if HFFT_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = aligned_smem(dyn_smem);
    auto *bar = reinterpret_cast<uint64_t *>(smem + TILE_BAR);
    const auto t = int(threadIdx.x);
    const auto rank = cluster_rank();
    if (0 == t) {
        mbar_init(bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_barrier();
    if (1 == rank) {
        // the writer: A into CTA 0's tile (the same offsets in both CTAs: aligned_smem() is the same)
        const auto remote_a = mapa(smem_u32(smem + TILE_A), 0);
        for (auto i = t; i < 64 * 32; i += 128) {
            const auto m = i >> 5;
            const auto k = i & 31;
            const auto h = __float2half_rn(A[i]);
            asm volatile("st.shared::cluster.b16 [%0], %1;" ::"r"(remote_a + a_mn_offset(m, k)),
                         "h"(*reinterpret_cast<const unsigned short *>(&h))
                         : "memory");
        }
        if (fence & 1) {
            asm volatile("fence.proxy.async.shared::cluster;" ::: "memory");
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (0 == t) {
            mbar_arrive_remote(mapa(smem_u32(bar), 0));
        }
    } else {
        for (auto i = t; i < 32 * 32; i += 128) {
            const auto k = i >> 5;
            const auto n = i & 31;
            *reinterpret_cast<half *>(smem + TILE_B + k_major_offset(n, k)) = __float2half_rn(B[i]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // the local B (ordinary stores)
        mbar_wait_cluster(bar, 0);
        if (fence & 2) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        float d[16];
#pragma unroll
        for (auto i = 0; i < 16; ++i) {
            d[i] = 0.f;
        }
        const auto sa = smem_u32(smem + TILE_A);
        const auto sb = smem_u32(smem + TILE_B);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (auto u = 0; u < 2; ++u) {
            wgmma_mn(d, make_desc(sa + (u << 11), 16, SWIZZLE_ATOM_BYTES), make_desc(sb + (u << 5), 16, SWIZZLE_ATOM_BYTES));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        const auto w = t >> 5;
        const auto lane = t & 31;
#pragma unroll
        for (auto i = 0; i < 16; ++i) {
            const auto row = (w << 4) + (lane >> 2) + (((i >> 1) & 1) << 3);
            const auto col = ((i >> 2) << 3) + ((lane & 3) << 1) + (i & 1);
            D[(row << 5) + col] = d[i];
        }
    }
    cluster_barrier();
#endif
}

#ifndef HFFT_NVRTC

namespace {

double median_of(std::vector<long long> v)
{
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : double(v[v.size() >> 1]);
}

/// Per-CTA clocks of a run: grid 2 x clusters
template <typename LAUNCH>
std::vector<long long> clocks_of(int clusters, LAUNCH launch)
{
    long long *clocks = nullptr;
    const auto ctas = 2 * clusters;
    CUDA_CHECK(cudaMalloc(&clocks, size_t(ctas) * sizeof(long long)));
    launch(ctas, clocks); // warm-up
    launch(ctas, clocks);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<long long> host(ctas);
    CUDA_CHECK(cudaMemcpy(host.data(), clocks, host.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    cudaFree(clocks);
    return host;
}

} // namespace

bool probe_cluster_t::available(std::string &why)
{
    return probe_tile_t::available(why);
}

double probe_cluster_t::write_bytes_per_clock(write_t kind, int clusters)
{
    static const auto configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(hfft_probe_cluster_write_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        BW_SMEM_BYTES));
        return true;
    }();
    (void)configured;
    const auto clocks = clocks_of(clusters, [kind](int ctas, long long *c) {
        hfft_probe_cluster_write_kernel<<<ctas, THREADS, BW_SMEM_BYTES>>>(int(kind), c);
    });
    return double(write_t::bulk == kind ? BULK_PASSES : PASSES) * PASS_BYTES / median_of(clocks);
}

double probe_cluster_t::sync_clocks(int clusters)
{
    const auto clocks =
        clocks_of(clusters, [](int ctas, long long *c) { hfft_probe_cluster_sync_kernel<<<ctas, THREADS>>>(c); });
    return median_of(clocks) / SYNCS;
}

void probe_cluster_t::remote_tile(const float *A, const float *B, float *D, fence_t fence)
{
    static const auto configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(hfft_probe_cluster_tile_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        TILE_SMEM_BYTES));
        return true;
    }();
    (void)configured;
    hfft_probe_cluster_tile_kernel<<<2, 128, TILE_SMEM_BYTES>>>(A, B, D, int(fence));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

#endif // HFFT_NVRTC

} // namespace HFFT
