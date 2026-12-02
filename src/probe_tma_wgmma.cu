/**
 * @file probe_tma_wgmma.cu
 * @brief Step 2 probe: the load / store TMA boxes of the N = 16384 kernel (include/probe_tma.hpp)
 *
 * One CTA of 128 threads, 64 KB staging buffer (dynamic shared memory, aligned to 1024 B by hand so
 * the TMA swizzle pattern, which XORs with address bits 7-9, matches line & 7) and one mbarrier.
 *   load:  thread 0 arms the barrier with 64 KB and issues one cp.async.bulk.tensor.3d; everyone
 *          waits for phase 0, then copies the buffer out word by word (the raw layout, swizzle and all).
 *   store: every thread writes its values at their staging offsets (the order the last FFT stage
 *          writes in), fence.proxy.async makes them visible to the TMA unit, thread 0 issues one
 *          cp.async.bulk.tensor.5d and waits for its bulk group.
 * The tensor maps are __grid_constant__ kernel parameters (no global copy, so no tensor-map fence).
 *
 * Lives in hfft_wgmma (the *_wgmma.cu pattern): sm_90a code, no relocatable device code.
 * HFFT_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HFFT_NVRTC
#include <common.hpp>
#include <probe_tma.hpp>
#include <tensor_map.hpp>

#include <cuda_runtime.h>
#endif

#ifdef HFFT_NVRTC
typedef unsigned int uint32_t; // NVRTC of the planning toolchain has no <cstdint>
typedef unsigned long long uint64_t;
typedef unsigned char uint8_t;
struct alignas(64) CUtensorMap
{
    unsigned long long opaque[16];
};
#else
#include <cstdint>
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HFFT_DEVICE_CODE 1 ///< this device pass may use TMA / mbarriers
#else
#define HFFT_DEVICE_CODE 0 ///< host pass or not sm_90a: the kernels compile to stubs
#endif

namespace HFFT {

namespace {

constexpr int N = 16384;
constexpr int BYTES = N * 4;
constexpr int SWIZZLE_ATOM_BYTES = 1024;
constexpr int SMEM_BYTES = BYTES + 16 + SWIZZLE_ATOM_BYTES; ///< buffer + mbarrier + alignment slack

#if HFFT_DEVICE_CODE

__device__ __forceinline__ uint32_t smem_u32(const void *p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t *bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t *bar, uint32_t parity)
{
    auto done = 0u;
    do {
        asm volatile("{\n"
                     "  .reg .pred p;\n"
                     "  mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                     "  selp.u32 %0, 1, 0, p;\n"
                     "}\n"
                     : "=r"(done)
                     : "r"(smem_u32(bar)), "r"(parity)
                     : "memory");
    } while (!done);
}

/// 3-dim TMA load of the box at (c0, c1, c2) into dst; completes its bytes on bar
__device__ __forceinline__ void tma_load_3d(void *dst, const CUtensorMap *map, uint64_t *bar, int c0, int c1, int c2)
{
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(smem_u32(dst)),
                 "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar))
                 : "memory");
}

/// 5-dim TMA store of src to the box at (c0 .. c4); one bulk group (commit / wait by the caller)
__device__ __forceinline__ void tma_store_5d(const CUtensorMap *map, const void *src, int c0, int c1, int c2, int c3,
                                             int c4)
{
    asm volatile("cp.async.bulk.tensor.5d.global.shared::cta.bulk_group"
                 " [%0, {%1, %2, %3, %4, %5}], [%6];" ::"l"(reinterpret_cast<uint64_t>(map)),
                 "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(smem_u32(src))
                 : "memory");
}

/// probe_tma_t::staging_offset() for the store order SRC_OUT = 11, 12, 6, 7, 8, 9, 10, 5, 13
__device__ __forceinline__ uint32_t store_offset(uint32_t i)
{
    const auto line = ((i >> 11) & 3) | (((i >> 6) & 31) << 2) | (((i >> 5) & 1) << 7) | (((i >> 13) & 1) << 8);
    return (line << 7) + ((((i >> 2) & 7) ^ (line & 7)) << 4) + ((i & 3) << 2);
}

__device__ __forceinline__ uint8_t *aligned_smem(uint8_t *dyn)
{
    return dyn + ((SWIZZLE_ATOM_BYTES - (smem_u32(dyn) & (SWIZZLE_ATOM_BYTES - 1))) & (SWIZZLE_ATOM_BYTES - 1));
}

#endif // HFFT_DEVICE_CODE

} // namespace

/// Store throughput: items w = blockIdx.x + i gridDim.x < items, 64 KB each from one buffer
extern "C" __global__ void __launch_bounds__(128, 1)
    hfft_probe_tma_stream_kernel(const __grid_constant__ CUtensorMap map, int kind, int items)
{
#if HFFT_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    uint8_t *buf = aligned_smem(dyn_smem);
    const auto t = int(threadIdx.x);
    for (auto i = t; i < (BYTES >> 2); i += 128) {
        reinterpret_cast<uint32_t *>(buf)[i] = uint32_t(i);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (0 == t) {
        for (auto w = int(blockIdx.x); w < items; w += int(gridDim.x)) {
            const auto signal = w >> 1;
            const auto d = w & 1;
            const auto src = smem_u32(buf);
            if (0 == kind) {
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%1, %2, %3}], [%4];" ::"l"(
                                 reinterpret_cast<uint64_t>(&map)),
                             "r"(0), "r"(0), "r"((signal << 2) | (d << 1)), "r"(src)
                             : "memory");
            } else {
                // py/dataflow32k.py DESIGN32: r at 4 d, the dim of k' bit 11 + signal at 2 s
                asm volatile("cp.async.bulk.tensor.5d.global.shared::cta.bulk_group"
                             " [%0, {%1, %2, %3, %4, %5}], [%6];" ::"l"(reinterpret_cast<uint64_t>(&map)),
                             "r"(d << 2), "r"(0), "r"(0), "r"(0), "r"(signal << 1), "r"(src)
                             : "memory");
            }
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            asm volatile("cp.async.bulk.wait_group.read 3;" ::: "memory"); // <= 4 stores in flight
        }
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
#endif
}

/// Load probe: signal `signal` through the 3-dim box into shared memory, the raw buffer to dump
extern "C" __global__ void __launch_bounds__(128, 1)
    hfft_probe_tma_load_kernel(const __grid_constant__ CUtensorMap map, int signal, uint32_t *__restrict__ dump)
{
#if HFFT_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *buf = aligned_smem(dyn_smem);
    auto *bar = reinterpret_cast<uint64_t *>(buf + BYTES);
    const auto t = int(threadIdx.x);
    if (0 == t) {
        mbar_init(bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (0 == t) {
        mbar_arrive_expect_tx(bar, BYTES);
        tma_load_3d(buf, &map, bar, 0, 0, signal << 1);
    }
    mbar_wait(bar, 0);
    const auto *words = reinterpret_cast<const uint4 *>(buf);
    for (auto i = t; i < (BYTES >> 4); i += 128) {
        reinterpret_cast<uint4 *>(dump)[i] = words[i];
    }
#endif
}

/// Store probe: value(signal, k) at store_offset(k), then the 5-dim box into signal `signal`
extern "C" __global__ void __launch_bounds__(128, 1) hfft_probe_tma_store_kernel(const __grid_constant__ CUtensorMap map,
                                                                                 int signal)
{
#if HFFT_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *buf = aligned_smem(dyn_smem);
    const auto t = int(threadIdx.x);
    for (auto k = t; k < N; k += 128) {
        *reinterpret_cast<uint32_t *>(buf + store_offset(k)) = (uint32_t(signal) << 16) | uint32_t(k);
    }
    // ordinary stores, then reads by the async proxy (the TMA store)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (0 == t) {
        tma_store_5d(&map, buf, 0, 0, 0, 0, signal << 1);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
#endif
}

/// Global store throughput by the threads: 256 threads, item w (signal w / 2, half d = w % 2) is
/// 4096 st.global.v4 of 16 B: strided = 0: contiguous 64 KB at element 16384 w; strided = 1: the
/// elements 4 d + 8 k' .. + 3 of the signal (k' = 0 .. 4095), 16 B every 32 B
extern "C" __global__ void __launch_bounds__(256, 1)
    hfft_probe_global_stream_kernel(uint32_t *__restrict__ tensor, int strided, int items)
{
#if HFFT_DEVICE_CODE
    const auto t = int(threadIdx.x);
    for (auto w = int(blockIdx.x); w < items; w += int(gridDim.x)) {
        const auto signal = size_t(w >> 1);
        const auto d = w & 1;
#pragma unroll 4
        for (auto it = 0; it < 16; ++it) {
            const auto k = t + (it << 8); // 0 .. 4095
            const auto element = strided ? (signal << 15) + size_t((k << 3) | (d << 2)) : (size_t(w) << 14) + size_t(k << 2);
            const auto v = uint32_t(k) * 0x9E3779B9u;
            asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(tensor + element), "r"(v), "r"(v + 1),
                         "r"(v + 2), "r"(v + 3)
                         : "memory");
        }
    }
#endif
}

#ifndef HFFT_NVRTC

void probe_tma_t::load(const uint32_t *tensor, int batch, int signal, uint32_t *dump, cudaStream_t stream)
{
    // natural order: {32 elements, 256 lines, 2 x batch halves of a signal}, 128 B / 32 KB strides
    const uint64_t dims[3] = {32, 256, 2 * uint64_t(batch)};
    const uint64_t strides[2] = {128, 32768};
    const uint32_t box[3] = {32, 256, 2};
    const CUtensorMap map = make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, tensor, dims, strides, box);
    CUDA_CHECK(cudaFuncSetAttribute(hfft_probe_tma_load_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    hfft_probe_tma_load_kernel<<<1, 128, SMEM_BYTES, stream>>>(map, signal, dump);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void probe_tma_t::store(uint32_t *tensor, int batch, int signal, cudaStream_t stream)
{
    // the 5-dim view of a signal (include/probe_tma.hpp); dimension 4 = bit 13 + the signal index
    const uint64_t dims[5] = {32, 4, 32, 2, 2 * uint64_t(batch)};
    const uint64_t strides[4] = {8192, 256, 128, 32768};
    const uint32_t box[5] = {32, 4, 32, 2, 2};
    const CUtensorMap map = make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 5, tensor, dims, strides, box);
    CUDA_CHECK(
        cudaFuncSetAttribute(hfft_probe_tma_store_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    hfft_probe_tma_store_kernel<<<1, 128, SMEM_BYTES, stream>>>(map, signal);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void probe_tma_t::store_stream(store_box_t box, uint32_t *tensor, int batch, cudaStream_t stream)
{
    if (store_box_t::global_contiguous == box || store_box_t::global_strided == box) {
        auto device = 0;
        auto sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        hfft_probe_global_stream_kernel<<<sms, 256, 0, stream>>>(tensor, int(store_box_t::global_strided == box),
                                                                 2 * batch);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    CUtensorMap map;
    if (store_box_t::contiguous == box) {
        // a signal of 32768 = 1024 lines; the halves {32, 256, 2} at line 512 d
        const uint64_t dims[3] = {32, 256, 4 * uint64_t(batch)};
        const uint64_t strides[2] = {128, 32768};
        const uint32_t boxes[3] = {32, 256, 2};
        map = make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, tensor, dims, strides, boxes);
    } else {
        // X[r + 8 k']: {8 (r), 4 (k' bits 9, 10), 32 (bits 4-8), 16 (bits 0-3), 2 x batch (bit 11, signal)}
        const uint64_t dims[5] = {8, 4, 32, 16, 2 * uint64_t(batch)};
        const uint64_t strides[4] = {16384, 512, 32, 65536};
        const uint32_t boxes[5] = {4, 4, 32, 16, 2};
        map = make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 5, tensor, dims, strides, boxes,
                              store_box_t::strided == box ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B);
    }
    static const auto configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(hfft_probe_tma_stream_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        SMEM_BYTES));
        return true;
    }();
    (void)configured;
    auto device = 0;
    auto sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    hfft_probe_tma_stream_kernel<<<sms, 128, SMEM_BYTES, stream>>>(map, int(box), 2 * batch);
    CUDA_CHECK(cudaGetLastError());
}

#endif // HFFT_NVRTC

} // namespace HFFT
