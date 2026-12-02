/**
 * @file probe_wgmma.cu
 * @brief Step 1 probe: one wgmma tile with A from shared memory, MN-major (include/probe_wgmma.hpp)
 *
 * One warpgroup (128 threads, one CTA). The threads write A and B into shared memory with ordinary
 * stores, in exactly the layouts the descriptors describe (the swizzle included), make them
 * visible to the async proxy (fence.proxy.async), then issue two wgmma m64n32k16 (K = 0..15 and
 * 16..31) with f32 accumulators and store D from the register fragment.
 *
 * Shared memory (dynamic, aligned to the 1024 B swizzle atom by hand):
 *   A at 0      MN-major: 2 x 2 KB (K steps), or K-major: 8 x 1 KB (64 rows of 128 B)
 *   B at 16 KB  K-major: 4 x 1 KB (32 rows n of 128 B, K 0..31 in the first 64 B of each row)
 * A gets 16 KB although it needs 8 at most: a wrong LBO / SBO in the sweep then reads garbage
 * from inside the allocation instead of faulting.
 *
 * wgmma descriptor and fragment conventions: see the PTX ISA (make_desc() below, the D
 * fragment layout). With tnspA = 1 the hardware reads A as MN-major.
 *
 * Arch guard: the body compiles only for sm_90a (__CUDA_ARCH_FEAT_SM90_ALL); available()
 * probes which code the runtime loaded.
 * HFFT_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HFFT_NVRTC
#include <common.hpp>
#include <probe_wgmma.hpp>

#include <cuda_runtime.h>
#endif

#include <cuda_fp16.h>

#ifdef HFFT_NVRTC
typedef unsigned int uint32_t;        // NVRTC of the planning toolchain has no <cstdint>
typedef unsigned long long uint64_t;
typedef unsigned char uint8_t;
#else
#include <cstdint>
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HFFT_DEVICE_CODE 1 ///< this device pass may use wgmma
#else
#define HFFT_DEVICE_CODE 0 ///< host pass or not sm_90a: the kernels compile to stubs
#endif

namespace HFFT {

namespace {

constexpr int A_OFFSET = 0;
constexpr int B_OFFSET = 16384;
constexpr int SMEM_BYTES = B_OFFSET + 4096 + 1024; ///< + slack for the 1024 B alignment
constexpr int SWIZZLE_ATOM_BYTES = 1024;

#if HFFT_DEVICE_CODE

__device__ __forceinline__ uint32_t smem_u32(const void *p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

/// Matrix descriptor for a 128 B swizzled operand
__device__ __forceinline__ uint64_t make_desc(uint32_t smem_addr, uint32_t lbo, uint32_t sbo)
{
    auto desc = uint64_t{0};
    desc |= static_cast<uint64_t>((smem_addr & 0x3FFFF) >> 4);
    desc |= static_cast<uint64_t>((lbo >> 4) & 0x3FFF) << 16;
    desc |= static_cast<uint64_t>((sbo >> 4) & 0x3FFF) << 32;
    desc |= 1ull << 62; // swizzle mode 1: 128 B
    return desc;
}

__device__ __forceinline__ void fence_operand(float &r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }

/// D += A . B, m64n32k16, f32 accumulators (16 per thread), B K-major (tnspB 0); TA = tnspA
/// (0: A K-major, 1: A MN-major). scale-d = 1 (the registers start at zero).
template <int TA>
__device__ __forceinline__ void wgmma_m64n32k16(float (&d)[16], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %18, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16\n"
        "  {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15},\n"
        "  %16, %17, p, 1, 1, %19, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(desc_a), "l"(desc_b), "r"(1), "n"(TA));
}

/// Byte offset of A[m][k] in the MN-major layout of the plan (see the header)
__device__ __forceinline__ uint32_t a_mn_offset(int m, int k)
{
    const auto u = k >> 4;
    const auto a = k & 15;
    const auto ka = a & 7;
    return (u << 11) + ((a >> 3) << 10) + (ka << 7) + (((m >> 3) ^ ka) << 4) + ((m & 7) << 1);
}

/// Byte offset of element (row, k) in a K-major 128 B swizzled layout (rows of 64 halfs)
__device__ __forceinline__ uint32_t k_major_offset(int row, int k)
{
    const auto r = row & 7;
    return ((row >> 3) << 10) + (r << 7) + ((((k << 1) >> 4) ^ r) << 4) + ((k << 1) & 15);
}

#endif // HFFT_DEVICE_CODE

} // namespace

/// The probe kernel (one CTA of 128 threads); mn: A MN-major (else K-major)
extern "C" __global__ void __launch_bounds__(128, 1)
    hfft_probe_tile_kernel(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ D, int mn,
                           uint32_t a_lbo, uint32_t a_sbo)
{
#if HFFT_DEVICE_CODE
    extern __shared__ uint8_t dyn_smem[];
    auto *smem = dyn_smem + ((SWIZZLE_ATOM_BYTES - (smem_u32(dyn_smem) & (SWIZZLE_ATOM_BYTES - 1))) & (SWIZZLE_ATOM_BYTES - 1));
    auto *sa = smem + A_OFFSET;
    auto *sb = smem + B_OFFSET;
    const auto t = int(threadIdx.x);
    for (auto i = t; i < ((B_OFFSET + 4096) >> 4); i += 128) {
        reinterpret_cast<uint4 *>(smem)[i] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    for (auto i = t; i < 64 * 32; i += 128) {
        const auto m = i >> 5;
        const auto k = i & 31;
        const auto off = mn ? a_mn_offset(m, k) : k_major_offset(m, k);
        *reinterpret_cast<half *>(sa + off) = __float2half_rn(A[m * 32 + k]);
    }
    for (auto i = t; i < 32 * 32; i += 128) {
        const auto k = i >> 5;
        const auto n = i & 31;
        *reinterpret_cast<half *>(sb + k_major_offset(n, k)) = __float2half_rn(B[k * 32 + n]);
    }
    // the ordinary stores above, then reads by the async proxy (wgmma): fence, then make every
    // thread's stores visible to the warpgroup
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    float d[16];
#pragma unroll
    for (auto i = 0; i < 16; ++i) {
        d[i] = 0.f;
        fence_operand(d[i]);
    }
    wgmma_fence();
#pragma unroll
    for (auto u = 0; u < 2; ++u) {
        const auto desc_b = make_desc(smem_u32(sb) + (u << 5), 16, SWIZZLE_ATOM_BYTES);
        if (mn) {
            wgmma_m64n32k16<1>(d, make_desc(smem_u32(sa) + (u << 11), a_lbo, a_sbo), desc_b);
        } else {
            wgmma_m64n32k16<0>(d, make_desc(smem_u32(sa) + (u << 5), 16, SWIZZLE_ATOM_BYTES), desc_b);
        }
    }
    wgmma_commit();
    wgmma_wait0();
#pragma unroll
    for (auto i = 0; i < 16; ++i) {
        fence_operand(d[i]);
    }
    // D fragment of m64nNk16: warp w rows 16 w .. 16 w + 15; register i: row 16 w + lane / 4 +
    // 8 ((i / 2) % 2), column 8 (i / 4) + 2 (lane % 4) + i % 2
    const auto w = t >> 5;
    const auto lane = t & 31;
#pragma unroll
    for (auto i = 0; i < 16; ++i) {
        const auto row = (w << 4) + (lane >> 2) + (((i >> 1) & 1) << 3);
        const auto col = ((i >> 2) << 3) + ((lane & 3) << 1) + (i & 1);
        D[(row << 5) + col] = d[i];
    }
#endif
}

/// Writes 1 when this device pass contains the real kernel (sm_90a), 0 otherwise
extern "C" __global__ void hfft_probe_flag_kernel(int *out)
{
    *out = HFFT_DEVICE_CODE;
}

#ifndef HFFT_NVRTC

bool probe_tile_t::available(std::string &why)
{
    auto device = 0;
    auto major = 0;
    auto minor = 0;
    if (cudaSuccess != cudaGetDevice(&device)
        || cudaSuccess != cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device)
        || cudaSuccess != cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device)) {
        cudaGetLastError();
        why = "no CUDA device";
        return false;
    }
    if (9 != major || 0 != minor) {
        why = "needs compute capability 9.0 (H100 / H200), this GPU is " + std::to_string(major) + "." + std::to_string(minor);
        return false;
    }
    int *flag = nullptr;
    auto value = 0;
    if (cudaSuccess != cudaMalloc(&flag, sizeof(int))) {
        cudaGetLastError();
        why = "cudaMalloc failed";
        return false;
    }
    hfft_probe_flag_kernel<<<1, 1>>>(flag);
    const auto launched = cudaGetLastError();
    const auto copied = cudaMemcpy(&value, flag, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(flag);
    if (cudaSuccess != launched || cudaSuccess != copied) {
        cudaGetLastError();
        why = "probe kernel failed: no code for this GPU in the build";
        return false;
    }
    if (1 != value) {
        why = "the build has no sm_90a code (CMake CUDA_ARCH must contain 90a-real)";
        return false;
    }
    return true;
}

void probe_tile_t::run(const float *A, const float *B, float *D, a_major_t a_major, uint32_t a_lbo, uint32_t a_sbo,
                       cudaStream_t stream)
{
    hfft_probe_tile_kernel<<<1, 128, SMEM_BYTES, stream>>>(A, B, D, a_major_t::mn == a_major ? 1 : 0, a_lbo, a_sbo);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

#endif // HFFT_NVRTC

} // namespace HFFT
