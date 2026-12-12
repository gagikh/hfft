/**
 * @file fft_common.cuh
 * @brief Device code shared by the FFT kernels (src/fft16k_wgmma.cu, src/fft32k_wgmma.cu): the
 *        layouts of the work buffer, the TMA / mbarrier / cluster / wgmma helpers, the
 *        twiddles, and the stages 0 and 1 of a 4096-point FFT batch (1024 rows, 16 tiles,
 *        py/dataflow16k.py DESIGN); stage 2 and the radix front are the kernels' own.
 *
 * Included by the *_wgmma.cu files after their host includes; everything is in an anonymous
 * namespace (each kernel file is its own translation unit, no relocatable device code).
 * HFFT_NVRTC: device code only (the planning toolchain compiles the kernel files with NVRTC + ptxas).
 */

#pragma once

#include <cuda_fp16.h>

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

/// The register handover (setmaxnreg: producer 40, consumers 232); CMake option HFFT_SETMAXNREG
#ifndef HFFT_SETMAXNREG
#define HFFT_SETMAXNREG 1
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HFFT_DEVICE_CODE 1 ///< this device pass may use wgmma / TMA / setmaxnreg / clusters
#else
#define HFFT_DEVICE_CODE 0 ///< host pass or not sm_90a: the kernels compile to stubs
#endif

namespace HFFT {

namespace {

constexpr int SLOT_BYTES = 65536; ///< a work buffer, a ring slot: 16384 complex halves



constexpr int PLANE = 32768;
constexpr int THREADS = 384;
constexpr int CONSUMER_THREADS = 256;
constexpr int PRODUCER_REGS = 40;
constexpr int CONSUMER_REGS = 232;
constexpr int HANDOVER_REGS = (128 * PRODUCER_REGS + CONSUMER_THREADS * CONSUMER_REGS) / THREADS; ///< 168
static_assert(HANDOVER_REGS * THREADS == 128 * PRODUCER_REGS + CONSUMER_THREADS * CONSUMER_REGS,
              "the register handover must hand over whole registers per thread");
constexpr int SWIZZLE_ATOM_BYTES = 1024;

/// A layout as a template argument: 4 bits per row bit, the slot (fft16k_t::PERM)
constexpr uint64_t pack(int s0, int s1, int s2, int s3, int s4, int s5, int s6, int s7, int s8, int s9)
{
    return uint64_t(s0) | uint64_t(s1) << 4 | uint64_t(s2) << 8 | uint64_t(s3) << 12 | uint64_t(s4) << 16
           | uint64_t(s5) << 20 | uint64_t(s6) << 24 | uint64_t(s7) << 28 | uint64_t(s8) << 32 | uint64_t(s9) << 36;
}
constexpr uint64_t LAYOUT0 = pack(6, 7, 2, 3, 4, 5, 8, 9, 0, 1);
constexpr uint64_t LAYOUT1 = pack(3, 4, 5, 6, 7, 8, 2, 9, 0, 1);
constexpr uint64_t LAYOUT2 = pack(0, 3, 4, 5, 6, 7, 8, 9, 1, 2);


#if HFFT_DEVICE_CODE

__device__ __forceinline__ uint32_t smem_u32(const void *p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ---------------------------------------------------------------- layouts

/// Row of (m, t) in layout L
template <uint64_t L>
__device__ __forceinline__ int unplace(int m, int t)
{
    auto row = 0;
#pragma unroll
    for (auto i = 0; i < 10; ++i) {
        const auto slot = int((L >> (4 * i)) & 15);
        const auto bit = 6 > slot ? (m >> slot) & 1 : (t >> (slot - 6)) & 1;
        row |= bit << i;
    }
    return row;
}

/// Byte offset of element (row, a) of plane u in layout L (fft16k_t::work_offset())
template <uint64_t L>
__device__ __forceinline__ uint32_t work_offset(int u, int row, int a)
{
    auto m = 0u;
    auto t = 0u;
#pragma unroll
    for (auto i = 0; i < 10; ++i) {
        const auto slot = int((L >> (4 * i)) & 15);
        const auto bit = uint32_t(row >> i) & 1;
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

/// Staging offset of element i in natural order (the load box)
__device__ __forceinline__ uint32_t load_offset(uint32_t i)
{
    const auto line = i >> 5;
    return (line << 7) + ((((i >> 2) & 7) ^ (line & 7)) << 4) + ((i & 3) << 2);
}

/// Byte offset of element (row, k) in a K-major 128 B swizzled layout (B: rows n, K contiguous)
__device__ __forceinline__ uint32_t k_major_offset(int row, int k)
{
    const auto r = row & 7;
    return ((row >> 3) << 10) + (r << 7) + ((((k << 1) >> 4) ^ r) << 4) + ((k << 1) & 15);
}

// ---------------------------------------------------------------- complex helpers

struct cf_t
{
    float re, im;
};

/**
 * Complex product: with a = (cos x, sin x), b = (cos y, sin y) it is the angle addition
 *     cos(x + y) = cos x cos y - sin x sin y,   sin(x + y) = sin x cos y + cos x sin y,
 * the step of the twiddle recurrence: W^(n alpha) = mul(W^((n - 1) alpha), W^alpha). Each step adds
 * about one f32 rounding (~1e-7), so the chains below stay short (<= 3 steps, the f16 data error is
 * 4e-4). It also applies a twiddle to a data value.
 */
__device__ __forceinline__ cf_t mul(cf_t a, cf_t b)
{
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

/// exp(-2 pi i e / 2^LOG_N): the angle reduced to [-pi, pi], then the fast sine / cosine
/// (__sincosf: absolute error <= 2^-21.4 there)
template <int LOG_N>
__device__ __forceinline__ cf_t twiddle(int e)
{
    constexpr auto n = 1 << LOG_N;
    auto r = e & (n - 1);
    r -= (r > (n >> 1)) ? n : 0;
    float s = 0.f;
    float c = 0.f;
    __sincosf(-6.283185307179586f / float(n) * float(r), &s, &c);
    return {c, s};
}

// ---------------------------------------------------------------- TMA, mbarrier, wgmma helpers

__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t *bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t *bar)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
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

__device__ __forceinline__ void tma_load_3d(void *dst, const CUtensorMap *map, uint64_t *bar, int c0, int c1, int c2)
{
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(smem_u32(dst)),
                 "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar))
                 : "memory");
}

/// tma_load_3d into the same offset `dst` of every CTA of the cluster in `mask` (bit k: rank k); the
/// bytes complete on the mbarrier at the offset of `bar` in each destination CTA
__device__ __forceinline__ void tma_load_3d_multicast(void *dst, const CUtensorMap *map, uint64_t *bar, int c0, int c1,
                                                      int c2, uint32_t mask)
{
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                 " [%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(smem_u32(dst)),
                 "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)), "h"(static_cast<unsigned short>(mask))
                 : "memory");
}

__device__ __forceinline__ void tma_store_5d(const CUtensorMap *map, const void *src, int c0, int c1, int c2, int c3,
                                             int c4)
{
    asm volatile("cp.async.bulk.tensor.5d.global.shared::cta.bulk_group"
                 " [%0, {%1, %2, %3, %4, %5}], [%6];" ::"l"(reinterpret_cast<uint64_t>(map)),
                 "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(smem_u32(src))
                 : "memory");
}

__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
/// Until the bulk groups but the newest N have read their shared memory
template <int N_>
__device__ __forceinline__ void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N_) : "memory"); }
/// Until the bulk groups but the newest N are complete
template <int N_>
__device__ __forceinline__ void bulk_wait() { asm volatile("cp.async.bulk.wait_group %0;" ::"n"(N_) : "memory"); }

__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

/// The 256 consumer threads (named barrier 1; 0 is __syncthreads)
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;" ::"n"(CONSUMER_THREADS) : "memory"); }

template <int REGS>
__device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REGS)); }
template <int REGS>
__device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REGS)); }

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

/// D = A . B (accumulate = 0) or D += A . B, m64n32k16, f32, A MN-major (tnspA 1), B K-major
__device__ __forceinline__ void wgmma_mn(float (&d)[16], uint64_t desc_a, uint64_t desc_b, int accumulate)
{
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %18, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16\n"
        "  {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15},\n"
        "  %16, %17, p, 1, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(desc_a), "l"(desc_b), "r"(accumulate));
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi)
{
    const auto h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&h);
}

/// stmatrix.x4.trans: matrix j's 8 rows from lanes 8 j .. 8 j + 7 (addr), r[j] = its fragment
__device__ __forceinline__ void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(r0),
                 "r"(r1), "r"(r2), "r"(r3)
                 : "memory");
}

__device__ __forceinline__ void st_shared_b32(uint32_t addr, uint32_t v)
{
    asm volatile("st.shared.b32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_shared_v2(uint32_t addr, uint32_t a, uint32_t b)
{
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};" ::"r"(addr), "r"(a), "r"(b) : "memory");
}

__device__ __forceinline__ void st_shared_v4(uint32_t addr, uint4 v)
{
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

// ---------------------------------------------------------------- the steps

/// B[k][n] of the planar DFT16 (rows k: Re a = k, then Im a = k - 16; columns n: Re c, then Im c)
__device__ __forceinline__ void build_b(uint8_t *sb, int ctid)
{
    for (auto i = ctid; i < 32 * 32; i += CONSUMER_THREADS) {
        const auto k = i >> 5;
        const auto n = i & 31;
        const auto w = twiddle<4>((k & 15) * (n & 15));
        // [Re w, Im w; -Im w, Re w]
        const auto v = 16 > k ? (16 > n ? w.re : w.im) : (16 > n ? -w.im : w.re);
        *reinterpret_cast<half *>(sb + k_major_offset(n, k)) = __float2half_rn(v);
    }
}

// Every address of the plan is a bit permutation of the index bits plus the swizzle XOR: linear
// over GF(2) in the bits of the thread (lane, warp, warpgroup g) and of the unrolled loop indices
// (j, h, cb, e, n3), the fields of distinct bits OR-ed (no carries). So
//     offset(thread, loop) = offset(thread, 0) ^ offset(0, loop):
// a base per thread and stage, and a constant the compiler folds after unrolling: one XOR per
// access instead of the whole bit shuffle (the integer instructions of that dominated the writes).
// The rows (unplace) are linear the same way.

/// The 16 x 2 wgmma of one warpgroup's 8 tiles: d[j] = tile 8 g + j times B
__device__ __forceinline__ void stage_mma(float (&d)[8][16], uint32_t work_addr, uint32_t b_addr, int g)
{
    wgmma_fence();
#pragma unroll
    for (auto j = 0; j < 8; ++j) {
        const auto t = (g << 3) + j;
#pragma unroll
        for (auto u = 0; u < 2; ++u) {
            wgmma_mn(d[j], make_desc(work_addr + u * PLANE + (t << 11), 16, SWIZZLE_ATOM_BYTES),
                     make_desc(b_addr + (u << 5), 16, SWIZZLE_ATOM_BYTES), u);
        }
    }
    wgmma_commit();
    wgmma_wait0();
#pragma unroll
    for (auto j = 0; j < 8; ++j) {
#pragma unroll
        for (auto i = 0; i < 16; ++i) {
            fence_operand(d[j][i]);
        }
    }
}

/// The twiddles of a thread's columns c = 2q, 2q + 1, 2q + 8, 2q + 9 (index 2 cb + e) from the
/// base at 2q and the steps step1 = W^(c + 1 - c), step8 = W^(c + 8 - c), by angle addition (mul())
__device__ __forceinline__ void twiddle_columns(cf_t (&tw)[4], cf_t base, cf_t step1, cf_t step8)
{
    tw[0] = base;              // c = 2q
    tw[1] = mul(base, step1);  // c = 2q + 1: one angle addition
    tw[2] = mul(base, step8);  // c = 2q + 8: one angle addition
    tw[3] = mul(tw[2], step1); // c = 2q + 9: recurrence, from c = 2q + 8 (2 steps from the base)
}

/// Row of the fragment row (lane / 4 + 8 h of warp `warp`) of tile 8 g + j in layout L
template <uint64_t L>
__device__ __forceinline__ int fragment_row(int g, int warp, int lane, int j, int h)
{
    return unplace<L>((warp << 4) | (lane >> 2) | (h << 3), (g << 3) | j);
}

/// Stage 0, the stmatrix address of lane `lane` (layout 1): matrix mi = lane / 8 is (plane mi / 2,
/// columns 8 (mi % 2) ..), its stored row lane % 8 = column c, at the row of fragment row 0
__device__ __forceinline__ uint32_t stage0_offset(int g, int warp, int lane, int j, int h)
{
    const auto row0 = fragment_row<LAYOUT0>(g, warp, 0, j, h);
    const auto mi = lane >> 3;
    const auto c = ((mi & 1) << 3) | (lane & 7);
    const auto rn = c | ((row0 & 15) << 4) | ((row0 >> 8) << 8);
    return work_offset<LAYOUT1>(mi >> 1, rn, (row0 >> 4) & 15);
}

/// Stage 1, the st.b32 address (RE plane, layout 2) of columns (c, c + 1), c = 8 cb + 2 (lane % 4)
__device__ __forceinline__ uint32_t stage1_offset(int g, int warp, int lane, int j, int h, int cb)
{
    const auto row = fragment_row<LAYOUT1>(g, warp, lane, j, h);
    const auto c = (cb << 3) | ((lane & 3) << 1);
    return work_offset<LAYOUT2>(0, c | ((row & 15) << 4) | ((row >> 8) << 8), (row >> 4) & 15);
}

/// Stage 0: layout 0 -> layout 1, twiddle W256^(d1 c), stmatrix.x4.trans
__device__ __forceinline__ void stage0(float (&d)[8][16], uint32_t work_addr, int g, int warp, int lane)
{
    const auto q = lane & 3;
    const auto row_base = fragment_row<LAYOUT0>(g, warp, lane, 0, 0);
    const auto at_base = stage0_offset(g, warp, lane, 0, 0);
#pragma unroll
    for (auto j = 0; j < 8; ++j) {
#pragma unroll
        for (auto h = 0; h < 2; ++h) {
            const auto row = row_base ^ fragment_row<LAYOUT0>(0, 0, 0, j, h);
            const auto d1 = (row >> 4) & 15;
            cf_t tw[4];
            twiddle_columns(tw, twiddle<8>(d1 * (q << 1)), twiddle<8>(d1), twiddle<8>(d1 << 3));
            uint32_t r[4]; // (Re, c 0-7), (Re, c 8-15), (Im, c 0-7), (Im, c 8-15)
#pragma unroll
            for (auto cb = 0; cb < 2; ++cb) {
                float re[2];
                float im[2];
#pragma unroll
                for (auto e = 0; e < 2; ++e) {
                    const auto i = (cb << 2) | (h << 1) | e;
                    const auto v = mul({d[j][i], d[j][i + 8]}, tw[(cb << 1) | e]);
                    re[e] = v.re;
                    im[e] = v.im;
                }
                r[cb] = pack_half2(re[0], re[1]);
                r[2 + cb] = pack_half2(im[0], im[1]);
            }
            stmatrix_x4_trans(work_addr + (at_base ^ stage0_offset(0, 0, 0, j, h)), r[0], r[1], r[2], r[3]);
        }
    }
}

/// W4096^(k dj), dj = 1, 2, 3: the constant factors of stage 1's twiddles (k = 1, 8, 16, 128)
struct stage1_constants_t
{
    cf_t k1[3], k8[3], k16[3], k128[3];
};
__device__ __forceinline__ stage1_constants_t stage1_constants()
{
    return {{{0.9999988234517019f, -0.0015339801862847655f},
             {0.9999952938095762f, -0.003067956762965976f},
             {0.9999894110819284f, -0.0046019261204485705f}},
            {{0.9999247018391445f, -0.012271538285719925f},
             {0.9996988186962042f, -0.024541228522912288f},
             {0.9993223845883495f, -0.03680722294135883f}},
            {{0.9996988186962042f, -0.024541228522912288f},
             {0.9987954562051724f, -0.049067674327418015f},
             {0.9972904566786902f, -0.07356456359966743f}},
            {{0.9807852804032304f, -0.19509032201612825f},
             {0.9238795325112867f, -0.3826834323650898f},
             {0.8314696123025452f, -0.5555702330196022f}}};
}

/**
 * Stage 1: layout 1 -> layout 2, twiddle W4096^(d1 (d0 + 16 c)), st.b32 of (c, c + 1) per plane.
 *
 * In layout 1 the row digits of fragment row (j, h) are d0 = h | warp << 1 | j0 << 3 and
 * d1 = dj | A, j = 2 dj + j0, A = ((lane >> 4) & 1) << 2 | g << 3 (checked for every thread in
 * py; the stage tests check the result). With P = warp << 1 | q << 5 (q = lane % 4) the base twiddle
 * of column c = 2q is
 *     W^(d1 (d0 + 32 q)) = W^(d1 P) . (W^d1)^h . (W^(8 d1))^j0,
 * W^(d1 P) = W^(A P) (W^P)^dj, W^(k d1) = W^(k A) W^(k dj): 6 fast sine / cosine per thread
 * (W^A, W^8A, W^16A, W^128A, W^(AP), W^P), the W^(k dj) are constants; the columns c + 1, c + 8 by
 * the steps W^(16 d1), W^(128 d1) (twiddle_columns()). Angle addition all the way (complex products
 * of at most 4 factors): before, 16 bases + 8 steps by sine / cosine.
 */
__device__ __forceinline__ void stage1(float (&d)[8][16], uint32_t work_addr, int g, int warp, int lane)
{
    const auto q = lane & 3;
    const auto at_base = stage1_offset(g, warp, lane, 0, 0, 0);
    const auto a = (((lane >> 4) & 1) << 2) | (g << 3);
    const auto p = (warp << 1) | (q << 5);
    const auto w_a = twiddle<12>(a);
    const auto w_8a = twiddle<12>(a << 3);
    const auto w_16a = twiddle<12>(a << 4);
    const auto w_128a = twiddle<12>(a << 7);
    const auto w_p = twiddle<12>(p);
    auto u = twiddle<12>(a * p); // W^(d1 P) of dj = 0, then the recurrence over dj (end of the loop)
    // the constants W^(k dj) (k = 1, 8, 16, 128): immediates of the multiplies once the dj loop
    // is unrolled (it must stay unrolled: with a run-time dj the table would go to local memory)
    const auto k = stage1_constants();
#pragma unroll
    for (auto dj = 0; dj < 4; ++dj) {
        // W^(k d1) = W^(k A) . W^(k dj): one angle addition each, W^(k A) by sine / cosine above
        const auto v = 0 == dj ? w_a : mul(w_a, k.k1[dj - 1]);          // W^d1: row half h
        const auto v8 = 0 == dj ? w_8a : mul(w_8a, k.k8[dj - 1]);       // W^(8 d1): tile bit j0
        const auto s1 = 0 == dj ? w_16a : mul(w_16a, k.k16[dj - 1]);    // W^(16 d1): column c + 1
        const auto s8 = 0 == dj ? w_128a : mul(w_128a, k.k128[dj - 1]); // W^(128 d1): column c + 8
#pragma unroll
        for (auto j0 = 0; j0 < 2; ++j0) {
            const auto j = (dj << 1) | j0;
            // base W^(d1 (d0 + 32 q)) = W^(d1 P) . (W^(8 d1))^j0 . (W^d1)^h: angle additions
            const auto base_j = 0 == j0 ? u : mul(u, v8);
#pragma unroll
            for (auto h = 0; h < 2; ++h) {
                cf_t tw[4];
                twiddle_columns(tw, 0 == h ? base_j : mul(base_j, v), s1, s8);
#pragma unroll
                for (auto cb = 0; cb < 2; ++cb) {
                    const auto i = (cb << 2) | (h << 1);
                    const auto v0 = mul({d[j][i], d[j][i + 8]}, tw[cb << 1]);
                    const auto v1 = mul({d[j][i + 1], d[j][i + 9]}, tw[(cb << 1) | 1]);
                    const auto at = work_addr + (at_base ^ stage1_offset(0, 0, 0, j, h, cb));
                    st_shared_b32(at, pack_half2(v0.re, v1.re));
                    st_shared_b32(at + PLANE, pack_half2(v0.im, v1.im));
                }
            }
        }
        if (3 > dj) {
            u = mul(u, w_p); // recurrence over dj: W^((d1 + 1) P) = W^(d1 P) . W^P
        }
    }
}

__device__ __forceinline__ uint8_t *aligned_smem(uint8_t *dyn)
{
    return dyn + ((SWIZZLE_ATOM_BYTES - (smem_u32(dyn) & (SWIZZLE_ATOM_BYTES - 1))) & (SWIZZLE_ATOM_BYTES - 1));
}

/// Copies the work buffer to dump (debug runs)
__device__ __forceinline__ void dump_work(const uint8_t *work, uint8_t *dump, int ctid)
{
    for (auto i = ctid; i < (SLOT_BYTES >> 4); i += CONSUMER_THREADS) {
        reinterpret_cast<uint4 *>(dump)[i] = reinterpret_cast<const uint4 *>(work)[i];
    }
}


// ---------------------------------------------------------------- the 16K output (store order, stage 2)

/// Staging offset of element i in the store order (src_out = 11, 12, 6, 7, 8, 9, 10, 5, 13)
__device__ __forceinline__ uint32_t store_offset(uint32_t i)
{
    const auto line = ((i >> 11) & 3) | (((i >> 6) & 31) << 2) | (((i >> 5) & 1) << 7) | (((i >> 13) & 1) << 8);
    return (line << 7) + ((((i >> 2) & 7) ^ (line & 7)) << 4) + ((i & 3) << 2);
}

/// Stage 2, the st.b32 address in the slot (store order) of output c = 8 cb + 2 (lane % 4) + e:
/// X[r + 4 (K0 + 16 K1 + 256 c)], rows (K1, K0, r)
__device__ __forceinline__ uint32_t stage2_offset(int g, int warp, int lane, int j, int h, int cb, int e)
{
    const auto row = fragment_row<LAYOUT2>(g, warp, lane, j, h);
    const auto c = (cb << 3) | ((lane & 3) << 1) | e;
    const auto k = (row >> 8) | ((((row >> 4) & 15) | ((row & 15) << 4) | (c << 8)) << 2);
#if defined(HFFT_STAGE2_NATURAL) && HFFT_STAGE2_NATURAL
    return load_offset(uint32_t(k)); // ablation build of fft16k: natural order in the slot
#else
    return store_offset(uint32_t(k));
#endif
}

/// Stage 2: layout 2 -> the slot in the store order, no twiddle
__device__ __forceinline__ void stage2(float (&d)[8][16], uint32_t slot_addr, int g, int warp, int lane)
{
    // the store addresses do not depend on the accumulators: without this the compiler computes
    // them before the wgmma wait, next to the 128 live accumulators, and spills
    asm volatile("" : "+r"(g), "+r"(warp), "+r"(lane));
    const auto at_base = stage2_offset(g, warp, lane, 0, 0, 0, 0);
#pragma unroll
    for (auto j = 0; j < 8; ++j) {
#pragma unroll
        for (auto h = 0; h < 2; ++h) {
#pragma unroll
            for (auto cb = 0; cb < 2; ++cb) {
#pragma unroll
                for (auto e = 0; e < 2; ++e) {
                    const auto i = (cb << 2) | (h << 1) | e;
                    st_shared_b32(slot_addr + (at_base ^ stage2_offset(0, 0, 0, j, h, cb, e)),
                                  pack_half2(d[j][i], d[j][i + 8]));
                }
            }
        }
    }
}

// ---------------------------------------------------------------- clusters (distributed shared memory)

/// This CTA's rank in its cluster
__device__ __forceinline__ uint32_t cluster_rank()
{
    uint32_t r = 0;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

/// The shared::cluster address of the same shared memory location in CTA `rank` of the cluster
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank)
{
    uint32_t r = 0;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

/// All threads of all CTAs of the cluster (release / acquire at cluster scope)
__device__ __forceinline__ void cluster_barrier()
{
    asm volatile("barrier.cluster.arrive.release.aligned;\n"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void st_cluster_v2(uint32_t addr, uint32_t a, uint32_t b)
{
    asm volatile("st.shared::cluster.v2.b32 [%0], {%1, %2};" ::"r"(addr), "r"(a), "r"(b) : "memory");
}

__device__ __forceinline__ void st_cluster_v4(uint32_t addr, uint4 v)
{
    asm volatile("st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void st_cluster_b32(uint32_t addr, uint32_t v)
{
    asm volatile("st.shared::cluster.b32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}

/// One arrival on the mbarrier at shared::cluster address `remote` (in a peer CTA), releasing the
/// writes before it at cluster scope (with the consumer barrier before it: everyone's writes)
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

#endif // HFFT_DEVICE_CODE

} // namespace

} // namespace HFFT
