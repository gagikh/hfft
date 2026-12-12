/**
 * @file probe_intake_wgmma.cu
 * @brief The intake probe (include/probe_intake.hpp): TMA loads of the 16K box into one SM
 *
 * Lives in hfft_wgmma (the *_wgmma.cu pattern): sm_90a code, no relocatable device code.
 * HFFT_NVRTC: device code only (the planning toolchain compiles this file with NVRTC + ptxas).
 */

#ifndef HFFT_NVRTC
#include <common.hpp>
#include <probe_intake.hpp>
#include <probe_wgmma.hpp>
#include <tensor_map.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>
#endif

#include "fft_common.cuh"

namespace HFFT {

namespace {

constexpr int PROBE_THREADS = 128;
constexpr int MAX_SLOTS = 3;
constexpr int PROBE_LOADS = 512;
constexpr int PROBE_SMEM_BYTES = MAX_SLOTS * SLOT_BYTES + 64 + SWIZZLE_ATOM_BYTES;

} // namespace

/// CTA c: PROBE_LOADS loads of box (c + w gridDim.x) mod boxes into a ring of `slots`; thread 0
/// writes the SM clocks from the first issue to the last completion to clocks[c]
extern "C" __global__ void __launch_bounds__(PROBE_THREADS, 1)
    hfft_probe_intake_kernel(const __grid_constant__ CUtensorMap map, int boxes, int slots, long long *clocks)
{
#if HFFT_DEVICE_CODE
    extern __shared__ uint8_t dyn[];
    auto *smem = aligned_smem(dyn);
    auto *full = reinterpret_cast<uint64_t *>(smem + MAX_SLOTS * SLOT_BYTES);
    if (0 != threadIdx.x) {
        return;
    }
    for (auto s = 0; s < slots; ++s) {
        mbar_init(&full[s], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    const auto c = int(blockIdx.x);
    const auto load = [&](int w) {
        const auto s = w % slots;
        const auto box = int((size_t(c) + size_t(w) * gridDim.x) % size_t(boxes));
        mbar_arrive_expect_tx(&full[s], SLOT_BYTES);
        tma_load_3d(smem + s * SLOT_BYTES, &map, &full[s], 0, 0, box << 1);
    };
    const auto t0 = clock64();
    for (auto w = 0; w < slots; ++w) {
        load(w);
    }
    for (auto w = 0; w < PROBE_LOADS; ++w) {
        const auto s = w % slots;
        mbar_wait(&full[s], (w / slots) & 1);
        if (PROBE_LOADS > w + slots) {
            load(w + slots);
        }
    }
    clocks[c] = clock64() - t0;
#endif
}

#ifndef HFFT_NVRTC

static_assert(PROBE_LOADS == probe_intake_t::LOADS && SLOT_BYTES == probe_intake_t::BOX_BYTES,
              "probe_intake.hpp and the kernel disagree");

bool probe_intake_t::available(std::string &why)
{
    return probe_tile_t::available(why);
}

probe_intake_t::result_t probe_intake_t::measure(int ctas, size_t footprint_bytes, int slots)
{
    if (0 >= ctas || 0 >= slots || MAX_SLOTS < slots || BOX_BYTES > footprint_bytes) {
        HFFT_ERROR("probe_intake_t::measure: bad arguments");
    }
    static const auto configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(hfft_probe_intake_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        PROBE_SMEM_BYTES));
        return true;
    }();
    (void)configured;
    const auto boxes = int(footprint_bytes / BOX_BYTES);
    void *src = nullptr;
    long long *clocks = nullptr;
    CUDA_CHECK(cudaMalloc(&src, size_t(boxes) * BOX_BYTES));
    CUDA_CHECK(cudaMemset(src, 0, size_t(boxes) * BOX_BYTES));
    CUDA_CHECK(cudaMalloc(&clocks, size_t(ctas) * sizeof(long long)));
    // the 16K load box of fft16k (map_in there): {32, 256, 2 x boxes} words, box {32, 256, 2}
    const uint64_t dims[3] = {32, 256, 2 * uint64_t(boxes)};
    const uint64_t strides[2] = {128, 32768};
    const uint32_t box[3] = {32, 256, 2};
    const auto map = make_tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, src, dims, strides, box);
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    hfft_probe_intake_kernel<<<ctas, PROBE_THREADS, PROBE_SMEM_BYTES>>>(map, boxes, slots, clocks); // warm-up
    CUDA_CHECK(cudaEventRecord(start));
    hfft_probe_intake_kernel<<<ctas, PROBE_THREADS, PROBE_SMEM_BYTES>>>(map, boxes, slots, clocks);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(stop));
    auto ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    std::vector<long long> host(ctas);
    CUDA_CHECK(cudaMemcpy(host.data(), clocks, host.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(clocks);
    cudaFree(src);
    std::sort(host.begin(), host.end());
    const auto bytes = double(LOADS) * BOX_BYTES;
    result_t r;
    r.bytes_per_clock = bytes / double(host[host.size() >> 1]);
    r.gbps = bytes * ctas / (double(ms) * 1e6);
    return r;
}

#endif // HFFT_NVRTC

} // namespace HFFT
