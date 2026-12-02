/**
 * @file test_kernels.cu
 * @brief Device helpers of include/test_kernels.hpp: random signals and conversions
 */

#include <common.hpp>
#include <test_kernels.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace HFFT {

namespace {

constexpr int THREADS = 256;

/// Grid of a grid-stride loop over count elements (enough blocks for every SM, not one per element)
unsigned blocks_for(size_t count)
{
    return static_cast<unsigned>(std::min<size_t>((count + THREADS - 1) / THREADS, 65535u * 4u));
}

/// 32 bit hash of (seed, index) (lowbias32 of Chris Wellons, on the mixed key)
__device__ __forceinline__ uint32_t hash32(uint32_t seed, uint64_t index)
{
    uint32_t x = seed ^ static_cast<uint32_t>(index) ^ (static_cast<uint32_t>(index >> 32) * 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

/// One thread: clock64 cycles and %globaltimer nanoseconds over a spin of at least ns nanoseconds
__global__ void clock_kernel(long long ns, long long *out)
{
    long long t0 = 0;
    long long t1 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    const auto c0 = clock64();
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < ns);
    const auto c1 = clock64();
    out[0] = c1 - c0;
    out[1] = t1 - t0;
}

/// uniform in [-1, 1) from the upper 24 bits of a hash
__device__ __forceinline__ float uniform(uint32_t h)
{
    return static_cast<float>(h >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

__global__ void fill_random_kernel(half2 *data, size_t count, unsigned seed)
{
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        data[i] = __floats2half2_rn(uniform(hash32(seed, 2 * i)), uniform(hash32(seed, 2 * i + 1)));
    }
}

template <typename From, typename To>
__global__ void convert_kernel(const From *from, To *to, size_t count)
{
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        if constexpr (std::is_same<From, half2>::value) {
            const float2 v = __half22float2(from[i]);
            to[i] = {v.x, v.y};
        } else {
            to[i] = {from[i].x, from[i].y};
        }
    }
}

template <typename From, typename To>
void convert_launch(const From *from, To *to, size_t count, cudaStream_t stream)
{
    if (0 == count) {
        return;
    }
    convert_kernel<<<blocks_for(count), THREADS, 0, stream>>>(from, to, count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void fill_random(half2 *data, size_t count, unsigned seed, cudaStream_t stream)
{
    if (0 == count) {
        return;
    }
    fill_random_kernel<<<blocks_for(count), THREADS, 0, stream>>>(data, count, seed);
    CUDA_CHECK(cudaGetLastError());
}

void convert(const half2 *from, float2 *to, size_t count, cudaStream_t stream) { convert_launch(from, to, count, stream); }
void convert(const half2 *from, double2 *to, size_t count, cudaStream_t stream) { convert_launch(from, to, count, stream); }
void convert(const float2 *from, double2 *to, size_t count, cudaStream_t stream) { convert_launch(from, to, count, stream); }

double sm_clock_mhz(cudaStream_t stream, int us)
{
    long long *out = nullptr;
    CUDA_CHECK(cudaMalloc(&out, 2 * sizeof(long long)));
    clock_kernel<<<1, 1, 0, stream>>>(1000LL * us, out);
    CUDA_CHECK(cudaGetLastError());
    long long host[2] = {};
    CUDA_CHECK(cudaMemcpyAsync(host, out, sizeof(host), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(out);
    return 0 < host[1] ? 1e3 * double(host[0]) / double(host[1]) : 0.0;
}

} // namespace HFFT
