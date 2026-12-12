/**
 * @file cufftdx_runner.cu
 * @brief cuFFTDx baseline kernels (see cufftdx_runner.hpp); compiled only into HFFT_CUFFTDX builds
 */

#include "cufftdx_runner.hpp"

#include <cufftdx.hpp>

#include <stdexcept>
#include <string>

namespace HFFT_TEST {

namespace {

#define DX_CHECK(call)                                                                                                 \
    do {                                                                                                               \
        const auto e_ = (call);                                                                                        \
        if (cudaSuccess != e_) {                                                                                       \
            throw std::runtime_error(std::string("cuFFTDx runner: ") + cudaGetErrorString(e_));                      \
        }                                                                                                              \
    } while (0)

/// The description without a block shape, and the full one with cuFFTDx's suggested shape
template <int N>
using base_t = decltype(cufftdx::Block() + cufftdx::Size<N>() + cufftdx::Type<cufftdx::fft_type::c2c>()
                        + cufftdx::Direction<cufftdx::fft_direction::forward>() + cufftdx::Precision<__half>()
                        + cufftdx::SM<900>());

template <int N>
using fft_t = decltype(base_t<N>() + cufftdx::ElementsPerThread<base_t<N>::elements_per_thread>()
                       + cufftdx::FFTsPerBlock<base_t<N>::suggested_ffts_per_block>());

/// Signals 2 p, 2 p + 1 of in -> out; p = the block's pair threadIdx.y (block_dim.y pairs per block)
template <class FFT>
__launch_bounds__(FFT::max_threads_per_block) __global__
    void dx_kernel(const __half2 *__restrict__ in, __half2 *__restrict__ out, int pairs)
{
    using complex_type = typename FFT::value_type; // complex<__half2>: (re of 2 signals, im of 2 signals)
    constexpr auto n = int(cufftdx::size_of<FFT>::value);
    constexpr auto ept = int(FFT::elements_per_thread);
    constexpr auto stride = int(FFT::stride);
    const auto pair = int(blockIdx.x) * int(FFT::block_dim.y) + int(threadIdx.y);
    const auto active = pair < pairs;
    const auto *a = in + size_t(2 * pair) * n;
    const auto *b = a + n;

    complex_type data[FFT::storage_size];
#pragma unroll
    for (auto i = 0; i < ept; ++i) {
        const auto k = int(threadIdx.x) + i * stride;
        if (active && k < n) {
            const auto x = a[k];
            const auto y = b[k];
            data[i] = complex_type{__lows2half2(x, y), __highs2half2(x, y)}; // RRII
        }
    }
    extern __shared__ __align__(16) unsigned char shared[];
    FFT().execute(data, shared);
    if (!active) {
        return;
    }
    auto *oa = out + size_t(2 * pair) * n;
    auto *ob = oa + n;
#pragma unroll
    for (auto i = 0; i < ept; ++i) {
        const auto k = int(threadIdx.x) + i * stride;
        if (k < n) {
            oa[k] = __lows2half2(data[i].x, data[i].y);
            ob[k] = __highs2half2(data[i].x, data[i].y);
        }
    }
}

template <int N>
void run(const half2 *in, half2 *out, int batch, cudaStream_t stream)
{
    using FFT = fft_t<N>;
    static bool once = false;
    if (!once) {
        DX_CHECK(cudaFuncSetAttribute(dx_kernel<FFT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      int(FFT::shared_memory_size)));
        once = true;
    }
    const auto pairs = batch / 2;
    const auto per_block = int(FFT::block_dim.y);
    const auto blocks = (pairs + per_block - 1) / per_block;
    dx_kernel<FFT><<<blocks, FFT::block_dim, FFT::shared_memory_size, stream>>>(
        reinterpret_cast<const __half2 *>(in), reinterpret_cast<__half2 *>(out), pairs);
    DX_CHECK(cudaGetLastError());
}

template <int N>
std::string describe()
{
    using FFT = fft_t<N>;
    return "cuFFTDx " + std::to_string(CUFFTDX_VERSION_MAJOR) + '.' + std::to_string(CUFFTDX_VERSION_MINOR) + '.'
           + std::to_string(CUFFTDX_VERSION_PATCH) + ", N " + std::to_string(N) + ", EPT "
           + std::to_string(FFT::elements_per_thread) + ", FFTs per block " + std::to_string(FFT::ffts_per_block)
           + ", threads " + std::to_string(FFT::block_dim.x) + " x " + std::to_string(FFT::block_dim.y)
           + ", shared memory " + std::to_string(FFT::shared_memory_size) + " B";
}

} // namespace

// the sizes: N <= 32768 in half precision on sm_90 (cuFFTDx's table), powers of two need no workspace
#define HFFT_DX_SIZES(X) X(256) X(512) X(1024) X(2048) X(4096) X(8192) X(16384) X(32768)

bool cufftdx_supported(int n)
{
#define HFFT_DX_CASE(N_)                                                                                               \
    if (N_ == n) {                                                                                                     \
        return true;                                                                                                   \
    }
    HFFT_DX_SIZES(HFFT_DX_CASE)
#undef HFFT_DX_CASE
    return false;
}

void cufftdx_forward(int n, const half2 *in, half2 *out, int batch, cudaStream_t stream)
{
    if (0 != (batch & 1)) {
        throw std::runtime_error("cuFFTDx runner: the batch must be even (two signals per __half2)");
    }
#define HFFT_DX_CASE(N_)                                                                                               \
    if (N_ == n) {                                                                                                     \
        run<N_>(in, out, batch, stream);                                                                               \
        return;                                                                                                        \
    }
    HFFT_DX_SIZES(HFFT_DX_CASE)
#undef HFFT_DX_CASE
    throw std::runtime_error("cuFFTDx runner: size " + std::to_string(n) + " not compiled in");
}

std::string cufftdx_describe(int n)
{
#define HFFT_DX_CASE(N_)                                                                                               \
    if (N_ == n) {                                                                                                     \
        return describe<N_>();                                                                                         \
    }
    HFFT_DX_SIZES(HFFT_DX_CASE)
#undef HFFT_DX_CASE
    return "cuFFTDx: size " + std::to_string(n) + " not compiled in";
}

} // namespace HFFT_TEST
