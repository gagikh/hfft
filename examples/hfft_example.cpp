/**
 * @file hfft_example.cpp
 * @brief Stand-alone use of hfft: transforms a batch of random signals of 16384, 32768 and 65536
 *        points, checks a few signals against cuFFT in double precision (Z2Z) and prints the
 *        throughput. Needs only the library and cuFFT.
 *
 *     ./bin/hfft_example            batch 2^26 points per size (256 MB of input)
 *     ./bin/hfft_example 1024       batch of 1024 signals for every size
 */

#include <common.hpp>
#include <fft16k.hpp>
#include <fft32k.hpp>
#include <fft64k.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

/// Relative L2 error of signal b of out (device, half2) against cuFFT Z2Z of the same input (host)
double check_signal(const std::vector<half2> &in_host, const half2 *out, int b, int n)
{
    std::vector<double2> z(n);
    for (auto i = 0; i < n; ++i) {
        const auto v = in_host[size_t(b) * n + i];
        z[i] = {__half2float(v.x), __half2float(v.y)};
    }
    double2 *dz = nullptr;
    CUDA_CHECK(cudaMalloc(&dz, n * sizeof(double2)));
    CUDA_CHECK(cudaMemcpy(dz, z.data(), n * sizeof(double2), cudaMemcpyHostToDevice));
    cufftHandle plan = 0;
    if (CUFFT_SUCCESS != cufftPlan1d(&plan, n, CUFFT_Z2Z, 1) || CUFFT_SUCCESS != cufftExecZ2Z(plan, dz, dz, CUFFT_FORWARD)) {
        HFFT_ERROR("cuFFT Z2Z failed");
    }
    CUDA_CHECK(cudaMemcpy(z.data(), dz, n * sizeof(double2), cudaMemcpyDeviceToHost));
    cufftDestroy(plan);
    cudaFree(dz);
    std::vector<half2> got(n);
    CUDA_CHECK(cudaMemcpy(got.data(), out + size_t(b) * n, n * sizeof(half2), cudaMemcpyDeviceToHost));
    auto num = 0.0;
    auto den = 0.0;
    for (auto k = 0; k < n; ++k) {
        const auto dr = __half2float(got[k].x) - z[k].x;
        const auto di = __half2float(got[k].y) - z[k].y;
        num += dr * dr + di * di;
        den += z[k].x * z[k].x + z[k].y * z[k].y;
    }
    return std::sqrt(num / den);
}

/// Runs forward on batch signals of n points: correctness of 3 signals, then the median of 20 timed calls
void run(const char *name, int n, int batch, const std::function<void(const half2 *, half2 *, int)> &forward)
{
    const auto count = size_t(batch) * n;
    std::vector<half2> in_host(count);
    std::mt19937 gen(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (auto &v : in_host) {
        v = __floats2half2_rn(u(gen), u(gen));
    }
    half2 *in = nullptr;
    half2 *out = nullptr;
    CUDA_CHECK(cudaMalloc(&in, count * sizeof(half2)));
    CUDA_CHECK(cudaMalloc(&out, count * sizeof(half2)));
    CUDA_CHECK(cudaMemcpy(in, in_host.data(), count * sizeof(half2), cudaMemcpyHostToDevice));

    forward(in, out, batch);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto worst = 0.0;
    for (const auto b : {0, batch / 2, batch - 1}) {
        worst = std::max(worst, check_signal(in_host, out, b, n));
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<float> ms(20);
    for (auto &t : ms) {
        CUDA_CHECK(cudaEventRecord(start));
        forward(in, out, batch);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&t, start, stop));
    }
    std::sort(ms.begin(), ms.end());
    const auto median = 0.5 * (ms[9] + ms[10]);
    std::cout << name << ": batch " << batch << ", " << median << " ms, " << 8.0 * count / (median * 1e6)
              << " GB/s, largest relative L2 error of 3 signals " << worst << (2e-3 > worst ? "  ok" : "  TOO LARGE")
              << std::endl;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(in);
    cudaFree(out);
}

} // namespace

int main(int argc, char **argv)
{
    try {
        std::string why;
        if (!HFFT::fft16k_t::available(why)) {
            std::cerr << "hfft cannot run here: " << why << std::endl;
            return 1;
        }
        const auto fixed = 1 < argc ? std::atoi(argv[1]) : 0;
        const auto batch = [&](int n) { return 0 < fixed ? fixed : (1 << 26) / n; };
        run("fft16k", HFFT::fft16k_t::N, batch(HFFT::fft16k_t::N),
            [](const half2 *in, half2 *out, int b) { HFFT::fft16k_t::forward(in, out, b, nullptr); });
        run("fft32k", HFFT::fft32k_t::N, batch(HFFT::fft32k_t::N),
            [](const half2 *in, half2 *out, int b) { HFFT::fft32k_t::forward(in, out, b, nullptr); });
        const HFFT::fft64k_t fft64k; // default group (1024 signals, 256 MB of scratch)
        run("fft64k", HFFT::fft64k_t::N, batch(HFFT::fft64k_t::N),
            [&](const half2 *in, half2 *out, int b) { fft64k.forward(in, out, b, nullptr); });
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
