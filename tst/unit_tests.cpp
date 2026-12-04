/**
 * @file unit_tests.cpp
 * @brief QtTest suite for the GPU parts of hfft
 *
 * GPU tests are skipped (not failed) when no H100 / sm_90a code is available.
 *     ./bin/test_unit_tests                       all tests
 *     ./bin/test_unit_tests wgmmaTileKMajor       step 1, control: A K-major (the common layout)
 *     ./bin/test_unit_tests wgmmaTileMnMajor      step 1: A MN-major as in the FFT plan, LBO / SBO sweep
 *     ./bin/test_unit_tests tmaLoadNatural        step 2: the 3-dim load box (natural order, 128 B swizzle)
 *     ./bin/test_unit_tests tmaStoreFiveDim       step 2: the 5-dim store box (last stage order -> natural)
 *     ./bin/test_unit_tests fft16kSteps           step 3: the work buffer after radix 4, stage 0, stage 1
 *     ./bin/test_unit_tests fft16kForward         step 3: the whole FFT against cuFFT Z2Z, and a timing
 *     ./bin/test_unit_tests fft16kPhases          the clock cycles of each phase of a signal (timing run)
 *     ./bin/test_unit_tests clusterWrites         step 5: distributed shared memory write bandwidth
 *     ./bin/test_unit_tests clusterSync           step 5: the cluster sync of the 32K kernel, clocks
 *     ./bin/test_unit_tests clusterTile           step 5: a wgmma tile written by the peer CTA, fences
 *     ./bin/test_unit_tests tmaStoreStrided       step 5: TMA store throughput, contiguous vs 16 B rows
 *     ./bin/test_unit_tests fft32kFront           32K: both CTAs' work buffers after the front and the exchange
 *     ./bin/test_unit_tests fft32kForward         32K: the whole FFT against cuFFT Z2Z, and a timing
 *     ./bin/test_unit_tests fft32kPhases          32K: the clock cycles of each phase, per signal and CTA
 *     ./bin/test_unit_tests fft64kPass1           64K: pass 1's F_r = FFT16384(x[4 m + r]) against cuFFT Z2Z
 *     ./bin/test_unit_tests fft64kForward         64K: both passes against cuFFT Z2Z; timing by group size
 *     ./bin/test_unit_tests fft64kPhases          64K: the clock cycles of each phase of pass 1
 *     ./bin/test_unit_tests fftCompare            the paper's comparison: 16K / 32K / 64K against cuFFT
 *                                                 c16f, rounds of (cool down, warm up, time) alternating
 *                                                 cuFFT and ours; prints "row," CSV lines

 *     ./bin/test_unit_tests vkfftCompare          (HFFT_VKFFT builds) cuFFT, VkFFT and ours alternating, as
 *                                                 fftCompare, plus VkFFT's error; prints "vk," CSV lines
 *     ./bin/test_unit_tests fftAccuracy           relative L2 error of ours, cuFFT c16f (and VkFFT) on 256 signals
 *                                                 per size against cuFFT Z2Z; prints "acc," CSV lines
 *     ./bin/test_unit_tests forwardArgs           forward() rejects a negative batch, misaligned and overlapping arrays
 *     ./bin/test_unit_tests fftBatchSweep         fftCompare's protocol over batch sizes: 2^22 .. 2^28 points
 *                                                 per call for each N, 3 rounds; prints "sweep," CSV lines
 */

#include <common.hpp>
#include <fft16k.hpp>
#include <fft32k.hpp>
#include <fft64k.hpp>
#include <probe_cluster.hpp>
#include <probe_tma.hpp>
#include <probe_wgmma.hpp>
#include <test_kernels.hpp>

#include "test_utils.hpp"

#include <QtTest/QtTest>
#if HFFT_VKFFT
#include <vkFFT.h>
#endif
#include <cufft.h>
#include <cufftXt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h> // the typed cudaMalloc overload

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using probe_t = HFFT::probe_tile_t;

/// Random values in [-1, 1), already rounded to half (so the reference sees what the GPU sees)
std::vector<float> random_halves(size_t count, unsigned seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> v(count);
    for (auto &x : v) {
        x = __half2float(__float2half(dist(gen)));
    }
    return v;
}

/// Device copies of A, B and room for D of the probe tile, freed by the destructor
struct probe_buffers_t
{
    float *A = nullptr;
    float *B = nullptr;
    float *D = nullptr;
    std::vector<float> hA, hB, ref;

    probe_buffers_t()
    {
        hA = random_halves(probe_t::M * probe_t::K, 11);
        hB = random_halves(probe_t::K * probe_t::N, 12);
        ref.assign(probe_t::M * probe_t::N, 0.f);
        for (auto m = 0; m < probe_t::M; ++m) {
            for (auto n = 0; n < probe_t::N; ++n) {
                auto s = 0.0;
                for (auto k = 0; k < probe_t::K; ++k) {
                    s += double(hA[m * probe_t::K + k]) * hB[k * probe_t::N + n];
                }
                ref[m * probe_t::N + n] = float(s);
            }
        }
        CUDA_CHECK(cudaMalloc(&A, hA.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&B, hB.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&D, ref.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(A, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(B, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    ~probe_buffers_t()
    {
        cudaFree(A);
        cudaFree(B);
        cudaFree(D);
    }
    probe_buffers_t(const probe_buffers_t &) = delete;
    probe_buffers_t &operator=(const probe_buffers_t &) = delete;

    /// Runs the probe and returns the largest |D - ref| relative to max |ref|
    double run(probe_t::a_major_t major, uint32_t lbo, uint32_t sbo)
    {
        CUDA_CHECK(cudaMemset(D, 0xff, ref.size() * sizeof(float))); // NaN: unwritten values fail
        probe_t::run(A, B, D, major, lbo, sbo, nullptr);
        return error();
    }

    /// The same tile, A written into the wgmma CTA by the peer CTA of a cluster (step 5)
    double run_remote(HFFT::probe_cluster_t::fence_t fence)
    {
        CUDA_CHECK(cudaMemset(D, 0xff, ref.size() * sizeof(float)));
        HFFT::probe_cluster_t::remote_tile(A, B, D, fence);
        return error();
    }

    /// The largest |D - ref| relative to max |ref|
    double error() const
    {
        std::vector<float> got(ref.size());
        CUDA_CHECK(cudaMemcpy(got.data(), D, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        auto worst = 0.0;
        auto scale = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const auto e = std::abs(double(got[i]) - ref[i]);
            worst = std::isnan(e) ? INFINITY : std::max(worst, e);
            scale = std::max(scale, std::abs(double(ref[i])));
        }
        return worst / scale;
    }
};

/// Products of halves are exact in f32; 32 terms summed in f32: errors ~1e-7 of max |D|
constexpr double TILE_TOL = 1e-5;

} // namespace

class UnitTests : public QObject
{
    Q_OBJECT

    bool m_gpu = false;
    std::string m_why;

private slots:
    void initTestCase();
    void wgmmaTileKMajor();
    void wgmmaTileMnMajor();
    void tmaLoadNatural();
    void tmaStoreFiveDim();
    void fft16kSteps();
    void fft16kForward();
    void fft16kPhases();
    void clusterWrites();
    void clusterSync();
    void clusterTile();
    void tmaStoreStrided();
    void fft32kFront();
    void fft32kForward();
    void fft32kPhases();
    void fft64kPass1();
    void fft64kForward();
    void fft64kPhases();
    void fftCompare();
    void fftBatchSweep();
    void forwardArgs();
    void vkfftCompare();
    void fftAccuracy();
};

void UnitTests::initTestCase()
{
    HFFT::print_build_config(std::cerr);
    m_gpu = probe_t::available(m_why);
    if (m_gpu) {
        HFFT::report_device_capabilities();
    }
}

void UnitTests::wgmmaTileKMajor()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    probe_buffers_t buffers;
    const auto err = buffers.run(probe_t::a_major_t::k, 16, 1024);
    std::cerr << "A K-major (LBO 16, SBO 1024): relative error " << err << std::endl;
    QVERIFY2(TILE_TOL > err, "the control fails: the probe itself is wrong (B layout, fragment, fences)");
}

void UnitTests::wgmmaTileMnMajor()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    probe_buffers_t buffers;
    // The MN-major tile is one 64-element atom wide (M = 64) and two atoms deep per K step (K rows
    // 0-7 at +0, 8-15 at +1024), so one of the two offsets must be 1024 and the other is not used
    // by this tile; the sweep finds out which, and checks nothing else passes by accident.
    const uint32_t values[] = {0, 16, 128, 256, 512, 1024, 2048, 4096, 8192};
    std::vector<std::pair<uint32_t, uint32_t>> passing;
    std::ostringstream table;
    table << "A MN-major, relative error by (LBO, SBO):\n";
    for (const auto lbo : values) {
        for (const auto sbo : values) {
            const auto err = buffers.run(probe_t::a_major_t::mn, lbo, sbo);
            if (TILE_TOL > err) {
                passing.emplace_back(lbo, sbo);
            }
            table << "  LBO " << lbo << ", SBO " << sbo << ": " << err << (TILE_TOL > err ? "  PASS" : "") << "\n";
        }
    }
    std::cerr << table.str();
    std::cerr << "passing (LBO, SBO):";
    for (const auto &[l, s] : passing) {
        std::cerr << " (" << l << ", " << s << ")";
    }
    std::cerr << std::endl;
    QVERIFY2(!passing.empty(), "no LBO / SBO reads the MN-major layout of the plan: the layout itself is wrong");
}

namespace {

using tma_t = HFFT::probe_tma_t;
constexpr int TMA_BATCH = 3; ///< signals in the tensor: the batch coordinate and the neighbours are checked too

/// Device buffer of TMA_BATCH signals (and a dump of one), freed by the destructor
struct tma_buffers_t
{
    uint32_t *tensor = nullptr;
    uint32_t *dump = nullptr;
    tma_buffers_t()
    {
        CUDA_CHECK(cudaMalloc(&tensor, size_t(TMA_BATCH) * tma_t::BYTES));
        CUDA_CHECK(cudaMalloc(&dump, tma_t::BYTES));
    }
    ~tma_buffers_t()
    {
        cudaFree(tensor);
        cudaFree(dump);
    }
    tma_buffers_t(const tma_buffers_t &) = delete;
    tma_buffers_t &operator=(const tma_buffers_t &) = delete;
};

/// Counts the mismatches, prints the first few
int report_mismatches(const char *what, const std::vector<std::pair<uint32_t, uint32_t>> &got_want,
                      const std::vector<int> &where)
{
    auto bad = 0;
    for (size_t i = 0; i < got_want.size(); ++i) {
        if (got_want[i].first != got_want[i].second) {
            if (8 > bad) {
                std::cerr << "  " << what << " " << where[i] << ": got 0x" << std::hex << got_want[i].first << ", want 0x"
                          << got_want[i].second << std::dec << std::endl;
            }
            ++bad;
        }
    }
    return bad;
}

} // namespace

void UnitTests::tmaLoadNatural()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    tma_buffers_t buffers;
    std::vector<uint32_t> host(size_t(TMA_BATCH) * tma_t::N);
    for (auto s = 0; s < TMA_BATCH; ++s) {
        for (auto k = 0; k < tma_t::N; ++k) {
            host[size_t(s) * tma_t::N + k] = tma_t::value(s, k);
        }
    }
    CUDA_CHECK(cudaMemcpy(buffers.tensor, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
    auto bad = 0;
    for (auto s = 0; s < TMA_BATCH; ++s) {
        CUDA_CHECK(cudaMemset(buffers.dump, 0xff, tma_t::BYTES));
        tma_t::load(buffers.tensor, TMA_BATCH, s, buffers.dump, nullptr);
        std::vector<uint32_t> dump(tma_t::N);
        CUDA_CHECK(cudaMemcpy(dump.data(), buffers.dump, tma_t::BYTES, cudaMemcpyDeviceToHost));
        std::vector<std::pair<uint32_t, uint32_t>> gw(tma_t::N);
        std::vector<int> where(tma_t::N);
        for (auto k = 0; k < tma_t::N; ++k) {
            gw[k] = {dump[tma_t::staging_offset(tma_t::SRC_IN, k) >> 2], tma_t::value(s, k)};
            where[k] = k;
        }
        const auto b = report_mismatches("element", gw, where);
        std::cerr << "TMA load, signal " << s << " of " << TMA_BATCH << ": " << b << " of " << tma_t::N
                  << " elements misplaced" << std::endl;
        bad += b;
    }
    QVERIFY2(0 == bad, "the 3-dim load box does not give the staging layout of the plan (saddr, src_in)");
}

void UnitTests::tmaStoreFiveDim()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    tma_buffers_t buffers;
    auto bad = 0;
    for (auto s = 0; s < TMA_BATCH; ++s) {
        CUDA_CHECK(cudaMemset(buffers.tensor, 0xff, size_t(TMA_BATCH) * tma_t::BYTES));
        tma_t::store(buffers.tensor, TMA_BATCH, s, nullptr);
        std::vector<uint32_t> host(size_t(TMA_BATCH) * tma_t::N);
        CUDA_CHECK(cudaMemcpy(host.data(), buffers.tensor, host.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<std::pair<uint32_t, uint32_t>> gw(host.size());
        std::vector<int> where(host.size());
        for (size_t i = 0; i < host.size(); ++i) {
            const auto sig = int(i / tma_t::N);
            const auto k = int(i % tma_t::N);
            gw[i] = {host[i], s == sig ? tma_t::value(s, k) : 0xffffffffu}; // the other signals untouched
            where[i] = int(i);
        }
        const auto b = report_mismatches("global index", gw, where);
        std::cerr << "TMA store, signal " << s << " of " << TMA_BATCH << ": " << b << " of " << host.size()
                  << " words wrong" << std::endl;
        bad += b;
    }
    QVERIFY2(0 == bad, "the 5-dim store box does not put the last stage's order (src_out) back in natural order");
}

namespace {

using fft_t = HFFT::fft16k_t;
using cplx = std::complex<double>;

/// exp(-2 pi i e / n)
cplx w(long long e, long long n)
{
    const auto a = -2.0 * 3.14159265358979323846 * double(e % n) / double(n);
    return {std::cos(a), std::sin(a)};
}

/// Relative L2 error of got against want
double rel_l2(const std::vector<cplx> &got, const std::vector<cplx> &want)
{
    auto num = 0.0;
    auto den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        num += std::norm(got[i] - want[i]);
        den += std::norm(want[i]);
    }
    return 0 < den ? std::sqrt(num / den) : 0.0;
}

/// Device random signals (half2), freed by the destructor
struct fft_signals_t
{
    half2 *in = nullptr;
    half2 *out = nullptr;
    uint8_t *dump = nullptr;
    int batch = 0;
    int points = 0; ///< per signal
    explicit fft_signals_t(int b, bool with_dump = false, int n = fft_t::N) : batch(b), points(n)
    {
        const auto bytes = size_t(batch) * points * sizeof(half2);
        CUDA_CHECK(cudaMalloc(&in, bytes));
        CUDA_CHECK(cudaMalloc(&out, bytes));
        if (with_dump) {
            CUDA_CHECK(cudaMalloc(&dump, bytes));
        }
        HFFT::fill_random(in, size_t(batch) * points, 7, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    ~fft_signals_t()
    {
        cudaFree(in);
        cudaFree(out);
        cudaFree(dump);
    }
    fft_signals_t(const fft_signals_t &) = delete;
    fft_signals_t &operator=(const fft_signals_t &) = delete;

    /// Signal b of a device half2 buffer, on the host
    std::vector<cplx> host(const half2 *data, int b) const
    {
        std::vector<half2> h(points);
        CUDA_CHECK(cudaMemcpy(h.data(), data + size_t(b) * points, size_t(points) * sizeof(half2),
                              cudaMemcpyDeviceToHost));
        std::vector<cplx> v(points);
        for (auto i = 0; i < points; ++i) {
            v[i] = {__half2float(h[i].x), __half2float(h[i].y)};
        }
        return v;
    }
};

/// The relative L2 error of every signal of data.out against cuFFT Z2Z of data.in
std::vector<double> errors_against_z2z(const fft_signals_t &data);

/// The largest relative error of data.out against cuFFT Z2Z of data.in (printed per signal)
double worst_against_z2z(const fft_signals_t &data)
{
    auto worst = 0.0;
    auto b = 0;
    for (const auto err : errors_against_z2z(data)) {
        std::cerr << "signal " << b++ << ": relative error against cuFFT Z2Z " << err << std::endl;
        worst = std::max(worst, err);
    }
    return worst;
}

std::vector<double> errors_against_z2z(const fft_signals_t &data)
{
    const auto n = data.points;
    double2 *z = nullptr;
    CUDA_CHECK(cudaMalloc(&z, size_t(data.batch) * n * sizeof(double2)));
    HFFT::convert(data.in, z, size_t(data.batch) * n, nullptr);
    cufftHandle plan = 0;
    CUFFT_CHECK(cufftPlan1d(&plan, n, CUFFT_Z2Z, data.batch));
    CUFFT_CHECK(cufftExecZ2Z(plan, z, z, CUFFT_FORWARD));
    CUDA_CHECK(cudaDeviceSynchronize());
    cufftDestroy(plan);
    std::vector<double2> ref(size_t(data.batch) * n);
    CUDA_CHECK(cudaMemcpy(ref.data(), z, ref.size() * sizeof(double2), cudaMemcpyDeviceToHost));
    cudaFree(z);
    std::vector<double> errors(data.batch);
    for (auto b = 0; b < data.batch; ++b) {
        std::vector<cplx> want(n);
        for (auto k = 0; k < n; ++k) {
            want[k] = {ref[size_t(b) * n + k].x, ref[size_t(b) * n + k].y};
        }
        errors[b] = rel_l2(data.host(data.out, b), want);
    }
    return errors;
}

/// cuFFT c16f (CUDA_C_16F, forward) on data.in -> data.out, timed with time_calls (cool_down_ms: see there)
HFFT::stat_t cufft_c16f(const fft_signals_t &data, int cool_down_ms)
{
    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));
    long long dims[1] = {data.points};
    auto workspace = size_t{0};
    CUFFT_CHECK(cufftXtMakePlanMany(plan, 1, dims, nullptr, 1, data.points, CUDA_C_16F, nullptr, 1, data.points,
                                    CUDA_C_16F, data.batch, &workspace, CUDA_C_16F));
    const auto t = HFFT::time_calls([&] { CUFFT_CHECK(cufftXtExec(plan, data.in, data.out, CUFFT_FORWARD)); },
                                    nullptr, 3, 300, 20, cool_down_ms);
    cufftDestroy(plan);
    return t;
}

/// Median ms of cuFFT c16f (CUDA_C_16F, forward) on data.in -> data.out
double cufft_c16f_ms(const fft_signals_t &data)
{
    return cufft_c16f(data, 0).median;
}

/**
 * Prints the cycles of each phase of a timing run: stamps [unit][phases], a unit (a signal, or a
 * signal and CTA) whose next unit on the same SM is unit + stride; the last phase runs to the next
 * unit's first stamp; the first and the last unit of every SM are left out (fill / drain)
 */
void phase_table(const std::vector<long long> &stamps, int phases, int units, int stride, const char *const *names)
{
    std::vector<std::vector<double>> cycles(phases + 1);
    for (auto u = stride; u + stride < units; ++u) {
        const auto *t = stamps.data() + size_t(u) * phases;
        const auto *next = stamps.data() + size_t(u + stride) * phases;
        for (auto p = 0; p < phases; ++p) {
            cycles[p].push_back(double((phases > p + 1 ? t[p + 1] : next[0]) - t[p]));
        }
        cycles[phases].push_back(double(next[0] - t[0]));
    }
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() >> 1];
    };
    const auto mean = [](const std::vector<double> &v) {
        auto sum = 0.0;
        for (const auto x : v) {
            sum += x;
        }
        return v.empty() ? 0.0 : sum / double(v.size());
    };
    const auto total = mean(cycles[phases]);
    std::cerr << std::defaultfloat << std::setprecision(4) << "cycles per unit (SM clock, " << cycles[0].size()
              << " units; median, mean, share of the mean unit):" << std::endl;
    for (auto p = 0; p < phases; ++p) {
        std::cerr << "  " << std::left << std::setw(22) << names[p] << std::right << std::setw(8) << median(cycles[p])
                  << std::setw(9) << mean(cycles[p]) << std::setw(7) << std::setprecision(3)
                  << 100.0 * mean(cycles[p]) / total << " %" << std::setprecision(4) << std::endl;
    }
    std::cerr << "  " << std::left << std::setw(22) << "unit" << std::right << std::setw(8) << median(cycles[phases])
              << std::setw(9) << total << std::endl;
}

/// The plan's steps in double, in index terms (include/fft16k.hpp): y[r][n'] after radix 4,
/// s0[(K0, n0, r)][n1] after stage 0, s1[(K1, K0, r)][n0] after stage 1 (row = d0 | d1 << 4 | r << 8)
struct fft_model_t
{
    std::vector<cplx> y, s0, s1; // [row][a], 1024 x 16, row-major

    explicit fft_model_t(const std::vector<cplx> &x) : y(fft_t::N), s0(fft_t::N), s1(fft_t::N)
    {
        // y as [row0(n', r)][n2]
        for (auto r = 0; r < 4; ++r) {
            for (auto n = 0; n < 4096; ++n) {
                cplx v = 0;
                for (auto n3 = 0; n3 < 4; ++n3) {
                    v += x[n + 4096 * n3] * w(n3 * r, 4);
                }
                y[size_t((n & 255) | (r << 8)) * 16 + (n >> 8)] = v * w(n * r, fft_t::N);
            }
        }
        for (auto r = 0; r < 4; ++r) {
            for (auto n0 = 0; n0 < 16; ++n0) {
                for (auto n1 = 0; n1 < 16; ++n1) {
                    for (auto k0 = 0; k0 < 16; ++k0) {
                        cplx v = 0;
                        for (auto n2 = 0; n2 < 16; ++n2) {
                            v += y[size_t(n0 | (n1 << 4) | (r << 8)) * 16 + n2] * w(n2 * k0, 16);
                        }
                        s0[size_t(k0 | (n0 << 4) | (r << 8)) * 16 + n1] = v * w(n1 * k0, 256);
                    }
                }
            }
        }
        for (auto r = 0; r < 4; ++r) {
            for (auto k0 = 0; k0 < 16; ++k0) {
                for (auto n0 = 0; n0 < 16; ++n0) {
                    for (auto k1 = 0; k1 < 16; ++k1) {
                        cplx v = 0;
                        for (auto n1 = 0; n1 < 16; ++n1) {
                            v += s0[size_t(k0 | (n0 << 4) | (r << 8)) * 16 + n1] * w(n1 * k1, 16);
                        }
                        s1[size_t(k1 | (k0 << 4) | (r << 8)) * 16 + n0] = v * w(n0 * (k0 + 16 * k1), 4096);
                    }
                }
            }
        }
    }
};

/// The work buffer of a debug dump (layout s) as [row][a]
std::vector<cplx> decode_work(const std::vector<uint8_t> &dump, int s)
{
    std::vector<cplx> v(fft_t::N);
    for (auto row = 0; row < 1024; ++row) {
        for (auto a = 0; a < 16; ++a) {
            half re;
            half im;
            std::memcpy(&re, dump.data() + fft_t::work_offset(s, 0, row, a), 2);
            std::memcpy(&im, dump.data() + fft_t::work_offset(s, 1, row, a), 2);
            v[size_t(row) * 16 + a] = {__half2float(re), __half2float(im)};
        }
    }
    return v;
}

/// The plan's f16 model error is 4.2e-4 (py/dataflow16k.py), cuFFT's c16f 1.65e-3
constexpr double FFT_TOL = 1e-3;

} // namespace

void UnitTests::fft16kSteps()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    std::cerr << std::defaultfloat << std::setprecision(3);
    fft_signals_t data(2, true);
    auto ok = true;
    for (auto b = 0; b < data.batch; ++b) {
        const fft_model_t model(data.host(data.in, b));
        const std::pair<fft_t::stop_t, const std::vector<cplx> *> steps[] = {
            {fft_t::stop_t::radix4, &model.y}, {fft_t::stop_t::stage0, &model.s0}, {fft_t::stop_t::stage1, &model.s1}};
        const char *names[] = {"radix 4 (layout 0)", "stage 0 (layout 1)", "stage 1 (layout 2)"};
        for (auto i = 0; i < 3; ++i) {
            fft_t::debug(data.in, data.batch, steps[i].first, data.dump, nullptr);
            std::vector<uint8_t> dump(fft_t::BYTES);
            CUDA_CHECK(cudaMemcpy(dump.data(), data.dump + size_t(b) * fft_t::BYTES, fft_t::BYTES,
                                  cudaMemcpyDeviceToHost));
            const auto err = rel_l2(decode_work(dump, i), *steps[i].second);
            std::cerr << "signal " << b << ", after " << names[i] << ": relative error " << err << std::endl;
            ok = ok && FFT_TOL > err;
        }
    }
    QVERIFY2(ok, "a step of the 16K plan is wrong (the first one above the tolerance)");
}

void UnitTests::fft16kForward()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    std::cerr << std::defaultfloat << std::setprecision(3);
    {
        fft_signals_t data(6);
        fft_t::forward(data.in, data.out, data.batch, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        QVERIFY2(FFT_TOL > worst_against_z2z(data), "the 16K FFT does not match cuFFT Z2Z");
    }
    // timing: this kernel against cuFFT c16f, same data
    const auto batch = 4096;
    fft_signals_t data(batch);
    const auto bytes = 2.0 * batch * fft_t::BYTES; // in + out
    const auto ours = HFFT::time_calls([&] { fft_t::forward(data.in, data.out, batch, nullptr); }, nullptr, 3,
                                       300, 20);
    const auto theirs = cufft_c16f_ms(data);
    std::cerr << "batch " << batch << " x 16384: fft16k " << ours.median << " ms (" << bytes / (ours.median * 1e6)
              << " GB/s), cuFFT c16f " << theirs << " ms (" << bytes / (theirs * 1e6) << " GB/s)" << std::endl;
}

void UnitTests::fft16kPhases()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    constexpr auto PHASES = int(fft_t::phase_t::count);
    const char *names[PHASES] = {"wait for the load", "radix 4",       "radix 4: sync",    "stage 0: wgmma",
                                 "stage 0: sync",     "stage 0: write", "stage 0: sync",    "stage 1: wgmma",
                                 "stage 1: sync",     "stage 1: write", "stage 1: sync",    "stage 2: wgmma",
                                 "stage 2: sync",     "stage 2: write", "stage 2: sync",    "store, next signal"};
    const auto batch = 4096;
    fft_signals_t data(batch);
    long long *timing = nullptr;
    CUDA_CHECK(cudaMalloc(&timing, size_t(batch) * PHASES * sizeof(long long)));
    fft_t::timed(data.in, data.out, batch, timing, nullptr); // warm-up
    fft_t::timed(data.in, data.out, batch, timing, nullptr);
    std::vector<long long> stamps(size_t(batch) * PHASES);
    CUDA_CHECK(cudaMemcpy(stamps.data(), timing, stamps.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    cudaFree(timing);
    auto device = 0;
    auto sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    // a unit = a signal; the same CTA's next signal is + grid
    phase_table(stamps, PHASES, batch, std::min(batch, sms), names);
}

namespace {

using cluster_t = HFFT::probe_cluster_t;

/// One CTA per SM: 2-CTA clusters on all SMs (an odd SM stays idle)
int clusters_of_device()
{
    auto device = 0;
    auto sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return sms >> 1;
}

double clock_ghz()
{
    auto device = 0;
    auto khz = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, device));
    return khz * 1e-6;
}

} // namespace

void UnitTests::clusterWrites()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    const auto clusters = clusters_of_device();
    const auto ghz = clock_ghz();
    const std::pair<cluster_t::write_t, const char *> kinds[] = {
        {cluster_t::write_t::local_v2, "st.shared.v2 (8 B / lane), local"},
        {cluster_t::write_t::remote_v2, "st.shared::cluster.v2, into the peer"},
        {cluster_t::write_t::local_b32, "st.shared.b32 (4 B / lane), local"},
        {cluster_t::write_t::remote_b32, "st.shared::cluster.b32, into the peer"},
        {cluster_t::write_t::bulk, "cp.async.bulk (2 x 16 KB), into the peer"}};
    std::cerr << std::defaultfloat << std::setprecision(3) << "write bandwidth per CTA (" << clusters
              << " clusters of 2, both CTAs writing, " << cluster_t::PASSES << " x " << cluster_t::PASS_BYTES
              << " B each):" << std::endl;
    for (const auto &k : kinds) {
        const auto b = cluster_t::write_bytes_per_clock(k.first, clusters);
        std::cerr << "  " << std::left << std::setw(40) << k.second << std::right << std::setw(7) << b
                  << " B / clock  (" << b * ghz << " GB/s per SM at " << ghz << " GHz, " << 2 * clusters * b * ghz
                  << " GB/s in all)" << std::endl;
        QVERIFY(0 < b);
    }
}

void UnitTests::clusterSync()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    const auto c = cluster_t::sync_clocks(clusters_of_device());
    std::cerr << std::defaultfloat << std::setprecision(4) << "cluster sync (256 threads, remote mbarrier arrival, "
              << cluster_t::SYNCS << " round trips): " << c << " clocks per sync" << std::endl;
    QVERIFY(0 < c);
}

void UnitTests::clusterTile()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    probe_buffers_t buffers;
    const std::pair<cluster_t::fence_t, const char *> fences[] = {
        {cluster_t::fence_t::none, "no async-proxy fence"},
        {cluster_t::fence_t::writer, "writer: fence.proxy.async.shared::cluster"},
        {cluster_t::fence_t::reader, "reader: fence.proxy.async.shared::cta"},
        {cluster_t::fence_t::both, "writer and reader"}};
    auto ok = true;
    for (const auto &f : fences) {
        const auto err = buffers.run_remote(f.first);
        std::cerr << "remote A tile, " << std::left << std::setw(44) << f.second << std::right << " relative error "
                  << err << std::endl;
        // without a fence the result is allowed to be right by luck; with one it must be
        ok = ok && (cluster_t::fence_t::none == f.first || TILE_TOL > err);
    }
    QVERIFY2(ok, "a wgmma tile written by the peer CTA is read wrongly with a fence");
}

void UnitTests::tmaStoreStrided()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    const auto batch = 2048; // signals of 32768: 256 MB
    uint32_t *tensor = nullptr;
    CUDA_CHECK(cudaMalloc(&tensor, size_t(batch) * 32768 * 4));
    const auto bytes = double(batch) * 32768 * 4;
    const std::pair<tma_t::store_box_t, const char *> boxes[] = {
        {tma_t::store_box_t::contiguous, "contiguous halves, box {32, 256, 2}, 128 B swizzle"},
        {tma_t::store_box_t::strided, "16 B rows every 32 B, box {4, 4, 32, 16, 2}, no swizzle"},
        {tma_t::store_box_t::global_contiguous, "st.global.v4 by 256 threads, contiguous"},
        {tma_t::store_box_t::global_strided, "st.global.v4 by 256 threads, 16 B every 32 B"}};
    // (the TMA box of 16 B rows with the 128 B swizzle failed with an illegal address: not timed;
    //  an error there is sticky and would end the other cases)
    std::cerr << std::defaultfloat << std::setprecision(4) << "TMA store throughput, one CTA per SM, " << batch
              << " signals of 32768 (2 x 64 KB stores each):" << std::endl;
    for (const auto &b : boxes) {
        try {
            const auto t = HFFT::time_calls([&] { tma_t::store_stream(b.first, tensor, batch, nullptr); }, nullptr, 3,
                                            200, 20);
            std::cerr << "  " << std::left << std::setw(56) << b.second << std::right << std::setw(8) << t.median
                      << " ms  " << bytes / (t.median * 1e6) << " GB/s" << std::endl;
        } catch (const std::exception &e) {
            std::cerr << "  " << b.second << ": " << e.what() << std::endl;
        }
    }
    cudaFree(tensor);
}

namespace {

using fft32_t = HFFT::fft32k_t;

} // namespace

void UnitTests::fft32kFront()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    std::cerr << std::defaultfloat << std::setprecision(3);
    fft_signals_t data(2, true, fft32_t::N);
    fft32_t::debug_front(data.in, data.batch, data.dump, nullptr);
    auto ok = true;
    for (auto b = 0; b < data.batch; ++b) {
        const auto x = data.host(data.in, b);
        for (auto d = 0; d < 2; ++d) {
            // CTA d holds y[4 d + r_lo][n'] at layout 0 (row0(n', r_lo), a = n' >> 8)
            std::vector<cplx> want(fft_t::N);
            for (auto r_lo = 0; r_lo < 4; ++r_lo) {
                const auto r = 4 * d + r_lo;
                for (auto n = 0; n < 4096; ++n) {
                    cplx v = 0;
                    for (auto n3 = 0; n3 < 8; ++n3) {
                        v += x[n + 4096 * n3] * w(n3 * r, 8);
                    }
                    want[size_t((n & 255) | (r_lo << 8)) * 16 + (n >> 8)] = v * w(n * r, fft32_t::N);
                }
            }
            std::vector<uint8_t> dump(fft32_t::CTA_BYTES);
            CUDA_CHECK(cudaMemcpy(dump.data(), data.dump + (size_t(b) * 2 + d) * fft32_t::CTA_BYTES, dump.size(),
                                  cudaMemcpyDeviceToHost));
            const auto err = rel_l2(decode_work(dump, 0), want);
            std::cerr << "signal " << b << ", CTA " << d << ", after the front and the exchange: relative error "
                      << err << std::endl;
            ok = ok && FFT_TOL > err;
        }
    }
    QVERIFY2(ok, "the 32K front (radix 8, the exchange between the CTAs) is wrong");
}

void UnitTests::fft32kForward()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    std::cerr << std::defaultfloat << std::setprecision(3);
    {
        fft_signals_t data(5, false, fft32_t::N); // 5: a cluster with 2 signals, others with 1 (and none)
        fft32_t::forward(data.in, data.out, data.batch, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        QVERIFY2(FFT_TOL > worst_against_z2z(data), "the 32K FFT does not match cuFFT Z2Z");
    }
    const auto batch = 2048;
    fft_signals_t data(batch, false, fft32_t::N);
    const auto bytes = 2.0 * batch * fft32_t::BYTES; // in + out
    const auto ours = HFFT::time_calls([&] { fft32_t::forward(data.in, data.out, batch, nullptr); }, nullptr, 3,
                                       300, 20);
    const auto theirs = cufft_c16f_ms(data);
    std::cerr << "batch " << batch << " x 32768 (" << fft32_t::clusters(batch) << " clusters of 2): fft32k "
              << ours.median << " ms (" << bytes / (ours.median * 1e6) << " GB/s), cuFFT c16f " << theirs << " ms ("
              << bytes / (theirs * 1e6) << " GB/s)" << std::endl;
}

void UnitTests::fft32kPhases()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    constexpr auto PHASES = int(fft32_t::phase_t::count);
    const char *names[PHASES] = {"wait for the load", "front: local",   "front: wait B",  "front: remote, sync",
                                 "wait A (CTA 1)",    "stage 0: wgmma", "stage 0: sync",  "stage 0: write",
                                 "stage 0: sync",     "stage 1: wgmma", "stage 1: sync",  "stage 1: write",
                                 "stage 1: sync",     "stage 2: wgmma", "stage 2: sync",  "stage 2: write",
                                 "stage 2: sync",     "next signal"};
    const auto batch = 2048;
    fft_signals_t data(batch, false, fft32_t::N);
    long long *timing = nullptr;
    CUDA_CHECK(cudaMalloc(&timing, size_t(batch) * 2 * PHASES * sizeof(long long)));
    fft32_t::timed(data.in, data.out, batch, timing, nullptr); // warm-up
    fft32_t::timed(data.in, data.out, batch, timing, nullptr);
    std::vector<long long> stamps(size_t(batch) * 2 * PHASES);
    CUDA_CHECK(cudaMemcpy(stamps.data(), timing, stamps.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    cudaFree(timing);
    // per CTA of the clusters: a unit = a signal; the same CTA's next signal is + clusters
    const auto clusters = fft32_t::clusters(batch);
    for (auto d = 0; d < 2; ++d) {
        std::vector<long long> own(size_t(batch) * PHASES);
        for (auto b = 0; b < batch; ++b) {
            std::copy_n(stamps.data() + (size_t(b) * 2 + d) * PHASES, PHASES, own.data() + size_t(b) * PHASES);
        }
        std::cerr << "CTA " << d << " of the clusters:" << std::endl;
        phase_table(own, PHASES, batch, clusters, names);
    }
}

namespace {

using fft64_t = HFFT::fft64k_t;

} // namespace

void UnitTests::fft64kPass1()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    std::cerr << std::defaultfloat << std::setprecision(3);
    fft_signals_t data(2, false, fft64_t::N);
    const auto items = 4 * data.batch;
    half2 *scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&scratch, size_t(items) * fft_t::BYTES));
    fft64_t::pass1(data.in, scratch, data.batch, nullptr, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    // the reference: cuFFT Z2Z of the gathered x[4 m + r]
    std::vector<double2> gathered(size_t(items) * fft_t::N);
    for (auto b = 0; b < data.batch; ++b) {
        const auto x = data.host(data.in, b);
        for (auto r = 0; r < 4; ++r) {
            for (auto m = 0; m < fft_t::N; ++m) {
                const auto v = x[4 * m + r];
                gathered[(size_t(4 * b + r)) * fft_t::N + m] = {v.real(), v.imag()};
            }
        }
    }
    double2 *z = nullptr;
    CUDA_CHECK(cudaMalloc(&z, gathered.size() * sizeof(double2)));
    CUDA_CHECK(cudaMemcpy(z, gathered.data(), gathered.size() * sizeof(double2), cudaMemcpyHostToDevice));
    cufftHandle plan = 0;
    CUFFT_CHECK(cufftPlan1d(&plan, fft_t::N, CUFFT_Z2Z, items));
    CUFFT_CHECK(cufftExecZ2Z(plan, z, z, CUFFT_FORWARD));
    CUDA_CHECK(cudaDeviceSynchronize());
    cufftDestroy(plan);
    CUDA_CHECK(cudaMemcpy(gathered.data(), z, gathered.size() * sizeof(double2), cudaMemcpyDeviceToHost));
    cudaFree(z);
    std::vector<half2> got(size_t(items) * fft_t::N);
    CUDA_CHECK(cudaMemcpy(got.data(), scratch, got.size() * sizeof(half2), cudaMemcpyDeviceToHost));
    cudaFree(scratch);
    auto worst = 0.0;
    for (auto w = 0; w < items; ++w) {
        std::vector<cplx> a(fft_t::N);
        std::vector<cplx> want(fft_t::N);
        for (auto k = 0; k < fft_t::N; ++k) {
            const auto &h = got[size_t(w) * fft_t::N + k];
            a[k] = {__half2float(h.x), __half2float(h.y)};
            const auto &d = gathered[size_t(w) * fft_t::N + k];
            want[k] = {d.x, d.y};
        }
        const auto err = rel_l2(a, want);
        std::cerr << "signal " << (w >> 2) << ", F_" << (w & 3) << ": relative error against cuFFT Z2Z " << err
                  << std::endl;
        worst = std::max(worst, err);
    }
    QVERIFY2(FFT_TOL > worst, "64K pass 1 (FFT16384 of x[4 m + r]) does not match cuFFT Z2Z");
}

void UnitTests::fft64kForward()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    std::cerr << std::defaultfloat << std::setprecision(3);
    {
        fft_signals_t data(3, false, fft64_t::N);
        const fft64_t plan(2); // 3 signals in groups of 2: a full and a partial group
        plan.forward(data.in, data.out, data.batch, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        QVERIFY2(FFT_TOL > worst_against_z2z(data), "the 64K FFT does not match cuFFT Z2Z");
    }
    const auto batch = 1024;
    fft_signals_t data(batch, false, fft64_t::N);
    const auto bytes = 2.0 * batch * fft64_t::BYTES; // in + out
    const auto theirs = cufft_c16f_ms(data);
    std::cerr << "batch " << batch << " x 65536: cuFFT c16f " << theirs << " ms (" << bytes / (theirs * 1e6)
              << " GB/s)" << std::endl;
    for (const auto group : {16, 32, 64, 128, 256, 1024}) {
        const fft64_t plan(group);
        const auto ours = HFFT::time_calls([&] { plan.forward(data.in, data.out, batch, nullptr); }, nullptr, 3,
                                           300, 20);
        std::cerr << "  fft64k, groups of " << std::setw(4) << group << " (scratch " << group / 4 << " MB): "
                  << ours.median << " ms (" << bytes / (ours.median * 1e6) << " GB/s)" << std::endl;
    }
    {
        // the passes alone (one group of all): pass 1, pass 2
        half2 *scratch = nullptr;
        CUDA_CHECK(cudaMalloc(&scratch, size_t(batch) * fft64_t::BYTES));
        const auto p1 = HFFT::time_calls([&] { fft64_t::pass1(data.in, scratch, batch, nullptr, nullptr); }, nullptr, 3,
                                         300, 20);
        const auto p2 = HFFT::time_calls([&] { fft64_t::pass2(scratch, data.out, batch, nullptr); }, nullptr, 3, 300,
                                         20);
        cudaFree(scratch);
        std::cerr << "  pass 1 alone " << p1.median << " ms (" << bytes / (p1.median * 1e6) << " GB/s), pass 2 alone "
                  << p2.median << " ms (" << bytes / (p2.median * 1e6) << " GB/s)" << std::endl;
    }
}

void UnitTests::fft64kPhases()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    constexpr auto PHASES = int(fft64_t::phase_t::count);
    const char *names[PHASES] = {"front: 4 quarters", "front: write",   "front: sync",    "stage 0: wgmma",
                                 "stage 0: sync",     "stage 0: write", "stage 0: sync",  "stage 1: wgmma",
                                 "stage 1: sync",     "stage 1: write", "stage 1: sync",  "stage 2: wgmma",
                                 "stage 2: sync",     "stage 2: write", "stage 2: sync",  "next item"};
    const auto batch = 256;
    const auto items = 4 * batch;
    fft_signals_t data(batch, false, fft64_t::N);
    half2 *scratch = nullptr;
    long long *timing = nullptr;
    CUDA_CHECK(cudaMalloc(&scratch, size_t(items) * fft_t::BYTES));
    CUDA_CHECK(cudaMalloc(&timing, size_t(items) * PHASES * sizeof(long long)));
    fft64_t::pass1(data.in, scratch, batch, timing, nullptr); // warm-up
    fft64_t::pass1(data.in, scratch, batch, timing, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<long long> stamps(size_t(items) * PHASES);
    CUDA_CHECK(cudaMemcpy(stamps.data(), timing, stamps.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    cudaFree(timing);
    cudaFree(scratch);
    // a unit = an item (F_r of a signal); the same CTA's next item is + grid
    phase_table(stamps, PHASES, items, fft64_t::grid(batch), names);
}

/**
 * The measurement of the paper. The SM clock is not locked on the cluster (boost up to 1980 MHz, the
 * power cap pulls it down under sustained load), so every series starts from the same state: an idle
 * cool-down (COOL_MS), the SM clock measured, 3 untimed calls and 300 ms of untimed calls, 20 timed
 * calls (median), the SM clock again. cuFFT and ours alternate within a round, ROUNDS rounds per size.
 * Output: one "row,N,batch,round,impl,ms,gbps,mhz_cool,mhz_hot" line per series.
 */
void UnitTests::fftCompare()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    constexpr auto ROUNDS = 5;
    constexpr auto COOL_MS = 3000;
    std::cerr << std::fixed << std::setprecision(4)
              << "row,N,batch,round,impl,ms,gbps,mhz_cool,mhz_hot" << std::endl;
    const auto print = [](int n, int batch, int round, const char *impl, const HFFT::stat_t &t) {
        const auto bytes = 2.0 * batch * n * 4.0;
        std::cerr << "row," << n << ',' << batch << ',' << round << ',' << impl << ',' << t.median << ','
                  << std::setprecision(1) << bytes / (t.median * 1e6) << ',' << t.mhz_cool << ',' << t.mhz_hot
                  << std::setprecision(4) << std::endl;
    };
    {
        const auto batch = 4096;
        fft_signals_t data(batch);
        for (auto round = 0; round < ROUNDS; ++round) {
            print(fft_t::N, batch, round, "cufft", cufft_c16f(data, COOL_MS));
            print(fft_t::N, batch, round, "ours",
                  HFFT::time_calls([&] { fft_t::forward(data.in, data.out, batch, nullptr); }, nullptr, 3, 300, 20,
                                   COOL_MS));
        }
    }
    {
        const auto batch = 2048;
        fft_signals_t data(batch, false, fft32_t::N);
        for (auto round = 0; round < ROUNDS; ++round) {
            print(fft32_t::N, batch, round, "cufft", cufft_c16f(data, COOL_MS));
            print(fft32_t::N, batch, round, "ours",
                  HFFT::time_calls([&] { fft32_t::forward(data.in, data.out, batch, nullptr); }, nullptr, 3, 300,
                                   20, COOL_MS));
        }
    }
    {
        const auto batch = 1024;
        fft_signals_t data(batch, false, fft64_t::N);
        const fft64_t plan(batch);
        for (auto round = 0; round < ROUNDS; ++round) {
            print(fft64_t::N, batch, round, "cufft", cufft_c16f(data, COOL_MS));
            print(fft64_t::N, batch, round, "ours",
                  HFFT::time_calls([&] { plan.forward(data.in, data.out, batch, nullptr); }, nullptr, 3, 300, 20,
                                   COOL_MS));
        }
    }
}

/**
 * fftCompare's protocol over the batch size: for each N, batches whose total is 2^22 .. 2^28 points
 * (16 MB .. 1 GB of input), SWEEP_ROUNDS rounds of (cuFFT, ours) per batch, each series after a
 * COOL_MS cool-down. Shows where each kernel reaches its throughput and that the comparison of
 * fftCompare does not depend on the batch chosen there. 64K: the plan's group is the batch, as in
 * fftCompare. Output: one "sweep,N,batch,round,impl,ms,gbps,mhz_cool,mhz_hot" line per series.
 */
void UnitTests::fftBatchSweep()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    constexpr auto SWEEP_ROUNDS = 3;
    constexpr auto COOL_MS = 3000;
    constexpr auto MIN_POINTS = 1 << 22;
    constexpr auto MAX_POINTS = 1 << 28;
    std::cerr << std::fixed << std::setprecision(4)
              << "sweep,N,batch,round,impl,ms,gbps,mhz_cool,mhz_hot" << std::endl;
    const auto print = [](int n, int batch, int round, const char *impl, const HFFT::stat_t &t) {
        const auto bytes = 2.0 * batch * n * 4.0;
        std::cerr << "sweep," << n << ',' << batch << ',' << round << ',' << impl << ',' << t.median << ','
                  << std::setprecision(1) << bytes / (t.median * 1e6) << ',' << t.mhz_cool << ',' << t.mhz_hot
                  << std::setprecision(4) << std::endl;
    };
    // one size: every batch from MIN_POINTS / n to MAX_POINTS / n (powers of two); make(data) returns
    // the call that runs ours on data (it may hold a plan)
    const auto sweep = [&](int n, const auto &make) {
        for (auto batch = MIN_POINTS / n; MAX_POINTS / n >= batch; batch <<= 1) {
            fft_signals_t data(batch, false, n);
            const auto ours = make(data);
            for (auto round = 0; round < SWEEP_ROUNDS; ++round) {
                print(n, batch, round, "cufft", cufft_c16f(data, COOL_MS));
                print(n, batch, round, "ours", HFFT::time_calls(ours, nullptr, 3, 300, 20, COOL_MS));
            }
        }
    };
    sweep(fft_t::N, [](const fft_signals_t &data) {
        return std::function<void()>([&data] { fft_t::forward(data.in, data.out, data.batch, nullptr); });
    });
    sweep(fft32_t::N, [](const fft_signals_t &data) {
        return std::function<void()>([&data] { fft32_t::forward(data.in, data.out, data.batch, nullptr); });
    });
    sweep(fft64_t::N, [](const fft_signals_t &data) {
        const auto plan = std::make_shared<fft64_t>(data.batch);
        return std::function<void()>([&data, plan] { plan->forward(data.in, data.out, data.batch, nullptr); });
    });
}

/// forward() checks its arguments: a negative batch, misaligned or overlapping arrays throw error_t;
/// batch 0 is a no-op; the 64K plan rejects group <= 0
void UnitTests::forwardArgs()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    fft_signals_t data(2, false, fft64_t::N); // room for 2 signals of 64K = 8 of 16K
    const auto *in = data.in;
    auto *out = data.out;
    const auto *odd = reinterpret_cast<const half2 *>(reinterpret_cast<const char *>(in) + 4);
    QVERIFY_EXCEPTION_THROWN(fft_t::forward(in, out, -1, nullptr), HFFT::error_t);
    QVERIFY_EXCEPTION_THROWN(fft_t::forward(odd, out, 1, nullptr), HFFT::error_t);
    QVERIFY_EXCEPTION_THROWN(fft_t::forward(in, data.in + fft_t::N, 2, nullptr), HFFT::error_t);
    QVERIFY_EXCEPTION_THROWN(fft_t::forward(in, data.in, 1, nullptr), HFFT::error_t);
    QVERIFY_EXCEPTION_THROWN(fft32_t::forward(in, data.in + 1024, 1, nullptr), HFFT::error_t);
    QVERIFY_EXCEPTION_THROWN(fft64_t(0), HFFT::error_t);
    const fft64_t plan(1);
    QVERIFY_EXCEPTION_THROWN(plan.forward(in, data.in, 1, nullptr), HFFT::error_t);
    fft_t::forward(in, out, 0, nullptr);   // no-op
    fft_t::forward(in, out, 1, nullptr);   // valid: no throw
    plan.forward(in, out, 2, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
}

#if HFFT_VKFFT
/// VkFFT, CUDA backend, forward, out of place on data.in -> data.out. halfPrecision = 1: half storage,
/// single-precision arithmetic (VkFFT's API guide), i.e. the same storage and arithmetic precision as ours
class vkfft_plan_t
{
public:
    explicit vkfft_plan_t(const fft_signals_t &data)
        : m_in(data.in), m_out(data.out), m_bytes(uint64_t(data.batch) * data.points * sizeof(half2))
    {
        CUDA_CHECK(cudaFree(nullptr)); // the primary context exists
        auto ordinal = 0;
        CUDA_CHECK(cudaGetDevice(&ordinal));
        if (CUDA_SUCCESS != cuDeviceGet(&m_device, ordinal)) {
            HFFT_ERROR("cuDeviceGet failed");
        }
        VkFFTConfiguration c = {};
        c.FFTdim = 1;
        c.size[0] = uint64_t(data.points);
        c.numberBatches = uint64_t(data.batch);
        c.halfPrecision = 1;
        c.device = &m_device;
        c.stream = &m_stream;
        c.num_streams = 1;
        c.isInputFormatted = 1;
        c.inputBuffer = &m_in;
        c.inputBufferSize = &m_bytes;
        c.buffer = &m_out;
        c.bufferSize = &m_bytes;
        const auto r = initializeVkFFT(&m_app, c);
        if (VKFFT_SUCCESS != r) {
            HFFT_ERROR("initializeVkFFT failed: VkFFTResult " + std::to_string(int(r)));
        }
    }
    ~vkfft_plan_t() { deleteVkFFT(&m_app); }
    vkfft_plan_t(const vkfft_plan_t &) = delete;
    vkfft_plan_t &operator=(const vkfft_plan_t &) = delete;

    void forward()
    {
        VkFFTLaunchParams p = {};
        p.inputBuffer = &m_in;
        p.buffer = &m_out;
        const auto r = VkFFTAppend(&m_app, -1, &p);
        if (VKFFT_SUCCESS != r) {
            HFFT_ERROR("VkFFTAppend failed: VkFFTResult " + std::to_string(int(r)));
        }
    }

private:
    void *m_in = nullptr;
    void *m_out = nullptr;
    uint64_t m_bytes = 0;
    CUdevice m_device = 0;
    cudaStream_t m_stream = nullptr;
    VkFFTApplication m_app = {};
};
#endif

/**
 * VkFFT as a second baseline: fftCompare's protocol (cool-down, warm-up, 20 timed calls, the SM clock)
 * with cuFFT, VkFFT and ours alternating, ROUNDS rounds per size, the batches of fftCompare; then the
 * largest relative error of VkFFT on 16 signals against cuFFT Z2Z. Output: "vk,N,batch,round,impl,ms,
 * gbps,mhz_cool,mhz_hot" lines and one "vkerr,N,worst" line per size.
 */
void UnitTests::vkfftCompare()
{
#if !HFFT_VKFFT
    QSKIP("built without HFFT_VKFFT");
#else
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    constexpr auto ROUNDS = 5;
    constexpr auto COOL_MS = 3000;
    std::cerr << std::fixed << std::setprecision(4) << "vk,N,batch,round,impl,ms,gbps,mhz_cool,mhz_hot" << std::endl;
    const auto print = [](int n, int batch, int round, const char *impl, const HFFT::stat_t &t) {
        const auto bytes = 2.0 * batch * n * 4.0;
        std::cerr << "vk," << n << ',' << batch << ',' << round << ',' << impl << ',' << t.median << ','
                  << std::setprecision(1) << bytes / (t.median * 1e6) << ',' << t.mhz_cool << ',' << t.mhz_hot
                  << std::setprecision(4) << std::endl;
    };
    const auto compare = [&](int n, int batch, const std::function<void(const fft_signals_t &)> &ours) {
        {
            fft_signals_t data(batch, false, n);
            vkfft_plan_t vk(data);
            for (auto round = 0; round < ROUNDS; ++round) {
                print(n, batch, round, "cufft", cufft_c16f(data, COOL_MS));
                print(n, batch, round, "vkfft", HFFT::time_calls([&] { vk.forward(); }, nullptr, 3, 300, 20, COOL_MS));
                print(n, batch, round, "ours", HFFT::time_calls([&] { ours(data); }, nullptr, 3, 300, 20, COOL_MS));
            }
        }
        fft_signals_t small(16, false, n);
        vkfft_plan_t vk(small);
        vk.forward();
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto worst = worst_against_z2z(small); // prints one line per signal first
        std::cerr << "vkerr," << n << ',' << std::scientific << worst << std::fixed << std::endl;
    };
    compare(fft_t::N, 4096, [](const fft_signals_t &d) { fft_t::forward(d.in, d.out, d.batch, nullptr); });
    compare(fft32_t::N, 2048, [](const fft_signals_t &d) { fft32_t::forward(d.in, d.out, d.batch, nullptr); });
    const fft64_t plan(1024);
    compare(fft64_t::N, 1024, [&](const fft_signals_t &d) { plan.forward(d.in, d.out, d.batch, nullptr); });
#endif
}

/**
 * The accuracy of the paper: SIGNALS random signals per size (inputs uniform in [-1, 1), rounded to
 * half), each implementation's output against cuFFT Z2Z of the same inputs; the median and the
 * largest relative L2 error. Output: "acc,N,impl,signals,median,max" lines.
 */
void UnitTests::fftAccuracy()
{
    if (!m_gpu) {
        QSKIP(m_why.c_str());
    }
    constexpr auto SIGNALS = 256;
    std::cerr << "acc,N,impl,signals,median,max" << std::endl;
    const auto report = [](int n, const char *impl, std::vector<double> e) {
        std::sort(e.begin(), e.end());
        const auto median = 0.5 * (e[e.size() / 2 - 1] + e[e.size() / 2]);
        std::cerr << "acc," << n << ',' << impl << ',' << e.size() << ',' << std::scientific << std::setprecision(4)
                  << median << ',' << e.back() << std::fixed << std::endl;
    };
    const auto measure = [&](int n, const std::function<void(const fft_signals_t &)> &ours) {
        fft_signals_t data(SIGNALS, false, n);
        ours(data);
        CUDA_CHECK(cudaDeviceSynchronize());
        report(n, "ours", errors_against_z2z(data));
        cufft_c16f(data, 0); // leaves cuFFT's result in data.out
        report(n, "cufft", errors_against_z2z(data));
#if HFFT_VKFFT
        vkfft_plan_t vk(data);
        vk.forward();
        CUDA_CHECK(cudaDeviceSynchronize());
        report(n, "vkfft", errors_against_z2z(data));
#endif
    };
    measure(fft_t::N, [](const fft_signals_t &d) { fft_t::forward(d.in, d.out, d.batch, nullptr); });
    measure(fft32_t::N, [](const fft_signals_t &d) { fft32_t::forward(d.in, d.out, d.batch, nullptr); });
    const fft64_t plan(SIGNALS);
    measure(fft64_t::N, [&](const fft_signals_t &d) { plan.forward(d.in, d.out, d.batch, nullptr); });
}

QTEST_MAIN(UnitTests)
#include "unit_tests.moc"
