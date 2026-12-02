/**
 * @file common.cpp
 * @brief Host utilities of include/common.hpp: build configuration and device report
 */

#include <common.hpp>

#include <cuda_runtime.h>

#include <iomanip>
#include <iostream>

namespace HFFT {

void print_build_config(std::ostream &out)
{
#ifdef HFFT_BUILD_CONFIG
    const char *config = HFFT_STRINGIFY(HFFT_BUILD_CONFIG);
#else
    const char *config = "unknown";
#endif
#ifdef HFFT_CUDA_ARCH
    const char *cuda_arch = HFFT_STRINGIFY(HFFT_CUDA_ARCH);
#else
    const char *cuda_arch = "unknown";
#endif
#ifdef NDEBUG
    const char *asserts = "asserts off";
#else
    const char *asserts = "asserts on";
#endif
    const auto on = [](bool v) { return v ? "ON " : "OFF"; };
    out << "=== hfft build configuration (CMake options) ===\n"
        << "  build                         " << config << ", " << asserts << ", sm_" << cuda_arch
        << (PRODUCTION_CODE ? ", PRODUCTION_CODE (benchmark settings forced)" : "") << "\n"
        << "  USE_NVTX                      " << on(USE_NVTX)
        << (USE_NVTX ? "  NVTX ranges around the launches" : "") << "\n"
        << "================================================" << std::endl;
}

std::string report_device_capabilities()
{
    auto count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    // CUDA 13 removed clockRate and memoryClockRate from cudaDeviceProp; the device attributes give
    // the same values in CUDA 12 and 13
    const auto attribute = [](cudaDeviceAttr a) {
        auto value = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&value, a, 0));
        return value;
    };
    auto runtime = 0;
    auto driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    std::cerr << "Total CUDA devices: " << count << ", using device 0: " << prop.name << " (" << prop.major << "."
              << prop.minor << ")\n"
              << "SMs: " << prop.multiProcessorCount << ", L2: " << prop.l2CacheSize / (1024 * 1024) << " MB"
              << ", shared memory per SM: " << attribute(cudaDevAttrMaxSharedMemoryPerMultiprocessor) / 1024 << " KB"
              << ", per block (opt-in): " << prop.sharedMemPerBlockOptin / 1024 << " KB\n"
              << "Clock: " << attribute(cudaDevAttrClockRate) / 1000 << " MHz, memory clock: "
              << attribute(cudaDevAttrMemoryClockRate) / 1000 << " MHz, bus width: " << prop.memoryBusWidth
              << " bit, peak DRAM: " << std::fixed << std::setprecision(0) << peak_dram_gbps() << " GB/s\n"
              << std::defaultfloat << "CUDA runtime " << runtime << ", driver " << driver << std::endl;
    return prop.name;
}

double peak_dram_gbps()
{
    auto clock_khz = 0;
    auto bus_bits = 0;
    if (cudaSuccess != cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, 0)
        || cudaSuccess != cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0)) {
        cudaGetLastError();
        return 0.0;
    }
    return 2.0 * clock_khz * 1e3 * (bus_bits / 8) / 1e9;
}

} // namespace HFFT
