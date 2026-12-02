/**
 * @file tensor_map.hpp
 * @brief TMA tensor maps (cuTensorMapEncodeTiled) without linking libcuda
 *
 * The driver function is looked up once through the runtime (cudaGetDriverEntryPoint). Header only:
 * the wgmma library (src/ *_wgmma.cu) and the hfft library both use it, and a static library may
 * not depend on the one that links it (hfft links hfft_wgmma).
 */

#pragma once

#include <common.hpp>

#include <cuda.h> // CUtensorMap and its enums (header only: the encoder comes from the driver entry point)
#include <cuda_runtime_api.h>

#include <cstdint>
#include <sstream>

namespace HFFT {

/// cuTensorMapEncodeTiled (driver API)
using encode_tiled_fn_t = CUresult (*)(CUtensorMap *,
                                       CUtensorMapDataType,
                                       cuuint32_t,
                                       void *,
                                       const cuuint64_t *,
                                       const cuuint64_t *,
                                       const cuuint32_t *,
                                       const cuuint32_t *,
                                       CUtensorMapInterleave,
                                       CUtensorMapSwizzle,
                                       CUtensorMapL2promotion,
                                       CUtensorMapFloatOOBfill);

/// The driver's cuTensorMapEncodeTiled, looked up through the runtime (throws if missing)
inline encode_tiled_fn_t encode_tiled()
{
    static const encode_tiled_fn_t fn = [] {
        void *p = nullptr;
        cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
        const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &status);
#else
        const auto err = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &status);
#endif
        if (cudaSuccess != err || cudaDriverEntryPointSuccess != status || nullptr == p) {
            CV_Error(cv::Error::GpuApiCallError, "cuTensorMapEncodeTiled not found in the driver");
        }
        return reinterpret_cast<encode_tiled_fn_t>(p);
    }();
    return fn;
}

/**
 * @brief Tiled tensor map, element strides 1, no OOB fill
 * @param type    element type (UINT32 for half2 / complex half)
 * @param rank    1..5
 * @param ptr     global base address (16 B aligned)
 * @param dims    elements per dimension, dims[0] innermost (contiguous)
 * @param strides bytes between consecutive indices of dimensions 1 .. rank-1 (rank-1 values,
 *                multiples of 16; any order, a dimension may be "inside" another)
 * @param box     box size per dimension (<= 256 each; box[0] * element bytes <= 128 for the swizzle)
 * @param swizzle the shared memory swizzle (default 128 B)
 * Throws cv::Exception with the CUresult and the arguments if the driver rejects the map.
 */
inline CUtensorMap make_tensor_map(CUtensorMapDataType type, int rank, const void *ptr, const uint64_t *dims,
                                   const uint64_t *strides, const uint32_t *box,
                                   CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B)
{
    CUtensorMap map{};
    cuuint64_t d[5];
    cuuint64_t s[4];
    cuuint32_t b[5];
    cuuint32_t e[5];
    for (auto i = 0; i < rank; ++i) {
        d[i] = dims[i];
        b[i] = box[i];
        e[i] = 1;
        if (rank > i + 1) {
            s[i] = strides[i];
        }
    }
    const auto result = encode_tiled()(&map, type, cuuint32_t(rank), const_cast<void *>(ptr), d, s, b, e,
                                       CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                       CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (CUDA_SUCCESS != result) {
        std::ostringstream os;
        os << "cuTensorMapEncodeTiled failed (" << int(result) << "), rank " << rank << ", swizzle " << int(swizzle)
           << ", dims";
        for (auto i = 0; i < rank; ++i) {
            os << " " << dims[i];
        }
        os << ", strides";
        for (auto i = 0; rank > i + 1; ++i) {
            os << " " << strides[i];
        }
        os << ", box";
        for (auto i = 0; i < rank; ++i) {
            os << " " << box[i];
        }
        CV_Error(cv::Error::GpuApiCallError, os.str());
    }
    return map;
}

} // namespace HFFT
