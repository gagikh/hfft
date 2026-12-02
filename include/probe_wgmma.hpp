/**
 * @file probe_wgmma.hpp
 * @brief Step 1 of the kernel plan: one wgmma tile with A read from shared memory in MN-major order
 *        (src/probe_wgmma.cu)
 *
 * D (64 x 32, f32) = A (64 x 32) . B (32 x 32), A and B rounded to half, two wgmma m64n32k16 (K = 16
 * each). B is stored K-major with the 128 B swizzle, the usual layout for a wgmma A operand
 * operand (LBO 16, SBO 1024, k step +32 B), so it is known to work. A is stored either
 *   - K-major in the same proven layout (a_major_t::k): the control, it checks the probe itself;
 *   - MN-major in the layout of the FFT plan (a_major_t::mn; py/dataflow_model.py, waddr()): per K
 *     step u (= plane) a region of 2 KB, two 1 KB swizzle atoms of 8 K rows x 64 M (128 B rows, M
 *     contiguous), the 16 B chunk index XORed with the K row: byte = u 2048 + (k / 8) 1024 +
 *     (k % 8) 128 + (((m / 8) ^ (k % 8)) 16) + (m % 8) 2, with k = K % 16.
 * For the MN-major case the descriptor's leading / stride byte offsets are parameters, so a test
 * can find the encoding the hardware expects (unit_tests.cpp, wgmmaTileMnMajor).
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

namespace HFFT {

struct probe_tile_t
{
    enum class a_major_t { k, mn };

    static constexpr int M = 64; ///< rows of A and D
    static constexpr int K = 32; ///< columns of A, rows of B
    static constexpr int N = 32; ///< columns of B and D

    /// True when the current device has compute capability 9.0 and the build has sm_90a code
    static bool available(std::string &why);

    /**
     * @brief D = A . B on the device (row-major float arrays: A M x K, B K x N, D M x N)
     * @param a_lbo, a_sbo descriptor byte offsets of A (used for a_major_t::mn; the K-major control
     *        uses 16 / 1024)
     * Synchronous (waits for the stream).
     */
    static void run(const float *A, const float *B, float *D, a_major_t a_major, uint32_t a_lbo, uint32_t a_sbo,
                    cudaStream_t stream);
};

} // namespace HFFT
