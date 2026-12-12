/**
 * @file probe_intake.hpp
 * @brief How fast an SM takes in data with the kernels' TMA load (src/probe_intake_wgmma.cu): the
 *        intake limit of the 65536-point pass 1 (paper, Section 7), measured instead of inferred
 *
 * One CTA per SM (ctas <= SMs), 128 threads, thread 0 the producer as in the kernels: the 16K load
 * box (64 KB, cp.async.bulk.tensor.3d, natural order) into a ring of `slots` 64 KB slots, the next
 * load issued as soon as its slot's load has completed (nothing reads the slots). Load w of CTA c
 * reads box (c + w ctas) mod (footprint / 64 KB) of a source of `footprint` bytes: a footprint below
 * the L2 size is read from L2 after the warm-up run, a large one from DRAM.
 */

#pragma once

#include <cstddef>
#include <string>

namespace HFFT {

struct probe_intake_t
{
    static constexpr int BOX_BYTES = 65536; ///< the 16K load box
    static constexpr int LOADS = 512;       ///< boxes per CTA in a run (32 MB)

    struct result_t
    {
        double bytes_per_clock = 0; ///< median over the CTAs: LOADS x BOX_BYTES / the CTA's SM clocks
        double gbps = 0;            ///< all CTAs together: bytes / kernel time (events)
    };

    /// sm_90a code in the build and a device of compute capability 9.0 (probe_tile_t::available())
    static bool available(std::string &why);

    /// One measurement (a warm-up run first). slots: 1 .. 3. Synchronous.
    static result_t measure(int ctas, size_t footprint_bytes, int slots);
};

} // namespace HFFT
