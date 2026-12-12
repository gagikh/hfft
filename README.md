# hfft: half-precision FFTs as tensor-core GEMMs on the H100

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24750455.svg)](https://doi.org/10.5281/zenodo.24750455)

Batched complex-to-complex FFTs in half precision (FP16 in and out, FP32 accumulation) for NVIDIA
Hopper (H100). Each radix-16 stage of the FFT is a small GEMM on the tensor cores (`wgmma`), data
moves with TMA and mbarriers, and the 32K transform splits each signal over a 2-block thread block
cluster that exchanges data through distributed shared memory. Sizes N = 16384, 32768 and 65536.

## Results (H100 SXM, forward transform)

Medians and ranges over 35 rounds in seven jobs on four nodes, cuFFT and hfft alternating with a
3 s cool-down before each series (`fftCompare`, `vkfftCompare`; logs in `data/h100/repro/`,
statistics by `paper/tools/repro_stats.py`):

| N | batch | hfft GB/s | cuFFT (half) GB/s | speedup | VkFFT GB/s | rel. L2 error: hfft / cuFFT / VkFFT |
|---|---|---|---|---|---|---|
| 16K | 4096 | 2637 (2609–2660) | 1373 | 1.92x | 1887 | 4.6e-4 / 1.7e-3 / 2.1e-4 |
| 32K | 2048 | 1740 (1681–1765) | 1222 | 1.42x | 941 | 4.6e-4 / 1.7e-3 / 3.0e-4 |
| 64K | 1024 | 1151 (1127–1161) | 992 | 1.16x | 938 | 5.1e-4 / 1.8e-3 / 3.0e-4 |

GB/s counts the bytes read and written once (batch x N x 4 B, twice). Errors: the largest relative
L2 error over 256 signals against cuFFT in double precision (Z2Z). VkFFT keeps its intermediates in
single precision, so it is more accurate and slower. With larger batches hfft reaches 2774 GB/s at
16K (93 % of a device-to-device copy); the paper's batch sweep shows the whole range. The GPU clock
is not locked on the test cluster; see the paper's methodology.

## Using it

```cpp
#include "fft16k.hpp"   // also fft32k.hpp, fft64k.hpp
std::string why;
if (!HFFT::fft16k_t::available(why)) { /* not an H100, or no sm_90a code: why says which */ }
// in, out: device pointers, batch x N half2 (re, im), signals back to back, 16 B aligned
HFFT::fft16k_t::forward(in, out, batch, stream);   // fft32k_t::forward the same

HFFT::fft64k_t fft64k;                             // 64K keeps a scratch buffer: 1024 signals x 256 KB
fft64k.forward(in, out, batch, stream);
```

Signals must be consecutive in memory (signal b starts at `in + b * N`), 16 B aligned, and `in` and
`out` must not overlap (out of place). Errors throw `HFFT::error_t` (a `std::runtime_error`). The
guide (`docs/guide`) explains the layout, its limits and how to add a stride. `examples/hfft_example.cpp`
is a complete program: it runs the three sizes, checks them against cuFFT and prints the throughput.

## Build

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=90a-real ..
make -j
```

The library needs only the CUDA runtime and CMake 3.17 or later; it is built and tested with CUDA 13.1
(older toolkits are untested); `CUDA_ARCH` must include `90a`
for the kernels (without it they compile to stubs and `available()` says so). The example needs
cuFFT (part of the toolkit). The tests need Qt 5 (Core, Test); turn them off with
`-DHFFT_BUILD_TESTS=OFF` to build only the library and `bin/hfft_example`. Other options:
`PRODUCTION_CODE`, `USE_NVTX`, `HFFT_SETMAXNREG`, `HFFT_VKFFT` (adds the VkFFT comparison to the
tests; see below), `HFFT_CUFFTDX` (adds the cuFFTDx comparison; see below). Each `tst/*.cpp`
builds one executable `bin/test_<name>`:

```bash
bin/test_unit_tests                  # all tests (probes, kernels against cuFFT Z2Z)
bin/test_unit_tests fft16kForward    # one test
bin/test_unit_tests fftCompare       # hfft vs cuFFT, alternating, with GPU cool-down
bin/test_unit_tests fftBatchSweep    # the same over batch sizes (2^22 .. 2^28 points per call)
bin/test_unit_tests vkfftCompare     # cuFFT, VkFFT and hfft alternating (HFFT_VKFFT builds)
bin/test_unit_tests cufftdxCompare   # cuFFT, cuFFTDx and hfft, 256 .. 32768 points (HFFT_CUFFTDX builds)
bin/test_unit_tests fftStructured    # errors on impulses, tones, chirps, ... against cuFFT Z2Z
bin/test_unit_tests fft32kTwoPass    # 32K in two passes (fft32k2_t) against the cluster kernel
bin/test_benchmark --results=DIR     # cuFFT baseline over sizes
bin/hfft_example                     # stand-alone check and throughput
```

`-DHFFT_VKFFT=ON` fetches VkFFT at a fixed commit (or uses `-DVKFFT_DIR=<checkout>`). VkFFT compiles
its kernels at run time with NVRTC and includes `<root>/include/cuda_fp16.h`; on a machine without
the CUDA toolkit, copy the toolkit's `include` folder there and set `-DVKFFT_CUDA_ROOT=<root>`.

`-DHFFT_CUFFTDX=ON -DMATHDX_INCLUDE=<dir>` builds cuFFTDx (header only) into the tests; `<dir>` holds
`cufftdx.hpp`, e.g. `pip install nvidia-mathdx` and `<site-packages>/nvidia/mathdx/include`.
`fftAblation` times the 16K kernel against cuFFT in builds with `-DCMAKE_CUDA_FLAGS=-DHFFT_ABLATION=v`
(v = 1 .. 5, see `src/fft16k_wgmma.cu`; for the measurement only).

`sh/remote_run.sh` builds on a build machine and submits to a Slurm cluster; set `BUILD_HOST` and
`CLUSTER` first (see `sh/cluster/README.md`).

## Repository

| Path | What |
|---|---|
| `examples/` | `hfft_example.cpp`: stand-alone use of the library |
| `include/`, `src/` | the kernels: `fft16k_wgmma.cu`, `fft32k_wgmma.cu`, `fft64k_wgmma.cu`, shared device code in `fft_common.cuh`; probes of wgmma, TMA and clusters |
| `tst/` | unit tests, the cuFFT comparison and the baseline benchmark |
| `py/` | numpy models of the arithmetic and data flow, written before each kernel (`*.json`: their outputs) |
| `viz/` | interactive page of the radix-16 data flow (`python viz/build.py`) |
| `data/` | the cuFFT baseline and the phase timings used by the paper's figures |
| `paper/` | the paper (LaTeX, `paper/main.pdf`) |
| `docs/guide/` | the implementation guide for developers, students and reviewers (`docs/guide/guide.pdf`) |
| `sh/` | build-and-submit scripts for a Slurm cluster |

## Documents

- `paper/main.pdf`: the algorithm, the kernels, the measurements and the designs that lost.
- `docs/guide/guide.pdf`: the H100 features used (with diagrams), every file, the kernels line by
  line, the models, the tests and the lessons.

## Licence and citation

MIT (`LICENSE`). To cite hfft, use `CITATION.cff` (GitHub shows it as "Cite this repository"); DOI [10.5281/zenodo.24750455](https://doi.org/10.5281/zenodo.24750455).
