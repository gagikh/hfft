# hfft: half-precision FFTs as tensor-core GEMMs on the H100

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24750456.svg)](https://doi.org/10.5281/zenodo.24750456)

Batched complex-to-complex FFTs in half precision (FP16 in and out, FP32 accumulation) for NVIDIA
Hopper (H100). Each radix-16 stage of the FFT is a small GEMM on the tensor cores (`wgmma`), data
moves with TMA and mbarriers, and the 32K transform splits each signal over a 2-block thread block
cluster that exchanges data through distributed shared memory. Sizes N = 16384, 32768 and 65536.

## Results (H100 SXM, forward transform, same job as the cuFFT runs)

| N | batch | hfft GB/s | cuFFT (half) GB/s | speedup | rel. L2 error, hfft | cuFFT |
|---|---|---|---|---|---|---|
| 16K | 4096 | 2580 | 1370 | 1.88x | 4.6e-4 | 1.65e-3 |
| 32K | 2048 | 1660 | 1220 | 1.36x | 4.6e-4 | 1.70e-3 |
| 64K | 1024 | 1150 | 993 | 1.16x | 5.0e-4 | 1.79e-3 |

GB/s counts the bytes read and written once (batch x N x 4 B, twice). Errors are against cuFFT in
double precision (Z2Z). The GPU clock is not locked on the test cluster; see the paper's methodology.

## Using it

```cpp
#include "fft16k.hpp"   // also fft32k.hpp, fft64k.hpp
std::string why;
if (!HFFT::fft16k_t::available(why)) { /* not an H100, or no sm_90a code: why says which */ }
// in, out: device pointers, batch x N half2 (re, im), signals back to back, 16 B aligned
HFFT::fft16k_t::forward(in, out, batch, stream);   // fft32k_t::forward the same

HFFT::fft64k_t fft64k(128);                        // 64K keeps a scratch buffer (group x 256 KB)
fft64k.forward(in, out, batch, stream);
```

Signals must be consecutive in memory (signal b starts at `in + b * N`). The guide
(`docs/guide`) explains the layout, its limits and how to add a stride.

## Build

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=90a-real ..
make -j
```

Needs CUDA 12.8 or later, CMake 3.17 or later, Qt 5 (Core, Test), OpenCV with CUDA (`core`) and
cuFFT. `CUDA_ARCH` must include `90a` for the kernels (without it they compile to stubs and
`available()` says so). Other options: `PRODUCTION_CODE`, `USE_NVTX`, `HFFT_SETMAXNREG`.
Each `tst/*.cpp` builds one executable `bin/test_<name>`:

```bash
bin/test_unit_tests                  # all tests (probes, kernels against cuFFT Z2Z)
bin/test_unit_tests fft16kForward    # one test
bin/test_unit_tests fftCompare       # hfft vs cuFFT, alternating, with GPU cool-down
bin/test_benchmark --results=DIR     # cuFFT baseline over sizes
```

`sh/remote_run.sh` builds on a build machine and submits to a Slurm cluster; set `BUILD_HOST` and
`CLUSTER` first (see `sh/cluster/README.md`).

## Repository

| Path | What |
|---|---|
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

MIT (`LICENSE`). To cite hfft, use `CITATION.cff` (GitHub shows it as "Cite this repository"); DOI [10.5281/zenodo.24750456](https://doi.org/10.5281/zenodo.24750456).
