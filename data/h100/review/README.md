# Runs for the review (December 2026)

Logs of the cluster jobs behind the review additions of the paper (H100 80GB HBM3, CUDA 13.1).

| job | node | binary / build | tests | paper |
|---|---|---|---|---|
| 424919 | gpu06 | main | intakeProbe, fft16kPhases, fftStampCost, fftSmallBatch | Methodology (clock stamps), Results (small batches) |
| 424920 | gpu04 | `HFFT_FRONT_VARIANT=1` | fft16kPhases | superseded by 424934/424935 |
| 424921 | gpu04 | `HFFT_FRONT_VARIANT=2` | fft16kPhases | superseded by 424934/424935 |
| 424922 | gpu04 | `HFFT_SETMAXNREG=OFF`, then main | fftCompare (both on one node) | Results (register handover) |
| 424933 | gpu05 | main | intakeProbe (1 .. 132 SMs) | What did not work (probes, the 65536-point front) |
| 424934 | gpu03 | main, `HFFT_FRONT_VARIANT=1`, `=2` | fft16kPhases (all three on one node) | Table front16k |
| 424935 | gpu05 | main, `HFFT_FRONT_VARIANT=1`, `=2` | fft16kPhases (all three on one node) | Table front16k (check) |
| 443317 | gpu05 | main with `HFFT_CUFFTDX=ON` (MathDx 25.6.0, cuFFTDx 1.5.0) | fft32kTwoPass, cufftdxCompare, fftStructured | Kernels (two-pass 32768), Tables cufftdx, structured |
| 443318 | gpu05 | main, `HFFT_ABLATION=1` .. `5`, `HFFT_FRONT_VARIANT=1`, `=2`, `HFFT_SETMAXNREG=OFF` | fftAblation (all nine on one node; rows labelled with the binary) | Table ablation, the front's GB/s |

Builds: Release, `CUDA_ARCH=90a-real`; the variants differ from the main build only in the option named.

Second round (443317, 443318): the variant builds differ from the main build only in
`-DCMAKE_CUDA_FLAGS=-D<macro>=<v>` (or the option named); `paper/tools/review_tables.py` writes the
tables from these two logs. The front variants and nothing else give wrong results by design.
