# Paper: half-precision FFTs as tensor-core GEMMs on Hopper

LaTeX source of the paper about the hfft kernels (N = 16384, 32768, 65536) on the H100,

```
cd paper && latexmk && cp build/main.pdf main.pdf   # build/ (latexmkrc); main.pdf: the built copy in the repo
```

- `main.tex`: article class, two columns (replace with the venue template).
- `sections/*.tex`: abstract, introduction, background, design (radix-16 stages as GEMMs, layouts,
  twiddles), kernels (16K, 32K, 64K), methodology, results, negative (the measured designs that
  lost, and the H100 probes), discussion, conclusion.
- `generated/*.tex`: table bodies, from `tools/make_tables.py` and the test logs (each file names the job).
- `figures/`: drawn by `tools/make_figures.py` (data: `data/h100/phases_407323.txt`).
- `references.bib`: only works whose data we are sure of; entries marked TODO need checking.

Open TODOs are marked `TODO(Gagik)` (authors, venue, system details, citations) and `TODO(data)`
(numbers still to be measured or regenerated).
