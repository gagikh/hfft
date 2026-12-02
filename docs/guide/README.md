# The implementation guide

`guide.tex` explains the code of the repository: the Hopper features it uses (for readers new to
them), the FFT decomposition, every file, the three kernels line by line, the Python models, the
tests and the measurement workflow, and the lessons learned. The paper (`../../paper`) explains the
algorithm and the results; this guide explains the code. It is a separate document: its figures
are copies in `figures/` (drawn by `paper/tools/make_figures.py`), and nothing here changes the paper.

```
cd docs/guide && latexmk && cp build/guide.pdf guide.pdf
```

Code excerpts are copied from the sources of the commit named on the title page; when the code
changes, update the excerpt next to the text that explains it.
