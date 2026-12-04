#!/usr/bin/env python3
"""Figures of the paper: the radix-16 stage as a GEMM, shared memory and barriers of the 16K kernel,
measured timelines, the 32K cluster, the 64K passes, and the throughput against cuFFT.

    python3 paper/tools/make_figures.py   ->  paper/figures/*.pdf

(a) stage_gemm.pdf      a radix-16 stage: 1024 rows x 16, 16 tiles of 64 rows, two warpgroups; one tile
                        as wgmma (A from shared memory x G^ = D in f32 registers); a thread's fragment
                        and its twiddles (the layout of src/fft_common.cuh)
(b) smem16k.pdf         shared memory of a 16K thread block to scale, and the path of a signal
(c) barriers16k.pdf     the mbarrier protocol of the 16K kernel (producer, TMA, consumers)
(d) timeline16k.pdf     two signals of the 16K kernel, measured phase medians (data/h100/phases_*.txt)
(e) cluster32k.pdf      the 32K cluster: who computes what, the exchanges, barriers A and B, and the
                        measured phases of both thread blocks
(f) pass64k.pdf         the 64K passes: the strided front of pass 1 and the combine of pass 2
(g) throughput.pdf      GB/s against N: cuFFT c16f and c32f (data/cufft_baseline_h100.csv), ours at the
                        same batches of 2^27 points (fftBatchSweep, data/h100/repro/summary.csv)
(h) sweep.pdf           GB/s against the batch for each N: ours and cuFFT, median and range over rounds
Reads only: the phase log, the cuFFT CSV and data/h100/repro/summary.csv (paper/tools/repro_stats.py
writes it); the layouts follow the comments of the kernels.
"""
from __future__ import annotations

import csv
import glob
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
OUT = os.path.join(PAPER, "figures")

C_IN, C_WORK, C_B, C_BAR = "#4e79a7", "#f28e2b", "#59a14f", "#b07aa1"
C_MMA, C_WRITE, C_SYNC, C_WAIT, C_REMOTE = "#4e79a7", "#f28e2b", "#bab0ac", "#e15759", "#9467bd"
C_FRONT = "#59a14f"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5, "mathtext.fontset": "cm",
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

DRAM_PEAK = 3352.0
COPY_GBPS = 2983.0  # device-to-device copy of 2^27 points (data/cufft_baseline_h100.csv, copy_gbps)
REPRO = os.path.join(ROOT, "data", "h100", "repro", "summary.csv")


def read_sweep():
    """{(N, impl): {batch: [GB/s of each round]}} from the fftBatchSweep series"""
    out = {}
    with open(REPRO) as f:
        for r in csv.DictReader(f):
            if "sweep" == r["kind"]:
                out.setdefault((int(r["N"]), r["impl"]), {}).setdefault(int(r["batch"]), []).append(float(r["gbps"]))
    return out


def median(xs):
    xs = sorted(xs)
    return 0.5 * (xs[(len(xs) - 1) // 2] + xs[len(xs) // 2])


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def box(ax, x, y, w, h, text="", color="#ffffff", alpha=1.0, fs=6.5, tc="black", lw=0.5, ec="black", **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=ec, linewidth=lw, alpha=alpha))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, **kw)


def arrow(ax, p0, p1, text="", color="black", fs=6, rad=0.0, lw=0.7, style="-|>", off=(0, 0), ha="center",
          ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=6, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, fontsize=fs, ha=ha,
                va="center", color=color)


def blank(ax, x0, x1, y0, y1):
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("auto")
    ax.axis("off")


# ---------------------------------------------------------------------------------------------
def read_phases():
    """{test: [(name, median cycles)]} from the newest data/h100/phases_*.txt (32K: test 'fft32k cta d')"""
    files = sorted(glob.glob(os.path.join(ROOT, "data", "h100", "phases_*.txt")))
    if not files:
        raise SystemExit("no data/h100/phases_*.txt")
    tables = {}
    test = None
    for line in open(files[-1]):
        m = re.search(r"UnitTests::(\w+)\(\) entering", line)
        if m:
            test = m.group(1)
            continue
        m = re.match(r"CTA (\d) of the clusters", line)
        if m:
            test = f"fft32kPhases cta {m.group(1)}"
            continue
        m = re.match(r"  (.+?)\s{2,}(\d[\d.e+]*)\s+([\d.e+]+)\s+([\d.]+) %", line)
        if m and test:
            tables.setdefault(test, []).append((m.group(1).strip(), float(m.group(2))))
    return tables, os.path.basename(files[-1])


# ---------------------------------------------------------------------------------------------
def fig_stage_gemm():
    """to scale, in matrix elements: one tile = two wgmma.m64n32k16 (M = 64, N = 32, K = 16)"""
    fig = plt.figure(figsize=(7.0, 2.9))
    # (a) the stage and its tiles
    ax = fig.add_axes([0.0, 0.0, 0.19, 1.0])
    blank(ax, -14, 40, -14, 150)
    ax.text(13, 145, "(a) one stage", ha="center", fontsize=8)
    for t in range(16):
        y = 128 - (t + 1) * 8
        box(ax, 0, y, 32, 8, f"tile {t}" if t in (0, 1, 7, 8, 15) else "", color=C_IN if t < 8 else C_WORK,
            alpha=0.45, fs=6)
    ax.text(16, 128 - 8 * 4 - 3, "...", ha="center", va="center", fontsize=8)
    ax.text(16, 128 - 8 * 12 - 3, "...", ha="center", va="center", fontsize=8)
    ax.text(-2, 96, "warp-\ngroup 0", ha="right", va="center", fontsize=6.5, color=C_IN)
    ax.text(-2, 32, "warp-\ngroup 1", ha="right", va="center", fontsize=6.5, color=C_WORK)
    ax.text(16, 132, "32 real (16 complex)", ha="center", fontsize=6.5)
    ax.text(16, -6, "1024 rows = 16 tiles\nof 64 rows", ha="center", va="top", fontsize=6.5)

    # (b) one tile: two wgmma instructions, to scale
    ax = fig.add_axes([0.21, 0.0, 0.79, 1.0])
    blank(ax, -4, 222, -22, 92)
    ax.set_aspect("equal")
    ax.text(109, 86, "(b) one tile = two wgmma.m64n32k16 (M = 64, N = 32, K = 16): "
            "$D \\leftarrow D + A\\,B$; A, B half, D f32", ha="center", fontsize=8)

    def mat(x, y, w, h, text, col, a, dims, fs=7):
        box(ax, x, y, w, h, text, color=col, alpha=a, fs=fs)
        ax.text(x + w / 2, y - 2.5, dims, ha="center", va="top", fontsize=6.5)

    # instruction 1: Re z x [Re G | Im G]
    mat(0, 0, 16, 64, "Re $z$", C_IN, 0.45, "64 $\\times$ 16")
    ax.text(21, 32, "$\\times$", ha="center", va="center", fontsize=10)
    box(ax, 26, 24, 16, 16, "Re $G$", color=C_B, alpha=0.45, fs=6.5)
    box(ax, 42, 24, 16, 16, "Im $G$", color=C_B, alpha=0.3, fs=6.5)
    ax.text(42, 21.5, "16 $\\times$ 32", ha="center", va="top", fontsize=6.5)
    ax.text(29, 72, "instruction 1 ($k$ = 0..15)", ha="center", fontsize=7)
    ax.text(66, 32, "$+$", ha="center", va="center", fontsize=10)
    # instruction 2: Im z x [-Im G | Re G]
    mat(74, 0, 16, 64, "Im $z$", C_IN, 0.25, "64 $\\times$ 16")
    ax.text(95, 32, "$\\times$", ha="center", va="center", fontsize=10)
    box(ax, 100, 24, 16, 16, "$-$Im $G$", color=C_B, alpha=0.3, fs=6.5)
    box(ax, 116, 24, 16, 16, "Re $G$", color=C_B, alpha=0.45, fs=6.5)
    ax.text(116, 21.5, "16 $\\times$ 32", ha="center", va="top", fontsize=6.5)
    ax.text(103, 72, "instruction 2 ($k$ = 16..31)", ha="center", fontsize=7)
    ax.text(140, 32, "$=$", ha="center", va="center", fontsize=10)
    # D
    box(ax, 148, 0, 16, 64, "Re $X$", color=C_MMA, alpha=0.6, fs=7)
    box(ax, 164, 0, 16, 64, "Im $X$", color=C_MMA, alpha=0.35, fs=7)
    ax.text(164, -2.5, "64 $\\times$ 32, f32", ha="center", va="top", fontsize=6.5)
    ax.text(164, 72, "accumulators", ha="center", fontsize=7)
    # sources
    ax.text(45, -11, "A: from the work buffer in shared memory (MN-major)", ha="center", va="top", fontsize=6.3,
            color="#444444")
    ax.text(100, -17, "B = $\\hat G$, the 32 $\\times$ 32 real form of the 16-point DFT matrix $G_{ck} = W_{16}^{ck}$: "
            "a constant (2 KB) in shared memory", ha="center", va="top", fontsize=6.3, color="#444444")
    ax.text(164, -11, "D: registers, 16 per thread", ha="center", va="top", fontsize=6.3, color="#444444")
    # right: what follows
    ax.text(198, 58, "then, per thread\nin f32 registers:", ha="center", va="center", fontsize=6.5)
    for i, t in enumerate(("$\\times$ twiddle $W_N^{jc}$", "round to half", "store: next\nstage's layout")):
        box(ax, 184, 40 - i * 16, 28, 12, t, color=(C_WAIT, C_SYNC, C_WRITE)[i], alpha=0.25, fs=6.3)
    arrow(ax, (181, 32), (184, 32))
    save(fig, "stage_gemm.pdf")


# ---------------------------------------------------------------------------------------------
def fig_smem16k():
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    blank(ax, -0.3, 10.3, -0.2, 9.2)
    # memory map to scale: 196 KB over a width of 10
    kb = 10.0 / 196.0
    regions = [(0, 64, "slot 0", C_IN, 0.45), (64, 64, "slot 1", C_IN, 0.3),
               (128, 32, "work Re", C_WORK, 0.45), (160, 32, "work Im", C_WORK, 0.3), (192, 4, "", C_B, 0.8)]
    y0 = 6.6
    for start, size, text, col, a in regions:
        box(ax, start * kb, y0, size * kb, 1.0, text, color=col, alpha=a, fs=6)
    ax.text(3.27, y0 + 1.25, "ring: TMA in, TMA out", ha="center", fontsize=5.5)
    ax.text(8.16, y0 + 1.25, "work buffer (planar)", ha="center", fontsize=5.5)
    arrow(ax, (10.0, y0 + 1.95), (9.95, y0 + 1.0), "", lw=0.5)
    ax.text(10.3, y0 + 2.1, "$\\hat G$ (4 KB), mbarriers", ha="right", fontsize=5.5)
    for k in (0, 64, 128, 192):
        ax.text(k * kb, y0 - 0.15, f"{k} KB", ha="center", va="top", fontsize=5.5)
    # the path of signal i, slot s
    steps = [("global", "#eeeeee"), ("slot $s$", C_IN), ("work", C_WORK), ("work", C_WORK), ("slot $s$", C_IN),
             ("global", "#eeeeee")]
    labels = ["TMA load\n(3-d box)", "radix 4,\ntwiddles", "stages 0, 1\n(in place)", "stage 2\n(store order)",
              "TMA store\n(5-d box)"]
    w, gap, y = 1.15, 0.62, 3.0
    for i, (t, col) in enumerate(steps):
        x = i * (w + gap)
        box(ax, x, y, w, 0.9, t, color=col, alpha=0.45 if col != "#eeeeee" else 1.0, fs=5.8)
        if i < len(labels):
            arrow(ax, (x + w, y + 0.45), (x + w + gap, y + 0.45))
            ax.text(x + w + gap / 2, y - 0.25, labels[i], ha="center", va="top", fontsize=5.0)
    ax.text(5.0, 4.6, "signal $i$ in slot $s$:", ha="center", fontsize=6.3)
    ax.text(5.0, 0.3, "meanwhile the producer loads signal $i{+}1$ into slot $s \\oplus 1$,\n"
            "as soon as the TMA store of signal $i{-}1$ has read it", ha="center", fontsize=5.5, style="italic")
    save(fig, "smem16k.pdf")


# ---------------------------------------------------------------------------------------------
def fig_barriers16k():
    fig, ax = plt.subplots(figsize=(7.0, 2.75))
    blank(ax, 0, 20, 0, 13.4)
    P, T, M, C = 1.2, 4.0, 6.8, 9.6
    for name, x in (("producer\n(1 thread)", P), ("TMA", T), ("mbarriers\nfull[$s$], empty[$s$]", M),
                    ("consumers\n(256 threads)", C)):
        ax.text(x, 12.7, name, ha="center", va="center", fontsize=6.5, weight="bold")
        ax.plot([x, x], [0.2, 11.9], color="#999999", lw=0.5, ls=":")

    def msg(y, x0, x1, text, col, below=False):
        arrow(ax, (x0, y), (x1, y), color=col, lw=0.8)
        ax.text((x0 + x1) / 2, y - 0.2 if below else y + 0.22, text, ha="center", va="top" if below else "bottom",
                fontsize=5.6)

    def act(y, text, col, h=0.75):
        box(ax, C + 0.3, y - h / 2, 10.0, h, text, color=col, alpha=0.25, fs=5.6)

    msg(11.0, P, M, "wait empty[$s$]; arrive.expect_tx full[$s$] (64 KB)", C_BAR)
    msg(10.1, P, T, "load signal $i$ $\\to$ slot $s$", C_IN)
    msg(9.2, T, M, "complete_tx on full[$s$]", C_IN)
    msg(8.3, C, M, "wait full[$s$]", C_WAIT)
    act(8.3, "radix 4: slot $s$ $\\to$ work buffer (layout 0)", C_FRONT)
    msg(7.2, C, T, "consumer 0: bulk wait_group.read (store of $i{-}1$ has read $s'$)", C_WAIT)
    msg(5.7, C, M, "consumer 0: arrive empty[$s'$]", C_BAR)
    act(5.7, "bar.sync 1, 256 (named barrier of the 2 consumer warpgroups)", C_SYNC)
    msg(4.85, M, P, "the producer may load signal $i{+}1$ into slot $s'$", C_BAR)
    act(3.75, "3 stages, each: wgmma (async proxy reads work) | wait | bar.sync |\n"
        "twiddles + writes of the next layout | fence.proxy.async | bar.sync", C_MMA, h=1.1)
    act(2.5, "stage 2: $X$ into slot $s$ (store order) | fence.proxy.async | bar.sync", C_WRITE)
    msg(1.6, C, T, "consumer 0: TMA store slot $s$ $\\to$ global", C_IN)
    act(0.7, "next signal: $s \\leftarrow s \\oplus 1$, $s' \\leftarrow s$", C_SYNC)
    save(fig, "barriers16k.pdf")


# ---------------------------------------------------------------------------------------------
def kind_of(name):
    n = name.lower()
    if "wgmma" in n:
        return C_MMA
    if "remote" in n:
        return C_REMOTE
    if "sync" in n:
        return C_SYNC
    if "write" in n:
        return C_WRITE
    if "wait" in n:
        return C_WAIT
    if "remote" in n:
        return C_REMOTE
    if "radix" in n or "front" in n:
        return C_FRONT
    return "#dddddd"


def short(name):
    return (name.replace("stage ", "s").replace(": wgmma", " mma").replace(": write", " wr")
            .replace(": sync", "").replace("radix 4", "radix 4").replace("front: ", ""))


def timeline_row(ax, phases, y, h, x0=0.0, label=True, min_label=600):
    x = x0
    for name, cyc in phases:
        col = kind_of(name)
        ax.add_patch(Rectangle((x, y), cyc, h, facecolor=col, edgecolor="white", linewidth=0.3,
                               alpha=0.85 if col != C_SYNC else 0.6))
        if label and cyc >= min_label:
            ax.text(x + cyc / 2, y + h / 2, short(name), ha="center", va="center", fontsize=5.2,
                    color="white" if col in (C_MMA, C_WAIT, C_REMOTE) else "black")
        x += cyc
    return x


def stage_brackets(ax, phases, x0, y, names=("stage 0", "stage 1", "stage 2")):
    """a bracket over each stage's phases (wgmma .. write .. sync) of one unit"""
    x = x0
    spans = {}
    for name, cyc in phases:
        for st in names:
            if name.startswith(st):
                lo, hi = spans.get(st, (x, x))
                spans[st] = (min(lo, x), x + cyc)
        x += cyc
    for st, (lo, hi) in spans.items():
        ax.plot([lo + 30, lo + 30, hi - 30, hi - 30], [y - 0.08, y, y, y - 0.08], color="black", lw=0.5)
        ax.text((lo + hi) / 2, y + 0.06, st, ha="center", va="bottom", fontsize=5.5)


def fig_timeline16k(tables, src):
    ph = tables["fft16kPhases"]
    total = sum(c for _, c in ph)
    fig, ax = plt.subplots(figsize=(7.0, 1.55))
    t = 0.0
    starts = []
    for k in range(2):
        starts.append(t)
        timeline_row(ax, ph, 2.0, 0.7, x0=t, label=False)
        acc = t
        for name, cyc in ph:
            if "radix 4" == name:
                ax.text(acc + cyc / 2, 2.35, "radix 4", ha="center", va="center", fontsize=5.5)
            acc += cyc
        stage_brackets(ax, ph, t, 2.85)
        t += total
    ax.text(-150, 2.35, "consumers", ha="right", va="center", fontsize=6.3)
    ax.text(-150, 1.25, "TMA", ha="right", va="center", fontsize=6.3)
    acc = 0.0
    release = None
    for name, cyc in ph:
        acc += cyc
        if "radix 4: sync" == name:
            release = acc
    store_issue = total - ph[-1][1]
    for k in range(2):
        s0 = starts[k]
        ax.add_patch(Rectangle((s0 + release, 0.9), total - release, 0.32, facecolor=C_IN, alpha=0.35,
                               edgecolor="none"))
        ax.text(s0 + release + 100, 1.06, f"load of signal {'$i{+}1$' if 0 == k else '$i{+}2$'} into the free slot",
                ha="left", va="center", fontsize=5.3)
        ax.add_patch(Rectangle((s0 + store_issue, 1.3), 1300, 0.32, facecolor=C_WRITE, alpha=0.35,
                               edgecolor="none"))
        ax.text(s0 + store_issue + 60, 1.46, f"store {'$i$' if 0 == k else '$i{+}1$'}", ha="left", va="center",
                fontsize=5.3)
    for k, s0 in enumerate(starts):
        ax.text(s0 + total / 2, 3.25, f"signal {'$i$' if 0 == k else '$i{+}1$'}: {total:,.0f} cycles",
                ha="center", fontsize=6.3)
    ax.set_xlim(-1900, 2 * total + 1500)
    ax.set_ylim(0.8, 3.5)
    ax.set_yticks([])
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("SM clock cycles (medians of the measured phases, " + src + ")", fontsize=6.3)
    ax.tick_params(labelsize=6)
    handles = [Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in (C_FRONT, C_MMA, C_WRITE, C_SYNC, C_WAIT)]
    ax.legend(handles, ["radix 4 (front)", "wgmma", "write next layout", "barrier", "wait"], ncol=5,
              fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), frameon=False)
    save(fig, "timeline16k.pdf")


# ---------------------------------------------------------------------------------------------
def fig_cluster32k(tables, src):
    fig = plt.figure(figsize=(7.0, 2.55))
    # (a) who computes what: two columns, exchanges as crossing arrows
    ax = fig.add_axes([0.0, 0.0, 0.34, 1.0])
    blank(ax, 0, 12, 0, 12.4)
    ax.text(6, 12.0, "(a) one signal, a cluster of two thread blocks", ha="center", fontsize=7)
    xs = {0: 0.1, 1: 8.3}
    rows = [(10.0, "load half $d$ (64 KB):\n$n'$ with bit 7 $= d$", C_IN), (7.4, "radix 8 over $n_3$,\n$r = 0..7$", C_FRONT),
            (4.8, "4 FFTs of 4096:\n$r = 4d..4d{+}3$", C_MMA), (2.2, "$X_k$, $k \\gg 14 = d$\n$\\to$ TMA store", C_WRITE)]
    for d, x in xs.items():
        ax.text(x + 1.8, 11.35, f"block $d={d}$", ha="center", fontsize=6.3, weight="bold")
        for y, text, col in rows:
            box(ax, x, y - 0.75, 3.6, 1.5, text, color=col, alpha=0.3, fs=5.4)
        for (y0, _, _), (y1, _, _) in zip(rows, rows[1:]):
            arrow(ax, (x + 1.8, y0 - 0.75), (x + 1.8, y1 + 0.75))
    for ya, yb, label in ((6.65, 5.55, "front: the peer's $r$\n(32 KB)"), (4.05, 2.95, "stage 2: the\npeer's $X$ (32 KB)")):
        arrow(ax, (3.7, ya), (8.2, yb), color=C_REMOTE, lw=1.0)
        arrow(ax, (8.2, ya), (3.7, yb), color=C_REMOTE, lw=1.0)
        ax.text(6.0, (ya + yb) / 2 - 0.95, label, ha="center", va="center", fontsize=5.2, color=C_REMOTE,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.text(6.0, 0.4, "remote writes: st.shared::cluster into the peer's shared memory", ha="center", fontsize=5.3,
            color=C_REMOTE)

    # (b) measured phases of both thread blocks
    ax = fig.add_axes([0.39, 0.16, 0.61, 0.72])
    labels = {"front: local": "radix 8", "wait A (CTA 1)": "wait for A", "stage 2: write": "stage 2 write\n(local + remote)",
              "front: remote, sync": ""}
    for d, y in ((0, 1.4), (1, 0.2)):
        ph = tables[f"fft32kPhases cta {d}"]
        timeline_row(ax, ph, y, 0.8, label=False)
        acc = 0.0
        for name, cyc in ph:
            if labels.get(name):
                ax.text(acc + cyc / 2, y + 0.4, labels[name], ha="center", va="center", fontsize=5.3,
                        color="white" if "wait" in name else "black")
            acc += cyc
        ax.text(-120, y + 0.4, f"block {d}", ha="right", va="center", fontsize=6.3)
        if 0 == d:
            stage_brackets(ax, ph, 0.0, 2.35)
    total = max(sum(c for _, c in tables[f"fft32kPhases cta {d}"]) for d in (0, 1))
    ax.set_xlim(-1500, total + 200)
    ax.set_ylim(0.0, 2.75)
    ax.set_yticks([])
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6)
    ax.set_xlabel(f"(b) one signal, SM clock cycles (measured phase medians, {src})", fontsize=6.3)
    handles = [Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in (C_FRONT, C_REMOTE, C_MMA, C_WRITE, C_WAIT,
                                                                      C_SYNC)]
    ax.legend(handles, ["radix 8 (local)", "remote writes", "wgmma", "write", "wait (A, B, load)", "barrier"],
              ncol=6, fontsize=5.3, loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False)
    save(fig, "cluster32k.pdf")


# ---------------------------------------------------------------------------------------------
def fig_pass64k():
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    blank(ax, 0, 31, 0, 12.4)
    ax.text(10.5, 12.0, "pass 1: $F_r = $ FFT$_{16384}(x_{4m+r})$, item $(s, r)$ on its own SM", ha="center",
            fontsize=7)
    ax.text(26.2, 12.0, "pass 2: radix-4 combine", ha="center", fontsize=7)
    cols = [C_IN, C_WORK, C_B, C_BAR]
    # the signal: 4 quarters, and the 16 B zoom
    ax.text(2.6, 10.9, "signal $x$ (256 KB)", ha="center", fontsize=6)
    for q in range(4):
        box(ax, 0.3, 9.4 - q * 1.35, 4.6, 1.15, f"quarter $n_3{{=}}{q}$", color="#dddddd", fs=5.6)
    for w in range(4):
        box(ax, 0.3 + w * 1.15, 2.6, 1.15, 0.9, f"$r{{=}}{w}$", color=cols[w], alpha=0.45, fs=5.6)
    ax.text(2.6, 2.1, "16 B = one word for each $r$", ha="center", fontsize=5.5)
    ax.plot([0.3, 0.3], [5.35, 3.5], color="#777777", lw=0.4)
    ax.plot([1.0, 4.9], [5.35, 3.5], color="#777777", lw=0.4)
    # the four SMs
    for r in range(4):
        y = 9.4 - r * 2.25
        box(ax, 5.7, y - 0.55, 10.5, 1.6, f"SM $r{{=}}{r}$: 4 quarters from L2, word {r} of each 16 B;\n"
            "radix 4 over $n_3$, then the 3 stages of 16K", color=cols[r], alpha=0.22, fs=5.3)
        arrow(ax, (4.9, 7.0), (5.7, y + 0.25), color="#999999", lw=0.5)
        arrow(ax, (16.2, y + 0.25), (17.0, y + 0.25))
        box(ax, 17.0, y - 0.2, 2.6, 0.9, f"$F_{r}$ (64 KB)", color=C_WRITE, alpha=0.35, fs=5.6)
    ax.text(18.3, 1.6, "scratch\n(global)", ha="center", fontsize=5.5)
    ax.text(11.4, 0.6, "each SM takes in 256 KB per item to use 64 KB of it", ha="center", fontsize=5.5,
            style="italic")
    # pass 2
    box(ax, 20.6, 2.4, 5.0, 8.0, "", color="#f7f7f7", lw=0.4)
    ax.text(23.1, 9.9, "thread: $k' .. k'{+}3$", ha="center", fontsize=6, weight="bold")
    for r in range(4):
        y = 9.4 - r * 2.25
        arrow(ax, (19.6, y + 0.25), (20.9, 8.8 - r * 0.95), color="#999999", lw=0.5)
        box(ax, 20.9, 8.45 - r * 0.95, 1.7, 0.75, f"$F_{r}$: 16 B", color=C_WRITE, alpha=0.3, fs=5.2)
    box(ax, 22.9, 3.0, 2.4, 6.2, "$\\times W_{65536}^{rk'}$\n(sincos,\nrecurrence)\n\nDFT 4\nover $r$",
        color=C_MMA, alpha=0.25, fs=5.0)
    for b in range(4):
        box(ax, 26.6, 8.6 - b * 1.6, 4.2, 1.0, f"$X[k' + 16384 \\cdot {b}]$", color=C_IN, alpha=0.2 + 0.1 * b,
            fs=5.6)
        arrow(ax, (25.3, 6.1), (26.6, 9.1 - b * 1.6), color="#999999", lw=0.5)
    ax.text(28.7, 1.8, "4 runs of 16 B per thread,\ncoalesced over the warp", ha="center", fontsize=5.5)
    save(fig, "pass64k.pdf")


# ---------------------------------------------------------------------------------------------
def fig_throughput():
    rows = []
    with open(os.path.join(ROOT, "data", "cufft_baseline_h100.csv")) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    fig, ax = plt.subplots(figsize=(3.35, 2.1))
    for kind, col, label in (("c16f", "#7f7f7f", "cuFFT, half (\\texttt{CUDA\\_C\\_16F})"),
                             ("c32f", "#bbbbbb", "cuFFT, single")):
        pts = sorted((int(r["N"]), float(r["gbps"])) for r in rows if kind == r["type"])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=2.5, lw=0.9, color=col,
                label=label.replace("\\texttt{", "").replace("}", "").replace("\\_", "_"))
    sweep = read_sweep()
    ours = {n: median(sweep[(n, "ours")][(1 << 27) // n]) for n in (16384, 32768, 65536)}
    ax.plot(list(ours), list(ours.values()), marker="s", ms=4, lw=1.2, color=C_WAIT, label="ours, half")
    for n, g in ours.items():
        ax.annotate(f"{g:.0f}", (n, g), textcoords="offset points", xytext=(4, 4), fontsize=5.5, color=C_WAIT)
    ax.axhline(DRAM_PEAK, color="black", lw=0.5, ls="--")
    ax.text(300, DRAM_PEAK + 40, "DRAM peak 3352 GB/s", fontsize=5.5)
    ax.axhline(COPY_GBPS, color="black", lw=0.5, ls=":")
    ax.text(2 ** 16, COPY_GBPS + 50, "device copy 2983 GB/s", fontsize=5.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2 ** k for k in range(8, 21, 2)])
    ax.set_xticklabels([f"{2 ** k}" if k < 14 else f"{2 ** (k - 10)}K" for k in range(8, 21, 2)])
    ax.set_xlabel("$N$ (points per signal)")
    ax.set_ylabel("GB/s (in + out)")
    ax.set_ylim(0, 3600)
    ax.legend(fontsize=5.5, frameon=False, loc="lower left")
    ax.tick_params(labelsize=6)
    ax.grid(lw=0.3, alpha=0.5)
    save(fig, "throughput.pdf")


def fig_sweep():
    """GB/s against the batch (points per call) for each N: ours and cuFFT, median and range over rounds"""
    sweep = read_sweep()
    sizes = (16384, 32768, 65536)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
    for ax, n in zip(axes, sizes):
        for impl, col, label in (("ours", C_WAIT, "ours"), ("cufft", "#7f7f7f", "cuFFT, half")):
            pts = sorted(sweep[(n, impl)].items())
            x = [b * n for b, _ in pts]
            m = [median(v) for _, v in pts]
            lo = [m_ - min(v) for m_, (_, v) in zip(m, pts)]
            hi = [max(v) - m_ for m_, (_, v) in zip(m, pts)]
            ax.errorbar(x, m, yerr=[lo, hi], marker="s" if "ours" == impl else "o", ms=3, lw=1.0, capsize=1.5,
                        elinewidth=0.6, color=col, label=label)
        ax.axhline(COPY_GBPS, color="black", lw=0.5, ls=":")
        ax.set_xscale("log", base=2)
        ticks = [1 << k for k in range(22, 29, 2)]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t >> 20}M" for t in ticks])
        ax.set_title(f"$N = {n // 1024}$K", fontsize=7, loc="left")
        ax.set_xlabel("points per call", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(lw=0.3, alpha=0.5)
        ax.margins(x=0.06)
    axes[0].set_ylabel("GB/s (in + out)", fontsize=7)
    axes[0].set_ylim(0, 3200)
    axes[0].text(1 << 22, COPY_GBPS + 40, "device copy", fontsize=7)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.subplots_adjust(wspace=0.08)
    save(fig, "sweep.pdf")


def fig_stages():
    """the stages of each size: radix fronts on CUDA cores, radix-16 stages on tensor cores"""
    fig, ax = plt.subplots(figsize=(7.0, 1.55))
    blank(ax, -26, 152, -3, 33)
    rows = [("$N$ = 16384", [("radix 4", C_FRONT, "CUDA cores"), ("radix 16", C_MMA, "stage 0"),
                             ("radix 16", C_MMA, "stage 1"), ("radix 16", C_MMA, "stage 2")], "$4 \\cdot 16^3$"),
            ("$N$ = 32768", [("radix 8", C_FRONT, "CUDA cores, 2 SMs"), ("radix 16", C_MMA, "stage 0"),
                             ("radix 16", C_MMA, "stage 1"), ("radix 16", C_MMA, "stage 2")], "$8 \\cdot 16^3$"),
            ("$N$ = 65536", [("radix 4", C_FRONT, "pass 1"), ("radix 16", C_MMA, "pass 1"),
                             ("radix 16", C_MMA, "pass 1"), ("radix 16", C_MMA, "pass 1"),
                             ("radix 4", C_FRONT, "pass 2, combine")], "$4 \\cdot 16^3 \\cdot 4$")]
    for i, (name, stages, prod) in enumerate(rows):
        y = 24 - i * 11
        ax.text(-3, y + 3, name, ha="right", va="center", fontsize=7)
        for k, (t, col, sub) in enumerate(stages):
            x = k * 22
            box(ax, x, y, 18, 6, t, color=col, alpha=0.35, fs=6.8)
            ax.text(x + 9, y - 0.6, sub, ha="center", va="top", fontsize=5.5, color="#444444")
            if k:
                arrow(ax, (x - 4, y + 3), (x, y + 3))
        ax.text(114, y + 3, f"{len(stages)} stages: {prod}", ha="left", va="center", fontsize=6.8)
    handles = [Rectangle((0, 0), 1, 1, color=c, alpha=0.5) for c in (C_FRONT, C_MMA)]
    ax.legend(handles, ["radix 4 / 8: CUDA cores, f32", "radix 16: tensor cores (wgmma), f32 accumulate"],
              ncol=2, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 0.02), frameon=False)
    save(fig, "stages.pdf")


def fig_radix():
    """what a radix-4 and a radix-16 step compute, and where a radix-4 butterfly takes its inputs"""
    import numpy as np
    fig = plt.figure(figsize=(7.0, 2.8))

    # (a) where the inputs of one radix-4 butterfly come from
    ax = fig.add_axes([0.0, 0.0, 0.29, 1.0])
    blank(ax, 0, 10, 0, 12)
    ax.text(5, 11.5, "(a) a signal of $N$ points, radix 4", ha="center", fontsize=7.5)
    for q in range(4):
        x0 = 0.5 + q * 2.25
        ax.text(x0 + 1.125, 9.45, f"quarter {q}", ha="center", fontsize=5.8)
        box(ax, x0, 8.2, 2.25, 0.9, "", color="#dddddd")
        ax.plot([x0 + 0.7], [8.65], marker="o", ms=4, color=C_WAIT)
        arrow(ax, (x0 + 0.7, 8.15), (3.4 + q * 1.1, 5.7), color=C_WAIT, lw=0.6)
    ax.text(5, 7.55, "$Q = N/4$ points each; the dot: offset $n'$", ha="center", fontsize=5.8)
    box(ax, 2.6, 4.3, 4.8, 1.4, "one radix-4\nbutterfly (b)", color=C_FRONT, alpha=0.35, fs=6.3)
    ax.text(5, 3.55, "inputs $x_{n'},\\ x_{n'+Q},\\ x_{n'+2Q},\\ x_{n'+3Q}$", ha="center", fontsize=6)
    ax.text(5, 1.6, "$Q$ butterflies, one per $n'$; output $r$ of\nevery butterfly goes to sub-FFT $r$\n"
            "(4 independent FFTs of $Q$ points)", ha="center", fontsize=5.8)

    def dft_panel(ax, n, cell, x0, y0, rows_lbl, cols_lbl, entries=None, image=None):
        """matrix n x n at (x0, y0) bottom-left; inputs as a column on the left (row k), outputs as a
        row below (column c): X_c = sum_k z_k M_kc"""
        size = n * cell
        if image is not None:
            ax.imshow(image, extent=(x0, x0 + size, y0, y0 + size), cmap="RdBu", vmin=-1.25, vmax=1.25,
                      interpolation="nearest", aspect="auto", zorder=1)
            ax.add_patch(Rectangle((x0, y0), size, size, fill=False, lw=0.5))
        else:
            for k in range(n):
                for c in range(n):
                    box(ax, x0 + c * cell, y0 + size - (k + 1) * cell, cell, cell, entries[k][c], color=C_FRONT,
                        alpha=0.2, fs=6)
        gap = 0.25
        for k in range(n):   # inputs: column left of the matrix, one per row k
            box(ax, x0 - gap - cell, y0 + size - (k + 1) * cell, cell, cell, rows_lbl[k] if rows_lbl else "",
                color=C_IN, alpha=0.3, fs=5.3)
        for c in range(n):   # outputs: row below the matrix, one per column c
            box(ax, x0 + c * cell, y0 - gap - cell, cell, cell, cols_lbl[c] if cols_lbl else "", color=C_MMA,
                alpha=0.3, fs=5.3)
        return size

    # (b) radix 4
    ax = fig.add_axes([0.31, 0.0, 0.32, 1.0])
    blank(ax, 0, 12, 0, 12)
    ax.text(6, 11.5, "(b) radix 4: a 4-point DFT", ha="center", fontsize=7.5)
    M = [["1", "1", "1", "1"], ["1", "$-i$", "$-1$", "$i$"], ["1", "$-1$", "1", "$-1$"], ["1", "$i$", "$-1$", "$-i$"]]
    ins = ["$x_{n'}$", "$x_{n'\\!+\\!Q}$", "$x_{n'\\!+\\!2Q}$", "$x_{n'\\!+\\!3Q}$"]
    cell = 1.15
    x0, y0 = 3.6, 5.0
    dft_panel(ax, 4, cell, x0, y0, ins, [f"$y_{c}$" for c in range(4)], entries=M)
    ax.text(x0 - 0.25 - cell / 2, y0 + 4 * cell + 0.35, "inputs", ha="center", fontsize=5.6, color=C_IN)
    ax.text(x0 + 4 * cell + 0.25, y0 - 0.25 - cell / 2, "outputs", ha="left", va="center", fontsize=5.6,
            color=C_MMA)
    ax.text(x0 + 2 * cell, y0 + 4 * cell + 0.35, "$W_4^{n_3 r}$, $W_4 = -i$", ha="center", fontsize=5.8)
    ax.text(6.0, 2.4, "$y_r = \\sum_{n_3} x_{n'+n_3Q}\\,(-i)^{n_3 r}$, then $y_r \\leftarrow y_r\\, W_N^{n'r}$ (twiddle)\n"
            "entries $\\pm1, \\pm i$: additions and Re/Im swaps only\n$\\to$ CUDA cores, f32",
            ha="center", va="center", fontsize=5.8)

    # (c) radix 16
    ax = fig.add_axes([0.65, 0.0, 0.35, 1.0])
    blank(ax, 0, 12, 0, 12)
    ax.text(6, 11.5, "(c) radix 16: a 16-point DFT", ha="center", fontsize=7.5)
    k = np.arange(16)
    G = np.cos(2 * np.pi * np.outer(k, k) / 16)
    cell = 0.33
    x0, y0 = 4.0, 4.55
    dft_panel(ax, 16, cell, x0, y0, None, None, image=G)
    ax.text(x0 - 0.25 - cell - 0.15, y0 + 8 * cell, "inputs\n$z_k$", ha="right", va="center", fontsize=5.8,
            color=C_IN)
    ax.text(x0 + 16 * cell + 0.25, y0 - 0.25 - cell / 2, "outputs $X_c$", ha="left", va="center", fontsize=5.8,
            color=C_MMA)
    ax.text(x0 + 8 * cell, y0 + 16 * cell + 0.35, "$G_{kc} = W_{16}^{kc}$ (real part: blue $+1$, red $-1$)",
            ha="center", fontsize=5.6)
    ax.text(6.0, 2.3, "$X_c = \\sum_k z_k G_{kc}$: one row times a 16$\\times$16 matrix,\n256 complex multiply-adds; "
            "1024 rows at once\n= a GEMM $\\to$ tensor cores (wgmma), then twiddles", ha="center", va="center",
            fontsize=5.8)
    save(fig, "radix.pdf")


def main():
    tables, src = read_phases()
    fig_stage_gemm()
    fig_stages()
    fig_radix()
    fig_smem16k()
    fig_barriers16k()
    fig_timeline16k(tables, src)
    fig_cluster32k(tables, src)
    fig_pass64k()
    fig_throughput()
    if os.path.exists(REPRO):
        fig_sweep()


if __name__ == "__main__":
    main()
