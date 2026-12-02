#!/usr/bin/env python3
"""Figures of the guide's architecture chapter (docs/guide/figures/arch_*.pdf); the paper's figures
are made by paper/tools/make_figures.py and copied.

    python3 docs/guide/tools/make_arch.py

arch_gpu.pdf      the H100 from the GPU down to one SM: GPCs, SMs, the SM-to-SM network, L2, HBM3 + ECC
arch_sm.pdf       inside one SM: 4 sub-partitions (registers, warp scheduler, tensor core), shared
                  memory / L1, TMA unit; what our block puts where
arch_mapping.pdf  software (grid, cluster, block, warpgroup, warp, thread) on hardware
Numbers: H100 SXM (132 SMs) as in the NVIDIA H100 white paper and the Hopper tuning guide.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
plt.rcParams.update({"font.size": 7, "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
C_SM, C_GPC, C_L2, C_DRAM, C_NET = "#4e79a7", "#a0cbe8", "#f28e2b", "#e15759", "#b07aa1"
C_REG, C_SMEM, C_TC, C_TMA = "#59a14f", "#edc948", "#4e79a7", "#9c755f"


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def box(ax, x, y, w, h, text="", color="#ffffff", alpha=1.0, fs=6.5, lw=0.5, tc="black", ls="-", **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="black", linewidth=lw, alpha=alpha,
                           linestyle=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, **kw)


def arrow(ax, p0, p1, color="black", lw=0.8, style="<|-|>"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=6, color=color, lw=lw))


def blank(ax, x0, x1, y0, y1):
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")


def fig_gpu():
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    blank(ax, 0, 30, 0, 17)
    box(ax, 0.2, 0.2, 29.6, 16.6, "", color="#fafafa", lw=0.6)
    ax.text(0.6, 16.2, "H100 SXM GPU", fontsize=8, weight="bold", va="center")
    # GPCs
    for g in range(8):
        col, row = g % 4, g // 4
        x, y = 0.8 + col * 7.2, 9.6 - row * 5.2
        box(ax, x, y, 6.6, 4.7, "", color=C_GPC, alpha=0.35, lw=0.5)
        ax.text(x + 0.25, y + 4.35, f"GPC {g}", fontsize=6, va="center", weight="bold")
        for s in range(16):
            sx, sy = x + 0.3 + (s % 8) * 0.76, y + 2.25 - (s // 8) * 1.05
            box(ax, sx, sy, 0.62, 0.85, "SM", color=C_SM, alpha=0.75, fs=3.8, tc="white", lw=0.3)
        box(ax, x + 0.3, y + 3.25, 6.0, 0.55, "SM-to-SM network", color=C_NET,
            alpha=0.35, fs=4.6, lw=0.3)
    box(ax, 0.8, 3.0, 28.4, 1.25, "L2 cache, 50 MiB (shared by all SMs)", color=C_L2, alpha=0.45, fs=7)
    box(ax, 0.8, 0.6, 28.4, 1.8, "HBM3, 80 GB, 3352 GB/s peak; written in 32 B sectors protected by ECC\n"
        "(a partial-sector write needs a read-modify-write)", color=C_DRAM, alpha=0.35, fs=6.5)
    for x in (4.1, 11.3, 18.5, 25.7):
        arrow(ax, (x, 4.3), (x, 4.65), lw=0.6)
    arrow(ax, (15, 2.45), (15, 2.95), lw=0.6)
    ax.text(29.6, 16.2, "132 of the 144 SMs enabled; GPCs have 16-18 SMs (drawn: 16)", fontsize=5.5,
            ha="right", va="center", style="italic")
    save(fig, "arch_gpu.pdf")


def fig_sm():
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    blank(ax, 0, 30, 0, 15.5)
    box(ax, 0.2, 0.2, 29.6, 15.1, "", color="#fafafa", lw=0.6)
    ax.text(0.6, 14.8, "one SM", fontsize=8, weight="bold", va="center")
    for p in range(4):
        x = 0.8 + p * 7.3
        box(ax, x, 6.6, 6.8, 7.6, "", color="#eeeeee", lw=0.4)
        ax.text(x + 3.4, 13.75, f"sub-partition {p}", ha="center", fontsize=6.3, weight="bold")
        box(ax, x + 0.3, 12.0, 6.2, 1.2, "warp scheduler\n(1 instruction / clock)", color="#dddddd", fs=5.4)
        box(ax, x + 0.3, 9.6, 6.2, 2.1, "registers\n16 384 x 32 bit\n(64 KB)", color=C_REG, alpha=0.4, fs=5.6)
        box(ax, x + 0.3, 8.0, 3.0, 1.35, "CUDA cores\n(f32 FMA)", color="#cccccc", fs=5.3)
        box(ax, x + 3.5, 8.0, 3.0, 1.35, "tensor\ncore", color=C_TC, alpha=0.5, fs=5.3, tc="white")
        box(ax, x + 0.3, 6.85, 6.2, 0.9, "load / store units", color="#e8e8e8", fs=5.3)
    box(ax, 0.8, 3.0, 21.8, 3.1, "shared memory / L1: 256 KB on chip, up to 228 KB as shared memory\n"
        "(227 KB per block); 32 banks x 4 B, ~128 B per clock", color=C_SMEM, alpha=0.45, fs=6.3)
    box(ax, 23.0, 3.0, 6.3, 3.1, "TMA unit\n(copies boxes\nglobal <-> shared)", color=C_TMA, alpha=0.45, fs=6)
    box(ax, 0.8, 0.6, 28.5, 1.8, "to L2 / HBM (all SMs)          to the SM-to-SM network of the GPC (peer blocks)",
        color="#f3f3f3", fs=6.2)
    arrow(ax, (11.7, 2.45), (11.7, 2.95), lw=0.6)
    arrow(ax, (26.1, 2.45), (26.1, 2.95), lw=0.6)
    save(fig, "arch_sm.pdf")


def fig_mapping():
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    blank(ax, 0, 30, 0, 11.5)
    rows = [("grid (one kernel launch)", "GPU", "132 blocks (16K kernel), one per SM: persistent"),
            ("thread block cluster", "GPC (2 SMs of it)", "32K kernel: 2 blocks; their shared memories joined"),
            ("block (CTA), 384 threads", "one SM", "its shared memory: 2 slots + work buffer + $\\hat G$"),
            ("warpgroup (128 threads)", "the 4 sub-partitions", "issues wgmma; 3 per block: producer + 2 consumers"),
            ("warp (32 threads)", "one sub-partition", "executes together; 4 per warpgroup"),
            ("thread", "registers (sub-partition)", "168 at launch; 40 (producer) / 232 (consumer)")]
    ax.text(5.0, 11.0, "software", ha="center", fontsize=7.5, weight="bold")
    ax.text(14.5, 11.0, "runs on (hardware)", ha="center", fontsize=7.5, weight="bold")
    ax.text(24.5, 11.0, "in hfft", ha="center", fontsize=7.5, weight="bold")
    for i, (sw, hw, ours) in enumerate(rows):
        y = 9.3 - i * 1.72
        box(ax, 0.3 + i * 0.35, y, 9.4 - i * 0.7, 1.35, sw, color=C_SM, alpha=0.12 + 0.08 * i, fs=6.2)
        arrow(ax, (10.0, y + 0.67), (11.0, y + 0.67), style="-|>", lw=0.6)
        box(ax, 11.0, y, 7.0, 1.35, hw, color=C_GPC, alpha=0.4, fs=6.2)
        ax.text(18.6, y + 0.67, ours, ha="left", va="center", fontsize=5.9)
    save(fig, "arch_mapping.pdf")


if __name__ == "__main__":
    fig_gpu()
    fig_sm()
    fig_mapping()
