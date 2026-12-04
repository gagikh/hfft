#!/usr/bin/env python3
"""Statistics of the reproducibility runs (data/h100/repro/hfft_<job>.log) and the paper's tables.

Reads every job log: the node, the "row," lines of fftCompare, "vk," of vkfftCompare, "sweep," of
fftBatchSweep, "acc," of fftAccuracy and the clock-stamp tables of fft16kPhases. Writes
data/h100/repro/summary.csv (one line per series) and the table bodies paper/generated/results.tex,
paper/generated/vkfft.tex and paper/generated/repro.tex, and prints the numbers the text quotes.

    python paper/tools/repro_stats.py
"""
import csv
import glob
import os
import re
import statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
LOGS = os.path.join(ROOT, 'data', 'h100', 'repro')
GEN = os.path.join(ROOT, 'paper', 'generated')
KIND = {'row': 'compare', 'vk': 'vkfft', 'sweep': 'sweep'}


def parse():
    series, acc, phases = [], [], []
    for path in sorted(glob.glob(os.path.join(LOGS, 'hfft_*.log'))):
        job = re.search(r'hfft_(\d+)', path).group(1)
        text = open(path, errors='replace').read()
        node = re.search(r'^node: (\S+)', text, re.M).group(1)
        for line in text.splitlines():
            p = line.split(',')
            if p[0] in KIND and p[1] != 'N':
                series.append(dict(job=job, node=node, kind=KIND[p[0]], N=int(p[1]), batch=int(p[2]),
                                   round=int(p[3]), impl=p[4], ms=float(p[5]), gbps=float(p[6]),
                                   mhz_cool=float(p[7]), mhz_hot=float(p[8])))
            elif p[0] == 'acc' and p[1] != 'N':
                acc.append(dict(job=job, N=int(p[1]), impl=p[2], signals=int(p[3]), median=float(p[4]),
                                max=float(p[5])))
        # fft16kPhases: the first "unit" line of a log is the 16K kernel's
        # (median and mean are printed without a space between them: "1.046e+041.054e+04")
        m = re.search(r'cycles per unit \(SM clock, 3832 units.*?\n\s+unit\s+(\d\.\d+e\+\d\d)', text, re.S)
        if m:
            phases.append(dict(job=job, node=node, unit_median=float(m.group(1))))
    return series, acc, phases


def med(xs):
    return st.median(xs) if xs else float('nan')


def main():
    series, acc, phases = parse()
    with open(os.path.join(LOGS, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(series[0].keys()))
        w.writeheader()
        w.writerows(series)

    # the comparison: every fftCompare and vkfftCompare round of cuFFT and ours (same protocol)
    cmp_ = [s for s in series if s['kind'] in ('compare', 'vkfft')]
    sizes = sorted({s['N'] for s in cmp_})
    jobs = sorted({s['job'] for s in cmp_})
    nodes = sorted({s['node'] for s in cmp_})
    print(f'comparison: {len(jobs)} jobs {jobs}, nodes {nodes}')
    rows = []
    for n in sizes:
        sel = [s for s in cmp_ if s['N'] == n]
        batch = sel[0]['batch']
        ours = [s['gbps'] for s in sel if s['impl'] == 'ours']
        cu = [s['gbps'] for s in sel if s['impl'] == 'cufft']
        # the speedup per round: ours over the cuFFT series right before it, same job
        ratios = []
        for s in sel:
            if s['impl'] == 'ours':
                c = [t for t in sel if t['impl'] == 'cufft' and t['job'] == s['job'] and t['round'] == s['round']]
                ratios.append(s['gbps'] / c[0]['gbps'])
        per_job = {j: med([s['gbps'] for s in sel if s['impl'] == 'ours' and s['job'] == j]) for j in jobs}
        per_job = {j: v for j, v in per_job.items() if v == v}
        hot = [s['mhz_hot'] for s in sel if s['impl'] == 'ours']
        a = {r['impl']: r for r in acc if r['N'] == n}
        rows.append(dict(N=n, batch=batch, ours=med(ours), ours_lo=min(ours), ours_hi=max(ours), cufft=med(cu),
                         cu_lo=min(cu), cu_hi=max(cu), ratio=med(ratios), r_lo=min(ratios), r_hi=max(ratios),
                         rounds=len(ours), jobs=len(per_job), job_lo=min(per_job.values()),
                         job_hi=max(per_job.values()), hot_lo=min(hot), hot_hi=max(hot), acc=a))
        print(f"N={n} batch={batch}: ours {med(ours):.0f} ({min(ours):.0f}-{max(ours):.0f}) over {len(ours)} rounds, "
              f"job medians {min(per_job.values()):.0f}-{max(per_job.values()):.0f}; cuFFT {med(cu):.0f} "
              f"({min(cu):.0f}-{max(cu):.0f}); speedup {med(ratios):.3f} ({min(ratios):.3f}-{max(ratios):.3f}); "
              f"SM clock after ours {min(hot):.0f}-{max(hot):.0f} MHz")
        for impl, r in a.items():
            print(f"   accuracy {impl}: median {r['median']:.2e}, max {r['max']:.2e} over {r['signals']} signals")

    def sci(x):
        m, e = f'{x:.1e}'.split('e')
        return f'${m}\\times10^{{{int(e)}}}$'

    k = {16384: '16K', 32768: '32K', 65536: '64K'}
    with open(os.path.join(GEN, 'results.tex'), 'w') as f:
        f.write('% written by paper/tools/repro_stats.py from data/h100/repro (fftCompare and vkfftCompare\n'
                '% rounds: medians, ranges over all rounds; errors from fftAccuracy). Do not edit by hand.\n')
        f.write('\\setlength{\\tabcolsep}{6pt}\n\\begin{tabular}{rrrrrrr}\n\\toprule\n'
                ' & \\multicolumn{2}{c}{GB/s, median (range)} & & & \\multicolumn{2}{c}{rel.\\ $L_2$ error, max} \\\\\n'
                '\\cmidrule(lr){2-3}\\cmidrule(lr){6-7}\n'
                '$N$ & ours & \\cufft & speedup & rounds & ours & \\cufft \\\\\n\\midrule\n')
        for r in rows:
            ao, ac = r['acc'].get('ours'), r['acc'].get('cufft')
            f.write(f"{k[r['N']]} & {r['ours']:.0f} ({r['ours_lo']:.0f}--{r['ours_hi']:.0f}) & "
                    f"{r['cufft']:.0f} ({r['cu_lo']:.0f}--{r['cu_hi']:.0f}) & {r['ratio']:.2f} & {r['rounds']} & "
                    f"{sci(ao['max']) if ao else '--'} & {sci(ac['max']) if ac else '--'} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n')

    vk = [s for s in series if s['kind'] == 'vkfft']
    if vk:
        with open(os.path.join(GEN, 'vkfft.tex'), 'w') as f:
            f.write('% written by paper/tools/repro_stats.py (vkfftCompare rounds, fftAccuracy). Do not edit.\n')
            f.write('\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{rrrrrr}\n\\toprule\n'
                    ' & \\multicolumn{3}{c}{GB/s (median)} & \\multicolumn{2}{c}{rel.\\ $L_2$ error, max} \\\\\n'
                    '\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n'
                    '$N$ & ours & VkFFT & \\cufft & ours & VkFFT \\\\\n\\midrule\n')
            for n in sorted({s['N'] for s in vk}):
                g = {i: med([s['gbps'] for s in vk if s['N'] == n and s['impl'] == i]) for i in ('ours', 'vkfft', 'cufft')}
                a = {r['impl']: r for r in acc if r['N'] == n}
                f.write(f"{k[n]} & {g['ours']:.0f} & {g['vkfft']:.0f} & {g['cufft']:.0f} & "
                        f"{sci(a['ours']['max']) if 'ours' in a else '--'} & "
                        f"{sci(a['vkfft']['max']) if 'vkfft' in a else '--'} \\\\\n")
                print(f"VkFFT N={n}: ours {g['ours']:.0f}, VkFFT {g['vkfft']:.0f}, cuFFT {g['cufft']:.0f} GB/s; "
                      f"ours/VkFFT {g['ours'] / g['vkfft']:.2f}")
            f.write('\\bottomrule\n\\end{tabular}\n')

    for p in phases:
        print(f"fft16kPhases job {p['job']} ({p['node']}): stamped cycles per signal {p['unit_median']:.0f}")

    sw = [s for s in series if s['kind'] == 'sweep']
    if sw:
        print('batch sweep (median GB/s over rounds):')
        for n in sorted({s['N'] for s in sw}):
            for b in sorted({s['batch'] for s in sw if s['N'] == n}):
                g = {i: med([s['gbps'] for s in sw if s['N'] == n and s['batch'] == b and s['impl'] == i])
                     for i in ('ours', 'cufft')}
                print(f"  N={n} batch={b}: ours {g['ours']:.0f}, cuFFT {g['cufft']:.0f}, ratio {g['ours'] / g['cufft']:.2f}")


if __name__ == '__main__':
    main()
