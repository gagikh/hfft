"""
review_tables.py - the tables added for the review, from the cluster logs (never edit generated/ by hand)

    python3 paper/tools/review_tables.py

reads   data/h100/review/hfft_443317.log  (fft32kTwoPass, cufftdxCompare, fftStructured; main build)
        data/h100/review/hfft_443318.log  (fftAblation: the main build and the ablation builds, one node)
writes  paper/generated/cufftdx.tex     (Table tab:cufftdx)
        paper/generated/ablation.tex    (Table tab:ablation)
        paper/generated/structured.tex  (Table tab:structured)
prints  the numbers the text quotes (two passes at 32768 points, front variants)
"""

import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REVIEW = os.path.join(ROOT, 'data', 'h100', 'review')
OUT = os.path.join(ROOT, 'paper', 'generated')


def rows(log, tag):
    """the comma separated fields after "tag," of every data line (header lines skipped)"""
    out = []
    with open(os.path.join(REVIEW, log)) as f:
        for line in f:
            if line.startswith(tag + ','):
                fields = line.strip().split(',')[1:]
                if fields[0] not in ('N', 'label'):
                    out.append(fields)
    return out


def size(n):
    return f'{n // 1024}K' if n >= 1024 else str(n)


def write(name, header, body, cols):
    with open(os.path.join(OUT, name), 'w') as f:
        f.write(f'% written by paper/tools/review_tables.py ({header}). Do not edit.\n')
        f.write('\\setlength{\\tabcolsep}{3pt}\n')
        f.write(f'\\begin{{tabular}}{{{cols}}}\n\\toprule\n')
        f.write(body)
        f.write('\\bottomrule\n\\end{tabular}\n')


def cufftdx_table():
    speed = {}
    for n, batch, rnd, impl, ms, gbps, *_ in rows('hfft_443317.log', 'dx'):
        speed.setdefault((int(n), impl), []).append(float(gbps))
    err = {(int(n), impl): float(worst) for n, impl, cnt, med, worst in rows('hfft_443317.log', 'dxacc')}
    body = (' & \\multicolumn{3}{c}{GB/s (median)} & \\multicolumn{3}{c}{error ($\\times10^{-4}$)} \\\\\n'
            '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n'
            '$N$ & Dx & \\cufft & ours & Dx & \\cufft & ours \\\\\n\\midrule\n')
    for n in sorted({k[0] for k in speed}):
        cells = [size(n)]
        for impl in ('cufftdx', 'cufft', 'ours'):
            cells.append(f'{statistics.median(speed[(n, impl)]):.0f}' if (n, impl) in speed else '--')
        for impl in ('cufftdx', 'cufft', 'ours'):
            cells.append(f'{1e4 * err[(n, impl)]:.1f}' if (n, impl) in err else '--')
        body += ' & '.join(cells) + ' \\\\\n'
    write('cufftdx.tex', 'cufftdxCompare, job 443317', body, 'rrrrrrr')


ABLATION = [  # build label, row text; the order of the table
    ('test_unit_tests_main', 'the kernel'),
    ('test_unit_tests_abl1', 'one slot (no overlap)'),
    ('test_unit_tests_abl2', 'slot released after stage 2'),
    ('test_unit_tests_abl3', 'one thread block per signal'),
    ('test_unit_tests_nomaxnreg', 'no \\texttt{setmaxnreg}'),
    ('test_unit_tests_abl4', 'natural order, 3-dim.\\ store'),
    ('test_unit_tests_abl5', 'twiddles by \\texttt{\\_\\_sincosf}'),
    ('test_unit_tests_front1', 'front: no twiddles$^*$'),
    ('test_unit_tests_front2', 'front: no arithmetic$^*$'),
]


def ablation_table():
    speed = {}
    for label, n, batch, rnd, impl, ms, gbps, *_ in rows('hfft_443318.log', 'abl'):
        speed.setdefault((label, impl), []).append(float(gbps))
    err = {label: float(worst) for label, worst in rows('hfft_443318.log', 'ablerr')}
    full = statistics.median(speed[('test_unit_tests_main', 'ours')])
    body = 'build & GB/s & change & \\cufft & error \\\\\n\\midrule\n'
    for label, text in ABLATION:
        ours = statistics.median(speed[(label, 'ours')])
        cufft = statistics.median(speed[(label, 'cufft')])
        rel = '--' if label.endswith('main') else f'${100 * (ours / full - 1):+.0f}$\\,\\%'
        e = err[label]
        body += f'{text} & {ours:.0f} & {rel} & {cufft:.0f} & {f'{1e4 * e:.1f}' if e < 1e-2 else 'wrong'} \\\\\n'
    write('ablation.tex', 'fftAblation, job 443318', body, '@{}lrrrr@{}')


STRUCT = ['impulse', 'tone', 'tone_off_bin', 'two_tones_80db', 'chirp', 'real', 'sparse8', 'tone_in_noise',
          'random_2^-12', 'random_2^2']
STRUCT_COLS = [(16384, 'ours'), (32768, 'ours'), (32768, 'ours_two_pass'), (65536, 'ours'),
               (16384, 'cufft'), (32768, 'cufft'), (65536, 'cufft'), (16384, 'cufftdx'), (32768, 'cufftdx')]


def structured_table():
    rel = {(int(n), c, impl): float(r) for n, c, impl, r, *_ in rows('hfft_443317.log', 'struct')}
    body = (' & \\multicolumn{4}{c}{ours} & \\multicolumn{3}{c}{\\cufft} & \\multicolumn{2}{c}{\\cufftdx} \\\\\n'
            '\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\n'
            'signals & 16K & 32K & 32K, 2 passes & 64K & 16K & 32K & 64K & 16K & 32K \\\\\n\\midrule\n')
    for c in STRUCT:
        name = c.replace('_', '\\_').replace('^', '\\textasciicircum{}')
        body += f'\\texttt{{{name}}} & ' + ' & '.join(f'{1e4 * rel[(n, c, i)]:.1f}' for n, i in STRUCT_COLS) + ' \\\\\n'
    write('structured.tex', 'fftStructured, job 443317; median rel. L2 error x 1e-4', body, '@{}lrrrrrrrrr@{}')
    for c in ('two_tones_40db', 'two_tones_60db', 'two_tones_80db'):
        print('weak tone', c, {f'{n}/{i}': f[3] for n, cc, i, *f in rows('hfft_443317.log', 'struct') if cc == c})


def text_numbers():
    tp = {}
    for n, batch, rnd, impl, ms, gbps, *_ in rows('hfft_443317.log', 'tp'):
        tp.setdefault(impl, []).append(float(gbps))
    print('32768 points, batch 2048, median GB/s:', {k: round(statistics.median(v)) for k, v in tp.items()})
    print('passes:', rows('hfft_443317.log', 'tppass'))
    print('accuracy:', rows('hfft_443317.log', 'tpacc'))
    print('cuFFTDx shapes:', [r[1:] for r in rows('hfft_443317.log', 'dxinfo')])


if __name__ == '__main__':
    cufftdx_table()
    ablation_table()
    structured_table()
    text_numbers()
