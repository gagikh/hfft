"""Shared-memory dataflow of the planned kernel for N = 16384 = 4 x 16 x 16 x 16: layouts, banks, correctness.

Planning model, no CUDA. Same machinery as dataflow_model.py (N = 4096); what is new:

  radix 4 first, fused into the planarize pass. n = n' + 4096 n3 (n3 = 0..3), n' = n0 + 16 n1 + 256 n2:
      y[r, n'] = W16384^(n' r) sum_n3 x[n' + 4096 n3] W4^(n3 r)          r = 0..3
  then four independent 4096-point FFTs (one per r) over n', exactly the three radix-16 stages of
  dataflow_model.py, run as one GEMM of 1024 rows (16 tiles of 64) per stage:
      stage 0: rows (n0, n1, r), transforms n2 -> K0, twiddle W256^(n1 K0)
      stage 1: rows (K0, n0, r), transforms n1 -> K1, twiddle W4096^(n0 (K0 + 16 K1))
      stage 2: rows (K1, K0, r), transforms n0 -> K2
  output X[r + 4 (K0 + 16 K1 + 256 K2)], natural order (X[r + 4 k'] = FFT4096_r[k']).

One signal is 64 KB; it is held by two consumer warpgroups (8 tiles each: 8 x 16 f32 = 128 registers
of D per thread), so a stage reads all of its tiles before it writes (in place), as for 4096.

Buffers: staging (TMA in / out, interleaved, 64 KB) and work (planar: RE plane 32 KB, IM plane 32 KB,
16 tiles of 2 KB per plane, canonical wgmma MN-major SW128 atoms as in dataflow_model.py).
A row has 10 bits: digit0 = bits 0-3, digit1 = bits 4-7, r = bits 8-9. A layout puts each into one
of the slots m0..m5 (row in the tile) and t0..t3 (tile). Only the m slots and the atom row (a % 8)
reach the bank bits, so the tile bits are assigned in a fixed order (they cannot cause conflicts).

Run:  python dataflow16k.py            checks DESIGN (end to end, all banks), writes dataflow16k.json (~1 s)
      python dataflow16k.py --search   searches for a design first (~90 s on the 2-core VM)
"""
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataflow_model import wavefronts, cost  # noqa: E402

N = 16384
PLANE = 32768
ROWBITS = 10
NSLOT = 10          # m0..m5, t0..t3
LINEBITS = list(range(5, 14))


# ---------------------------------------------------------------- layouts
def place(perm, row):
    m = t = 0
    for i in range(ROWBITS):
        b = (row >> i) & 1
        s = perm[i]
        if s < 6:
            m |= b << s
        else:
            t |= b << (s - 6)
    return m, t


def unplace(perm, m, t):
    row = 0
    for i in range(ROWBITS):
        s = perm[i]
        b = (m >> s) & 1 if s < 6 else (t >> (s - 6)) & 1
        row |= b << i
    return row


def waddr(perm, u, row, a):
    m, t = place(perm, row)
    ka = a & 7
    return u * PLANE + t * 2048 + (a >> 3) * 1024 + ka * 128 + (((m >> 3) ^ ka) << 4) + (m & 7) * 2


def saddr(src, i):
    line = 0
    for j, b in enumerate(src):
        line |= ((i >> b) & 1) << j
    return line * 128 + ((((i >> 2) & 7) ^ (line & 7)) << 4) + (i & 3) * 4


def tma_perms():
    """Line-bit orders a TMA box of <= 5 dims can make: bits 5..13 cut into <= 4 contiguous ranges, any order"""
    out = []
    bits = LINEBITS
    for cuts in itertools.product([0, 1], repeat=len(bits) - 1):
        ranges, cur = [], [bits[0]]
        for b, c in zip(bits[1:], cuts):
            if c:
                ranges.append(cur)
                cur = [b]
            else:
                cur.append(b)
        ranges.append(cur)
        if len(ranges) > 4:
            continue
        for order in itertools.permutations(ranges):
            out.append(([b for r in order for b in r], [list(r) for r in order]))
    return out


def layouts_with(fixed):
    """Layouts with the given {row bit: slot}; the free bits fill the free m slots in every order and
    the t slots in increasing order (tile bits do not reach the banks)"""
    free_bits = [b for b in range(ROWBITS) if b not in fixed]
    used = set(fixed.values())
    free_m = [s for s in range(6) if s not in used]
    free_t = [s for s in range(6, NSLOT) if s not in used]
    for chosen in itertools.permutations(free_bits, len(free_m)):
        perm = [None] * ROWBITS
        for b, s in fixed.items():
            perm[b] = s
        for b, s in zip(chosen, free_m):
            perm[b] = s
        rest = [b for b in free_bits if b not in chosen]
        for b, s in zip(rest, free_t):
            perm[b] = s
        yield tuple(perm)


# ---------------------------------------------------------------- digits
def next_row(s, row, c):
    """stage s element (row, output digit c) -> (row', a') of layout s+1, or k for s = 2"""
    d0, d1, r = row & 15, (row >> 4) & 15, row >> 8
    if s < 2:            # s0: (n0, n1, r) -> (K0, n0, r), a' = n1;  s1: (K0, n0, r) -> (K1, K0, r), a' = n0
        return c | (d0 << 4) | (r << 8), d1
    return r + 4 * (d1 + 16 * d0 + 256 * c)  # s2: row (K1, K0, r), c = K2


def row0(nprime, r):
    return (nprime & 15) | (((nprime >> 4) & 15) << 4) | (r << 8)


# ---------------------------------------------------------------- write phases
def stage_writes(s, perm, perm_next, src_out, option, sample=False):
    """Shared-memory accesses of the stage-s store (as in dataflow_model.stage_writes), or None"""
    def addr(row, c, v):
        if s == 2:
            return saddr(src_out, next_row(2, row, c)) + 2 * v
        rn, an = next_row(s, row, c)
        return waddr(perm_next, v, rn, an)

    phases = []
    for t in range(1 if sample else 16):
        for w in range(1 if sample else 4):
            rows = lambda h, g: unplace(perm, 16 * w + 8 * h + g, t)
            if s == 2:
                if option != 'st.b32':
                    return None
                for h in range(2):
                    for j in range(2):
                        for e in range(2):
                            ph = []
                            for lane in range(32):
                                g, q = lane >> 2, lane & 3
                                ph.append((addr(rows(h, g), 8 * j + 2 * q + e, 0), 4))
                            phases.append(ph)
                continue
            for h in range(2):
                for v in range(2):
                    for cb in (0, 8):
                        if option == 'stmatrix':
                            ph = []
                            for g in range(8):
                                base = addr(rows(h, g), cb, v)
                                if base % 16 or any(addr(rows(h, g), cb + j, v) != base + 2 * j for j in range(8)):
                                    return None
                                ph.append((base, 16))
                            phases.append(ph)
                        elif option == 'stmatrix.trans':
                            ph = []
                            for j in range(8):
                                base = addr(rows(h, 0), cb + j, v)
                                if base % 16 or any(addr(rows(h, g), cb + j, v) != base + 2 * g for g in range(8)):
                                    return None
                                ph.append((base, 16))
                            phases.append(ph)
                        else:
                            if cb == 8:
                                continue
                            for jj in range(2):
                                ph = []
                                for lane in range(32):
                                    g, q = lane >> 2, lane & 3
                                    c = 8 * jj + 2 * q
                                    base = addr(rows(h, g), c, v)
                                    if base % 4 or addr(rows(h, g), c + 1, v) != base + 2:
                                        return None
                                    ph.append((base, 4))
                                phases.append(ph)
    return phases


def planarize_phases(src_in, perm0, mode, sample=False):
    """Radix-4 + planarize. Lane L of step i holds n' = 4 (L + 32 i) .. + 3 and reads them in the four
    quarters (4 x ld.shared.v4); after the radix-4 and the twiddle it writes 8 B per plane and store:
      mode 'n': for each r, n' .. n' + 3 (needs n0 bits 0, 1 in m0, m1)
      mode 'r': for each of the 4 n', r = 0 .. 3 (needs r bits in m0, m1)
    Returns (read phases, write phases) or None."""
    reads, writes = [], []
    for it in range(1 if sample else 4096 // 128):
        for n3 in range(4):
            reads.append([(saddr(src_in, 4 * (lane + 32 * it) + 4096 * n3), 16) for lane in range(32)])
        outer = range(4)  # r (mode n) or j (mode r)
        for o in outer:
            for u in range(2):
                ph = []
                for lane in range(32):
                    base_n = 4 * (lane + 32 * it)
                    if mode == 'n':
                        elems = [(base_n + j, o) for j in range(4)]
                    else:
                        elems = [(base_n + o, r) for r in range(4)]
                    addrs = [waddr(perm0, u, row0(n, r), n >> 8) for n, r in elems]
                    if addrs[0] % 8 or any(addrs[j] != addrs[0] + 2 * j for j in range(4)):
                        return None
                    ph.append((addrs[0], 8))
                writes.append(ph)
    return reads, writes


def ideal(ph):
    return ph is not None and all(wavefronts(p)[0] == wavefronts(p)[1] for p in ph)


def ideal_pl(pl):
    return pl is not None and ideal(pl[0]) and ideal(pl[1])


def candidates_next(s, perm, option):
    if option == 'stmatrix':
        return layouts_with({0: 0, 1: 1, 2: 2})
    if option == 'st.b32':
        return layouts_with({0: 0})
    fixed = {}
    for k in range(3):
        b = perm.index(k)
        if 4 <= b < 8:           # digit1 becomes the next transform digit: not a row bit any more
            return iter(())
        fixed[(4 + b) if b < 4 else b] = k
    return layouts_with(fixed)


# ---------------------------------------------------------------- search
def search():
    src_in = LINEBITS
    outs = tma_perms()
    for mode, fixed0 in (('r', {8: 0, 9: 1}), ('n', {0: 0, 1: 1})):
        for perm0 in layouts_with(fixed0):
            if not ideal_pl(planarize_phases(src_in, perm0, mode, sample=True)):
                continue
            for o0 in ('stmatrix.trans', 'stmatrix', 'st.b32'):
                for perm1 in candidates_next(0, perm0, o0):
                    if not ideal(stage_writes(0, perm0, perm1, None, o0, sample=True)):
                        continue
                    for o1 in ('stmatrix.trans', 'stmatrix', 'st.b32'):
                        for perm2 in candidates_next(1, perm1, o1):
                            if not ideal(stage_writes(1, perm1, perm2, None, o1, sample=True)):
                                continue
                            for src_out, dims in outs:
                                if ideal(stage_writes(2, perm2, None, src_out, 'st.b32', sample=True)):
                                    return dict(mode=mode, perm0=perm0, perm1=perm1, perm2=perm2, opt0=o0, opt1=o1,
                                                src_in=src_in, src_out=src_out, out_dims=dims)
    return None


# ---------------------------------------------------------------- numeric check
def g16_planar():
    a = np.arange(16)
    w = np.exp(-2j * np.pi * np.outer(a, a) / 16)
    B = np.zeros((32, 32))
    B[:16, :16], B[16:, :16] = w.real, -w.imag
    B[:16, 16:], B[16:, 16:] = w.imag, w.real
    return B


def simulate(d, x, f16=False):
    rnd = (lambda v: np.float16(v).astype(np.float64)) if f16 else (lambda v: np.asarray(v, dtype=np.float64))
    perms = [d['perm0'], d['perm1'], d['perm2']]
    # TMA load + radix 4 + planarize (vectorized over n')
    xs = rnd(x.real) + 1j * rnd(x.imag)
    npr = np.arange(4096)
    W4 = np.exp(-2j * np.pi * np.outer(np.arange(4), np.arange(4)) / 4)
    quarters = np.stack([xs[npr + 4096 * n3] for n3 in range(4)])           # [n3, n']
    y = W4 @ quarters                                                         # [r, n']
    y = y * np.exp(-2j * np.pi * (np.outer(np.arange(4), npr) % N) / N)
    work = {}
    for r in range(4):
        for n in range(4096):
            row = row0(n, r)
            work[waddr(perms[0], 0, row, n >> 8)] = float(rnd(y[r, n].real))
            work[waddr(perms[0], 1, row, n >> 8)] = float(rnd(y[r, n].imag))
    B = g16_planar()
    out = {}
    for s in range(3):
        perm = perms[s]
        D = {}
        for t in range(16):
            A = np.zeros((64, 32))
            for m in range(64):
                row = unplace(perm, m, t)
                for u in range(2):
                    for a in range(16):
                        A[m, 16 * u + a] = work[waddr(perm, u, row, a)]
            D[t] = A @ B
        new = {}
        for t in range(16):
            for m in range(64):
                row = unplace(perm, m, t)
                d0, d1 = row & 15, (row >> 4) & 15
                yv = D[t][m, :16] + 1j * D[t][m, 16:]
                c = np.arange(16)
                if s == 0:     # row (n0, n1, r), c = K0: W256^(n1 K0)
                    yv = yv * np.exp(-2j * np.pi * (d1 * c % 256) / 256)
                elif s == 1:   # row (K0, n0, r), c = K1: W4096^(n0 (K0 + 16 K1))
                    yv = yv * np.exp(-2j * np.pi * (d1 * (d0 + 16 * c) % 4096) / 4096)
                for cc in range(16):
                    if s < 2:
                        rn, an = next_row(s, row, cc)
                        new[waddr(perms[s + 1], 0, rn, an)] = float(rnd(yv[cc].real))
                        new[waddr(perms[s + 1], 1, rn, an)] = float(rnd(yv[cc].imag))
                    else:
                        a0 = saddr(d['src_out'], next_row(2, row, cc))
                        out[a0], out[a0 + 2] = float(rnd(yv[cc].real)), float(rnd(yv[cc].imag))
        work = new
    return np.array([out[saddr(d['src_out'], k)] + 1j * out[saddr(d['src_out'], k) + 2] for k in range(N)])


def full_report(d):
    """Per step: whole-signal wavefronts (all tiles, warps, instructions) and, for the page, the
    phases of tile 0 / warp 0 (or the first planarize step): addresses of one warp's instructions"""
    perms = [d['perm0'], d['perm1'], d['perm2']]
    pl_full = planarize_phases(d['src_in'], d['perm0'], d['mode'])
    pl_one = planarize_phases(d['src_in'], d['perm0'], d['mode'], sample=True)
    tma = [[(saddr(d['src_in'], n), 16) for n in range(32 * j, 32 * j + 32, 4)] for j in range(N // 32)]
    rows = [('Load', 'staging', 'TMA box (cp.async.bulk.tensor)', 'global -> shared, interleaved, natural order', tma, tma),
            ('Radix 4 + planarize: read', 'staging', '4 x ld.shared.v4 (the 4 quarters n3)',
             "lane L reads n' = 4L .. 4L + 3 in each quarter", pl_full[0], pl_one[0]),
            ('Radix 4 + planarize: write', 'work', 'st.shared.v2 per plane (r = 0..3 contiguous)',
             "after the 4-point DFT and W16384^(n' r), into layout 0", pl_full[1], pl_one[1])]
    for s in range(3):
        rows.append((f'Stage {s}: read A', 'work', 'wgmma m64n32k16, A from shared (MN-major descriptor)',
                     f'16 tiles x 2 planes; layout {s}', None, None))
        opt = 'st.b32' if s == 2 else d[f'opt{s}']
        nxt = perms[s + 1] if s < 2 else None
        rows.append((f'Stage {s}: write', 'staging out' if s == 2 else 'work',
                     'st.shared.b32 (half2 re, im)' if s == 2 else (opt + ('.x4' if 'stmatrix' in opt else '')),
                     "natural order X[r + 4 k'], for the TMA store" if s == 2 else f'twiddle, then into layout {s + 1}',
                     stage_writes(s, perms[s], nxt, d['src_out'], opt),
                     stage_writes(s, perms[s], nxt, d['src_out'], opt, sample=True)))
    out_tma = [[(saddr(d['src_out'], n), 16) for n in range(32 * j, 32 * j + 32, 4)] for j in range(N // 32)]
    rows.append(('Store', 'staging out', 'TMA tensor store (5-dim box)', 'shared -> global, natural order', out_tma, out_tma))
    rep = []
    for name, buf, instr, note, full, one in rows:
        st = dict(name=name, buffer=buf, instr=instr, note=note)
        if full is None:
            st.update(wavefronts=None, ideal=None, bytes=N * 4, phases=[])
        else:
            got, ide = cost(full)
            st.update(wavefronts=got, ideal=ide, bytes=sum(n for p in full for _, n in p),
                      phases=[[[a, n] for a, n in p] for p in one[:16]])
        rep.append(st)
    return rep


SLOT = ['m0', 'm1', 'm2', 'm3', 'm4', 'm5', 't0', 't1', 't2', 't3']
NAMES = [('n0', 'n1'), ('K0', 'n0'), ('K1', 'K0')]


def layout_table(s, perm):
    d0, d1 = NAMES[s]
    lab = [f'{d0}.{i}' for i in range(4)] + [f'{d1}.{i}' for i in range(4)] + ['r.0', 'r.1']
    return [dict(bit=lab[i], slot=SLOT[perm[i]]) for i in range(ROWBITS)]


# The design found by search(): radix 4 writes r into m0, m1 (mode 'r'), stage 0 stores with
# stmatrix.trans, stages 1 and 2 with st.b32, the output through a 5-dim TMA store box.
DESIGN = dict(mode='r', perm0=(6, 7, 2, 3, 4, 5, 8, 9, 0, 1), perm1=(3, 4, 5, 6, 7, 8, 2, 9, 0, 1),
              perm2=(0, 3, 4, 5, 6, 7, 8, 9, 1, 2), opt0='stmatrix.trans', opt1='st.b32', src_in=LINEBITS,
              src_out=[11, 12, 6, 7, 8, 9, 10, 5, 13], out_dims=[[11, 12], [6, 7, 8, 9, 10], [5], [13]])


if __name__ == '__main__':
    t0 = time.time()
    d = DESIGN
    if '--search' in sys.argv:
        d = search()
        if d is None:
            raise SystemExit('no conflict-free design found')
        print(f'search {time.time() - t0:.1f} s:', d)
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, N) + 1j * rng.uniform(-1, 1, N)
    x = np.float16(x.real).astype(float) + 1j * np.float16(x.imag).astype(float)
    ref = np.fft.fft(x)
    t = time.time()
    e = np.linalg.norm(simulate(d, x) - ref) / np.linalg.norm(ref)
    eh = np.linalg.norm(simulate(d, x, f16=True) - ref) / np.linalg.norm(ref)
    fl = np.float16(ref.real).astype(float) + 1j * np.float16(ref.imag).astype(float)
    ef = np.linalg.norm(fl - ref) / np.linalg.norm(ref)
    print(f'end-to-end: exact {e:.2e}, f16 storage {eh:.2e}, f16 floor {ef:.2e} ({time.time() - t:.1f} s)')
    t = time.time()
    rep = full_report(d)
    for r in rep:
        print(f"{r['name']:28s} {r['instr']:48s} wavefronts {r['wavefronts']} / ideal {r['ideal']}")
    print(f'bank check {time.time() - t:.1f} s, total {time.time() - t0:.1f} s')
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataflow16k.json'), 'w') as f:
        json.dump(dict(design={k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()},
                       steps=rep, errors=dict(exact=e, f16=eh, floor=ef),
                       layouts=[layout_table(s, p) for s, p in enumerate([d['perm0'], d['perm1'], d['perm2']])],
                       out_dims=d['out_dims'], options=[d['opt0'], d['opt1'], 'st.b32'], plane_bytes=PLANE,
                       buffer_bytes=N * 4), f)
