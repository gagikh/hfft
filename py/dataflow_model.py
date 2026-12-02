"""Shared-memory dataflow of the planned radix-16 kernel, N = 4096: layouts, bank conflicts, correctness.

Planning model, no CUDA. One signal, one consumer warpgroup (4 warps, 128 threads).

Steps and buffers (each buffer 16 KB):
  load       TMA: global (interleaved re/im, natural order) -> staging_in (128 B swizzle)
  planarize  ld.shared.v4 from staging_in -> work, planar (RE plane 8 KB, IM plane 8 KB), layout 0
  stage s    A from work via wgmma descriptor (MN-major, 128 B swizzle atoms), B = DFT16 (planar 32 x 32),
             then twiddle and write the outputs into layout s+1 (in place: all four tiles are read
             before anything is written)
  stage 2    writes (re, im) pairs into staging_out, natural order of k
  store      TMA: staging_out -> global

Index digits: n = n0 + 16 n1 + 256 n2 (input), k = k0 + 16 k1 + 256 k2 (output).
  stage 0: rows (n0, n1), transforms n2 -> k0, then twiddle W256^(n1 k0)
  stage 1: rows (k0, n0), transforms n1 -> k1, then twiddle W4096^(n0 (k0 + 16 k1))
  stage 2: rows (k1, k0), transforms n0 -> k2
  (X[k] = sum_n0 W4096^(n0 k0) W256^(n0 k1) W16^(n0 k2) sum_n1 W256^(n1 k0) W16^(n1 k1) sum_n2 W16^(n2 k0) x[n])

Working layout s (planar, the canonical wgmma MN-major SW128 atom for 16-bit data: 64 M x 8 K,
M contiguous, 128 B per K row, 16 B chunk index XOR (K row % 8)):
  a row is 8 bits (digit0 = bits 0-3, digit1 = bits 4-7); a permutation P_s puts each bit into one
  of 8 slots: m0..m5 (row inside a 64-row tile) and t0, t1 (tile 0..3). Element (plane u, row, a):
    byte = u 8192 + t 2048 + (a / 8) 1024 + (a % 8) 128 + (((m / 8) ^ (a % 8)) 16) + (m % 8) 2
Staging layouts (interleaved complex, 4 B): complex index i at
    byte = line 128 + ((((i >> 2) & 7) ^ (line & 7)) 16) + (i & 3) 4,  line = bits 5..11 of i, permuted;
  the permutation must be a concatenation of contiguous bit ranges (a TMA tensor map of <= 5 dims).

Bank model: an instruction (or ldmatrix/stmatrix matrix phase) needs as many shared-memory
wavefronts as the largest number of distinct 4-byte words it touches in one bank; ideal =
bytes / 128.

Run:  python dataflow_model.py            checks DESIGN (end to end, all banks), writes dataflow_model.json
      python dataflow_model.py --search   searches for a design first
"""
import itertools
import json
import os

import numpy as np

R = 16
N = 4096
PLANE = 8192


# ---------------------------------------------------------------- banks
def wavefronts(acc):
    """acc: list of (byte address, bytes). -> (wavefronts needed, ideal)"""
    banks = {}
    total = 0
    for a, n in acc:
        total += n
        for w in range(a // 4, (a + n - 1) // 4 + 1):
            banks.setdefault(w % 32, set()).add(w)
    return max(len(s) for s in banks.values()), -(-total // 128)


# ---------------------------------------------------------------- working layouts
def place(perm, row):
    m = t = 0
    for i in range(8):
        b = (row >> i) & 1
        s = perm[i]
        if s < 6:
            m |= b << s
        else:
            t |= b << (s - 6)
    return m, t


def unplace(perm, m, t):
    row = 0
    for i in range(8):
        s = perm[i]
        b = (m >> s) & 1 if s < 6 else (t >> (s - 6)) & 1
        row |= b << i
    return row


def waddr(perm, u, row, a):
    m, t = place(perm, row)
    ka = a & 7
    return u * PLANE + t * 2048 + (a >> 3) * 1024 + ka * 128 + (((m >> 3) ^ ka) << 4) + (m & 7) * 2


# ---------------------------------------------------------------- staging layouts (TMA)
def tma_perms():
    """Line-bit orders of a TMA box: k bits 5..11 cut into contiguous ranges, ranges in any order,
    at most 4 ranges (dim 0 is the 128 B line itself). Returns list of (src bits for line bits 0..6, dims)"""
    out = []
    bits = list(range(5, 12))
    for cuts in itertools.product([0, 1], repeat=6):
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


def saddr(src, i):
    line = 0
    for j, b in enumerate(src):
        line |= ((i >> b) & 1) << j
    return line * 128 + ((((i >> 2) & 7) ^ (line & 7)) << 4) + (i & 3) * 4


# ---------------------------------------------------------------- stage digit bookkeeping
def next_row(s, row, c):
    """stage s element (row, output digit c) -> (row', a') of layout s+1, or k (output index) for s = 2"""
    lo, hi = row & 15, row >> 4
    if s == 0:   # row (n0, n1), c = k0 -> row' (k0, n0), a' = n1
        return c | (lo << 4), hi
    if s == 1:   # row (k0, n0), c = k1 -> row' (k1, k0), a' = n0
        return c | (lo << 4), hi
    return hi + 16 * lo + 256 * c  # row (k1, k0), c = k2 -> k


def frag(w, lane, i):
    """D fragment of wgmma m64n32: register i of (warp w, lane) -> (m, n)"""
    return 16 * w + (lane >> 2) + 8 * ((i >> 1) & 1), 8 * (i >> 2) + 2 * (lane & 3) + (i & 1)


# ---------------------------------------------------------------- write instructions of a stage
def stage_writes(s, perm, perm_next, src_out, option, sample=False):
    """All shared-memory accesses of the stage-s write, grouped by instruction phase.
    option: 'stmatrix' | 'stmatrix.trans' | 'st.b32'. Returns list of phases (list of (addr, bytes))
    or None if the option cannot be used with these layouts (data not contiguous where needed).
    sample=True: tile 0, warp 0 only. Every address is an XOR-linear function of the index bits, so the
    phases of other tiles and warps are XOR-translates of these and have the same bank conflicts."""
    def addr(row, c, v):
        if s == 2:
            return saddr(src_out, next_row(2, row, c)) + 2 * v
        rn, an = next_row(s, row, c)
        return waddr(perm_next, v, rn, an)

    phases = []
    for t in range(1 if sample else 4):
        for w in range(1 if sample else 4):
            rows = lambda h, g: unplace(perm, 16 * w + 8 * h + g, t)
            if s == 2:   # pack (re, im) of one c into a half2, one st.b32 per lane
                if option != 'st.b32':
                    return None
                for h in range(2):
                    for j in range(2):
                        for e in range(2):
                            ph = []
                            for lane in range(32):
                                g, q = lane >> 2, lane & 3
                                c = 8 * j + 2 * q + e
                                a0 = addr(rows(h, g), c, 0)
                                if addr(rows(h, g), c, 1) != a0 + 2:
                                    return None
                                ph.append((a0, 4))
                            phases.append(ph)
                continue
            for h in range(2):
                for v in range(2):
                    for cb in (0, 8):
                        if option == 'stmatrix':        # stored row: row g, c = cb .. cb + 7
                            ph = []
                            for g in range(8):
                                base = addr(rows(h, g), cb, v)
                                if any(addr(rows(h, g), cb + j, v) != base + 2 * j for j in range(8)) or base % 16:
                                    return None
                                ph.append((base, 16))
                            phases.append(ph)
                        elif option == 'stmatrix.trans':  # stored row: column c, rows g = 0 .. 7
                            ph = []
                            for j in range(8):
                                base = addr(rows(h, 0), cb + j, v)
                                if any(addr(rows(h, g), cb + j, v) != base + 2 * g for g in range(8)) or base % 16:
                                    return None
                                ph.append((base, 16))
                            phases.append(ph)
                        else:                              # st.b32: pairs (c, c + 1), one per lane
                            if cb == 8:
                                continue
                            for jj in range(2):
                                ph = []
                                for lane in range(32):
                                    g, q = lane >> 2, lane & 3
                                    c = 8 * jj + 2 * q
                                    base = addr(rows(h, g), c, v)
                                    if addr(rows(h, g), c + 1, v) != base + 2 or base % 4:
                                        return None
                                    ph.append((base, 4))
                                phases.append(ph)
    return phases


def planarize_phases(src_in, perm0, sample=False):
    """ld.shared.v4 (4 complex) from staging_in, then 2 x st.shared.v2 (4 halfs per plane) into layout 0.
    Lane L of instruction it handles n = 4 (L + 32 it). Returns (read phases, write phases) or None"""
    reads, writes = [], []
    for it in range(1 if sample else N // 128):
        rd, wr = [], []
        for lane in range(32):
            n = 4 * (lane + 32 * it)
            rd.append((saddr(src_in, n), 16))
            for u in range(2):
                base = waddr(perm0, u, (n & 15) | (((n >> 4) & 15) << 4), n >> 8)
                if any(waddr(perm0, u, ((n + j) & 15) | ((((n + j) >> 4) & 15) << 4), (n + j) >> 8) != base + 2 * j
                       for j in range(4)) or base % 8:
                    return None
                wr.append((base, 8))
        reads.append(rd)
        writes.append(wr[0::2] + wr[1::2])   # one instruction per plane
    # split the write list per plane into two instructions of 32 lanes
    wphases = []
    for wr in writes:
        wphases += [wr[:32], wr[32:]]
    return reads, wphases


def cost(phases):
    got = ideal = 0
    for ph in phases:
        a, b = wavefronts(ph)
        got += a
        ideal += b
    return got, ideal


# ---------------------------------------------------------------- search
def perms_with(fixed):
    """permutations of 8 row bits into slots, with fixed {row bit: slot}"""
    free_bits = [b for b in range(8) if b not in fixed]
    free_slots = [s for s in range(8) if s not in fixed.values()]
    for p in itertools.permutations(free_slots):
        perm = [0] * 8
        for b, s in fixed.items():
            perm[b] = s
        for b, s in zip(free_bits, p):
            perm[b] = s
        yield tuple(perm)


def candidates_next(s, perm, option):
    """layouts for stage s+1 that make the option's stores contiguous"""
    # row' bits 0-3 = c (output digit), bits 4-7 = digit0 of the current row
    if option == 'stmatrix':      # c bits 0..2 -> m0..m2
        return perms_with({0: 0, 1: 1, 2: 2})
    if option == 'st.b32':        # c bit 0 -> m0
        return perms_with({0: 0})
    # stmatrix.trans: the row bits that g (m0..m2 of this stage) runs through -> m0..m2 of the next
    fixed = {}
    for k in range(3):
        b = perm.index(k)          # current row bit in slot m_k
        if b >= 4:                 # digit1 of the row becomes the next transform digit: impossible
            return iter(())
        fixed[4 + b] = k           # current digit0 bit b is next row bit 4 + b
    return perms_with(fixed)


def search(max_solutions=1):
    """Depth-first search for layouts where every step is free of bank conflicts.
    Order matters: stage 2 writes (re, im) pairs as st.b32 into natural order of k, and a warp's
    32 lanes hit 32 banks only if its 8 rows g run through the lowest bits of k (k0 bits 0-2).
    That holds when stage 0 stores with plain stmatrix (k0 bits 0-2 -> m0..m2 of layout 1) and
    stage 1 with stmatrix.trans (those row bits stay in m0..m2 of layout 2), so that branch is
    tried first; the others are exhausted only if it fails."""
    src_id = list(range(5, 12))
    outs = tma_perms()
    found = []
    ok = lambda ph: ph is not None and cost(ph)[0] == cost(ph)[1]
    for perm0 in perms_with({0: 0, 1: 1}):
        pl = planarize_phases(src_id, perm0, sample=True)
        if pl is None or not ok(pl[0]) or not ok(pl[1]):
            continue
        for o0 in ('stmatrix', 'stmatrix.trans', 'st.b32'):
            for perm1 in candidates_next(0, perm0, o0):
                if not ok(stage_writes(0, perm0, perm1, None, o0, sample=True)):
                    continue
                for o1 in ('stmatrix.trans', 'stmatrix', 'st.b32'):
                    for perm2 in candidates_next(1, perm1, o1):
                        if not ok(stage_writes(1, perm1, perm2, None, o1, sample=True)):
                            continue
                        for src_out, dims in outs:
                            if ok(stage_writes(2, perm2, None, src_out, 'st.b32', sample=True)):
                                found.append(dict(perm0=perm0, perm1=perm1, perm2=perm2, opt0=o0, opt1=o1,
                                                  src_in=src_id, src_out=src_out, out_dims=dims))
                                if len(found) >= max_solutions:
                                    return found
                                break
    return found


# ---------------------------------------------------------------- numeric end-to-end check
def g16_planar(inverse=False):
    sgn = 1.0 if inverse else -1.0
    a = np.arange(R)
    w = np.exp(sgn * 2j * np.pi * np.outer(a, a) / R)
    B = np.zeros((32, 32))
    B[:16, :16], B[16:, :16] = w.real, -w.imag      # K = (u, a), N = (v, c)
    B[:16, 16:], B[16:, 16:] = w.imag, w.real
    return B


def simulate(design, x, f16=False):
    """Moves real numbers through every address of the design; returns X (natural order)"""
    rnd = (lambda v: float(np.float16(v))) if f16 else (lambda v: float(v))
    mem_in, work, mem_out = {}, {}, {}
    src_in, src_out = design['src_in'], design['src_out']
    perms = [design['perm0'], design['perm1'], design['perm2']]
    opts = [design['opt0'], design['opt1'], 'st.b32']
    for n in range(N):                                   # TMA load
        a = saddr(src_in, n)
        mem_in[a], mem_in[a + 2] = rnd(x[n].real), rnd(x[n].imag)
    for n in range(N):                                   # planarize
        a = saddr(src_in, n)
        for u in range(2):
            work[waddr(perms[0], u, (n & 15) | (((n >> 4) & 15) << 4), n >> 8)] = mem_in[a + 2 * u]
    B = g16_planar()
    for s in range(3):
        perm = perms[s]
        D = {}
        for t in range(4):                               # read all tiles first (in place)
            A = np.zeros((64, 32))
            for m in range(64):
                row = unplace(perm, m, t)
                for u in range(2):
                    for a in range(16):
                        A[m, 16 * u + a] = work[waddr(perm, u, row, a)]
            D[t] = A @ B
        new = {}
        for t in range(4):
            for m in range(64):
                row = unplace(perm, m, t)
                lo, hi = row & 15, row >> 4
                for c in range(16):
                    y = D[t][m, c] + 1j * D[t][m, 16 + c]
                    if s == 0:
                        y *= np.exp(-2j * np.pi * (hi * c % 256) / 256)
                    elif s == 1:
                        y *= np.exp(-2j * np.pi * (hi * (lo + 16 * c) % 4096) / 4096)
                    if s < 2:
                        rn, an = next_row(s, row, c)
                        new[waddr(perms[s + 1], 0, rn, an)] = rnd(y.real)
                        new[waddr(perms[s + 1], 1, rn, an)] = rnd(y.imag)
                    else:
                        a = saddr(src_out, next_row(2, row, c))
                        mem_out[a], mem_out[a + 2] = rnd(y.real), rnd(y.imag)
        work = new
    return np.array([mem_out[saddr(src_out, k)] + 1j * mem_out[saddr(src_out, k) + 2] for k in range(N)])


# ---------------------------------------------------------------- report for the page
SLOT = ['m0', 'm1', 'm2', 'm3', 'm4', 'm5', 't0', 't1']
ROWNAMES = [('n0', 'n1'), ('k0', 'n0'), ('k1', 'k0')]


def layout_table(s, perm):
    d0, d1 = ROWNAMES[s]
    return [dict(bit=(f'{d0}.{i}' if i < 4 else f'{d1}.{i - 4}'), slot=SLOT[perm[i]]) for i in range(8)]


def report(design):
    perms = [design['perm0'], design['perm1'], design['perm2']]
    pl_r, pl_w = planarize_phases(design['src_in'], perms[0])
    steps = []

    def add(name, buf, phases, instr, note):
        got, ideal = cost(phases)
        warp0 = phases[:min(len(phases), 16)]
        steps.append(dict(name=name, buffer=buf, instr=instr, note=note, wavefronts=got, ideal=ideal,
                          bytes=sum(n for ph in phases for _, n in ph),
                          phases=[[[a, n] for a, n in ph] for ph in warp0]))

    # TMA load: whole buffer, shown as one phase per 128 B line group
    add('Load', 'staging', [[(saddr(design['src_in'], n), 16) for n in range(32 * j, 32 * j + 32, 4)] for j in range(N // 32)],
        'TMA 2D box (cp.async.bulk.tensor)', 'global -> shared, interleaved, natural order, 128 B swizzle')
    add('Planarize: read', 'staging', pl_r, 'ld.shared.v4 (4 complex per lane)', 'lane L of step i reads n = 4 (L + 32 i)')
    add('Planarize: write', 'work', pl_w, 'st.shared.v2 x 2 (4 re, 4 im per lane)', 'into layout 0, planar')
    for s in range(3):
        # wgmma reads: tile t, plane u -> two 1 KB atoms (hardware, conflict-free by construction)
        rd = []
        for t in range(4):
            for u in range(2):
                for kg in range(2):
                    rd.append([(u * PLANE + t * 2048 + kg * 1024 + r * 128 + ch * 16, 16) for r in range(8) for ch in range(8)][:8])
        steps.append(dict(name=f'Stage {s}: read A', buffer='work', instr='wgmma m64n32k16, A from shared (MN-major descriptor)',
                          note=f'tile t, plane u: two 1 KB swizzle atoms; layout {s}', wavefronts=None, ideal=None,
                          bytes=16384, phases=[[[a, n] for a, n in ph] for ph in rd[:16]]))
        opt = 'st.b32' if s == 2 else design[f'opt{s}']
        ph = stage_writes(s, perms[s], perms[s + 1] if s < 2 else None, design['src_out'], opt)
        add(f'Stage {s}: write', 'staging out' if s == 2 else 'work',
            ph, ('st.shared.b32 (half2 re, im)' if s == 2 else opt + ('.x4' if 'stmatrix' in opt else '')),
            'natural order of k, for the TMA store' if s == 2 else f'twiddle, then into layout {s + 1}')
    add('Store', 'staging out', [[(saddr(design['src_out'], n), 16) for n in range(32 * j, 32 * j + 32, 4)] for j in range(N // 32)],
        'TMA tensor store', 'shared -> global, natural order')
    return dict(steps=steps, layouts=[layout_table(s, p) for s, p in enumerate(perms)],
                staging_in=design['src_in'], staging_out=design['src_out'], out_dims=design['out_dims'],
                options=[design['opt0'], design['opt1'], 'st.b32'])


# The design found by search() (stage 0 stmatrix, stage 1 stmatrix.trans, stage 2 st.b32 into a
# 4-dim TMA store box). Checked in full by verify(); search() is only run with --search.
DESIGN = dict(perm0=(0, 1, 2, 3, 4, 5, 6, 7), perm1=(0, 1, 2, 6, 3, 4, 5, 7), perm2=(3, 4, 5, 6, 0, 1, 2, 7),
              opt0='stmatrix', opt1='stmatrix.trans', src_in=list(range(5, 12)),
              src_out=[11, 9, 10, 5, 6, 7, 8], out_dims=[[11], [9, 10], [5, 6, 7, 8]])


if __name__ == '__main__':
    import sys
    import time
    t0 = time.time()
    d = DESIGN
    if '--search' in sys.argv:
        sols = search(1)
        if not sols:
            raise SystemExit('no conflict-free design found')
        d = sols[0]
        print(f'search: {time.time() - t0:.1f} s', d)
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, N) + 1j * rng.uniform(-1, 1, N)
    x = np.float16(x.real).astype(float) + 1j * np.float16(x.imag).astype(float)
    ref = np.fft.fft(x)
    t = time.time()
    e = np.linalg.norm(simulate(d, x) - ref) / np.linalg.norm(ref)
    eh = np.linalg.norm(simulate(d, x, f16=True) - ref) / np.linalg.norm(ref)
    print(f'end-to-end through the simulated addresses: exact {e:.2e}, f16 storage {eh:.2e} ({time.time() - t:.1f} s)')
    t = time.time()
    rep = report(d)   # full bank check: every tile, warp and instruction
    rep['errors'] = dict(exact=e, f16=eh)
    for st in rep['steps']:
        print(f"{st['name']:18s} {st['instr']:52s} wavefronts {st['wavefronts']} / ideal {st['ideal']}")
    print(f'bank check {time.time() - t:.1f} s, total {time.time() - t0:.1f} s')
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataflow_model.json'), 'w') as f:
        json.dump(dict(design={k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}, **rep), f)
