"""Dataflow of the N = 32768 kernel as two 16K FFTs (decimation in time), a cluster of 2 CTAs.

Planning model, no CUDA; built on dataflow16k.py (its layouts, stages, search and bank counter).

NOT the kernel in src/: built and measured (git commit 5027f42, H100, batch 2048), correct (5.0e-4
against cuFFT Z2Z) but 1,510 GB/s against 1,730 GB/s of the exchange design (dataflow32k.py) -
18,680 against 16,840 clocks per signal and CTA. It halves the SM-to-SM traffic (32 KB), but pays
for it with the work buffer as the output staging (the next front waits ~1,830 clocks for the TMA
store to read it), the combine pass (~1,660) and the 128 KB multicast input slowing the stages; the
32 KB remote half of stage 2 still drains at ~19 B / clock (~4,000 clocks with its sync).

  N = 2 x 16384, n = 2 m + p:  F_p = FFT16384(x[2 m + p])  (p = 0, 1)
      X[k' + 16384 b] = F_0[k'] + (-1)^b W32768^k' F_1[k']          k' = 0 .. 16383, b = 0, 1
  CTA c of the cluster computes F_c, with the 16K kernel's radix 4 and 3 stages, unchanged but for
  where the radix 4 reads its input and where stage 2 writes its output:
    load      the signal in 2 contiguous halves (64 KB each): CTA h's producer issues half h as the
              16K load box, multicast to both CTAs (slot h of both). DRAM reads each byte once.
    front     the 16K radix 4 on z[m] = x[2 m + c]: z[n' + 4096 n3] = x[2 n' + 8192 n3 + c], slot
              n3 >> 1, index (2 n' + 8192 (n3 & 1) + c) & 16383 - every other word: read with
              contiguous loads (2 or 1 useful values per lane and load; see front_reads())
    stages    0, 1, 2 of dataflow16k on F_c; stage 2's output F_c[k'], k' = r + 4 (K0 + 16 K1 + 256 K2),
              goes to CTA t = k' >> 13 (= K2 >> 3 = the st.b32's column block cb): locally for t = c,
              into the peer's work buffer for t = 1 - c, at the element (b = c, j = k' % 8192) of the
              combine order (below)
    combine   CTA t, j = 0 .. 8191, k' = 8192 t + j: X[k' + 16384 b] from F_0[k'] and F_1[k'], in
              place (X for b at the place of F_b), twiddle W32768^k' by recurrence
    store     CTA t: X[8192 t + j + 16384 b] for all j, b: one TMA box; dim 0 = j bits 0-4 (128 B
              rows), ranges of j bits 5-12 (the one with bit 12 continues with bit 13 = t: box
              coordinate t 2^len), and (b, signal) as one dimension (bit 14 and up: box 2 at 2 s)
  Memory as fft16k: 2 slots (the whole signal now), work 64 KB (also the combine buffer: F_0 and
  F_1 of CTA t's 8192 k'), B 4 KB. The next signal's load runs during the stages, as in 16K.
  The SM-to-SM traffic: stage 2's 32 KB per CTA and signal (half of the exchange design's 64 KB).

  Synchronization (check_schedule()):
    empty[h]  in CTA h, 2 arrivals (both CTAs' fronts have read slot h)
    full[h]   each CTA's own, armed by its producer (64 KB), completed by the multicast of half h
    W         after stage 2's wgmma: my work buffer is free (the peer may write its F into it)
    B         after stage 2's writes: the peer's part of my combine buffer is complete
    work      the next front writes the work buffer only after the store has read it

Run:  python dataflow32k_dit.py            checks DESIGN_DIT (numbers, banks, schedule)
      python dataflow32k_dit.py --search   searches layout 2, the stage 1 store and the store order
"""
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataflow_model import wavefronts, cost  # noqa: E402
import dataflow16k as d16  # noqa: E402

N = 32768
HALF = 16384
LINEBITS = d16.LINEBITS
saddr, waddr, unplace, row0 = d16.saddr, d16.waddr, d16.unplace, d16.row0


# ---------------------------------------------------------------- index maps
def z_source(c, m):
    """CTA c's input z[m] = x[2 m + c] -> (slot h, slot index)"""
    n = 2 * m + c
    return n >> 14, n & (HALF - 1)


def stage2_target(row, c):
    """stage 2 element (row (K1, K0, r), output digit c = K2) of F -> (target CTA t, j)"""
    k1, k0, r = row & 15, (row >> 4) & 15, row >> 8
    kp = r + 4 * (k0 + 16 * k1 + 256 * c)
    return kp >> 13, kp & 8191


def caddr(order, b, j):
    """byte offset in the combine buffer (the work buffer) of element (b, j): 128 B rows of j bits
    0-4 (128 B swizzle), the rows in the order `order` of j bits 5-12; b at 32 KB"""
    line = 0
    for i, bit in enumerate(order):
        line |= ((j >> bit) & 1) << i
    return b * 32768 + line * 128 + ((((j >> 2) & 7) ^ (line & 7)) << 4) + (j & 3) * 4


def store_ranges():
    """orders of j bits 5-12 a store box makes: <= 3 ranges of contiguous bits in any order (dim 0,
    the ranges, (b, signal): <= 5 dims); the range with bit 12 continues with t (bit 13)"""
    bits = list(range(5, 13))
    out = []
    for cuts in itertools.product([0, 1], repeat=len(bits) - 1):
        ranges, cur = [], [bits[0]]
        for b, c in zip(bits[1:], cuts):
            if c:
                ranges.append(cur)
                cur = [b]
            else:
                cur.append(b)
        ranges.append(cur)
        if len(ranges) > 3:
            continue
        for order in itertools.permutations(ranges):
            out.append(([b for r in order for b in r], [list(r) for r in order]))
    return out


# ---------------------------------------------------------------- shared memory phases
def front_reads(mode, sample=False):
    """the radix 4's reads of every other word. Modes (a lane's n' and its loads per n3):
      'v4'      ld.shared.v4 of 4 contiguous words (x[4 L' .. + 3], 2 useful): lane L, step it, load
                l (0, 1): n' = 2 (L + 32 (2 it + l)) + {0, 1}; 512 contiguous bytes per instruction
      'v2'      ld.shared.v2 of 2 words (1 useful): n' = L + 32 it
      'strided' 16K's lane pattern n' = 4 L + {0 .. 3} (2 x ld.shared.v4, 16 B every 32 B)
    -> (phases, the n' of each lane per step: {step: [n' list per lane]})"""
    phases, lanes_np = [], {}
    if mode == 'v4':
        steps = 4096 // 128
        for it in range(1 if sample else steps):
            for n3 in range(4):
                for l in range(2):
                    ph = []
                    for lane in range(32):
                        base = 2 * (lane + 32 * (2 * it + l))
                        h, i = z_source(0, base + 4096 * n3)   # c = 0: words 2 n' .. 2 n' + 3
                        ph.append((saddr(LINEBITS, i & ~3), 16))
                    phases.append(ph)
            lanes_np[it] = [[2 * (lane + 32 * (2 * it + l)) + e for l in range(2) for e in range(2)] for lane in range(32)]
    elif mode == 'v2':
        for it in range(1 if sample else 4096 // 32):
            for n3 in range(4):
                ph = []
                for lane in range(32):
                    h, i = z_source(0, lane + 32 * it + 4096 * n3)
                    ph.append((saddr(LINEBITS, i), 8))
                phases.append(ph)
            lanes_np[it] = [[lane + 32 * it] for lane in range(32)]
    else:
        for it in range(1 if sample else 4096 // 128):
            for n3 in range(4):
                for half in range(2):
                    ph = []
                    for lane in range(32):
                        h, i = z_source(0, 4 * (lane + 32 * it) + 2 * half + 4096 * n3)
                        ph.append((saddr(LINEBITS, i), 16))
                    phases.append(ph)
            lanes_np[it] = [[4 * (lane + 32 * it) + e for e in range(4)] for lane in range(32)]
    return phases, lanes_np


def front_writes(perm0, lanes_np):
    """after the radix 4: per n' of a lane and plane, r = 0..3 contiguous (8 B), as fft16k"""
    out = []
    for it, lanes in lanes_np.items():
        for e in range(len(lanes[0])):
            for u in range(2):
                ph = []
                for lane in range(32):
                    n = lanes[lane][e]
                    addrs = [waddr(perm0, u, row0(n, r), n >> 8) for r in range(4)]
                    assert addrs[0] % 8 == 0 and all(addrs[j] == addrs[0] + 2 * j for j in range(4))
                    ph.append((addrs[0], 8))
                out.append(ph)
    return out


def stage2_writes(perm2, order, sample=False):
    """stage 2's st.b32 (half2 re, im) into the combine buffer (b = the writer, here 0: the bank
    pattern does not depend on b), {target: phases}; None if an instruction targets both CTAs"""
    out = {0: [], 1: []}
    for t in range(1 if sample else 16):
        for w in range(1 if sample else 4):
            for h in range(2):
                for cb in range(2):
                    for e in range(2):
                        ph, targets = [], set()
                        for lane in range(32):
                            g, q = lane >> 2, lane & 3
                            row = unplace(perm2, 16 * w + 8 * h + g, t)
                            tgt, j = stage2_target(row, 8 * cb + 2 * q + e)
                            targets.add(tgt)
                            ph.append((caddr(order, 0, j), 4))
                        if len(targets) != 1:
                            return None
                        out[targets.pop()].append(ph)
    return out


def combine_phases(order, sample=False):
    """the combine: lane L of step it, j = 4 (L + 32 it) .. + 3: ld.shared.v4 of F_0 and F_1, the
    same for X (st.shared.v4)"""
    out = []
    for it in range(1 if sample else 8192 // 128):
        for b in range(2):
            out.append([(caddr(order, b, 4 * (lane + 32 * it)), 16) for lane in range(32)])
    return out


def ideal(phases):
    return all(wavefronts(p)[0] == wavefronts(p)[1] for p in phases)


def search():
    """layout 2 (and the stage 1 store that writes it) and the store order: stage 1 and stage 2
    writes and the combine free of bank conflicts; layouts 0, 1 and stage 0 as fft16k"""
    found = []
    perm1 = d16.DESIGN['perm1']
    orders = store_ranges()
    for opt1 in ('st.b32', 'stmatrix.trans', 'stmatrix'):
        for perm2 in d16.candidates_next(1, perm1, opt1):
            if not ideal(d16.stage_writes(1, perm1, perm2, None, opt1, sample=True) or [[(0, 4)] * 33]):
                continue
            for order, ranges in orders:
                w = stage2_writes(perm2, order, sample=True)
                if w is None or not ideal(w[0]) or not ideal(w[1]):
                    continue
                if not ideal(combine_phases(order, sample=True)):
                    continue
                found.append(dict(opt1=opt1, perm2=tuple(perm2), order=order, ranges=ranges))
    return found


# ---------------------------------------------------------------- the schedule
def check_schedule(signals=4):
    """Happens-before of the protocol, 2 CTAs, a few signals: every pair of conflicting accesses
    to a buffer is ordered. Buffers: ('slot', cta, h) - both slots hold one signal; ('work', cta,
    part): part 'own' = tiles / F_own / X, the stages' buffer; 'peer' = the half the peer writes."""
    E = {}

    def edge(a, b):
        E.setdefault(b, set()).add(a)

    for d in range(2):
        p = 1 - d
        for i in range(signals):
            ev = lambda n, ii=i, dd=d: (dd, ii, n)  # noqa: E731
            # loads: CTA h issues half h into both CTAs' slot h after both fronts of i - 1 read it
            for h in range(2):
                if i >= 1:
                    edge((d, i - 1, 'front'), (h, i, f'load{h}'))
                    edge((p, i - 1, 'front'), (h, i, f'load{h}'))
            edge((0, i, 'load0'), ev('front'))
            edge((1, i, 'load1'), ev('front'))
            if i >= 1:
                edge((d, i - 1, 'store_read'), ev('front'))    # thread T, then the consumer barrier
                edge((d, i - 1, 'combine'), ev('front'))
            edge(ev('front'), ev('stages'))
            edge(ev('stages'), ev('mma2'))
            edge(ev('mma2'), ev('W_arrive'))
            edge(ev('mma2'), ev('write2_local'))
            edge(ev('write2_local'), ev('W_wait'))
            edge((p, i, 'W_arrive'), ev('W_wait'))
            edge(ev('W_wait'), ev('write2_remote'))
            edge(ev('write2_remote'), ev('B_arrive'))
            edge(ev('B_arrive'), ev('B_wait'))
            edge((p, i, 'B_arrive'), ev('B_wait'))
            edge(ev('B_wait'), ev('combine'))
            edge(ev('combine'), ev('store'))
            edge(ev('store'), ev('store_read'))

    memo = {}

    def before(a, b):
        key = (a, b)
        if key not in memo:
            memo[key] = any(x == a or before(a, x) for x in E.get(b, ()))
        return memo[key]

    acc = []
    for d in range(2):
        p = 1 - d
        for i in range(signals):
            for h in range(2):
                acc.append(((h, i, f'load{h}'), ('slot', d, h), 'W'))      # the multicast into CTA d
                acc.append(((d, i, 'front'), ('slot', d, h), 'R'))
            acc += [((d, i, 'front'), ('work', d, 'own'), 'W'), ((d, i, 'front'), ('work', d, 'peer'), 'W'),
                    ((d, i, 'stages'), ('work', d, 'own'), 'W'), ((d, i, 'stages'), ('work', d, 'peer'), 'W'),
                    ((d, i, 'mma2'), ('work', d, 'own'), 'R'), ((d, i, 'mma2'), ('work', d, 'peer'), 'R'),
                    ((d, i, 'write2_local'), ('work', d, 'own'), 'W'),
                    ((d, i, 'write2_remote'), ('work', p, 'peer'), 'W'),
                    ((d, i, 'combine'), ('work', d, 'own'), 'W'), ((d, i, 'combine'), ('work', d, 'peer'), 'W'),
                    ((d, i, 'store'), ('work', d, 'own'), 'R'), ((d, i, 'store'), ('work', d, 'peer'), 'R'),
                    ((d, i, 'store_read'), ('work', d, 'own'), 'R'), ((d, i, 'store_read'), ('work', d, 'peer'), 'R')]
    rank = {'load0': 0, 'load1': 0, 'front': 1, 'stages': 2, 'mma2': 3, 'write2_local': 4, 'write2_remote': 4,
            'combine': 5, 'store': 6, 'store_read': 6}
    order = lambda a: (a[0][1], rank[a[0][2]])  # noqa: E731
    bad = []
    for a, b in itertools.combinations(acc, 2):
        if a[1] != b[1] or ('R' == a[2] == b[2]) or a[0] == b[0]:
            continue
        x, y = (a, b) if order(a) <= order(b) else (b, a)
        if order(x) == order(y):
            continue
        if not before(x[0], y[0]):
            bad.append((x, y))
    return bad


# ---------------------------------------------------------------- numeric check
def simulate(d, x, f16=False):
    """both CTAs: F_c by the 16K dataflow on z = x[2 m + c] (layouts of d), stage 2 into the
    combine buffers, the combine in place, the stores"""
    rnd = (lambda v: np.float16(v).astype(np.float64)) if f16 else (lambda v: np.asarray(v, dtype=np.float64))
    xs = rnd(x.real) + 1j * rnd(x.imag)
    perms = [d16.DESIGN['perm0'], d16.DESIGN['perm1'], d['perm2']]
    B = d16.g16_planar()
    comb = [{}, {}]
    for c in range(2):
        z = xs[c::2]
        npr = np.arange(4096)
        W4 = np.exp(-2j * np.pi * np.outer(np.arange(4), np.arange(4)) / 4)
        y = (W4 @ np.stack([z[npr + 4096 * n3] for n3 in range(4)])) * \
            np.exp(-2j * np.pi * (np.outer(np.arange(4), npr) % HALF) / HALF)
        wk = {}
        for r in range(4):
            for n in range(4096):
                wk[waddr(perms[0], 0, row0(n, r), n >> 8)] = float(rnd(y[r, n].real))
                wk[waddr(perms[0], 1, row0(n, r), n >> 8)] = float(rnd(y[r, n].imag))
        for s in range(3):
            perm = perms[s]
            new = {}
            for t in range(16):
                A = np.zeros((64, 32))
                for m in range(64):
                    row = unplace(perm, m, t)
                    for u in range(2):
                        for a in range(16):
                            A[m, 16 * u + a] = wk[waddr(perm, u, row, a)]
                D = A @ B
                for m in range(64):
                    row = unplace(perm, m, t)
                    d0, d1 = row & 15, (row >> 4) & 15
                    yv = D[m, :16] + 1j * D[m, 16:]
                    cc = np.arange(16)
                    if s == 0:
                        yv = yv * np.exp(-2j * np.pi * (d1 * cc % 256) / 256)
                    elif s == 1:
                        yv = yv * np.exp(-2j * np.pi * (d1 * (d0 + 16 * cc) % 4096) / 4096)
                    for k in range(16):
                        if s < 2:
                            rn, an = d16.next_row(s, row, k)
                            new[waddr(perms[s + 1], 0, rn, an)] = float(rnd(yv[k].real))
                            new[waddr(perms[s + 1], 1, rn, an)] = float(rnd(yv[k].imag))
                        else:
                            tgt, j = stage2_target(row, k)
                            a0 = caddr(d['order'], c, j)
                            assert a0 not in comb[tgt]
                            comb[tgt][a0] = complex(float(rnd(yv[k].real)), float(rnd(yv[k].imag)))
            wk = new
    X = np.zeros(N, dtype=complex)
    for t in range(2):
        for j in range(8192):
            kp = 8192 * t + j
            f0, f1 = comb[t][caddr(d['order'], 0, j)], comb[t][caddr(d['order'], 1, j)]
            tw = np.exp(-2j * np.pi * kp / N) * f1
            X[kp], X[kp + HALF] = f0 + tw, f0 - tw
    return X


def full_report(d, mode):
    perms = [d16.DESIGN['perm0'], d16.DESIGN['perm1'], d['perm2']]
    rows = []

    def add(name, instr, phases):
        got, ide = cost(phases)
        rows.append(dict(name=name, instr=instr, wavefronts=got, ideal=ide))

    rd, lanes = front_reads(mode)
    add('Front: read', f'ld.shared ({mode})', rd)
    add('Front: write', 'st.shared.v2 per plane', front_writes(perms[0], lanes))
    add('Stage 0: write', 'stmatrix.trans', d16.stage_writes(0, perms[0], perms[1], None, 'stmatrix.trans'))
    add('Stage 1: write', d['opt1'], d16.stage_writes(1, perms[1], perms[2], None, d['opt1']))
    w = stage2_writes(perms[2], d['order'])
    add('Stage 2: write, local', 'st.shared.b32', w[0])
    add('Stage 2: write, remote', 'st.shared::cluster.b32', w[1])
    add('Combine: read / write', 'ld / st.shared.v4', combine_phases(d['order']))
    return rows


# The 16K layouts and stores unchanged (the first of the 20 designs search() finds): in a stage 2
# instruction the lanes vary r (j bits 0, 1: the word), K1 bit 0 (m0: j bit 6) and K2 bits 1, 2
# (q: j bits 11, 12), so the chunk (line bits 0-2, swizzle) needs j bits 11, 12, 6: the ranges
# [11, 12], [6 .. 10], [5] - with dim 0 and (b, signal) a 5-dim store box {32, 4, 32, 2, 2}.
# The front reads with the 16K lane pattern (n' = 4 L .. 4 L + 3, two ld.shared.v4 per n3 of which
# every other word is used): free of conflicts, the swizzle puts every second line's chunks on the
# free banks.
DESIGN_DIT = dict(perm2=d16.DESIGN['perm2'], opt1='st.b32', order=[11, 12, 6, 7, 8, 9, 10, 5],
                  ranges=[[11, 12], [6, 7, 8, 9, 10], [5]], front='strided')


if __name__ == '__main__':
    t0 = time.time()
    d = dict(DESIGN_DIT)
    if '--search' in sys.argv:
        found = search()
        print(f'designs (layout 2, stage 1 store, store order): {len(found)} ({time.time() - t0:.1f} s)')
        for f in found[:12]:
            print('  ', f)
        for mode in ('v4', 'v2', 'strided'):
            rd, lanes = front_reads(mode, sample=True)
            print(f'front reads {mode:8s}: ideal {ideal(rd)}, writes ideal '
                  f'{ideal(front_writes(d16.DESIGN["perm0"], lanes))}')
    bad = check_schedule()
    print(f'schedule: {len(bad)} unordered conflicting accesses' + (f', e.g. {bad[:2]}' if bad else ''))
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, N) + 1j * rng.uniform(-1, 1, N)
    x = np.float16(x.real).astype(float) + 1j * np.float16(x.imag).astype(float)
    ref = np.fft.fft(x)
    e = np.linalg.norm(simulate(d, x) - ref) / np.linalg.norm(ref)
    eh = np.linalg.norm(simulate(d, x, f16=True) - ref) / np.linalg.norm(ref)
    print(f'end-to-end: exact {e:.2e}, f16 storage {eh:.2e}')
    rep = full_report(d, d['front'])
    for r in rep:
        print(f"{r['name']:24s} {r['instr']:26s} wavefronts {r['wavefronts']} / ideal {r['ideal']}")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataflow32k_dit.json'), 'w') as f:
        json.dump(dict(design={k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}, steps=rep,
                       errors=dict(exact=e, f16=eh), schedule_violations=len(bad)), f)
    print(f'total {time.time() - t0:.1f} s')
