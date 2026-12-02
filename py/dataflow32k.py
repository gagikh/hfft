"""Dataflow of the planned N = 32768 kernel: a cluster of 2 CTAs per signal, each with half of it.

Planning model, no CUDA; built on dataflow16k.py (its layouts, stages and bank counter).

  N = 8 x 4096, n = n' + 4096 n3 (n3 = 0..7), DIF:
      y[r, n'] = W32768^(n' r) sum_n3 x[n' + 4096 n3] W8^(n3 r)            r = 0..7
      X[r + 8 k'] = FFT4096(y[r, .])[k']
  CTA c of the cluster (c = 0, 1):
    load    x[n' + 4096 n3] for the n' with bit 7 = c, all n3: one 5-dim TMA box {32, 4, 1, 16, 8}
            of the view {32, 4 (n' bits 5, 6), 2 (bit 7), 16 (bits 8-11), 8 x batch (n3, signal)} at
            (0, 0, c, 0, 8 s); slot index i = j | n3 << 11, j = n' bits 0-6, 8-11 (natural order)
    front   radix 8 over n3 + W32768^(n' r), f32: y[r, n'] for its n' and all 8 r; r = 4 d + r_lo
            goes to CTA d's work buffer (layout 0 of dataflow16k with r_lo as r): locally for d = c,
            through distributed shared memory (st.shared::cluster) for d = 1 - c. n' bit 7 is tile
            bit t3 of layout 0, so CTA c's front fills tiles 8 c .. 8 c + 7 of both work buffers:
            in CTA d, warpgroup d's tiles are its own front's, warpgroup 1 - d's the peer's.
    stages  CTA d: the four 4096-point FFTs of r = 4 d .. 4 d + 3, the 3 stages of dataflow16k
    exchange  stage 2 writes X[k], k = r_lo + 4 d + 8 k', into the slot of CTA k >> 14 (= K2 >> 3,
            the column block of the st.b32: one CTA per warp instruction), store order src_out
    store   CTA c: X[16384 c .. + 16383], one 4-dim TMA box (contiguous half)
  The other designs (no exchange: multicast in, 16 B pieces out) were dropped after the probes:
  writing 16 B of each 32 B sector from each CTA runs at 1,258 GB/s (st.global.v4) or 674 GB/s
  (TMA rows of 16 B), against 2,700-2,830 GB/s contiguous.

  Synchronization (check_schedule() checks it): per signal two remote mbarrier arrivals each way
  (thread 0 after the consumer barrier; separate barriers, so no CTA is ever two phases ahead):
    A  after the front's remote writes: the peer's tiles of my warpgroup 1 - d are complete; only
       that warpgroup waits for it before its stage 0 wgmma (warpgroup d starts at once)
    B  after the stage 2 writes (local and remote): the peer's slot is complete, and my work buffer
       has been read by my stage 2 wgmma. Waited lazily: by thread 0 just before the TMA store,
       which it issues at the next signal's remote front writes, where everyone waits for B anyway
       (the local front writes go first).
  slot release: consumer 0 after the store of the previous signal has read its slot (bulk
  wait_group.read), after the next front, as in 16K.

Run:  python dataflow32k.py            checks DESIGN32 end to end, all banks and the schedule
      python dataflow32k.py --search   searches the stage 2 store order first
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
LINEBITS = d16.LINEBITS   # slot index bits 5..13
saddr, waddr, unplace, row0 = d16.saddr, d16.waddr, d16.unplace, d16.row0


# ---------------------------------------------------------------- index maps
def nprime(c, j):
    """CTA c's local n' index j (n' bits 0-6, 8-11) -> n' (bit 7 = c)"""
    return (j & 127) | (c << 7) | ((j >> 7) << 8)


def load_global(c, i):
    """slot index i of CTA c -> global n"""
    return nprime(c, i & 2047) | ((i >> 11) << 12)


def stage2_target(d, row, c):
    """CTA d, stage 2 element (row (K1, K0, r_lo), output digit c = K2) -> (target CTA, slot index)"""
    k1, k0, r_lo = row & 15, (row >> 4) & 15, row >> 8
    k = r_lo + 4 * d + 8 * (k0 + 16 * k1 + 256 * c)
    return k >> 14, k & (HALF - 1)


# ---------------------------------------------------------------- the TMA boxes
def load_box():
    """the 5-dim view {32, 4 (bits 5, 6), 2 (bit 7), 16 (bits 8-11), 8 x batch (n3 + 8 s)}, strides
    128 B, 512 B, 1 KB, 16 KB; box {32, 4, 1, 16, 8} at (0, 0, c, 0, 8 s). Checks the slot order."""
    for c in range(2):
        for d4 in range(8):
            for d3 in range(16):
                for d1 in range(4):
                    for d0 in range(32):
                        n = d0 + 32 * d1 + 128 * c + 256 * d3 + 4096 * d4
                        smem_elem = d0 + 32 * (d1 + 4 * (d3 + 16 * d4))   # box order (dim 2 has 1)
                        assert load_global(c, smem_elem) == n, 'load box'
    return dict(dims=[32, 4, 2, 16, '8 x batch'], strides_bytes=[128, 512, 1024, 16384], box=[32, 4, 1, 16, 8],
                coords='(0, 0, c, 0, 8 s)')


def store_box(src_out, ranges):
    """dim 0 = bits 0-4, one dim per range of line bits (in src_out order); the range ending at bit
    13 continues with the half c and the signal index (extent 2^len x 2 x batch, coordinate
    (2 s + c) 2^len); it may be any of the dimensions"""
    assert [b for r in ranges for b in r] == list(src_out)
    for r in ranges:
        assert r == list(range(r[0], r[0] + len(r)))
    top = next(j for j, r in enumerate(ranges) if r[-1] == 13)
    dims = [32] + [2 ** len(r) for r in ranges]
    dims[1 + top] = f'{dims[1 + top]} x 2 x batch'
    return dict(dims=dims, strides_bytes=[4 * 2 ** r[0] for r in ranges], box=[32] + [2 ** len(r) for r in ranges],
                coords=f'dimension {1 + top} at (2 s + c) {2 ** len(ranges[top])}, the others 0')


# ---------------------------------------------------------------- shared memory phases
def front_reads(sample=False):
    """lane L of step it holds local j = 4 (L + 32 it) .. + 3 and reads them for each n3 (ld.shared.v4)"""
    out = []
    for it in range(1 if sample else 2048 // 128):
        for n3 in range(8):
            out.append([(saddr(LINEBITS, 4 * (lane + 32 * it) + 2048 * n3), 16) for lane in range(32)])
    return out


def front_writes(perm0, c, sample=False):
    """after the radix 8, per n' of a lane, target CTA d and plane u: r_lo = 0..3 contiguous (8 B)
    -> ({d: phases}, the tiles written)"""
    out = {0: [], 1: []}
    tiles = set()
    for it in range(1 if sample else 2048 // 128):
        for e in range(4):
            for d in range(2):
                for u in range(2):
                    ph = []
                    for lane in range(32):
                        n = nprime(c, 4 * (lane + 32 * it) + e)
                        addrs = [waddr(perm0, u, row0(n, r_lo), n >> 8) for r_lo in range(4)]
                        assert addrs[0] % 8 == 0 and all(addrs[j] == addrs[0] + 2 * j for j in range(4))
                        tiles.add(d16.place(perm0, row0(n, 0))[1])
                        ph.append((addrs[0], 8))
                    out[d].append(ph)
    return out, tiles


def stage2_writes(perm2, src_out, d, sample=False):
    """CTA d's stage 2 st.b32: {target CTA: phases}; None if an instruction targets both CTAs"""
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
                            tgt, i = stage2_target(d, row, 8 * cb + 2 * q + e)
                            targets.add(tgt)
                            ph.append((saddr(src_out, i), 4))
                        if len(targets) != 1:
                            return None
                        out[targets.pop()].append(ph)
    return out


def ideal(phases):
    return all(wavefronts(p)[0] == wavefronts(p)[1] for p in phases)


def search_src_out(perm2):
    found = []
    for src_out, ranges in d16.tma_perms():
        ok = True
        for dd in range(2):
            w = stage2_writes(perm2, src_out, dd, sample=True)
            if w is None or not ideal(w[0]) or not ideal(w[1]):
                ok = False
                break
        if ok:
            found.append((src_out, ranges))
    return found


# ---------------------------------------------------------------- the schedule
def check_schedule(signals=4):
    """Happens-before of the protocol above, for 2 CTAs and a few signals: every pair of accesses to
    a buffer that must be ordered is ordered. Events (cta, signal, name); edges = program order of
    the consumers (and of thread 0 / one warpgroup where they differ), the barriers, the producer."""
    E = {}

    def edge(a, b):
        E.setdefault(b, set()).add(a)

    for d in range(2):
        p = 1 - d
        for i in range(signals):
            ev = lambda n, ii=i, dd=d: (dd, ii, n)  # noqa: E731
            # producer: load i into slot i % 2 after the slot's release (signal i - 1 released it)
            if i >= 2:
                edge(ev('release', i - 1), ev('load'))
            edge(ev('load'), ev('front_local'))
            # consumers, in order
            edge(ev('front_local'), ev('front_remote'))
            if i >= 1:
                edge((p, i - 1, 'B_arrive'), ev('front_remote'))     # wait for the peer's B(i - 1)
                edge(ev('front_local'), (d, i - 1, 'store'))         # thread 0 issues store(i - 1) here (it
                                                                     # orders nobody else's accesses)
                edge((d, i - 1, 'store_read'), ev('release'))        # bulk wait_group.read
                edge((d, i - 1, 'B_arrive'), ev('front_local'))      # program order across signals
            edge(ev('front_remote'), ev('release'))
            edge(ev('release'), ev('A_arrive'))
            edge(ev('A_arrive'), ev('mma0_own'))
            edge(ev('A_arrive'), ev('A_wait'))
            edge((p, i, 'A_arrive'), ev('A_wait'))
            edge(ev('A_wait'), ev('mma0_peer'))
            edge(ev('mma0_own'), ev('stages'))      # consumer barrier: both warpgroups read all tiles
            edge(ev('mma0_peer'), ev('stages'))
            edge(ev('stages'), ev('mma2'))
            edge(ev('mma2'), ev('write2'))
            edge(ev('write2'), ev('B_arrive'))
            # thread 0: the store of i at the next signal's remote front writes, after the peer's B(i)
            edge((p, i, 'B_arrive'), ev('store'))
            edge(ev('B_arrive'), ev('store'))
            edge(ev('store'), ev('store_read'))

    memo = {}

    def before(a, b):
        """a happens before b"""
        key = (a, b)
        if key not in memo:
            memo[key] = any(x == a or before(a, x) for x in E.get(b, ()))
        return memo[key]

    # accesses: (event, buffer, 'R' / 'W'); buffers: ('slot', cta, s), ('tiles', cta, owner half)
    acc = []
    for d in range(2):
        p = 1 - d
        for i in range(signals):
            s = i % 2
            acc += [((d, i, 'load'), ('slot', d, s), 'W'),
                    ((d, i, 'front_local'), ('slot', d, s), 'R'),
                    ((d, i, 'front_local'), ('tiles', d, d), 'W'),
                    ((d, i, 'front_remote'), ('tiles', p, d), 'W'),
                    ((d, i, 'mma0_own'), ('tiles', d, d), 'R'),
                    ((d, i, 'mma0_peer'), ('tiles', d, p), 'R'),
                    ((d, i, 'stages'), ('tiles', d, d), 'W'), ((d, i, 'stages'), ('tiles', d, p), 'W'),
                    ((d, i, 'mma2'), ('tiles', d, d), 'R'), ((d, i, 'mma2'), ('tiles', d, p), 'R'),
                    ((d, i, 'write2'), ('slot', d, s), 'W'), ((d, i, 'write2'), ('slot', p, s), 'W'),
                    ((d, i, 'store'), ('slot', d, s), 'R'), ((d, i, 'store_read'), ('slot', d, s), 'R')]
    # within one signal a buffer goes: load / front writes -> reads -> stage writes -> store; across
    # signals all of signal i before signal i + 2 (slots) / i + 1 (work). Rank the accesses.
    rank = {'load': 0, 'front_local': 1, 'front_remote': 1, 'mma0_own': 2, 'mma0_peer': 2, 'stages': 3, 'mma2': 4,
            'write2': 5, 'store': 6, 'store_read': 6}
    order = lambda a: (a[0][1], rank[a[0][2]])  # noqa: E731
    bad = []
    for a, b in itertools.combinations(acc, 2):
        if a[1] != b[1] or ('R' == a[2] == b[2]) or a[0] == b[0]:
            continue
        x, y = (a, b) if order(a) <= order(b) else (b, a)
        if order(x) == order(y):
            continue  # the same step of the same signal (e.g. the two front writers of disjoint tiles)
        # (a slot buffer is (cta, i % 2): reused every second signal; the work tiles every signal.
        # E.g. the peer's stage 2 writes into my slot must come after my front read its input.)
        if not before(x[0], y[0]):
            bad.append((x, y))
    return bad


# ---------------------------------------------------------------- numeric check
def simulate(d, x, f16=False):
    """The cluster dataflow on a signal x (complex, N), with f16 storage between steps if asked"""
    rnd = (lambda v: np.float16(v).astype(np.float64)) if f16 else (lambda v: np.asarray(v, dtype=np.float64))
    perms = [d['perm0'], d['perm1'], d['perm2']]
    xs = rnd(x.real) + 1j * rnd(x.imag)
    W8 = np.exp(-2j * np.pi * np.outer(np.arange(8), np.arange(8)) / 8)
    slots = [np.array([xs[load_global(c, i)] for i in range(HALF)]) for c in range(2)]
    work = [{}, {}]
    for c in range(2):
        j = np.arange(2048)
        n = np.array([nprime(c, int(v)) for v in j])
        blocks = np.stack([slots[c][j + 2048 * n3] for n3 in range(8)])                    # [n3, j]
        y = (W8 @ blocks) * np.exp(-2j * np.pi * (np.outer(np.arange(8), n) % N) / N)    # [r, j]
        for r in range(8):
            dd, r_lo = r >> 2, r & 3
            for jj, nn in enumerate(n):
                row = row0(int(nn), r_lo)
                work[dd][waddr(perms[0], 0, row, int(nn) >> 8)] = float(rnd(y[r, jj].real))
                work[dd][waddr(perms[0], 1, row, int(nn) >> 8)] = float(rnd(y[r, jj].imag))
    B = d16.g16_planar()
    out = [{}, {}]
    for dd in range(2):
        wk = work[dd]
        assert len(wk) == 2 * HALF, 'both fronts fill the work buffer'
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
                    c = np.arange(16)
                    if s == 0:
                        yv = yv * np.exp(-2j * np.pi * (d1 * c % 256) / 256)
                    elif s == 1:
                        yv = yv * np.exp(-2j * np.pi * (d1 * (d0 + 16 * c) % 4096) / 4096)
                    for cc in range(16):
                        if s < 2:
                            rn, an = d16.next_row(s, row, cc)
                            new[waddr(perms[s + 1], 0, rn, an)] = float(rnd(yv[cc].real))
                            new[waddr(perms[s + 1], 1, rn, an)] = float(rnd(yv[cc].imag))
                        else:
                            tgt, i = stage2_target(dd, row, cc)
                            a0 = saddr(d['src_out'], i)
                            assert a0 not in out[tgt]
                            out[tgt][a0], out[tgt][a0 + 2] = float(rnd(yv[cc].real)), float(rnd(yv[cc].imag))
            wk = new
    X = np.zeros(N, dtype=complex)
    for c in range(2):
        for i in range(HALF):
            a0 = saddr(d['src_out'], i)
            X[HALF * c + i] = out[c][a0] + 1j * out[c][a0 + 2]
    return X


# ---------------------------------------------------------------- report
def full_report(d):
    perms = [d['perm0'], d['perm1'], d['perm2']]
    rows = []

    def add(name, instr, note, phases):
        got, ide = cost(phases)
        rows.append(dict(name=name, instr=instr, note=note, wavefronts=got, ideal=ide))

    add('Front: read', '8 x ld.shared.v4 (n3 = 0..7)', "lane L: j = 4L .. 4L + 3", front_reads())
    for c in range(2):
        fw, tiles = front_writes(perms[0], c)
        assert tiles == set(range(8 * c, 8 * c + 8)), f'CTA {c} front tiles {sorted(tiles)}'
        add(f'Front: write, CTA {c} local', 'st.shared.v2 per plane', f'tiles {8 * c}-{8 * c + 7}', fw[c])
        add(f'Front: write, CTA {c} remote', 'st.shared::cluster.v2 per plane', "the same tiles of the peer", fw[1 - c])
    for s in range(2):
        opt = d16.DESIGN[f'opt{s}']
        add(f'Stage {s}: write', opt, 'as dataflow16k', d16.stage_writes(s, perms[s], perms[s + 1], None, opt))
    for dd in range(2):
        w = stage2_writes(perms[2], d['src_out'], dd)
        add(f'Stage 2: write, CTA {dd} local', 'st.shared.b32', 'X into its own slot', w[dd])
        add(f'Stage 2: write, CTA {dd} remote', 'st.shared::cluster.b32', "X into the peer's slot", w[1 - dd])
    return rows


# The 16K layouts, and the stage 2 store order found by search_src_out() (the first of 15): in a
# warp instruction the lanes vary r_lo (row in m1, m2: slot index bits 0, 1), K1 bit 0 (m0: bit 7)
# and K2 bits 1, 2 (q: bits 12, 13); the bank bits are the word (bits 0, 1) and the chunk, which
# the swizzle XORs with line bits 0-2, so those must be bits 12, 13, 7. A 4-dim store box:
# {32, 4 (bits 12, 13, merged with the half and the signal), 32 (bits 7-11), 4 (bits 5, 6)}.
DESIGN32 = dict(perm0=d16.DESIGN['perm0'], perm1=d16.DESIGN['perm1'], perm2=d16.DESIGN['perm2'],
                src_out=[12, 13, 7, 8, 9, 10, 11, 5, 6], out_ranges=[[12, 13], [7, 8, 9, 10, 11], [5, 6]])


if __name__ == '__main__':
    t0 = time.time()
    d = dict(DESIGN32)
    if '--search' in sys.argv:
        found = search_src_out(d['perm2'])
        print(f'conflict-free stage 2 store orders: {len(found)} ({time.time() - t0:.1f} s)')
        for so, rg in found[:8]:
            print('  ', so, rg)
        if not found:
            raise SystemExit('none')
        d['src_out'], d['out_ranges'] = list(found[0][0]), [list(r) for r in found[0][1]]
    print('load box ', load_box())
    print('store box', store_box(d['src_out'], d['out_ranges']))
    bad = check_schedule()
    print(f'schedule: {len(bad)} unordered conflicting accesses' + (f', e.g. {bad[:3]}' if bad else ''))
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, N) + 1j * rng.uniform(-1, 1, N)
    x = np.float16(x.real).astype(float) + 1j * np.float16(x.imag).astype(float)
    ref = np.fft.fft(x)
    t = time.time()
    e = np.linalg.norm(simulate(d, x) - ref) / np.linalg.norm(ref)
    eh = np.linalg.norm(simulate(d, x, f16=True) - ref) / np.linalg.norm(ref)
    print(f'end-to-end: exact {e:.2e}, f16 storage {eh:.2e} ({time.time() - t:.1f} s)')
    rep = full_report(d)
    for r in rep:
        print(f"{r['name']:30s} {r['instr']:34s} wavefronts {r['wavefronts']} / ideal {r['ideal']}")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataflow32k.json'), 'w') as f:
        json.dump(dict(design={k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}, steps=rep,
                       errors=dict(exact=e, f16=eh), load_box=load_box(),
                       store_box=store_box(d['src_out'], d['out_ranges']), schedule_violations=len(bad)), f,
                  default=str)
    print(f'total {time.time() - t0:.1f} s')
