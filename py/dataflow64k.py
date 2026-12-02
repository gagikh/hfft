"""
dataflow64k.py - the exchange front of the 64K pass 1: data movement, bank conflicts and the cluster
protocol. MEASURED AND NOT USED (commit 164c007): correct (5.0e-4), but the all-to-all send of 48 KB
per SM took 11,730 cycles (about 4 B/clock per SM, against 19 B/clock one-way in the cluster probe)
and the receive 3,446 (the wait for the slowest sender): front 15,200 cycles, 851 GB/s. The kernel
in src/fft64k_wgmma.cu is the first design (each CTA loads all 4 quarters, 1,150 GB/s).

Pass 1 item (s, r): F_r = FFT16384(z), z[n' + 4096 n3] = x[16384 n3 + 4 n' + r] (n' < 4096, n3 < 4).
Every 16 B of the signal holds one word of each r, so if the 4 CTAs computing F_0 .. F_3 split the
input, 3/4 of it has to move between them. The design: a cluster of 4 CTAs per signal, rank c:
    load    rank c TMA-loads quarter c of the signal (64 KB, contiguous, the 16K load box) into its
            single LOAD slot - prefetched during the previous item's stages
    send    thread ctid, j < 4 (t = ctid + 256 j): the 4 x 16 B at words 16 t .. 16 t + 15 of the
            quarter (n' = 4 t .. 4 t + 3, every r), transposed in registers: for each r, the v4
            (x[16384 c + 4 n' + r], n' = 4 t .. 4 t + 3) -> RECV of rank r at word 4096 c + 4 t
            (st.shared::cluster.v4 for the 3 peers, st.shared.v4 for itself)
    recv    rank r's RECV = z in natural order ([n3][n'], linear, 64 KB): thread ctid, j: the v4 at
            word 4096 n3 + 4 t for n3 < 4 = z[n' + 4096 n3], n' = 4 t + e: the radix 4 over n3, then
            W16384^(n' r') and layout 0 exactly as now (acc[j][e][r'])
Shared memory as now: LOAD (64 KB) + RECV (64 KB) replace the 2 slots; WORK 64 KB, B 4 KB.
Barriers per CTA (the protocol below, consumer thread 0 arrives after a consumer barrier):
    full        count 1   the TMA load of the quarter (producer: expect_tx)
    load_empty  count 1   local: the consumers have read LOAD (sent) - the producer loads the next
    recv_full   count 4   remote: each rank's sends into this RECV are done (release.cluster)
    recv_free   count 4   remote: each receiver has read its RECV - this rank may send the next item
Consumer item i:  wait full (i & 1); wait recv_free ((i & 1) ^ 1, the first passes); send;
                  barrier; arrive load_empty, recv_full of all 4; wait recv_full (i & 1); read RECV
                  (radix 4); barrier; arrive recv_free of all 4; twiddles, layout 0, stages, store
End: a cluster barrier. Producer item i: wait load_empty ((i & 1) ^ 1); load quarter `rank`.

Measured and rejected before this design (each CTA must take in 256 KB per item otherwise):
    no exchange, each CTA loads all 4 quarters (2 slots)       front  7,343 cycles   1,150 GB/s (kept)
    multicast: rank n3 multicasts quarter n3 to the 4 CTAs     front 10,130 cycles     980 GB/s
    multicast of 16 KB pieces (all 4 TMAs on every chunk)      front 18,560 cycles     767 GB/s
    this exchange (below)                                      front 15,180 cycles     851 GB/s
The SM's intake is the limit (about 35 B/clock from L2, 14 - 25 B/clock by multicast, about 4 B/clock
all-to-all in the cluster), not L2's output: the 4x overfetch from L2 is the cheapest way in.

usage: python3 py/dataflow64k.py
"""

import random

CTAS = 4
N4 = 4096            # n' per quarter
QUARTER = 4 * N4     # words per quarter
THREADS = 256        # consumer threads


# ---------------------------------------------------------------- data movement

def load_offset(i):
    """byte offset of word i of a quarter in LOAD (the 16K load box, 128 B swizzle; fft_common.cuh)"""
    line = i >> 5
    return (line << 7) + ((((i >> 2) & 7) ^ (line & 7)) << 4) + ((i & 3) << 2)


def check_movement():
    x = list(range(4 * QUARTER))                                   # x[n] = n
    load = [[None] * QUARTER for _ in range(CTAS)]                 # LOAD of each rank, by word offset
    for c in range(CTAS):
        for i in range(QUARTER):
            load[c][load_offset(i) >> 2] = x[QUARTER * c + i]
    recv = [[None] * QUARTER for _ in range(CTAS)]
    for c in range(CTAS):                                          # senders
        for ctid in range(THREADS):
            for j in range(4):
                t = ctid + 256 * j
                v = [[load[c][load_offset(16 * t + 4 * k + w) >> 2] for w in range(4)] for k in range(4)]
                for r in range(CTAS):                              # transposed: word r of each v4
                    at = 4096 * c + 4 * t
                    for k in range(4):
                        assert recv[r][at + k] is None, "RECV word written twice"
                        recv[r][at + k] = v[k][r]
    for r in range(CTAS):                                          # receivers: z in natural order
        for n3 in range(4):
            for n in range(N4):
                assert recv[r][4096 * n3 + n] == x[QUARTER * n3 + 4 * n + r], (r, n3, n)
    print("data movement ok: RECV of rank r = z[n' + 4096 n3] = x[16384 n3 + 4 n' + r]")


def wavefronts(addresses):
    """shared memory wavefronts of one warp instruction (16 B accesses: 4 phases of 8 lanes)"""
    total = 0
    for p in range(4):
        banks = {}
        for a in addresses[8 * p:8 * p + 8]:
            for b in range(4):
                bank = ((a >> 2) + b) & 31
                banks.setdefault(bank, set()).add((a >> 2) + b)
        total += max(len(v) for v in banks.values())
    return total


def check_banks():
    worst = {}
    for warp in range(THREADS // 32):
        for j in range(4):
            lanes = [32 * warp + l for l in range(32)]
            for k in range(4):                                     # send: LOAD reads
                w = wavefronts([load_offset(16 * (c + 256 * j) + 4 * k) for c in lanes])
                worst['send read'] = max(worst.get('send read', 0), w)
            for n3 in range(4):                                    # send stores = receiver reads
                w = wavefronts([4 * (4096 * n3 + 4 * (c + 256 * j)) for c in lanes])
                worst['RECV store / read'] = max(worst.get('RECV store / read', 0), w)
    for k, v in worst.items():
        print(f"  {k:20s} {v} wavefronts per 16 B warp access (4 = conflict free)")
        assert 4 == v, k


# ---------------------------------------------------------------- the cluster protocol

class Barrier:
    def __init__(self, count):
        self.count = count
        self.pending = count
        self.tx = 0
        self.phase = 0

    def _complete(self):
        if 0 == self.pending and 0 == self.tx:
            self.phase += 1
            self.pending = self.count

    def arrive(self, expect=0):
        assert 0 < self.pending, "arrival on a phase without pending arrivals"
        self.tx += expect
        self.pending -= 1
        self._complete()

    def complete_tx(self, n):
        self.tx -= n
        self._complete()

    def passes(self, parity):
        return (self.phase & 1) != parity


def run(items, mutation=None, seed=0):
    """True: ran to the end with every check; AssertionError on a data race; False on a deadlock"""
    rnd = random.Random(seed)
    full = [Barrier(1) for _ in range(CTAS)]
    load_empty = [Barrier(1) for _ in range(CTAS)]
    count = 1 if 'count_1' == mutation else CTAS
    recv_full = [Barrier(count) for _ in range(CTAS)]
    recv_free = [Barrier(count) for _ in range(CTAS)]
    load = [None] * CTAS                  # the item a LOAD holds
    load_read = [True] * CTAS
    recv = [[None] * CTAS for _ in range(CTAS)]   # recv[r][c]: the item of sender c's piece
    recv_read = [[True] * CTAS for _ in range(CTAS)]
    in_flight = []                        # TMA loads (rank, item)
    prod = [0] * CTAS
    cons = [0] * CTAS
    state = ['full'] * CTAS

    def producer(c):
        i = prod[c]
        if i >= items:
            return False
        if 'no_load_empty' != mutation and not load_empty[c].passes((i & 1) ^ 1):
            return False
        full[c].arrive(1)
        in_flight.append((c, i))
        prod[c] += 1
        return True

    def deliver(k):
        c, i = in_flight.pop(k)
        assert load_read[c], f"rank {c}: LOAD overwritten by item {i} before item {load[c]} was sent"
        load[c] = i
        load_read[c] = False
        full[c].complete_tx(1)

    def consumer(c):
        i = cons[c]
        if i >= items:
            return False
        st = state[c]
        if 'full' == st:
            if not full[c].passes(i & 1):
                return False
            assert load[c] == i and not load_read[c]
            state[c] = 'free'
        elif 'free' == st:
            parity = i & 1 if 'free_strict' == mutation else (i & 1) ^ 1
            if 'no_recv_free' != mutation and not recv_free[c].passes(parity):
                return False
            state[c] = 'send'
        elif 'send' == st:
            for r in range(CTAS):
                assert recv_read[r][c], f"rank {c} -> {r}: item {i} over item {recv[r][c]} not yet read"
                recv[r][c] = i
                recv_read[r][c] = False
            load_read[c] = True
            load_empty[c].arrive()
            for r in ([c] if 'full_to_self' == mutation else range(CTAS)):
                recv_full[r].arrive()
            state[c] = 'recv'
        elif 'recv' == st:
            if 'no_recv_full' != mutation and not recv_full[c].passes(i & 1):
                return False
            for s in range(CTAS):
                assert recv[c][s] == i and not recv_read[c][s], \
                    f"rank {c}: piece of rank {s} is item {recv[c][s]}, item {i} expected"
                recv_read[c][s] = True
            for r in ([c] if 'free_to_self' == mutation else range(CTAS)):
                recv_free[r].arrive()
            cons[c] += 1
            state[c] = 'full'
        return True

    while True:
        moves = [('p', c) for c in range(CTAS)] + [('c', c) for c in range(CTAS)]
        moves += [('t', k) for k in range(len(in_flight))]
        rnd.shuffle(moves)
        progressed = False
        for kind, x in moves:
            if 't' == kind:
                deliver(x)
                progressed = True
            elif 'p' == kind:
                progressed = producer(x)
            else:
                progressed = consumer(x)
            if progressed:
                break
        if not progressed:
            break
    return all(p >= items for p in prod) and all(c >= items for c in cons) and not in_flight


MUTATIONS = ['no_load_empty', 'no_recv_free', 'free_strict', 'no_recv_full', 'full_to_self', 'free_to_self',
             'count_1']


def check_protocol(seeds=300, items=(1, 2, 3, 7)):
    for n in items:
        for seed in range(seeds):
            assert run(n, None, seed), f"deadlock: items {n}, seed {seed}"
    print(f"protocol ok: {seeds} interleavings x items {items}")
    for m in MUTATIONS:
        caught = False
        for n in items:
            for seed in range(seeds):
                try:
                    caught = not run(n, m, seed)
                except AssertionError:
                    caught = True
                if caught:
                    break
            if caught:
                break
        print(f"  mutation {m:16s} {'caught' if caught else 'NOT CAUGHT'}")
        assert caught, m


if __name__ == '__main__':
    check_movement()
    check_banks()
    check_protocol()
