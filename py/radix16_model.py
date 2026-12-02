"""Radix-16 FFT on Hopper tensor cores: numpy model of the planned kernel (planning stage, no CUDA).

N = 16^S points (S = 3: N = 4096). In-place decimation in frequency, S stages. Stage s works on
"rows" of 16 points with stride st = N / 16^(s+1):

    row (b, j), b = 0 .. 16^s - 1, j = 0 .. st - 1:  positions p_a = 16 st b + j + st a,  a = 0 .. 15
    y_c = sum_a x[p_a] w16^(a c)          (one 16-point DFT = one row of a GEMM, K = 16 complex)
    x[p_c] = y_c * w_(16 st)^(j c)        (twiddle, none in the last stage: st = 1, j = 0)

After S stages X[k] sits at position digit_reverse_16(k); the kernel undoes that in its store.

Tensor-core shape of one stage: the N / 16 rows of a signal form the M dimension (tiles of 64
rows = one wgmma m64n32k16 pair), K = 32 real (16 complex, re / im interleaved), and
B = G16, the 32 x 32 real form of the 16-point DFT matrix (2 KB, constant):
    G16[2a + u][2c + v] = [[Re w, Im w], [-Im w, Re w]][u][v],  w = w16^(a c)
so D = A . G16 gives (Re y_c, Im y_c) in the adjacent columns (2c, 2c + 1).

Accumulator layout of m64nNk16 (PTX ISA, wgmma D fragment): thread (warp w, lane) register i
holds row 16 w + lane / 4 + 8 ((i / 2) % 2), column 8 (i / 4) + 2 (lane % 4) + i % 2. For N = 32
that is 16 f32 registers = 8 complex values: rows r0 = 16 w + g and r0 + 8 (g = lane / 4), outputs
c = q + 4 m (q = lane % 4, m = 0 .. 3). So each thread needs, per row, the twiddles
    w^(j q), w^(j (q + 4)), w^(j (q + 8)), w^(j (q + 12))
which it generates from two values by angle addition (the cos(n a), sin(n a) idea):
    t_(q + 4 (m + 1)) = t_(q + 4 m) * w^(4 j)      [cos(x + y) = cos x cos y - sin x sin y, ...]

Run:  python radix16_model.py            (checks, prints a report, writes radix16_model.json)
"""
import json
import os

import numpy as np

R = 16  # radix


def digit_reverse(k, digits, radix=R):
    out = 0
    for _ in range(digits):
        out = out * radix + k % radix
        k //= radix
    return out


def plan(stages):
    """Rows of every stage: list of (positions (rows x 16), j per row, sub-DFT length 16 st)"""
    n = R ** stages
    result = []
    for s in range(stages):
        st = n // R ** (s + 1)
        blocks = R ** s
        b, j = np.meshgrid(np.arange(blocks), np.arange(st), indexing='ij')
        b, j = b.ravel(), j.ravel()                      # row index = b * st + j
        a = np.arange(R)
        pos = (R * st * b + j)[:, None] + st * a[None, :]
        result.append(dict(stage=s, stride=st, length=R * st, positions=pos, j=j))
    return result


def g16(inverse=False):
    sgn = 1.0 if inverse else -1.0
    a = np.arange(R)
    w = np.exp(sgn * 2j * np.pi * np.outer(a, a) / R)
    G = np.zeros((2 * R, 2 * R))
    G[0::2, 0::2], G[0::2, 1::2] = w.real, w.imag
    G[1::2, 0::2], G[1::2, 1::2] = -w.imag, w.real
    return G


def to_f16(a):
    return a.astype(np.float16).astype(np.float64)


def twiddles_recurrence(j, length, inverse, dtype=np.float32):
    """Per row j: twiddles w_length^(j c), c = 0 .. 15, as the thread with q = lane % 4 makes them:
    t_q directly (sincospi), step = w^(4 j) directly, then 3 angle additions in `dtype`"""
    sgn = 1.0 if inverse else -1.0
    t = np.zeros((len(j), R), complex)
    for q in range(4):
        ang = sgn * 2 * np.pi * ((j * q) % length) / length
        cr, ci = np.cos(ang).astype(dtype), np.sin(ang).astype(dtype)
        ang4 = sgn * 2 * np.pi * ((4 * j) % length) / length
        sr, si = np.cos(ang4).astype(dtype), np.sin(ang4).astype(dtype)
        for m in range(4):
            t[:, q + 4 * m] = cr.astype(np.float64) + 1j * ci.astype(np.float64)
            cr, ci = (cr * sr - ci * si).astype(dtype), (cr * si + ci * sr).astype(dtype)
    return t


def fft_model(x, inverse=False, f16=True, twiddle='recurrence'):
    """The kernel's arithmetic: f16 data between stages, f16 DFT matrix, f32 accumulation"""
    n = len(x)
    stages = int(round(np.log(n) / np.log(R)))
    assert R ** stages == n
    rnd = to_f16 if f16 else (lambda v: v)
    G = rnd(g16(inverse))
    buf = rnd(x.real) + 1j * rnd(x.imag)
    sgn = 1.0 if inverse else -1.0
    for p in plan(stages):
        pos, j, length = p['positions'], p['j'], p['length']
        rows = buf[pos]                                    # gather: 16 points per row
        A = np.empty((rows.shape[0], 2 * R))
        A[:, 0::2], A[:, 1::2] = rows.real, rows.imag
        D = A @ G                                          # wgmma, f32 accumulation (exact here)
        y = D[:, 0::2] + 1j * D[:, 1::2]
        if p['stride'] > 1:
            if twiddle == 'recurrence':
                t = twiddles_recurrence(j, length, inverse)
            else:
                t = np.exp(sgn * 2j * np.pi * (np.outer(j, np.arange(R)) % length) / length)
            y = y * t
        buf[pos] = rnd(y.real) + 1j * rnd(y.imag)          # stage result in shared memory, f16
    return buf[[digit_reverse(k, stages) for k in range(n)]]  # out[k] = buf[digit_reverse(k)]


def fft_dit(x, inverse=False):
    """Decimation in time, exact arithmetic (for the comparison with DIF): input in digit-reversed
    order, stage s has stride 16^s, the twiddle w_(16 st)^(j a) multiplies the INPUTS of each
    16-point DFT (A side), output in natural order. The flow graph is the DIF graph mirrored."""
    n = len(x)
    stages = int(round(np.log(n) / np.log(R)))
    sgn = 1.0 if inverse else -1.0
    F = np.exp(sgn * 2j * np.pi * np.outer(np.arange(R), np.arange(R)) / R)
    buf = np.array([x[digit_reverse(p, stages)] for p in range(n)], complex)
    for s in range(stages):
        st = R ** s
        length = R * st
        for b in range(n // length):
            for j in range(st):
                pos = b * length + j + st * np.arange(R)
                buf[pos] = F @ (buf[pos] * np.exp(sgn * 2j * np.pi * j * np.arange(R) / length))
    return buf


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def recurrence_study():
    """Error of generating cos(n a), sin(n a) by angle addition from (cos a, sin a), as a function of
    the chain length n, in f32 and f16 arithmetic; and the Chebyshev form cos(n a) = 2 cos a cos((n-1) a)
    - cos((n-2) a) (cos only). Worst case over the angles a = 2 pi j / 4096, j = 1 .. 4095."""
    j = np.arange(1, 4096)
    alpha = 2 * np.pi * j / 4096
    nmax = 256
    res = {}
    for name, dt in (('f32', np.float32), ('f16', np.float16)):
        c1, s1 = np.cos(alpha).astype(dt), np.sin(alpha).astype(dt)
        c, s = c1.copy(), s1.copy()
        err = []
        for n in range(1, nmax + 1):
            e = np.maximum(np.abs(c.astype(float) - np.cos(n * alpha)), np.abs(s.astype(float) - np.sin(n * alpha)))
            err.append(float(e.max()))
            c, s = (c * c1 - s * s1).astype(dt), (c * s1 + s * c1).astype(dt)
        res['rotation_' + name] = err
    # Chebyshev, f32
    c0 = np.ones_like(alpha, dtype=np.float32)
    c1 = np.cos(alpha).astype(np.float32)
    two_c = (2 * c1).astype(np.float32)
    err = [float(np.abs(c1.astype(float) - np.cos(alpha)).max())]
    prev, cur = c0, c1
    for n in range(2, nmax + 1):
        prev, cur = cur, (two_c * cur - prev).astype(np.float32)
        err.append(float(np.abs(cur.astype(float) - np.cos(n * alpha)).max()))
    res['chebyshev_f32'] = err
    # direct f32 sincos (reference floor) and f16 rounding of the exact value
    res['direct_f32'] = float(np.abs(np.cos(alpha).astype(np.float32).astype(float) - np.cos(alpha)).max())
    res['f16_rounding'] = float(np.abs(to_f16(np.cos(alpha)) - np.cos(alpha)).max())
    return res


def counts(stages=3):
    n = R ** stages
    flops_tc = stages * 2 * (n // R) * (2 * R) * (2 * R) / n     # real flops per point on the tensor cores
    flops_bfly = 5 * np.log2(n)                                   # classic radix-2 estimate
    bytes_per_point = 8                                           # f16 complex in + out
    return dict(N=n, stages=stages, tc_flops_per_point=flops_tc, butterfly_flops_per_point=flops_bfly,
                tc_flop_per_byte=flops_tc / bytes_per_point,
                h100_ridge_tc=989e12 / 3.35e12, h100_ridge_fp32=67e12 / 3.35e12,
                rows_per_stage=n // R, wgmma_tiles_per_stage=n // R // 64,
                g16_bytes=2 * R * 2 * R * 2)


if __name__ == '__main__':
    rng = np.random.default_rng(7)
    report = dict(counts=counts(3))
    errs = {}
    for n in (256, 4096):
        for inverse in (False, True):
            x = rng.uniform(-1, 1, n) + 1j * rng.uniform(-1, 1, n)
            x = to_f16(x.real) + 1j * to_f16(x.imag)
            ref = np.fft.ifft(x) * n if inverse else np.fft.fft(x)
            exact = fft_model(x, inverse, f16=False, twiddle='direct')
            assert rel(exact, ref) < 1e-12, rel(exact, ref)          # index algebra
            assert rel(fft_dit(x, inverse), ref) < 1e-12             # the DIT variant
            m_rec = fft_model(x, inverse, f16=True, twiddle='recurrence')
            m_dir = fft_model(x, inverse, f16=True, twiddle='direct')
            floor = to_f16(ref.real) + 1j * to_f16(ref.imag)        # best possible f16 output
            key = f"N{n}_{'inv' if inverse else 'fwd'}"
            errs[key] = dict(exact_algebra=rel(exact, ref), f16_recurrence=rel(m_rec, ref),
                             f16_direct_twiddles=rel(m_dir, ref), f16_output_rounding_floor=rel(floor, ref))
    report['errors'] = errs
    report['recurrence'] = recurrence_study()
    for k, v in errs.items():
        print(k, {a: f"{b:.2e}" for a, b in v.items()})
    rec = report['recurrence']
    print("angle addition f32, max error after 3 / 15 / 255 steps:",
          f"{rec['rotation_f32'][3]:.1e} / {rec['rotation_f32'][15]:.1e} / {rec['rotation_f32'][255]:.1e}")
    print("angle addition f16, after 3 / 15 steps:", f"{rec['rotation_f16'][3]:.1e} / {rec['rotation_f16'][15]:.1e}")
    print("Chebyshev f32 after 15 / 255 steps:", f"{rec['chebyshev_f32'][14]:.1e} / {rec['chebyshev_f32'][254]:.1e}")
    print("f16 rounding of a twiddle:", f"{rec['f16_rounding']:.1e}")
    print("counts:", report['counts'])
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'radix16_model.json'), 'w') as f:
        json.dump(report, f)
