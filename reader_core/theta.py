"""Exact theta-series sphere enumerators and moment invariants.

Provides two independent exact enumeration algorithms:
1. Fraction-free integer Schur complement enumeration (counts the half-ball with
   last nonzero coordinate positive and accounts for both signs; uses checked
   finite differences on the innermost even-pivot line).
2. Rational LDL^T enumeration using exact Fraction arithmetic (for independent
   cross-checks).

All counts follow the convention: a_H(t) = #{x in Z^n : x^t H x / 2 = t},
including the origin (a_H(0) = 1) and both signs x and -x.
"""
from __future__ import annotations

from fractions import Fraction
from math import isqrt, prod
from typing import Iterable

from .linalg import dot, exact_div, gram_norm, matmul, transpose


def schur_factors(h: list[list[int]]) -> tuple[list[tuple[list[int], int]], int]:
    """Compute fraction-free Schur elimination rows and determinant for symmetric positive definite H."""
    n = len(h)
    cur = [row[:] for row in h]
    d = 1
    rows: list[tuple[list[int], int]] = []
    for _ in range(n):
        row = cur[0]
        p = row[0]
        if p <= 0:
            raise ValueError(f"Non-positive Schur pivot {p}")
        rows.append((row, d))
        nxt: list[list[int]] = []
        for b in cur[1:]:
            b0 = b[0]
            nxt.append([exact_div(p * a - b0 * c, d) for a, c in zip(b[1:], row[1:])])
        cur = nxt
        d = p
    return rows, d


def enumerate_schur(
    h: list[list[int]],
    stop: int,
    short_cap: int | None = None,
    expected_det: int | None = None,
    direct_inner: bool = False,
) -> tuple[list[int], list[tuple[int, tuple[int, ...]]]]:
    """Count a_H(0..stop) inclusive by fraction-free integer Schur complements.

    Returns (counts, short_pairs), where short_pairs holds one representative
    (exponent, x) per antipodal pair with 0 < e(x) <= short_cap.
    """
    if stop < 0:
        raise ValueError(f"stop must be nonnegative, got {stop}")
    n = len(h)
    w, det = schur_factors(h)
    if expected_det is not None and det != expected_det:
        raise ValueError(f"determinant mismatch in Schur elimination: got {det}, expected {expected_det}")

    # Precompute sparse tail coefficients for each coordinate level.
    levels = []
    for i, (row, d) in enumerate(w):
        u0 = row[0]
        tail = tuple((i + off, c) for off, c in enumerate(row[1:], 1) if c != 0)
        levels.append((u0, d, tail))

    counts = [0] * (stop + 1)
    counts[0] = 1
    short: list[tuple[int, tuple[int, ...]]] = []
    x = [0] * n
    collect = short_cap is not None and short_cap > 0
    scap = short_cap if collect else -1

    u0_last, d_last, tail_last = levels[0]
    u0_even = (u0_last & 1) == 0
    half_u0 = u0_last >> 1
    two_u0 = 2 * u0_last

    def visit(i: int, t: int, neg: bool) -> None:
        if i == 0:
            b = 0
            for k, c in tail_last:
                xk = x[k]
                if xk:
                    b += c * xk
            s = t * d_last
            lim = isqrt(s)
            lo = -((lim + b) // u0_last)
            if not neg and lo < 1:
                lo = 1
            hi = (lim - b) // u0_last
            if lo > hi:
                return
            if not direct_inner and u0_even and not collect:
                cur = u0_last * lo + b
                q_lo, r_lo = divmod(s - cur * cur, two_u0)
                if r_lo != 0:
                    raise ValueError(f"inexact inner norm division at lo={lo}")
                idx = stop - q_lo
                if idx < 0 or idx > stop:
                    raise ValueError(f"exponent {idx} out of range [0, {stop}]")
                # Check hi endpoint as an exact guard on the stepped recurrence.
                cur_hi = u0_last * hi + b
                q_hi, r_hi = divmod(s - cur_hi * cur_hi, two_u0)
                if r_hi != 0:
                    raise ValueError(f"inexact inner norm division at hi={hi}")
                step_base = cur + half_u0
                # Unrolled-style simple integer recurrence; every step is exact for even u0.
                for _z in range(lo, hi + 1):
                    counts[idx] += 2
                    idx += step_base
                    step_base += u0_last
                # Verify final stepped index equals expected step past hi.
                expected_after = (stop - q_hi) + (cur_hi + half_u0)
                if idx != expected_after:
                    raise AssertionError("inner recurrence endpoint mismatch")
            else:
                for z in range(lo, hi + 1):
                    x[0] = z
                    e = exact_div(s - (u0_last * z + b) ** 2, u0_last)
                    f = stop - exact_div(e, 2)
                    counts[f] += 2
                    if collect and f <= scap:
                        short.append((f, tuple(x)))
                x[0] = 0
            return

        u0, d, tail = levels[i]
        b = 0
        for k, c in tail:
            xk = x[k]
            if xk:
                b += c * xk
        s = t * d
        lim = isqrt(s)
        lo = -((lim + b) // u0)
        if not neg and lo < 0:
            lo = 0
        hi = (lim - b) // u0
        for z in range(lo, hi + 1):
            x[i] = z
            rem = exact_div(s - (u0 * z + b) ** 2, u0)
            visit(i - 1, rem, neg or z > 0)
        x[i] = 0

    visit(n - 1, 2 * stop * det, False)
    return counts, short


def enumerate_schur_with_short(
    h: list[list[int]],
    stop: int,
    short_cap: int,
    expected_det: int | None = None,
) -> tuple[list[int], list[tuple[int, tuple[int, ...]]]]:
    """Fast variant that collects short vectors only on branches where min remaining exponent <= short_cap.

    Wait: since we do not tighten pruning when short_cap < stop, we simply run
    exact_inner when collect is enabled on the short cutoff, or collect during a
    single pass with stop == short_cap (fast) and fast recurrence for stop > short_cap.
    """
    short_counts, short = enumerate_schur(h, short_cap, short_cap=short_cap, expected_det=expected_det, direct_inner=True)
    if stop == short_cap:
        return short_counts, short
    full_counts, _ = enumerate_schur(h, stop, short_cap=None, expected_det=expected_det, direct_inner=False)
    if full_counts[: short_cap + 1] != short_counts:
        raise ValueError("mismatch between short-pass and full-pass theta counts")
    return full_counts, short


def ldl_fraction(h: list[list[int]]) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Exact rational LDL^T factorization H = L diag(d) L^t (lower unitriangular L)."""
    n = len(h)
    piv: list[Fraction] = []
    lrows: list[list[Fraction]] = []
    for i, row in enumerate(h):
        v: list[Fraction] = []
        for j in range(i):
            s = sum(a * b * dj for a, b, dj in zip(v, lrows[j], piv))
            v.append((Fraction(row[j]) - s) / piv[j])
        di = Fraction(row[i]) - sum(a * a * dj for a, dj in zip(v, piv))
        if di <= 0:
            raise ValueError(f"Non-positive LDL pivot {di} at index {i}")
        piv.append(di)
        lrows.append(v)
    return lrows, piv


def enumerate_ldl_fraction(
    h: list[list[int]],
    stop: int,
    expected_det: int | None = None,
) -> tuple[list[int], list[tuple[int, tuple[int, ...]]]]:
    """Independent exact rational LDL^T enumerator for cross-checking."""
    n = len(h)
    lrows, piv = ldl_fraction(h)
    det_val = prod(piv)
    if det_val.denominator != 1:
        raise ValueError(f"Non-integral determinant from LDL^T: {det_val}")
    if expected_det is not None and det_val.numerator != expected_det:
        raise ValueError(f"LDL^T determinant mismatch: got {det_val.numerator}, expected {expected_det}")

    counts = [0] * (stop + 1)
    counts[0] = 1
    short: list[tuple[int, tuple[int, ...]]] = []
    x = [0] * n

    def rec(i: int, rem: Fraction, neg: bool) -> None:
        if i < 0:
            if neg:
                g = gram_norm(h, x)
                if g <= 0 or g % 2 != 0:
                    raise ValueError(f"Invalid Gram norm {g} at {x}")
                e = g // 2
                if e > stop:
                    raise ValueError(f"Exponent {e} exceeds stop {stop}")
                counts[e] += 2
                short.append((e, tuple(x)))
            return
        p = sum((lrows[j][i] * x[j] for j in range(i + 1, n)), Fraction(0))
        bound_q = rem * (p.denominator ** 2) / piv[i]
        r = isqrt(bound_q.numerator // bound_q.denominator)
        lo = -((r + p.numerator) // p.denominator)
        if not neg and lo < 0:
            lo = 0
        hi = (r - p.numerator) // p.denominator
        di = piv[i]
        for c in range(lo, hi + 1):
            x[i] = c
            rec(i - 1, rem - di * (p + c) ** 2, neg or c > 0)
        x[i] = 0

    rec(n - 1, Fraction(2 * stop), False)
    return counts, short


def verify_short_norms(h: list[list[int]], short: Iterable[tuple[int, tuple[int, ...]]]) -> None:
    for e, x in short:
        g = gram_norm(h, x)
        if g != 2 * e:
            raise ValueError(f"Vector {x} has norm {g}, expected {2 * e}")


def weighted_trace_k(h: list[list[int]], short: list[tuple[int, tuple[int, ...]]], cutoff: int) -> int:
    """Compute K_T = tr((H M_T)^2), M_T = sum_{e(x)<=T} e(x) x x^t over antipodal pairs."""
    n = len(h)
    m = [[0] * n for _ in range(n)]
    for e, x in short:
        if e <= cutoff:
            for i in range(n):
                exi = e * x[i]
                if exi:
                    mi = m[i]
                    for j in range(n):
                        mi[j] += exi * x[j]
    r = matmul(h, m)
    return sum(dot(row, col) for row, col in zip(r, transpose(r)))


def weighted_pair_sum_k(h: list[list[int]], short: list[tuple[int, tuple[int, ...]]], cutoff: int) -> int:
    """Second independent formula: K_T = sum_{x, y} e(x) e(y) (x^t H y)^2 (ordered pairs, diagonal included)."""
    sel = [(e, x, [dot(row, x) for row in h]) for e, x in short if e <= cutoff]
    total = 0
    for ex, x, _ in sel:
        for ey, _, hy in sel:
            ip = dot(x, hy)
            total += ex * ey * ip * ip
    return total


def unweighted_trace_j(h: list[list[int]], short: list[tuple[int, tuple[int, ...]]], cutoff: int) -> int:
    """Compute unweighted cumulative J_T = tr((H sum_{e(x)<=T} x x^t)^2)."""
    n = len(h)
    m = [[0] * n for _ in range(n)]
    for e, x in short:
        if e <= cutoff:
            for i in range(n):
                xi = x[i]
                if xi:
                    mi = m[i]
                    for j in range(n):
                        mi[j] += xi * x[j]
    r = matmul(h, m)
    return sum(dot(row, col) for row, col in zip(r, transpose(r)))


def unweighted_pair_sum_j(h: list[list[int]], short: list[tuple[int, tuple[int, ...]]], cutoff: int) -> int:
    sel = [(x, [dot(row, x) for row in h]) for e, x in short if e <= cutoff]
    total = 0
    for x, _ in sel:
        for _, hy in sel:
            ip = dot(x, hy)
            total += ip * ip
    return total
