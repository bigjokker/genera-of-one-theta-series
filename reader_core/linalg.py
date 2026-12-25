"""Exact integer and rational linear algebra for even positive definite lattices.

Conventions:
- A lattice is represented by an even integral symmetric positive definite bilinear
  Gram matrix H on Z^n, with exponent e(x) = x^t H x / 2.
- All numeric inputs are validated as exact Python ints (rejecting bool and float).
- Local 2-adic ranks r_j count invariant factors of H of 2-adic valuation exactly j,
  with zero-based scale index j = 0, 1, 2, ...
- The level N is the least positive integer such that N H^{-1} is integral with even diagonal.
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, lcm
from typing import Any


def require_int(value: Any, label: str = "value") -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be an exact int, got {type(value).__name__}")
    return value


def reject_non_int_json(obj: Any, path: str = "$", allow_bool_keys: frozenset[str] = frozenset()) -> None:
    """Recursively reject bool (outside explicit flag keys) and float values in JSON data."""
    if isinstance(obj, bool):
        raise ValueError(f"Boolean value not permitted at {path}")
    if isinstance(obj, float):
        raise ValueError(f"Float value not permitted at {path}")
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            reject_non_int_json(item, f"{path}[{i}]", allow_bool_keys)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, bool) and k in allow_bool_keys:
                continue
            reject_non_int_json(v, f"{path}.{k}", allow_bool_keys)


def unpack_matrix(obj: Any, expected_n: int | None = None, label: str = "matrix") -> list[list[int]]:
    """Unpack {"n": n, "upper": [row-order upper triangle]} into a symmetric n x n int matrix."""
    if not isinstance(obj, dict) or set(obj.keys()) != {"n", "upper"}:
        raise ValueError(f"{label} must be an object with exact keys 'n' and 'upper'")
    n = require_int(obj["n"], f"{label}.n")
    if n <= 0:
        raise ValueError(f"{label}.n must be positive, got {n}")
    if expected_n is not None and n != expected_n:
        raise ValueError(f"{label}.n expected {expected_n}, got {n}")
    upper = obj["upper"]
    want = n * (n + 1) // 2
    if not isinstance(upper, list) or len(upper) != want:
        raise ValueError(f"{label}.upper must be a list of {want} ints")
    vals = [require_int(x, f"{label}.upper[{i}]") for i, x in enumerate(upper)]
    mat = [[0] * n for _ in range(n)]
    idx = 0
    for i in range(n):
        for j in range(i, n):
            mat[i][j] = vals[idx]
            mat[j][i] = vals[idx]
            idx += 1
    return mat


def validate_int_matrix(mat: Any, n: int, label: str = "Z") -> list[list[int]]:
    if not isinstance(mat, list) or len(mat) != n:
        raise ValueError(f"{label} must be a list of {n} rows")
    out: list[list[int]] = []
    for i, row in enumerate(mat):
        if not isinstance(row, list) or len(row) != n:
            raise ValueError(f"{label}[{i}] must have length {n}")
        out.append([require_int(x, f"{label}[{i}][{j}]") for j, x in enumerate(row)])
    return out


def exact_div(x: int, y: int) -> int:
    if y == 0:
        raise ZeroDivisionError("division by zero in exact_div")
    q, r = divmod(x, y)
    if r != 0:
        raise ValueError(f"inexact integer division: {x} / {y} (remainder {r})")
    return q


def dot(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> int:
    return sum(x * y for x, y in zip(a, b))


def transpose(a: list[list[int]]) -> list[list[int]]:
    return [list(col) for col in zip(*a)]


def matmul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]


def is_symmetric(a: list[list[int]]) -> bool:
    n = len(a)
    return all(len(r) == n for r in a) and all(a[i][j] == a[j][i] for i in range(n) for j in range(i + 1, n))


def is_even_symmetric(a: list[list[int]]) -> bool:
    return is_symmetric(a) and all(a[i][i] % 2 == 0 for i in range(len(a)))


def gram_norm(h: list[list[int]], x: list[int] | tuple[int, ...]) -> int:
    """Return bilinear norm x^t H x (twice the exponent e(x) for even H)."""
    return sum(xi * dot(row, x) for xi, row in zip(x, h))


def bareiss_det(a: list[list[int]]) -> int:
    """Exact determinant over Z using fraction-free Bareiss elimination with row pivoting."""
    n = len(a)
    if n == 0:
        return 1
    v = [row[:] for row in a]
    sign = 1
    last = 1
    for i in range(n):
        piv = i
        while piv < n and v[piv][i] == 0:
            piv += 1
        if piv == n:
            return 0
        if piv != i:
            v[i], v[piv] = v[piv], v[i]
            sign = -sign
        x = v[i][i]
        for j in range(i + 1, n):
            vji = v[j][i]
            for k in range(i + 1, n):
                v[j][k] = exact_div(v[j][k] * x - vji * v[i][k], last)
        last = x
    return sign * last


def leading_minors(a: list[list[int]]) -> list[int]:
    """Return leading principal minors [Delta_1, ..., Delta_n] via fraction-free elimination."""
    n = len(a)
    v = [row[:] for row in a]
    minors: list[int] = []
    last = 1
    for i in range(n):
        x = v[i][i]
        minors.append(x)
        if x <= 0:
            # Stop early; caller checks positivity.
            return minors
        for j in range(i + 1, n):
            vji = v[j][i]
            for k in range(i + 1, n):
                v[j][k] = exact_div(v[j][k] * x - vji * v[i][k], last)
        last = x
    return minors


def check_even_posdef(h: list[list[int]], expected_det: int | None = None, label: str = "H") -> int:
    """Verify H is symmetric, even on the diagonal, and positive definite (Sylvester criterion)."""
    n = len(h)
    if n == 0 or not is_symmetric(h):
        raise ValueError(f"{label} must be nonempty and symmetric")
    for i in range(n):
        if h[i][i] % 2 != 0:
            raise ValueError(f"{label}[{i}][{i}] = {h[i][i]} is odd; even bilinear Gram required")
        if h[i][i] <= 0:
            raise ValueError(f"{label}[{i}][{i}] = {h[i][i]} must be positive")
    minors = leading_minors(h)
    if len(minors) != n or any(m <= 0 for m in minors):
        raise ValueError(f"{label} is not positive definite (leading minors: {minors})")
    d = minors[-1]
    if expected_det is not None and d != expected_det:
        raise ValueError(f"{label} determinant mismatch: got {d}, expected {expected_det}")
    return d


def exact_inverse(h: list[list[int]]) -> list[list[Fraction]]:
    """Ordinary matrix inverse H^{-1} over Q via Gauss-Jordan elimination."""
    n = len(h)
    aug = [[Fraction(x) for x in row] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(h)]
    for col in range(n):
        piv = col
        while piv < n and aug[piv][col] == 0:
            piv += 1
        if piv == n:
            raise ValueError("Matrix is singular")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        p = aug[col][col]
        aug[col] = [x / p for x in aug[col]]
        for row in range(n):
            if row != col:
                f = aug[row][col]
                if f:
                    aug[row] = [x - f * y for x, y in zip(aug[row], aug[col])]
    return [row[n:] for row in aug]


def level_from_inverse(inv: list[list[Fraction]]) -> int:
    """Least positive N such that N H^{-1} is integral with even diagonal."""
    n = len(inv)
    lvl = 1
    for i in range(n):
        for j in range(n):
            q = inv[i][j] / 2 if i == j else inv[i][j]
            lvl = lcm(lvl, q.denominator)
    return lvl


def scaled_dual_from_inverse(inv: list[list[Fraction]], scale: int) -> list[list[int]]:
    """Return scale * H^{-1}, requiring exact integrality and even diagonal."""
    n = len(inv)
    out: list[list[int]] = []
    for i in range(n):
        row: list[int] = []
        for j in range(n):
            val = exact_div(inv[i][j].numerator * scale, inv[i][j].denominator)
            if i == j and val % 2 != 0:
                raise ValueError(f"scaled dual {scale} * H^-1 has odd diagonal entry {val} at ({i},{i})")
            row.append(val)
        out.append(row)
    return out


def v2(x: int) -> int:
    """Exact 2-adic valuation of a nonzero integer."""
    if x == 0:
        raise ValueError("v2(0) is undefined")
    return (abs(x) & -abs(x)).bit_length() - 1


def smith_normal_form_z(mat: list[list[int]]) -> list[int]:
    """Exact integral Smith normal form invariant factors [s_1, ..., s_n] with s_1 | s_2 | ... | s_n.

    Uses exact unimodular row and column operations over Z (no modular precision cutoff).
    """
    n = len(mat)
    a = [row[:] for row in mat]
    factors: list[int] = []
    for k in range(n):
        while True:
            # Choose nonzero entry of smallest absolute value in submatrix [k:, k:].
            best = None
            for i in range(k, n):
                for j in range(k, n):
                    val = abs(a[i][j])
                    if val and (best is None or val < best[0]):
                        best = (val, i, j)
            if best is None:
                factors.append(0)
                break
            _, bi, bj = best
            if bi != k:
                a[k], a[bi] = a[bi], a[k]
            if bj != k:
                for i in range(n):
                    a[i][k], a[i][bj] = a[i][bj], a[i][k]
            if a[k][k] < 0:
                for j in range(k, n):
                    a[k][j] = -a[k][j]
            piv = a[k][k]
            changed = False
            # Reduce column k below pivot.
            for i in range(k + 1, n):
                if a[i][k]:
                    q = a[i][k] // piv
                    for j in range(k, n):
                        a[i][j] -= q * a[k][j]
                    if a[i][k]:
                        changed = True
            # Reduce row k right of pivot.
            for j in range(k + 1, n):
                if a[k][j]:
                    q = a[k][j] // piv
                    for i in range(k, n):
                        a[i][j] -= q * a[i][k]
                    if a[k][j]:
                        changed = True
            if changed:
                continue
            # Ensure pivot divides every entry of the remaining submatrix.
            bad = None
            for i in range(k + 1, n):
                for j in range(k + 1, n):
                    if a[i][j] % piv != 0:
                        bad = i
                        break
                if bad is not None:
                    break
            if bad is not None:
                for j in range(k, n):
                    a[k][j] += a[bad][j]
                continue
            factors.append(piv)
            break
    # Verify divisibility chain s_k | s_{k+1}.
    for i in range(len(factors) - 1):
        if factors[i] == 0:
            assert factors[i + 1] == 0
        else:
            assert factors[i + 1] % factors[i] == 0
    return factors


def dyadic_ranks_from_factors(factors: list[int], width: int | None = None) -> list[int]:
    """Zero-based dyadic rank list [r_0, r_1, ..., r_E] from Smith invariant factors."""
    vals = [v2(f) for f in factors]
    top = max(vals) if vals else 0
    if width is not None:
        if top >= width:
            raise ValueError(f"dyadic valuation {top} exceeds requested width {width}")
        top = width - 1
    return [vals.count(j) for j in range(top + 1)]


def dyadic_valuations_mod2(mat: list[list[int]], precision: int) -> list[int]:
    """2-adic invariant-factor valuations by unit-pivot elimination modulo 2^precision.

    Requires precision > max_i v_2(s_i), which is guaranteed a priori by choosing
    precision > v_2(det mat) = sum_i v_2(s_i). Whenever no odd entry remains in the
    active block, dividing by 2 reduces the remaining modulus exponent by 1,
    preserving exactness of every remaining factor's valuation.
    """
    if precision <= 0:
        raise ValueError("precision must be positive")
    a = [row[:] for row in mat]
    bits = precision
    exps: list[int] = []
    while a:
        choices = [(i, j) for i, row in enumerate(a) for j, x in enumerate(row) if x & 1]
        if not choices:
            bits -= 1
            if bits <= 0:
                raise ValueError(
                    f"2-adic precision {precision} exhausted before terminating (matrix singular or precision <= v_2(det))"
                )
            a = [[exact_div(x, 2) if x % 2 == 0 else x for x in row] for row in a]
            continue
        pi, pj = choices[0]
        mod = 1 << bits
        piv_row = a.pop(pi)
        inv_p = pow(piv_row[pj], -1, mod)
        a = [
            [(x - r[pj] * inv_p * y) % mod for k, (x, y) in enumerate(zip(r, piv_row)) if k != pj]
            for r in a
        ]
        exps.append(precision - bits)
    # After stripping every valuation < precision, the final bits >= 1 confirms precision > max valuation.
    return sorted(exps)


def check_connected_nonorth(vectors: list[tuple[int, ...]], h: list[list[int]]) -> bool:
    """Return True iff the graph joining vectors with x^t H y != 0 is connected."""
    if not vectors:
        return False
    hv = [[dot(row, v) for row in h] for v in vectors]
    seen = {0}
    stack = [0]
    while stack:
        i = stack.pop()
        hi = hv[i]
        for j, v in enumerate(vectors):
            if j not in seen and dot(hi, v) != 0:
                seen.add(j)
                stack.append(j)
    return len(seen) == len(vectors)


def span_gram_det(vectors: list[tuple[int, ...]], n: int) -> int:
    """Return det(sum_v v v^t), which is positive iff vectors span Q^n (and hence R^n)."""
    s = [[0] * n for _ in range(n)]
    for v in vectors:
        for i in range(n):
            vi = v[i]
            if vi:
                si = s[i]
                for j in range(n):
                    si[j] += vi * v[j]
    return bareiss_det(s)
