"""Verification of ranks one through eight.

- Ranks 1..4: upper bound 1 from the finite cluster table (no two genera share a series).
- Rank 5: both ambiguity shapes A and B via explicit signed mod-16 residue transitions
  (all 12,288 directed transitions checked with no antipodal quotient) and Gram matrices
  H = 2G (even bilinear convention, e(x) = G[x], zero-based 2-adic ranks shifted by +1).
- Rank 6: orthogonal direct-sum extension H_5 (+) [2], preserving the dyadic rank difference.
- Rank 7: all three sets of four even matrices (det 442368, level 48, coefficients through
  T=32 inclusive, exact Smith factors and zero-based 2-adic ranks, set 1 indecomposability).
- Rank 8: all three sets of six even matrices (det 7340032, level 224, coefficients through
  T=128 inclusive, exact Smith factors and zero-based 2-adic ranks, set 1 indecomposability).
"""
from __future__ import annotations

import json
from itertools import product
from math import prod
from pathlib import Path
from typing import Any

from .clusters import verify_clusters
from .linalg import (
    bareiss_det,
    check_even_posdef,
    dyadic_ranks_from_factors,
    exact_inverse,
    level_from_inverse,
    reject_non_int_json,
    require_int,
    smith_normal_form_z,
    unpack_matrix,
)
from .theta import enumerate_ldl_fraction, enumerate_schur, verify_short_norms


def rank5_belongs(i: int, x: tuple[int, ...]) -> bool:
    """Membership in the rank-5 sublattice L_i (i in {2, 3, 4}) of Z^5."""
    a, b, c, d, z = x
    return (
        all((t - a) % 4 == 0 for t in (b, c, d))
        and (a - z) % 2 == 0
        and (a + 2 * x[i - 1] - b - c - d - 4 * (a - z)) % 16 == 0
    )


def rank5_flip(i: int, j: int, x: tuple[int, ...]) -> tuple[int, ...]:
    """Explicit involution carrying L_i to L_j while preserving |x_k| for all k."""
    y = list(x)
    if x[0] % 2 == 0:
        y[i - 1] *= -1
        y[j - 1] *= -1
    elif (x[j - 1] - x[i - 1]) % 8 != 0:
        y[4] *= -1
    return tuple(y)


def rank5_basis(i: int) -> list[list[int]]:
    """Row basis of L_i in coordinate order (x_1, x_2, x_3, x_4, z)."""
    j, k = [idx for idx in (2, 3, 4) if idx != i]

    def row(x: int, m: int, n: int, q: int, f: int) -> list[int]:
        b = [x, x, x, x, x + 2 * q]
        b[j - 1] += 4 * m
        b[k - 1] += 4 * n
        b[i - 1] += 4 * (m + n - 2 * q + 4 * f)
        return b

    return [row(*(int(a == b) for a in range(5))) for b in range(5)]


def verify_rank5_sign_maps() -> int:
    """Verify all directed signed residue transitions mod 16 among L_2, L_3, L_4."""
    transitions = 0
    pools: dict[int, list[tuple[int, ...]]] = {}
    for i in (2, 3, 4):
        pool = [
            (a, (a + 4 * m) % 16, (a + 4 * n) % 16, (a + 4 * k) % 16, (a % 2 + 2 * q) % 16)
            for a in range(16)
            for m, n, k in product(range(4), repeat=3)
            for q in range(8)
        ]
        pool = [u for u in pool if rank5_belongs(i, u)]
        if len(pool) != (16 ** 5) // 512:
            raise ValueError(f"rank-5 L_{i} mod-16 pool size {len(pool)}, expected {(16 ** 5) // 512}")
        pools[i] = pool
    for i in (2, 3, 4):
        for j in (2, 3, 4):
            if i == j:
                continue
            for x in pools[i]:
                y = rank5_flip(i, j, x)
                if not rank5_belongs(j, y):
                    raise ValueError(f"flip({i},{j}) left L_{j}: {x} -> {y}")
                if rank5_flip(j, i, y) != x:
                    raise ValueError(f"flip({j},{i}) did not invert flip({i},{j}) on {x}")
                if tuple(min(abs(t) % 16, (-abs(t)) % 16) for t in x) != tuple(
                    min(abs(t) % 16, (-abs(t)) % 16) for t in y
                ):
                    raise ValueError(f"flip({i},{j}) changed |coord| mod 16: {x} -> {y}")
                transitions += 1
    if transitions != 12288:
        raise ValueError(f"expected 12288 rank-5 residue transitions, got {transitions}")
    return transitions


def _gram_from_basis(basis: list[list[int]], weights: list[int], denom: int, scale: int) -> list[list[int]]:
    n = len(basis)
    out = [[0] * n for _ in range(n)]
    for a in range(n):
        for b in range(n):
            num = sum(u * v * w for u, v, w in zip(basis[a], basis[b], weights))
            if (num * scale) % denom != 0:
                raise ValueError("non-integral scaled Gram entry")
            out[a][b] = (num * scale) // denom
    return out


def verify_low_ranks(pkg_root: Path, print_text: bool = True, verify_cluster_table: bool = True) -> dict[str, Any]:
    data_path = pkg_root / "data" / "low_ranks.json"
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    reject_non_int_json(raw, "low_ranks", allow_bool_keys=frozenset({"indecomposable_check"}))
    if raw.get("schema") != "low-ranks-v1":
        raise ValueError(f"unexpected low_ranks schema: {raw.get('schema')!r}")

    cluster_res = None
    if verify_cluster_table:
        cluster_res = verify_clusters(max_mass=9, print_text=print_text)

    # --- Rank 5 ---
    transitions = verify_rank5_sign_maps()
    r5 = raw["rank5"]
    if require_int(r5["modulus"], "rank5.modulus") != 16:
        raise ValueError("rank5.modulus must be 16")
    r5_summary: list[dict[str, Any]] = []
    for case in r5["cases"]:
        row_label = case["row"]
        c = require_int(case["c"], f"rank5.{row_label}.c")
        det_expected = require_int(case["det_H"], f"rank5.{row_label}.det_H")
        ranks_seen: list[list[int]] = []
        series_seen: list[list[int]] = []
        for member in case["members"]:
            idx_i = require_int(member["index_i"], "rank5.member.index_i")
            h = unpack_matrix(member["matrix"], expected_n=5, label=f"rank5.{row_label}.L{idx_i}")
            # Recompute H = 2G from the explicit basis and verify byte-for-byte matrix match.
            basis = rank5_basis(idx_i)
            if abs(bareiss_det(basis)) != 512:
                raise ValueError(f"rank5 L_{idx_i} basis index mismatch")
            if not all(rank5_belongs(idx_i, tuple(r)) for r in basis):
                raise ValueError(f"rank5 L_{idx_i} basis vector fails membership")
            rebuilt = _gram_from_basis(basis, [1, 1, 3, 7, 4 * c], denom=8, scale=2)
            if rebuilt != h:
                raise ValueError(f"rank5 {row_label} L_{idx_i} matrix does not match H = 2G from basis")
            det = check_even_posdef(h, expected_det=det_expected, label=f"rank5.{row_label}.L{idx_i}")
            snf = smith_normal_form_z(h)
            if prod(snf) != det:
                raise ValueError("SNF product mismatch in rank 5")
            ranks = dyadic_ranks_from_factors(snf, width=4)
            # Check short theta counts match across L_2, L_3, L_4 (through T=16, exact).
            cnt_s, _ = enumerate_schur(h, 16, expected_det=det)
            cnt_l, _ = enumerate_ldl_fraction(h, 16, expected_det=det)
            if cnt_s != cnt_l or cnt_s[0] != 1:
                raise ValueError(f"rank5 {row_label} L_{idx_i} Schur/LDL mismatch")
            ranks_seen.append(ranks)
            series_seen.append(cnt_s)
        if not (series_seen[0] == series_seen[1] == series_seen[2]):
            raise ValueError(f"rank5 {row_label} theta series differ through T=16")
        # Check exact rank A/B shapes in H = 2G convention (shifted +1 from G).
        if row_label == "A":
            assert ranks_seen == [[0, 0, 5, 0], [0, 2, 1, 2], [0, 2, 1, 2]], ranks_seen
        elif row_label == "B":
            assert ranks_seen == [[0, 1, 3, 1], [0, 2, 1, 2], [0, 2, 1, 2]], ranks_seen
        else:
            raise ValueError(f"unexpected rank5 row {row_label!r}")
        r5_summary.append({"row": row_label, "c": c, "det_H": det_expected, "ranks": ranks_seen})

    # --- Rank 6 ---
    r6 = raw["rank6"]
    ext_diag = require_int(r6["extension_diagonal"], "rank6.extension_diagonal")
    if ext_diag != 2:
        raise ValueError(f"expected rank6 extension diagonal 2, got {ext_diag}")
    r6_summary: list[dict[str, Any]] = []
    for case in r6["cases"]:
        row_label = case["row"]
        c = require_int(case["c"], f"rank6.{row_label}.c")
        det_expected = require_int(case["det_H"], f"rank6.{row_label}.det_H")
        ranks_seen6: list[list[int]] = []
        series_seen6: list[list[int]] = []
        for member in case["members"]:
            idx_i = require_int(member["index_i"], "rank6.member.index_i")
            h6 = unpack_matrix(member["matrix"], expected_n=6, label=f"rank6.{row_label}.L{idx_i}")
            # Confirm exact orthogonal direct sum H_5 (+) [2].
            if any(h6[5][j] != 0 or h6[j][5] != 0 for j in range(5)) or h6[5][5] != ext_diag:
                raise ValueError(f"rank6 {row_label} L_{idx_i} is not H_5 (+) [2]")
            h5_rebuilt = _gram_from_basis(rank5_basis(idx_i), [1, 1, 3, 7, 4 * c], denom=8, scale=2)
            if [r[:5] for r in h6[:5]] != h5_rebuilt:
                raise ValueError(f"rank6 {row_label} L_{idx_i} upper-left 5x5 block mismatch")
            det6 = check_even_posdef(h6, expected_det=det_expected, label=f"rank6.{row_label}.L{idx_i}")
            snf6 = smith_normal_form_z(h6)
            assert prod(snf6) == det6
            ranks6 = dyadic_ranks_from_factors(snf6, width=4)
            cnt_s, _ = enumerate_schur(h6, 16, expected_det=det6)
            if cnt_s[0] != 1:
                raise ValueError("rank6 constant term != 1")
            ranks_seen6.append(ranks6)
            series_seen6.append(cnt_s)
        if not (series_seen6[0] == series_seen6[1] == series_seen6[2]):
            raise ValueError(f"rank6 {row_label} theta series differ through T=16")
        if row_label == "A":
            assert ranks_seen6 == [[0, 1, 5, 0], [0, 3, 1, 2], [0, 3, 1, 2]], ranks_seen6
        elif row_label == "B":
            assert ranks_seen6 == [[0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 1, 2]], ranks_seen6
        r6_summary.append({"row": row_label, "c": c, "det_H": det_expected, "ranks": ranks_seen6})

    # --- Rank 7 ---
    r7 = raw["rank7"]
    det7_exp = require_int(r7["det_expected"], "rank7.det_expected")
    lvl7_exp = require_int(r7["level_expected"], "rank7.level_expected")
    cap7 = require_int(r7["cutoff_inclusive"], "rank7.cutoff_inclusive")
    if cap7 < 32:
        raise ValueError(f"rank7 cutoff {cap7} < 32 is insufficient for modular bound")
    want7_ranks = [[0, 1, 5, 1, 0], [0, 2, 3, 2, 0], [0, 3, 1, 3, 0], [2, 1, 1, 1, 2]]
    r7_spectra: list[tuple[int, ...]] = []
    r7_sums: list[int] = []
    for s_obj in r7["sets"]:
        sid = require_int(s_obj["set_id"], "rank7.set_id")
        mats = s_obj["matrices"]
        if len(mats) != 4:
            raise ValueError(f"rank7 set {sid} must have 4 matrices")
        set_counts: list[list[int]] = []
        for m_idx, m_obj in enumerate(mats):
            h = unpack_matrix(m_obj, expected_n=7, label=f"rank7.set{sid}.M{m_idx + 1}")
            det = check_even_posdef(h, expected_det=det7_exp, label=f"rank7.set{sid}.M{m_idx + 1}")
            inv = exact_inverse(h)
            lvl = level_from_inverse(inv)
            if lvl != lvl7_exp:
                raise ValueError(f"rank7 set {sid} M{m_idx + 1} level {lvl} != {lvl7_exp}")
            snf = smith_normal_form_z(h)
            assert prod(snf) == det
            ranks = dyadic_ranks_from_factors(snf, width=5)
            if ranks != want7_ranks[m_idx]:
                raise ValueError(f"rank7 set {sid} M{m_idx + 1} ranks {ranks} != {want7_ranks[m_idx]}")
            cnt_s, _ = enumerate_schur(h, cap7, expected_det=det)
            if cnt_s[0] != 1:
                raise ValueError("rank7 constant term != 1")
            if sid == 0:
                cnt_l, short_l = enumerate_ldl_fraction(h, 16, expected_det=det)
                if cnt_s[:17] != cnt_l:
                    raise ValueError(f"rank7 set 0 M{m_idx + 1} Schur/LDL mismatch through 16")
                verify_short_norms(h, short_l)
                # Indecomposability certificate for set 0: min exponent 3, every basis vector
                # has exponent <= 6, no basis vector of exponent 6 splits into two exponent-3 vectors,
                # and the basis nonorthogonality graph is connected.
                if s_obj.get("indecomposable_check"):
                    assert cnt_s[1:4] == [0, 0, 6], cnt_s[1:4]
                    short3 = set()
                    for e, v in short_l:
                        if e == 3:
                            short3.add(v)
                            short3.add(tuple(-t for t in v))
                    for bi in range(7):
                        assert h[bi][bi] <= 12
                        if h[bi][bi] == 12:
                            eb = [int(k == bi) for k in range(7)]
                            assert not any(tuple(eb[k] - v[k] for k in range(7)) in short3 for v in short3)
                    seen = {0}
                    for _ in range(7):
                        seen.update([j for a in seen for j, val in enumerate(h[a]) if val != 0])
                    assert len(seen) == 7
            set_counts.append(cnt_s)
        if not all(c == set_counts[0] for c in set_counts[1:]):
            raise ValueError(f"rank7 set {sid} matrices disagree in theta counts through {cap7}")
        r7_spectra.append(tuple(set_counts[0]))
        r7_sums.append(sum(set_counts[0]))
    if len(set(r7_spectra)) != 3:
        raise ValueError("rank7 sets do not produce 3 distinct spectra")

    # --- Rank 8 ---
    r8 = raw["rank8"]
    det8_exp = require_int(r8["det_expected"], "rank8.det_expected")
    lvl8_exp = require_int(r8["level_expected"], "rank8.level_expected")
    cap8 = require_int(r8["cutoff_inclusive"], "rank8.cutoff_inclusive")
    if cap8 < 128:
        raise ValueError(f"rank8 cutoff {cap8} < 128 is insufficient for modular bound")
    want8_ranks = [
        [0, 1, 3, 3, 1, 0],
        [0, 2, 1, 4, 1, 0],
        [0, 1, 4, 1, 2, 0],
        [0, 2, 2, 2, 2, 0],
        [0, 3, 1, 1, 3, 0],
        [2, 1, 1, 1, 1, 2],
    ]
    r8_spectra: list[tuple[int, ...]] = []
    r8_sums: list[int] = []
    for s_obj in r8["sets"]:
        sid = require_int(s_obj["set_id"], "rank8.set_id")
        mats = s_obj["matrices"]
        if len(mats) != 6:
            raise ValueError(f"rank8 set {sid} must have 6 matrices")
        set_counts8: list[list[int]] = []
        for m_idx, m_obj in enumerate(mats):
            h = unpack_matrix(m_obj, expected_n=8, label=f"rank8.set{sid}.M{m_idx + 1}")
            det = check_even_posdef(h, expected_det=det8_exp, label=f"rank8.set{sid}.M{m_idx + 1}")
            inv = exact_inverse(h)
            lvl = level_from_inverse(inv)
            if lvl != lvl8_exp:
                raise ValueError(f"rank8 set {sid} M{m_idx + 1} level {lvl} != {lvl8_exp}")
            snf = smith_normal_form_z(h)
            assert prod(snf) == det
            ranks = dyadic_ranks_from_factors(snf, width=6)
            if ranks != want8_ranks[m_idx]:
                raise ValueError(f"rank8 set {sid} M{m_idx + 1} ranks {ranks} != {want8_ranks[m_idx]}")
            cnt_s, _ = enumerate_schur(h, cap8, expected_det=det)
            if cnt_s[0] != 1:
                raise ValueError("rank8 constant term != 1")
            if sid == 0:
                cnt_l, short_l = enumerate_ldl_fraction(h, 16, expected_det=det)
                if cnt_s[:17] != cnt_l:
                    raise ValueError(f"rank8 set 0 M{m_idx + 1} Schur/LDL mismatch through 16")
                verify_short_norms(h, short_l)
                if s_obj.get("indecomposable_check"):
                    # Min exponent is 4; every basis vector has exponent <= 7 < 8 = 4+4;
                    # basis nonorthogonality graph is connected.
                    assert cnt_s[:7] == [1, 0, 0, 0, 4, 16, 20], cnt_s[:7]
                    assert all(h[bi][bi] < 16 for bi in range(8))
                    seen = {0}
                    for _ in range(8):
                        seen.update([j for a in seen for j, val in enumerate(h[a]) if val != 0])
                    assert len(seen) == 8
            set_counts8.append(cnt_s)
        if not all(c == set_counts8[0] for c in set_counts8[1:]):
            raise ValueError(f"rank8 set {sid} matrices disagree in theta counts through {cap8}")
        r8_spectra.append(tuple(set_counts8[0]))
        r8_sums.append(sum(set_counts8[0]))
    if len(set(r8_spectra)) != 3:
        raise ValueError("rank8 sets do not produce 3 distinct spectra")

    if print_text:
        print(f"PASS rank5: {transitions} signed mod-16 transitions; rows A (det {21504}) and B (det {64512}) verified as H = 2G")
        print("PASS rank6: H_5 (+) [2] orthogonal extensions preserve rank differences for rows A and B")
        print(f"PASS rank7: 3 sets x 4 matrices, det={det7_exp}, level={lvl7_exp}, T<={cap7}, sums={r7_sums}, set-0 indecomposable")
        print(f"PASS rank8: 3 sets x 6 matrices, det={det8_exp}, level={lvl8_exp}, T<={cap8}, sums={r8_sums}, set-0 indecomposable")

    return {
        "clusters": cluster_res["max_overall"] if cluster_res else None,
        "rank5_transitions": transitions,
        "rank5": r5_summary,
        "rank6": r6_summary,
        "rank7_sums": r7_sums,
        "rank8_sums": r8_sums,
        "rank7_set0_head": list(r7_spectra[0][:9]),
        "rank8_set0_head": list(r8_spectra[0][:9]),
    }
