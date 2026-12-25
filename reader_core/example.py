"""Fast offline worked example covering ranks five, seven, and nine.

Designed so a reader can verify key phenomena by hand or in under one second:
- Rank 5 row B (c = 3) worked example (L_2 and L_3): basis, index 512, det G = 2016,
  first rows (3,2,4,2,2) and (3,2,5,0,6), evenness outside row/col 1, rank(G mod 2) = 1 and 2,
  zero-based H = 2G strings [0,1,3,1] and [0,2,1,2], sign map bijection/involution/Q-preservation
  on all lattice vectors with |coordinates| <= 7, and theta coefficients a(0..40).
- Rank 7 first four matrices: determinant, level, Smith ranks, and series through T=8.
- Rank 9 duality on pair 0 <-> 2 and fixed point 73 via Z^t (576 H^{-1}) Z = H_partner.
- Rank 9 row 0 short vectors through T=23, connectedness, span det 8,632,918.
- Rank 9 weighted trace K_20 separation versus the K_21 collision on rows (4, 31).
- Two-cusp modular bound arithmetic: 2*(241+241) = 964 > 960 = 10*1152/12.
"""
from __future__ import annotations

import json
from math import prod
from pathlib import Path
from typing import Any

from .linalg import (
    bareiss_det,
    check_connected_nonorth,
    check_even_posdef,
    dyadic_ranks_from_factors,
    exact_inverse,
    level_from_inverse,
    matmul,
    scaled_dual_from_inverse,
    smith_normal_form_z,
    span_gram_det,
    transpose,
    unpack_matrix,
)
from .low_ranks import _gram_from_basis, rank5_basis, rank5_belongs, rank5_flip
from .rank9 import load_rank9_dataset
from .theta import (
    enumerate_ldl_fraction,
    enumerate_schur,
    verify_short_norms,
    weighted_pair_sum_k,
    weighted_trace_k,
)


def _rank_mod2(mat: list[list[int]]) -> int:
    rows = [[x & 1 for x in r] for r in mat]
    n = len(rows)
    r = 0
    for col in range(n):
        piv = next((i for i in range(r, n) if rows[i][col]), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(n):
            if i != r and rows[i][col]:
                rows[i] = [a ^ b for a, b in zip(rows[i], rows[r])]
        r += 1
    return r


def _q_r5_rowb(x: tuple[int, ...]) -> int:
    x1, x2, x3, x4, z = x
    num = x1 * x1 + x2 * x2 + 3 * x3 * x3 + 7 * x4 * x4 + 12 * z * z
    assert num % 8 == 0, f"non-integral Q at {x}: {num}/8"
    return num // 8


def _check_r5_rowb_example() -> dict[str, Any]:
    """Full check of the paper's worked rank-five row-B (c=3) example."""
    weights = [1, 1, 3, 7, 12]
    g_mats: dict[int, list[list[int]]] = {}
    h_mats: dict[int, list[list[int]]] = {}
    first_rows: dict[int, list[int]] = {}
    ranks_mod2: dict[int, int] = {}
    strings_h: dict[int, list[int]] = {}
    series40: dict[int, list[int]] = {}

    for i in (2, 3):
        basis = rank5_basis(i)
        idx_val = abs(bareiss_det(basis))
        assert idx_val == 512, f"L_{i} index {idx_val} != 512"
        assert all(rank5_belongs(i, tuple(row)) for row in basis), f"L_{i} basis fails membership"
        g = _gram_from_basis(basis, weights, denom=8, scale=1)
        det_g = bareiss_det(g)
        assert det_g == 2016, f"L_{i} det G = {det_g} != 2016"
        assert all(g[a][b] % 2 == 0 for a in range(1, 5) for b in range(1, 5)), f"L_{i} G not even outside row/col 1"
        h = [[2 * val for val in row] for row in g]
        det_h = check_even_posdef(h, expected_det=64512, label=f"example.r5.B.L{i}")
        snf_h = smith_normal_form_z(h)
        assert prod(snf_h) == det_h
        g_mats[i] = g
        h_mats[i] = h
        first_rows[i] = g[0][:]
        ranks_mod2[i] = _rank_mod2(g)
        strings_h[i] = dyadic_ranks_from_factors(snf_h, width=4)
        cnt, _ = enumerate_schur(h, 40, expected_det=det_h)
        series40[i] = cnt

    assert first_rows[2] == [3, 2, 4, 2, 2], f"L_2 first row {first_rows[2]}"
    assert first_rows[3] == [3, 2, 5, 0, 6], f"L_3 first row {first_rows[3]}"
    assert ranks_mod2[2] == 1 and ranks_mod2[3] == 2, f"ranks mod 2: {ranks_mod2}"
    assert strings_h[2] == [0, 1, 3, 1] and strings_h[3] == [0, 2, 1, 2], f"strings: {strings_h}"
    assert series40[2] == series40[3], "L_2 and L_3 disagree on a(0..40)"
    assert series40[2][:11] == [1, 0, 0, 2, 2, 2, 2, 8, 4, 10, 16], f"a(0..10) = {series40[2][:11]}"

    # Sign map on ALL vectors in [-7..7]^5 belonging to L_2 or L_3 (exact bijection, involution, preserves Q).
    def box_vectors(i: int) -> set[tuple[int, ...]]:
        found: set[tuple[int, ...]] = set()
        for x1 in range(-7, 8):
            xs = [v for v in range(-7, 8) if (v - x1) % 4 == 0]
            zs = [v for v in range(-7, 8) if (v - x1) % 2 == 0]
            for x2 in xs:
                for x3 in xs:
                    for x4 in xs:
                        for z in zs:
                            vec = (x1, x2, x3, x4, z)
                            if rank5_belongs(i, vec):
                                found.add(vec)
        return found

    box2 = box_vectors(2)
    box3 = box_vectors(3)
    assert len(box2) == len(box3) and len(box2) > 0, (len(box2), len(box3))
    mapped2: set[tuple[int, ...]] = set()
    for x in box2:
        y = rank5_flip(2, 3, x)
        assert all(-7 <= c <= 7 for c in y), f"flip left box: {x} -> {y}"
        assert y in box3, f"flip(2,3) left L_3: {x} -> {y}"
        assert rank5_flip(3, 2, y) == x, f"flip not involution on {x}"
        assert _q_r5_rowb(y) == _q_r5_rowb(x), f"flip changed Q: {x} -> {y}"
        mapped2.add(y)
    assert mapped2 == box3, "flip(2,3) not surjective onto L_3 cap [-7..7]^5"
    for y in box3:
        x = rank5_flip(3, 2, y)
        assert x in box2 and rank5_flip(2, 3, x) == y and _q_r5_rowb(x) == _q_r5_rowb(y)

    return {
        "index": 512,
        "det_G": 2016,
        "first_rows_G": [first_rows[2], first_rows[3]],
        "rank_G_mod2": [ranks_mod2[2], ranks_mod2[3]],
        "strings_H": [strings_h[2], strings_h[3]],
        "box_radius": 7,
        "box_vectors_per_lattice": len(box2),
        "a_0_10": series40[2][:11],
        "a_0_40_sum": sum(series40[2]),
        "h_mats": h_mats,
    }


def run_example(pkg_root: Path, print_text: bool = True) -> dict[str, Any]:
    # 1. Paper's worked rank-five row-B (c=3) example, plus mod-16 even/odd flip spotlight.
    r5b = _check_r5_rowb_example()
    ex_even = (2, 2, 6, 6, 0)
    assert rank5_belongs(2, ex_even), f"ex_even not in L_2: {ex_even}"
    ex_even_img = rank5_flip(2, 3, ex_even)
    assert rank5_belongs(3, ex_even_img) and rank5_flip(3, 2, ex_even_img) == ex_even, "ex_even flip failed"
    ex_odd = (1, 1, 5, 13, 1)
    assert rank5_belongs(2, ex_odd), f"ex_odd not in L_2: {ex_odd}"
    ex_odd_img = rank5_flip(2, 3, ex_odd)
    assert rank5_belongs(3, ex_odd_img) and rank5_flip(3, 2, ex_odd_img) == ex_odd, "ex_odd flip failed"

    # 2. Rank-7 set 0, M1..M4 through T=8.
    low = json.loads((pkg_root / "data" / "low_ranks.json").read_text(encoding="utf-8"))
    for idx_pos, idx_i in enumerate((2, 3)):
        stored = unpack_matrix(low["rank5"]["cases"][1]["members"][idx_pos]["matrix"], expected_n=5)
        assert stored == r5b["h_mats"][idx_i], f"stored rank5 row B L_{idx_i} mismatch"
    r7_set0 = low["rank7"]["sets"][0]["matrices"]
    r7_ranks = []
    r7_heads = []
    for m_idx, m_obj in enumerate(r7_set0):
        h = unpack_matrix(m_obj, expected_n=7, label=f"rank7.M{m_idx + 1}")
        det = check_even_posdef(h, expected_det=442368)
        lvl = level_from_inverse(exact_inverse(h))
        assert lvl == 48
        snf = smith_normal_form_z(h)
        assert prod(snf) == det
        r7_ranks.append(dyadic_ranks_from_factors(snf, width=5))
        cnt, _ = enumerate_schur(h, 8, expected_det=det)
        r7_heads.append(cnt)
    assert all(x == r7_heads[0] for x in r7_heads[1:])
    assert r7_heads[0] == [1, 0, 0, 6, 6, 14, 32, 30, 44]

    # 3. Rank-9 spotlight rows: 0, 2 (2-cycle), 73 (fixed point), 4 and 31 (K_21 collision).
    ds = load_rank9_dataset(pkg_root)
    classes = ds["classes"]
    mats = [c["matrix"] for c in classes]
    for i in (0, 2, 73, 4, 31):
        h = mats[i]
        p = classes[i]["partner"]
        z = classes[i]["z"]
        check_even_posdef(h, expected_det=24 ** 9)
        inv = exact_inverse(h)
        lvl = level_from_inverse(inv)
        assert lvl == 576, f"row {i} level {lvl} != 576"
        k_dual = scaled_dual_from_inverse(inv, 576)
        assert matmul(matmul(transpose(z), k_dual), z) == mats[p], f"row {i} duality identity failed"
        assert bareiss_det(z) in (-1, 1), f"row {i} Z not unimodular"

    # Row 0 short vectors, span det, connectedness, K_20.
    cnt0_s, short0 = enumerate_schur(mats[0], 23, short_cap=23, expected_det=24 ** 9, direct_inner=True)
    cnt0_l, _ = enumerate_ldl_fraction(mats[0], 23, expected_det=24 ** 9)
    assert cnt0_s == cnt0_l, "row 0 Schur vs LDL mismatch"
    verify_short_norms(mats[0], short0)
    vecs0 = [v for _, v in short0]
    assert check_connected_nonorth(vecs0, mats[0]), "row 0 graph disconnected"
    span_det0 = span_gram_det(vecs0, 9)
    assert span_det0 == 8632918, f"row 0 span det {span_det0} != 8632918"
    k20_0 = weighted_trace_k(mats[0], short0, 20)
    assert k20_0 == weighted_pair_sum_k(mats[0], short0, 20) == 20797188, f"row 0 K_20={k20_0}"

    # Rows 4 and 31: K_20 separates them, K_21 collides.
    _, short4 = enumerate_schur(mats[4], 23, short_cap=23, expected_det=24 ** 9, direct_inner=True)
    _, short31 = enumerate_schur(mats[31], 23, short_cap=23, expected_det=24 ** 9, direct_inner=True)
    k20_4 = weighted_trace_k(mats[4], short4, 20)
    k20_31 = weighted_trace_k(mats[31], short31, 20)
    k21_4 = weighted_trace_k(mats[4], short4, 21)
    k21_31 = weighted_trace_k(mats[31], short31, 21)
    assert k20_4 == 19888644 and k20_31 == 19997508 and k20_4 != k20_31, f"K_20 mismatch: {k20_4}, {k20_31}"
    assert k21_4 == k21_31 == 31748772, f"K_21 mismatch: {k21_4}, {k21_31}"

    if print_text:
        print("PASS example (offline worked spotlight):")
        print(f"  rank5 row B (c=3) L2/L3: index={r5b['index']}, det G={r5b['det_G']}, first_rows={r5b['first_rows_G']}, even outside row/col 1")
        print(f"  rank5 row B rank(G mod 2)={r5b['rank_G_mod2']}, H=2G strings={r5b['strings_H']}")
        print(f"  rank5 row B box |coord|<={r5b['box_radius']}: {r5b['box_vectors_per_lattice']} vectors each, exact Q-preserving involution")
        print(f"  rank5 row B a(0..10)={r5b['a_0_10']}, a(0..40) equal (sum={r5b['a_0_40_sum']})")
        print(f"  rank5 flip L2->L3 (even): {ex_even} -> {ex_even_img}")
        print(f"  rank5 flip L2->L3 (odd):  {ex_odd} -> {ex_odd_img}")
        print(f"  rank7 set0 ranks (scales 0..4): {r7_ranks}")
        print(f"  rank7 set0 a(0..8): {r7_heads[0]}")
        print(f"  rank9 duality: 0<->2 (det Z0={bareiss_det(classes[0]['z'])}, det Z2={bareiss_det(classes[2]['z'])}), fixed 73 (det Z73={bareiss_det(classes[73]['z'])})")
        print(f"  rank9 row0: a(0..23) sum={sum(cnt0_s)}, span_det={span_det0}, K_20={k20_0}")
        print(f"  rank9 K_20 vs K_21: row4=({k20_4}, {k21_4}), row31=({k20_31}, {k21_31}) [collides at 21]")
        print(f"  rank9 two-cusp arithmetic: 2*(240+1) + 2*(240+1) = {2 * 241 * 2} > {10 * 1152 // 12} = 10*1152/12")

    r5b_summary = {k: v for k, v in r5b.items() if k != "h_mats"}
    return {
        "rank5_rowB_example": r5b_summary,
        "rank7_set0_head": r7_heads[0],
        "rank9_row0_span_det": span_det0,
        "rank9_row0_k20": k20_0,
        "rank9_collision21": {"row4": [k20_4, k21_4], "row31": [k20_31, k21_31]},
        "two_cusp_orders": [482, 482, 964, 960],
    }
