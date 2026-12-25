"""Direct verification of the 208 rank-nine matrices, duality, invariants, and two-cusp counts.

All local invariants, determinants, levels, dual maps, short-vector graphs, spans,
weighted traces, and theta coefficients are recomputed directly from the stored
integer matrices and integral basis maps Z. No label or stored digest is trusted
as mathematical evidence.

Precision note at p = 2:
For det(H) = 24^9 = 2^{27} * 3^9, the sum of all 2-adic invariant-factor valuations
is 27, so every individual valuation is at most 27 (in fact at most 5 here). Algorithm 2
performs unit-pivot elimination modulo 2^M with M = 28 > 27. Whenever no odd entry
remains in the active Schur complement, dividing out a factor of 2 leaves at least
M - max_i v_2(s_i) >= 1 bits at every step (in fact >= 23 bits here), so odd pivots
remain invertible and no factor can vanish modulo the current modulus. (Note that
choosing M <= max_i v_2(s_i), such as M = 5, exhausts the modulus and is rejected.)
Algorithm 1 computes the exact integral Smith normal form over Z with no modular
cutoff, providing an independent check of both the 2-adic and 3-adic invariant factors.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import prod
from pathlib import Path
from typing import Any

from .linalg import (
    bareiss_det,
    check_connected_nonorth,
    check_even_posdef,
    dyadic_ranks_from_factors,
    dyadic_valuations_mod2,
    exact_inverse,
    level_from_inverse,
    matmul,
    reject_non_int_json,
    require_int,
    scaled_dual_from_inverse,
    smith_normal_form_z,
    span_gram_det,
    transpose,
    unpack_matrix,
    v2,
    validate_int_matrix,
)
from .theta import (
    enumerate_ldl_fraction,
    enumerate_schur,
    enumerate_schur_with_short,
    unweighted_pair_sum_j,
    unweighted_trace_j,
    verify_short_norms,
    weighted_pair_sum_k,
    weighted_trace_k,
)

EXPECTED_GENUS_COUNTS = {
    (0, 1, 1, 5, 1, 1): 4,
    (0, 1, 2, 3, 2, 1): 4,
    (0, 1, 3, 1, 3, 1): 16,
    (0, 1, 3, 2, 1, 2): 20,
    (0, 2, 1, 2, 3, 1): 20,
    (0, 2, 1, 3, 1, 2): 40,
    (0, 2, 2, 1, 2, 2): 16,
    (0, 3, 1, 1, 1, 3): 88,
}
EXPECTED_SHORT_COUNTS = {11: 1, 14: 2, 15: 2, 17: 4, 18: 2, 20: 8, 21: 4, 23: 12}
EXPECTED_FIXED = [73, 74, 77, 87]
EXPECTED_COUNT_60_SUM = 4877
EXPECTED_COUNT_240_SUM = 2397965


def load_rank9_dataset(pkg_root: Path) -> dict[str, Any]:
    path = pkg_root / "data" / "rank9_bank208.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    reject_non_int_json(raw, "rank9_bank208")
    if raw.get("schema") != "rank9-bank208-v1":
        raise ValueError(f"unexpected rank9 schema: {raw.get('schema')!r}")
    n = require_int(raw["n"], "n")
    count = require_int(raw["count"], "count")
    scale = require_int(raw["scale"], "scale")
    det_exp = require_int(raw["det_expected"], "det_expected")
    cap_full = require_int(raw["cutoff_two_cusp"], "cutoff_two_cusp")
    cap_short = require_int(raw["cutoff_short"], "cutoff_short")
    cap_trace = require_int(raw["cutoff_trace"], "cutoff_trace")
    if n != 9 or scale != 576 or det_exp != 24 ** 9:
        raise ValueError(f"unexpected rank9 header parameters: n={n}, scale={scale}, det={det_exp}")
    if cap_full < 240:
        raise ValueError(f"two-cusp cutoff {cap_full} < 240 is inadequate (need 2*(T+1)+2*(T+1) > 960)")
    if cap_short != 23 or cap_trace != 20:
        raise ValueError(f"unexpected short/trace cutoffs: short={cap_short}, trace={cap_trace}")
    classes = raw["classes"]
    if not isinstance(classes, list) or len(classes) != count or count != 208:
        raise ValueError(f"expected 208 classes, got {len(classes) if isinstance(classes, list) else type(classes).__name__}")

    parsed = []
    seen_upper: set[tuple[int, ...]] = set()
    for i, entry in enumerate(classes):
        if not isinstance(entry, dict) or set(entry.keys()) != {"index", "matrix", "partner", "z"}:
            raise ValueError(f"class {i} must have exact keys index, matrix, partner, z")
        idx = require_int(entry["index"], f"classes[{i}].index")
        if idx != i:
            raise ValueError(f"class index mismatch at {i}: got {idx}")
        h = unpack_matrix(entry["matrix"], expected_n=9, label=f"classes[{i}].matrix")
        upper_key = tuple(entry["matrix"]["upper"])
        if upper_key in seen_upper:
            raise ValueError(f"duplicate matrix encountered at index {i}")
        seen_upper.add(upper_key)
        partner = require_int(entry["partner"], f"classes[{i}].partner")
        if not (0 <= partner < count):
            raise ValueError(f"partner index {partner} out of range at {i}")
        z = validate_int_matrix(entry["z"], 9, label=f"classes[{i}].z")
        parsed.append({"index": i, "matrix": h, "partner": partner, "z": z})
    return {
        "n": n,
        "count": count,
        "scale": scale,
        "det_expected": det_exp,
        "cutoff_two_cusp": cap_full,
        "cutoff_short": cap_short,
        "cutoff_trace": cap_trace,
        "classes": parsed,
    }


def _count_worker(args: tuple[list[list[int]], int, int]) -> list[int]:
    h, stop, det_exp = args
    counts, _ = enumerate_schur(h, stop, short_cap=None, expected_det=det_exp, direct_inner=False)
    return counts


def verify_rank9(
    pkg_root: Path,
    cutoff: int = 240,
    workers: int = 1,
    only_indices: list[int] | None = None,
    print_text: bool = True,
) -> dict[str, Any]:
    if cutoff < 23:
        raise ValueError(f"cutoff must be >= 23, got {cutoff}")
    if workers < 1 or workers > 16:
        raise ValueError(f"workers must be in 1..16, got {workers}")

    ds = load_rank9_dataset(pkg_root)
    classes = ds["classes"]
    n = ds["n"]
    scale = ds["scale"]
    det_exp = ds["det_expected"]
    cap_short = ds["cutoff_short"]
    cap_trace = ds["cutoff_trace"]
    mats = [c["matrix"] for c in classes]

    partial = only_indices is not None and sorted(set(only_indices)) != list(range(len(classes)))
    if only_indices is None:
        selected = list(range(len(classes)))
    else:
        for idx in only_indices:
            if not (0 <= idx < len(classes)):
                raise ValueError(f"index {idx} out of range 0..{len(classes) - 1}")
        selected = sorted(set(only_indices))

    # 1. Check matrix positivity, evenness, determinant, level, ordinary inverse, Z, involution, Smith ranks.
    det_z_signs = Counter()
    fixed_points: list[int] = []
    fixed_det_z: dict[int, int] = {}
    cycle_det_prod = Counter()
    levels_seen = Counter()
    rank_counts = Counter()
    k_rows: list[list[int]] = []
    j_rows: list[list[int]] = []
    first_span = Counter()
    span_det_row0: int | None = None
    pair_sum_cross_checked = 0
    ldl_cross_checked = 0

    # Check involution globally whenever full dataset is loaded.
    for i in range(len(classes)):
        p = classes[i]["partner"]
        if classes[p]["partner"] != i:
            raise ValueError(f"partner map is not an involution at index {i} -> {p} -> {classes[p]['partner']}")

    # Pre-check structural properties across all selected rows.
    for i in selected:
        c = classes[i]
        h = c["matrix"]
        p = c["partner"]
        z = c["z"]
        check_even_posdef(h, expected_det=det_exp, label=f"H[{i}]")
        inv = exact_inverse(h)
        lvl = level_from_inverse(inv)
        if scale % lvl != 0:
            raise ValueError(f"H[{i}] level {lvl} does not divide {scale}")
        levels_seen[lvl] += 1
        k_dual = scaled_dual_from_inverse(inv, scale)
        # Ordinary inverse identity: Z^t (576 H_i^{-1}) Z = H_partner (printed coordinate order).
        transformed = matmul(matmul(transpose(z), k_dual), z)
        if transformed != mats[p]:
            raise ValueError(f"duality identity Z^t (576 H[{i}]^-1) Z != H[{p}]")
        dz = bareiss_det(z)
        if dz not in (-1, 1):
            raise ValueError(f"Z[{i}] is not unimodular: det = {dz}")
        det_z_signs[dz] += 1
        if i == p:
            fixed_points.append(i)
            fixed_det_z[i] = dz
        elif p > i:
            dz_p = bareiss_det(classes[p]["z"])
            cycle_det_prod[dz * dz_p] += 1

        # Dyadic Smith ranks by exact integral SNF AND unit-pivot mod 2^28 (plus 2^36 check).
        snf = smith_normal_form_z(h)
        if prod(snf) != det_exp:
            raise ValueError(f"H[{i}] SNF product {prod(snf)} != {det_exp}")
        v2_snf = sorted(v2(f) for f in snf)
        v2_det = v2(det_exp)
        assert v2_det == 27 and sum(v2_snf) == v2_det
        v2_mod28 = dyadic_valuations_mod2(h, precision=v2_det + 1)
        if v2_mod28 != v2_snf:
            raise ValueError(f"H[{i}] 2-adic mod-2^28 valuations {v2_mod28} != exact SNF {v2_snf}")
        if i == 0:
            v2_mod36 = dyadic_valuations_mod2(h, precision=v2_det + 9)
            if v2_mod36 != v2_snf:
                raise ValueError("H[0] mod-2^36 valuations disagree with exact SNF")
        ranks = tuple(dyadic_ranks_from_factors(snf, width=6))
        rank_counts[ranks] += 1

    # 2. Count short vectors through 23, verify indecomposability and weighted/unweighted traces,
    #    and count theta through `cutoff`.
    common_counts: list[int] | None = None
    grand_total = 0
    for i in selected:
        h = mats[i]
        short_cnt, short = enumerate_schur_with_short(h, min(cutoff, 60) if workers > 1 and cutoff > 60 else cutoff, cap_short, expected_det=det_exp)
        if short_cnt[0] != 1:
            raise ValueError(f"H[{i}] omitted origin: a(0) = {short_cnt[0]}")
        verify_short_norms(h, short)
        # Check exact short-vector pair counts through 23.
        pair_counts = Counter(e for e, _ in short)
        if dict(pair_counts) != EXPECTED_SHORT_COUNTS:
            raise ValueError(f"H[{i}] short-vector counts mismatch: {dict(pair_counts)}")
        # Check a_H(t) == 2 * pair_count(t) for 1..23 (both signs accounted for).
        for t in range(1, cap_short + 1):
            want_at = 2 * pair_counts.get(t, 0)
            if short_cnt[t] != want_at:
                raise ValueError(f"H[{i}] coefficient a({t}) = {short_cnt[t]}, expected {want_at} (missing sign?)")
        # No sum of two short exponents <= 23 belongs to the short exponent set.
        exps = set(pair_counts.keys())
        for a in exps:
            for b in exps:
                if a + b in exps:
                    raise ValueError(f"short exponent set closed under {a}+{b}={a+b}")
        # Connectedness and full span through 23 (and record first span at 21 vs 23).
        vecs23 = [v for _, v in short]
        vecs21 = [v for e, v in short if e <= 21]
        if not check_connected_nonorth(vecs23, h):
            raise ValueError(f"H[{i}] short-vector nonorthogonality graph is disconnected")
        d23 = span_gram_det(vecs23, n)
        if d23 <= 0:
            raise ValueError(f"H[{i}] short vectors through 23 fail to span R^9 (det={d23})")
        d21 = span_gram_det(vecs21, n)
        first_span[21 if d21 > 0 else 23] += 1
        if i == 0:
            span_det_row0 = d23

        # Independent rational LDL^T cross-check on all rows through T=23 (fast: 19..35 pairs).
        cnt_ldl, short_ldl = enumerate_ldl_fraction(h, cap_short, expected_det=det_exp)
        if cnt_ldl != short_cnt[: cap_short + 1]:
            raise ValueError(f"H[{i}] rational LDL^T disagrees with integer Schur through {cap_short}")
        set_s = {(e, v) for e, v in short}
        set_l = {(e, v) for e, v in short_ldl}
        if set_s != set_l:
            raise ValueError(f"H[{i}] short-vector sets differ between integer Schur and rational LDL^T")
        ldl_cross_checked += 1
        # Cross-check unstepped direct inner division vs stepped finite-difference inner loop on row 0.
        if i == 0 and cutoff >= 60:
            cnt_direct60, _ = enumerate_schur(h, 60, short_cap=None, expected_det=det_exp, direct_inner=True)
            if cnt_direct60 != short_cnt[:61]:
                raise ValueError("H[0] direct_inner disagrees with stepped inner recurrence through T=60")

        # Weighted trace K_T at 17, 18, 20, 21, 23 (cross-checked with explicit ordered pair sum)
        # and unweighted cumulative J_T at 20, 21, 23.
        k_vals = [weighted_trace_k(h, short, t) for t in (17, 18, 20, 21, 23)]
        k_pair = [weighted_pair_sum_k(h, short, t) for t in (17, 18, 20, 21, 23)]
        if k_vals != k_pair:
            raise ValueError(f"H[{i}] weighted trace K_T != explicit pair sum: {k_vals} vs {k_pair}")
        k_rows.append(k_vals)
        j_vals = [unweighted_trace_j(h, short, t) for t in (11, 14, 15, 17, 18, 20, 21, 23)]
        j_pair = [unweighted_pair_sum_j(h, short, t) for t in (20, 21, 23)]
        if j_vals[5:] != j_pair:
            raise ValueError(f"H[{i}] unweighted trace J_T != explicit pair sum")
        j_rows.append(j_vals)
        pair_sum_cross_checked += 1

        if not (workers > 1 and cutoff > 60):
            if len(short_cnt) != cutoff + 1:
                raise ValueError(f"H[{i}] count length {len(short_cnt)} != {cutoff + 1}")
            if common_counts is None:
                common_counts = short_cnt
            elif short_cnt != common_counts:
                diff = next(t for t in range(cutoff + 1) if short_cnt[t] != common_counts[t])
                raise ValueError(f"H[{i}] theta differs from H[{selected[0]}] at t={diff}: {short_cnt[diff]} vs {common_counts[diff]}")
            grand_total += sum(short_cnt)
        else:
            if common_counts is None:
                common_counts = short_cnt
            elif short_cnt != common_counts:
                diff = next(t for t in range(len(short_cnt)) if short_cnt[t] != common_counts[t])
                raise ValueError(f"H[{i}] theta differs at t={diff}")

    # Optional parallel full-cutoff count when workers > 1 and cutoff > 60.
    if workers > 1 and cutoff > 60:
        tasks = [(mats[i], cutoff, det_exp) for i in selected]
        head_60 = common_counts
        common_counts = None
        grand_total = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, arr in zip(selected, pool.map(_count_worker, tasks)):
                if len(arr) != cutoff + 1 or arr[0] != 1:
                    raise ValueError(f"H[{i}] invalid full count array")
                if arr[:61] != head_60:
                    raise ValueError(f"H[{i}] full count disagrees with 60-cutoff check")
                if common_counts is None:
                    common_counts = arr
                elif arr != common_counts:
                    diff = next(t for t in range(cutoff + 1) if arr[t] != common_counts[t])
                    raise ValueError(f"H[{i}] theta differs from H[{selected[0]}] at t={diff}")
                grand_total += sum(arr)

    assert common_counts is not None

    # Validate global invariants when all 208 rows are checked.
    k_distinct: list[int] = [len({r[col] for r in k_rows}) for col in range(5)]
    j_prefix_distinct = [len({tuple(r[: col + 1]) for r in j_rows}) for col in range(8)]
    foil21_indices: list[int] = []
    if not partial:
        if fixed_points != EXPECTED_FIXED:
            raise ValueError(f"unexpected involution fixed points: {fixed_points}")
        if dict(rank_counts) != EXPECTED_GENUS_COUNTS:
            raise ValueError(f"dyadic genus counts mismatch: {dict(rank_counts)}")
        if k_distinct != [196, 205, 208, 207, 207]:
            raise ValueError(f"distinct K_T counts at (17,18,20,21,23) mismatch: {k_distinct}")
        # Confirm K_21 collision explicitly.
        k21_counts = Counter(r[3] for r in k_rows)
        foil21_indices = [i for i, r in enumerate(k_rows) if k21_counts[r[3]] > 1]
        if foil21_indices != [4, 31]:
            raise ValueError(f"unexpected K_21 collision indices: {foil21_indices}")
        if k_rows[4][3] != 31748772 or k_rows[4][2] != 19888644 or k_rows[31][2] != 19997508:
            raise ValueError("unexpected K_20 / K_21 values at collision pair (4, 31)")
        if k_rows[0][2] != 20797188:
            raise ValueError(f"unexpected K_20 at index 0: {k_rows[0][2]}")
        if min(r[2] for r in k_rows) != 18487140 or max(r[2] for r in k_rows) != 22922244:
            raise ValueError("unexpected K_20 min/max range")
        if span_det_row0 != 8632918:
            raise ValueError(f"unexpected row-0 span determinant: {span_det_row0}")
        if dict(first_span) != {21: 162, 23: 46}:
            raise ValueError(f"unexpected first-span counts: {dict(first_span)}")
        if j_prefix_distinct[5] != 207 or j_prefix_distinct[6] != 208:
            raise ValueError(f"unexpected unweighted J prefix counts: {j_prefix_distinct}")
        # Cross-check sum of coefficients at key cutoffs.
        if cutoff >= 60 and sum(common_counts[:61]) != EXPECTED_COUNT_60_SUM:
            raise ValueError(f"sum through 60 is {sum(common_counts[:61])}, expected {EXPECTED_COUNT_60_SUM}")
        if cutoff >= 240:
            if sum(common_counts[:241]) != EXPECTED_COUNT_240_SUM:
                raise ValueError(f"sum through 240 is {sum(common_counts[:241])}, expected {EXPECTED_COUNT_240_SUM}")
            if grand_total != 208 * EXPECTED_COUNT_240_SUM:
                raise ValueError(f"grand total {grand_total} != {208 * EXPECTED_COUNT_240_SUM}")

    # Two-cusp order arithmetic check (weight 10, level 576, index 1152, Sturm/valence bound 960).
    cusp_order_inf = 2 * (cutoff + 1)
    cusp_order_zero = 2 * (cutoff + 1)  # guaranteed by checked involution Z^t(576 H^-1)Z = H_partner
    valence_bound = 10 * 1152 // 12
    two_cusp_sufficient = (not partial) and (cusp_order_inf + cusp_order_zero > valence_bound)

    if print_text:
        tag = "INCOMPLETE partial" if partial else ("PASS" if two_cusp_sufficient else "PASS_PARTIAL_CUTOFF")
        print(f"{tag} rank9 (rows={len(selected)}/208, cutoff={cutoff}, workers={workers}):")
        print(f"  levels={dict(sorted(levels_seen.items()))} det=24^9={det_exp}")
        print(f"  involution fixed={fixed_points} fixed_det_Z={fixed_det_z} det(Z) signs={dict(sorted(det_z_signs.items()))} cycle_det_prod={dict(sorted(cycle_det_prod.items()))}")
        print(f"  genera={len(rank_counts)} rank_counts={ {''.join(str(x) for x in k[1:]): v for k, v in sorted(rank_counts.items())} }")
        print(f"  short T<=23: pair_counts={EXPECTED_SHORT_COUNTS}, span_first={dict(sorted(first_span.items()))}, row0_span_det={span_det_row0}")
        print(f"  K_T distinct at (17,18,20,21,23): {k_distinct}; K_21 collision={foil21_indices}")
        print(f"  J_T prefix distinct at (11,14,15,17,18,20,21,23): {j_prefix_distinct}")
        print(f"  cross-checks: rational_LDL_T<=23={ldl_cross_checked}, explicit_pair_sum={pair_sum_cross_checked}")
        print(f"  theta T=0..{cutoff}: sum_per_matrix={sum(common_counts)} grand_total={grand_total}")
        print(f"  two-cusp order check: {cusp_order_inf}+{cusp_order_zero}={cusp_order_inf + cusp_order_zero} vs bound {valence_bound} (sufficient={two_cusp_sufficient})")

    return {
        "partial": partial,
        "rows_checked": len(selected),
        "cutoff": cutoff,
        "workers": workers,
        "levels": {str(k): v for k, v in sorted(levels_seen.items())},
        "fixed_points": fixed_points,
        "fixed_det_z": {str(k): v for k, v in sorted(fixed_det_z.items())},
        "det_z_signs": {str(k): v for k, v in sorted(det_z_signs.items())},
        "cycle_det_prod": {str(k): v for k, v in sorted(cycle_det_prod.items())},
        "genus_count": len(rank_counts),
        "rank_counts": {"".join(str(x) for x in k[1:]): v for k, v in sorted(rank_counts.items())},
        "k_distinct": k_distinct,
        "foil21_indices": foil21_indices,
        "k20_min": min(r[2] for r in k_rows),
        "k20_max": max(r[2] for r in k_rows),
        "j_prefix_distinct": j_prefix_distinct,
        "first_span": {str(k): v for k, v in sorted(first_span.items())},
        "row0_span_det": span_det_row0,
        "sum_per_matrix": sum(common_counts),
        "grand_total": grand_total,
        "cusp_order_total": cusp_order_inf + cusp_order_zero,
        "valence_bound": valence_bound,
        "two_cusp_sufficient": two_cusp_sufficient,
        "counts_head": common_counts[:25],
    }
