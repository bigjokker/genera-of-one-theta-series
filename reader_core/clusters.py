"""Independent recount of the finite dyadic ambiguity table through mass nine.

For a connected cluster of marked odd-block sites S (starting at 1, successive gaps
in {1, 2}), an admissible rank list r = (r_0, r_1, ..., r_{last+1}) satisfies:
- r_j >= 1 (any integer) for j in S,
- r_j >= 0 (even integer) for j not in S,
- total mass sum r_j = m.
The invariant key of the cluster is:
- the gap tuple (s_2 - s_1, ..., s_k - s_{k-1}),
- mass m,
- first moment sum j * r_j,
- internal unmarked values h(g) = sum_{j<g} (g - j) r_j for g in [2, max(S)] \\ S.

Implements two independent algorithms:
1. Multigraded generating-series expansion.
2. Direct recursive backtracking enumeration.
Also computes the global maximum over products of disjoint clusters for each mass 1..max_m.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
from typing import Any


def _cluster_key(gaps_tuple: tuple[int, ...], r: tuple[int, ...], unmarked_interior: list[int]) -> tuple[int, ...]:
    mass = sum(r)
    moment = sum(i * u for i, u in enumerate(r))
    return (mass, moment, *(sum((g - j) * r[j] for j in range(g)) for g in unmarked_interior))


def _sites_and_interior(gap_pattern: tuple[int, ...]) -> tuple[list[int], list[int]]:
    sites = [1]
    for step in gap_pattern:
        sites.append(sites[-1] + step)
    site_set = set(sites)
    interior = [g for g in range(2, sites[-1]) if g not in site_set]
    return sites, interior


def recount_series(max_mass: int = 9) -> dict[str, Any]:
    """Algorithm 1: multigraded generating-series expansion over all connected patterns."""
    totals = Counter()
    max_single = [0] * (max_mass + 1)
    winners: list[list[dict[str, Any]]] = [[] for _ in range(max_mass + 1)]
    seen_patterns = 0
    for k in range(1, max_mass + 1):
        for gap_pattern in product((1, 2), repeat=k - 1):
            seen_patterns += 1
            sites, interior = _sites_and_interior(gap_pattern)
            site_set = set(sites)
            length = sites[-1] + 2
            base = tuple(1 if j in site_set else 0 for j in range(length))

            def grade(vec: tuple[int, ...]) -> tuple[int, ...]:
                return _cluster_key(gap_pattern, vec, interior)

            coeff: dict[tuple[int, ...], list[tuple[int, ...]]] = {grade(base): [base]}
            for idx, b in enumerate(base):
                step = 2 - b
                unit = tuple(step if j == idx else 0 for j in range(length))
                ugrade = grade(unit)
                nxt: dict[tuple[int, ...], list[tuple[int, ...]]] = defaultdict(list)
                for key, lists in coeff.items():
                    max_q = (max_mass - key[0]) // step
                    for q in range(max_q + 1):
                        nkey = tuple(a + q * g for a, g in zip(key, ugrade))
                        if q == 0:
                            nxt[nkey].extend(lists)
                        else:
                            delta = tuple(q * u for u in unit)
                            nxt[nkey].extend(tuple(x + y for x, y in zip(v, delta)) for v in lists)
                coeff = nxt

            for key, lists in coeff.items():
                m = key[0]
                if m < 1 or m > max_mass:
                    continue
                if len(set(lists)) != len(lists):
                    raise AssertionError(f"duplicate list generated for pattern {gap_pattern}, key {key}")
                cnt = len(lists)
                totals[m] += cnt
                if cnt > max_single[m]:
                    max_single[m] = cnt
                    winners[m] = []
                if cnt == max_single[m]:
                    winners[m].append(
                        {
                            "gaps": list(gap_pattern),
                            "sites": sites,
                            "interior_unmarked": interior,
                            "mass": m,
                            "moment": key[1],
                            "interior_h": list(key[2:]),
                            "lists": [list(v) for v in sorted(lists)],
                        }
                    )

    max_with_products = max_single[:]
    product_best = [0] * (max_mass + 1)
    for m in range(1, max_mass + 1):
        best_prod = 0
        for j in range(1, m):
            cand = max_with_products[j] * max_with_products[m - j]
            if cand > best_prod:
                best_prod = cand
        product_best[m] = best_prod
        if best_prod > max_with_products[m]:
            max_with_products[m] = best_prod

    return {
        "max_mass": max_mass,
        "patterns_tested": seen_patterns,
        "totals": [totals[m] for m in range(1, max_mass + 1)],
        "max_single": max_single[1:],
        "max_proper_product": product_best[1:],
        "max_overall": max_with_products[1:],
        "winners": winners[1:],
    }


def recount_backtrack(max_mass: int = 9) -> dict[str, Any]:
    """Algorithm 2: direct recursive backtracking enumeration (independent cross-check)."""
    totals = Counter()
    max_single = [0] * (max_mass + 1)
    groups: dict[tuple[Any, ...], list[list[int]]] = defaultdict(list)

    for k in range(1, max_mass + 1):
        for gap_pattern in product((1, 2), repeat=k - 1):
            sites, interior = _sites_and_interior(gap_pattern)
            site_set = set(sites)
            length = sites[-1] + 2
            min_tail = [0] * (length + 1)
            for j in range(length - 1, -1, -1):
                min_tail[j] = min_tail[j + 1] + (1 if j in site_set else 0)
            cur = [0] * length

            def walk(pos: int, left: int) -> None:
                if pos == length:
                    m = max_mass - left
                    if m < 1:
                        return
                    key_num = _cluster_key(gap_pattern, tuple(cur), interior)
                    full_key = (gap_pattern, *key_num)
                    groups[full_key].append(cur[:])
                    totals[m] += 1
                    cnt = len(groups[full_key])
                    if cnt > max_single[m]:
                        max_single[m] = cnt
                    return
                if pos in site_set:
                    step = 1
                    start = 1
                else:
                    step = 2
                    start = 0
                hi = left - min_tail[pos + 1]
                for val in range(start, hi + 1, step):
                    cur[pos] = val
                    walk(pos + 1, left - val)

            walk(0, max_mass)

    max_with_products = max_single[:]
    for m in range(1, max_mass + 1):
        for j in range(1, m):
            cand = max_with_products[j] * max_with_products[m - j]
            if cand > max_with_products[m]:
                max_with_products[m] = cand

    return {
        "max_mass": max_mass,
        "totals": [totals[m] for m in range(1, max_mass + 1)],
        "max_single": max_single[1:],
        "max_overall": max_with_products[1:],
        "winners_count": [
            sum(1 for k, v in groups.items() if k[1] == m and len(v) == max_single[m])
            for m in range(1, max_mass + 1)
        ],
    }


def verify_clusters(max_mass: int = 9, print_text: bool = True) -> dict[str, Any]:
    res1 = recount_series(max_mass)
    res2 = recount_backtrack(max_mass)

    assert res1["totals"] == res2["totals"], (res1["totals"], res2["totals"])
    assert res1["max_single"] == res2["max_single"], (res1["max_single"], res2["max_single"])
    assert res1["max_overall"] == res2["max_overall"], (res1["max_overall"], res2["max_overall"])
    assert [len(w) for w in res1["winners"]] == res2["winners_count"]

    if max_mass == 9:
        assert res1["totals"] == [1, 3, 11, 34, 108, 336, 1049, 3267, 10179], res1["totals"]
        assert res1["max_single"] == [1, 1, 1, 1, 2, 2, 4, 6, 9], res1["max_single"]
        assert res1["max_proper_product"] == [0, 1, 1, 1, 1, 2, 2, 4, 6], res1["max_proper_product"]
        assert res1["max_overall"] == [1, 1, 1, 1, 2, 2, 4, 6, 9], res1["max_overall"]
        w9 = res1["winners"][8]
        assert len(w9) == 1
        assert w9[0]["sites"] == [1, 2, 3, 4, 5] and w9[0]["moment"] == 27 and w9[0]["interior_h"] == []

    # Check interior unmarked positions actually appeared and were keyed.
    interior_checked = sum(
        1 for wlist in res1["winners"] for w in wlist if len(w["interior_unmarked"]) > 0
    )
    if print_text:
        print(f"PASS clusters (1..{max_mass}, two independent algorithms agree):")
        print(f"  patterns tested: {res1['patterns_tested']}")
        print(f"  labelled list totals: {res1['totals']}")
        print(f"  single-cluster maxima: {res1['max_single']}")
        print(f"  best proper-product maxima: {res1['max_proper_product']}")
        print(f"  overall maxima (with products): {res1['max_overall']}")
        print(f"  maximizing-key counts: {[len(w) for w in res1['winners']]}")
        if max_mass == 9:
            w9 = res1["winners"][8][0]
            print(f"  mass-9 unique maximizing key: sites={w9['sites']} moment={w9['moment']} lists={len(w9['lists'])}")
        print(f"  maximizing keys with interior unmarked positions: {interior_checked}")
    return res1
