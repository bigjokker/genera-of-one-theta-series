"""Hostile and negative test suite run strictly on disposable temporary copies.

Every mathematical mutation test re-hashes SHA256SUMS on its temporary copy before
invoking reader.py as a subprocess. This proves the mathematical checks reject
corrupted inputs and broken code even when file-digest identity passes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from .linalg import dyadic_valuations_mod2, unpack_matrix
from .rank9 import load_rank9_dataset, verify_rank9
from .theta import enumerate_schur, weighted_trace_k


def _rehash_copy(root: Path) -> None:
    lines: list[str] = []
    for dp, dn, fn in os.walk(root):
        if Path(dp) == root:
            dn[:] = [d for d in dn if d != ".git"]
        dn[:] = sorted(d for d in dn if d != "__pycache__")
        for name in sorted(fn):
            p = Path(dp) / name
            rel = p.relative_to(root).as_posix()
            if rel == "SHA256SUMS":
                continue
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{digest}  {rel}")
    lines.sort(key=lambda s: s.split("  ", 1)[1])
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _copy_pkg(src: Path, dst: Path) -> None:
    def ignore(directory: str, names: list[str]) -> set[str]:
        bad = set()
        for name in names:
            if name == "__pycache__" or (Path(directory) == src and name == ".git"):
                bad.add(name)
        return bad

    shutil.copytree(src, dst, ignore=ignore)


def _run_py(script: Path, args: list[str], extra_flags: list[str] | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-I", *(extra_flags or []), "-B", str(script), *args]
    return subprocess.run(cmd, cwd=str(script.parent), capture_output=True, text=True, timeout=timeout)


def _mutate_json(path: Path, fn: Callable[[dict[str, Any]], None]) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    fn(obj)
    path.write_text(json.dumps(obj, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def _replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise AssertionError(f"expected exactly 1 occurrence of {old!r} in {path.name}, found {text.count(old)}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")


def run_all(pkg_root: Path, print_text: bool = True) -> dict[str, Any]:
    results: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append({"name": name, "passed": ok, "detail": detail})
        if print_text:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    def hash_bypass_test(
        name: str,
        mutate_fn: Callable[[Path], None],
        stage: str,
        extra_args: list[str] | None = None,
        expect_rc: int = 1,
        expect_substr: str = "",
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "pkg copy"
            _copy_pkg(pkg_root, copy)
            mutate_fn(copy)
            _rehash_copy(copy)
            # Confirm identity check actually passes on the damaged copy.
            id_proc = _run_py(copy / "integrity.py", [])
            if id_proc.returncode != 0:
                record(name, False, f"re-hashed copy failed integrity unexpectedly: {id_proc.stderr.strip()}")
                return
            proc = _run_py(copy / "reader.py", [stage, *(extra_args or [])])
            combined = proc.stdout + "\n" + proc.stderr
            ok = proc.returncode == expect_rc and (not expect_substr or expect_substr in combined)
            snippet = (proc.stderr.strip().splitlines() or proc.stdout.strip().splitlines() or [""])[-1][:140]
            record(name, ok, f"rc={proc.returncode} (want {expect_rc}) | {snippet}")

    if print_text:
        print("Running damage and interface-guard tests on disposable copies:", flush=True)

    # 1. Changed scale (multiply H[0] by 2 -> scale/det broken even with re-hashed SHA256SUMS).
    hash_bypass_test(
        "changed_scale",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: o["classes"][0]["matrix"].update(
                {"upper": [2 * x for x in o["classes"][0]["matrix"]["upper"]]}
            ),
        ),
        "example",
        expect_substr="determinant mismatch",
    )

    # 2. Odd diagonal (breaks even bilinear Gram requirement).
    hash_bypass_test(
        "odd_diagonal",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: o["classes"][0]["matrix"]["upper"].__setitem__(0, o["classes"][0]["matrix"]["upper"][0] + 1),
        ),
        "example",
        expect_substr="odd",
    )

    # 3. Omitted sign (count half-ball with weight 1 instead of 2).
    hash_bypass_test(
        "omitted_sign",
        lambda d: _replace_once(
            d / "reader_core" / "theta.py",
            "counts[f] += 2",
            "counts[f] += 1",
        ),
        "example",
        expect_substr="AssertionError",
    )

    # 4. Omitted zero (set a_H(0) = 0 instead of 1 in enumerate_schur).
    hash_bypass_test(
        "omitted_zero",
        lambda d: _replace_once(
            d / "reader_core" / "theta.py",
            "    counts = [0] * (stop + 1)\n    counts[0] = 1\n    short: list[tuple[int, tuple[int, ...]]] = []\n    x = [0] * n\n    collect",
            "    counts = [0] * (stop + 1)\n    counts[0] = 0\n    short: list[tuple[int, tuple[int, ...]]] = []\n    x = [0] * n\n    collect",
        ),
        "example",
        expect_substr="AssertionError",
    )

    # 5. Repeated matrix in rank-9 bank.
    hash_bypass_test(
        "repeated_matrix",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: o["classes"][1].update({"matrix": o["classes"][0]["matrix"]}),
        ),
        "example",
        expect_substr="duplicate matrix",
    )

    # 6. Wrong dual permutation (swap partner indices of rows 0 and 1).
    hash_bypass_test(
        "wrong_dual_permutation",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: (
                o["classes"][0].__setitem__("partner", 3),
                o["classes"][3].__setitem__("partner", 0),
            ),
        ),
        "example",
        expect_substr="AssertionError",
    )

    # 7. Wrong dual basis Z (corrupt one entry).
    hash_bypass_test(
        "wrong_dual_basis_entry",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: o["classes"][0]["z"][0].__setitem__(0, o["classes"][0]["z"][0][0] + 1),
        ),
        "example",
        expect_substr="AssertionError",
    )

    # 8. Non-unimodular dual basis Z (scale row 0 by 2 -> |det Z| = 2).
    hash_bypass_test(
        "non_unimodular_dual_basis",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: o["classes"][0].__setitem__(
                "z", [[2 * x for x in o["classes"][0]["z"][0]]] + o["classes"][0]["z"][1:]
            ),
        ),
        "example",
        expect_substr="AssertionError",
    )

    # 9. Wrong trace normalization (drop exponent weight e in weighted_trace_k).
    hash_bypass_test(
        "wrong_trace_normalization",
        lambda d: _replace_once(
            d / "reader_core" / "theta.py",
            "exi = e * x[i]",
            "exi = x[i]",
        ),
        "example",
        expect_substr="AssertionError",
    )

    # 10. Tie on the cutoff: header cutoff_trace=21 AND math-level K_21 used in place of K_20.
    hash_bypass_test(
        "tie_on_cutoff_header",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: o.__setitem__("cutoff_trace", 21),
        ),
        "example",
        expect_substr="unexpected short/trace cutoffs",
    )
    hash_bypass_test(
        "tie_on_cutoff_k21_math",
        lambda d: (
            _replace_once(
                d / "reader_core" / "rank9.py",
                "k_vals = [weighted_trace_k(h, short, t) for t in (17, 18, 20, 21, 23)]",
                "k_vals = [weighted_trace_k(h, short, t) for t in (17, 18, 21, 21, 23)]",
            ),
            _replace_once(
                d / "reader_core" / "rank9.py",
                "k_pair = [weighted_pair_sum_k(h, short, t) for t in (17, 18, 20, 21, 23)]",
                "k_pair = [weighted_pair_sum_k(h, short, t) for t in (17, 18, 21, 21, 23)]",
            ),
        ),
        "quick",
        expect_substr="distinct K_T counts",
    )

    # 11. One missing local string in EXPECTED_GENUS_COUNTS.
    hash_bypass_test(
        "missing_local_string",
        lambda d: _replace_once(
            d / "reader_core" / "rank9.py",
            "(0, 1, 1, 5, 1, 1): 4,\n",
            "",
        ),
        "quick",
        expect_substr="dyadic genus counts mismatch",
    )

    # 12. Inadequate two-cusp modular bound in rank-9 header (239 < 240).
    hash_bypass_test(
        "inadequate_modular_bound_rank9",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: o.__setitem__("cutoff_two_cusp", 239),
        ),
        "example",
        expect_substr="inadequate",
    )

    # 13. Inadequate modular bound in rank-7 header (31 < 32).
    hash_bypass_test(
        "inadequate_modular_bound_rank7",
        lambda d: _mutate_json(
            d / "data" / "low_ranks.json",
            lambda o: o["rank7"].__setitem__("cutoff_inclusive", 31),
        ),
        "low",
        expect_substr="insufficient for modular bound",
    )

    # 14. Float and bool rejected in JSON integers.
    hash_bypass_test(
        "corrupt_json_bool",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: o["classes"][0].__setitem__("partner", True),
        ),
        "example",
        expect_substr="Boolean value",
    )
    hash_bypass_test(
        "corrupt_json_float",
        lambda d: _mutate_json(
            d / "data" / "rank9_bank208.json",
            lambda o: o["classes"][0].__setitem__("partner", 2.0),
        ),
        "example",
        expect_substr="Float value",
    )
    hash_bypass_test(
        "corrupt_json_syntax",
        lambda d: (d / "data" / "rank9_bank208.json").write_text('{"schema": "rank9-bank208-v1", truncated\n', encoding="utf-8"),
        "example",
        expect_substr="JSONDecodeError",
    )

    # 15. Corrupted rank-5 sign flip rule.
    hash_bypass_test(
        "rank5_damaged_sign_flip",
        lambda d: _replace_once(
            d / "reader_core" / "low_ranks.py",
            "y[4] *= -1",
            "y[4] += 0",
        ),
        "low",
        expect_substr="left L_",
    )

    # 16. Same-det, same-level, same-ranks false competitor swap in rank 7 (set 1 M1 swapped into set 0).
    hash_bypass_test(
        "rank7_same_genus_false_competitor",
        lambda d: _mutate_json(
            d / "data" / "low_ranks.json",
            lambda o: o["rank7"]["sets"][0]["matrices"].__setitem__(0, o["rank7"]["sets"][1]["matrices"][0]),
        ),
        "low",
        expect_substr="AssertionError",
    )

    # 17. Direct mathematical verification of the T=21 collision and short cutoff=60 inadequacy.
    ds = load_rank9_dataset(pkg_root)
    mats = [c["matrix"] for c in ds["classes"]]
    _, s4 = enumerate_schur(mats[4], 23, short_cap=23, expected_det=24 ** 9, direct_inner=True)
    _, s31 = enumerate_schur(mats[31], 23, short_cap=23, expected_det=24 ** 9, direct_inner=True)
    k20_4, k21_4 = weighted_trace_k(mats[4], s4, 20), weighted_trace_k(mats[4], s4, 21)
    k20_31, k21_31 = weighted_trace_k(mats[31], s31, 20), weighted_trace_k(mats[31], s31, 21)
    ok_coll = (k21_4 == k21_31 == 31748772) and (k20_4 == 19888644) and (k20_31 == 19997508)
    record("k21_collision_verified", ok_coll, f"row4=({k20_4},{k21_4}) row31=({k20_31},{k21_31})")

    r9_60 = verify_rank9(pkg_root, cutoff=60, workers=1, only_indices=[0], print_text=False)
    ok_short = (not r9_60["two_cusp_sufficient"]) and (r9_60["cusp_order_total"] == 244) and (r9_60["valence_bound"] == 960)
    record("short_cutoff_60_not_two_cusp_proof", ok_short, f"orders={r9_60['cusp_order_total']} <= bound={r9_60['valence_bound']}")

    # 18. Insufficient 2-adic precision (<= max invariant-factor valuation = 5) rejected cleanly.
    prec_rejected = False
    prec_msg = ""
    try:
        dyadic_valuations_mod2(mats[0], precision=5)
    except ValueError as exc:
        prec_rejected = True
        prec_msg = str(exc)
    record("insufficient_2adic_precision_rejected", prec_rejected, prec_msg[:120])

    # 19. Interface guards: -O, -OO, inside-package --json-out, partial --only-indices.
    p_o = _run_py(pkg_root / "reader.py", ["identity"], extra_flags=["-O"])
    record("disabled_assertions_O", p_o.returncode == 1, f"rc={p_o.returncode} | {p_o.stderr.strip()}")
    p_oo = _run_py(pkg_root / "reader.py", ["identity"], extra_flags=["-OO"])
    record("disabled_assertions_OO", p_oo.returncode == 1, f"rc={p_oo.returncode} | {p_oo.stderr.strip()}")
    p_in = _run_py(pkg_root / "reader.py", ["identity", "--json-out", str(pkg_root / "leak.json")])
    record("refuse_inside_package_output", p_in.returncode == 2 and not (pkg_root / "leak.json").exists(), f"rc={p_in.returncode}")
    p_part = _run_py(pkg_root / "reader.py", ["full", "--only-indices", "0"])
    record("partial_run_exit_incomplete", p_part.returncode == 3 and "INCOMPLETE" in p_part.stdout, f"rc={p_part.returncode}")
    p_bad_usage = _run_py(pkg_root / "reader.py", ["example", "--skip-full"])
    record("bad_usage_exit_2", p_bad_usage.returncode == 2, f"rc={p_bad_usage.returncode}")
    p_direct_skip = _run_py(pkg_root / "reader.py", ["example", "--workers", "2"])
    record("bad_workers_flag_exit_2", p_direct_skip.returncode == 2, f"rc={p_direct_skip.returncode}")
    # Check --skip-full policy returns exit 3 without recursing into damage.
    import reader as _reader_mod
    record("skip_full_exit_code_policy", _reader_mod._status_to_exit(["PASS", "OPTIONAL_SKIPPED", "PASS"]) == 3, "status OPTIONAL_SKIPPED -> exit 3")

    # 20. Integrity negative tests on disposable copy (no re-hashing).
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "int copy"
        _copy_pkg(pkg_root, base)

        # Altered file
        (base / "README.md").write_bytes((base / "README.md").read_bytes() + b"\n")
        pa = _run_py(base / "integrity.py", [])
        record("integrity_rejects_altered_file", pa.returncode == 2, f"rc={pa.returncode}")
        # Unexpected file rejected by both integrity.py and reader.py identity (exit 2)
        _copy_pkg(pkg_root, Path(td) / "int_extra")
        (Path(td) / "int_extra" / "unexpected.txt").write_text("x\n", encoding="utf-8")
        pe = _run_py(Path(td) / "int_extra" / "integrity.py", [])
        pr = _run_py(Path(td) / "int_extra" / "reader.py", ["identity"])
        record("integrity_rejects_unexpected_file", pe.returncode == 2 and pr.returncode == 2, f"integrity_rc={pe.returncode} reader_rc={pr.returncode}")

        # Missing file
        _copy_pkg(pkg_root, Path(td) / "int_miss")
        (Path(td) / "int_miss" / "README.md").unlink()
        pm = _run_py(Path(td) / "int_miss" / "integrity.py", [])
        record("integrity_rejects_missing_file", pm.returncode == 2, f"rc={pm.returncode}")

        # Escaping path in SHA256SUMS
        _copy_pkg(pkg_root, Path(td) / "int_esc")
        sums = Path(td) / "int_esc" / "SHA256SUMS"
        sums.write_text(sums.read_text(encoding="utf-8") + ("0" * 64) + "  ../escape.txt\n", encoding="utf-8", newline="\n")
        ps = _run_py(Path(td) / "int_esc" / "integrity.py", [])
        record("integrity_rejects_escaping_path", ps.returncode == 2, f"rc={ps.returncode}")

        # Root .git directory allowed (clean Git checkout compatibility)
        _copy_pkg(pkg_root, Path(td) / "int_git")
        git_dir = Path(td) / "int_git" / ".git"
        git_dir.mkdir()
        (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8", newline="\n")
        pg = _run_py(Path(td) / "int_git" / "integrity.py", [])
        record("integrity_allows_root_git_dir", pg.returncode == 0, f"rc={pg.returncode}")

        # Symlink test (handles OS privilege restrictions explicitly)
        _copy_pkg(pkg_root, Path(td) / "int_sym")
        sym_target = Path(td) / "int_sym" / "README.md"
        sym_link = Path(td) / "int_sym" / "sym_extra.md"
        try:
            os.symlink(sym_target, sym_link)
        except OSError as exc:
            record("integrity_symlink_os_check", True, f"OS denied symlink creation ({exc.__class__.__name__}); reported explicitly")
        else:
            psy = _run_py(Path(td) / "int_sym" / "integrity.py", [])
            record("integrity_rejects_symlink", psy.returncode == 2, f"rc={psy.returncode}")

    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    if print_text:
        print(f"{'PASS' if passed == total else 'FAIL'} damage: {passed}/{total} checks passed", flush=True)
    return {"all_passed": passed == total, "passed": passed, "total": total, "tests": results}
