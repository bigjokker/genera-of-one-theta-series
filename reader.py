"""Portable offline reader for genera sharing an ordinary theta series (ranks 1 to 9).

Single entry point (Python 3.10+, standard library only; assertions required, never -O or -OO).

Usage (from any working directory, including paths with spaces):
    python -I -B reader.py identity [--json-out FILE]
    python -I -B reader.py example  [--json-out FILE]
    python -I -B reader.py clusters [--json-out FILE]
    python -I -B reader.py low      [--json-out FILE]
    python -I -B reader.py quick    [--json-out FILE]
    python -I -B reader.py full     [--workers N] [--only-indices I ...] [--json-out FILE]
    python -I -B reader.py damage   [--json-out FILE]
    python -I -B reader.py all      [--workers N] [--skip-full] [--json-out FILE]
    python -I -B reader.py prereqs

Exit codes:
    0  PASS
    1  FAIL (failed check, disabled assertions, corrupt input, or uncaught fault)
    2  Bad usage, --json-out inside package, or failed standalone identity stage
    3  INCOMPLETE (partial --only-indices subset or --skip-full)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

if not __debug__:
    raise SystemExit("Assertions are required; run Python without -O or -OO.")
if sys.version_info < (3, 10):
    raise SystemExit(f"Python 3.10+ required; found {sys.version_info[0]}.{sys.version_info[1]}")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _check_outside_pkg(path_str: str, label: str) -> Path:
    p = Path(path_str).resolve()
    if p == HERE or HERE in p.parents:
        print(f"ERROR: {label} must lie outside the package directory.", file=sys.stderr)
        raise SystemExit(2)
    return p


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _inputs_digest(rel_paths: tuple[str, ...]) -> dict[str, str]:
    return {r: _sha256_file(HERE / r) for r in rel_paths if (HERE / r).is_file()}


def _stage_rec(
    stage: str,
    status: str,
    kind: str,
    claims: list[str],
    inputs: tuple[str, ...],
    summary_metrics: dict[str, Any] | None = None,
    note: str = "",
) -> dict[str, Any]:
    return {
        "stage": stage,
        "status": status,
        "kind": kind,
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "assertions_enabled": __debug__,
        "inputs_digest": _inputs_digest(inputs),
        "claims": claims,
        "summary_metrics": summary_metrics or {},
        "note": note,
    }


def _stage_identity(stage_name: str = "identity") -> dict[str, Any]:
    target = (HERE / "integrity.py").resolve()
    proc = subprocess.run([sys.executable, "-I", "-B", str(target)], cwd=str(HERE), capture_output=True, text=True)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
        if not proc.stdout.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()
    if proc.stderr:
        sys.stderr.write(proc.stderr)
        if not proc.stderr.endswith("\n"):
            sys.stderr.write("\n")
        sys.stderr.flush()
    return _stage_rec(
        stage_name,
        "PASS" if proc.returncode == 0 else "FAIL",
        "IDENTITY_ONLY",
        ["archive-integrity"],
        ("SHA256SUMS", "integrity.py"),
        note="File-digest identity check only; proves no theorem.",
    )


def _stage_example() -> dict[str, Any]:
    from reader_core import example

    try:
        res = example.run_example(HERE, print_text=True)
        return _stage_rec(
            "example",
            "PASS",
            "LIVE_EXACT",
            ["worked-example"],
            ("data/low_ranks.json", "data/rank9_bank208.json", "reader_core/example.py"),
            summary_metrics=res,
            note="Offline worked spotlight across ranks 5, 7, and 9.",
        )
    except Exception as exc:
        print(f"FAIL example: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return _stage_rec(
            "example",
            "FAIL",
            "LIVE_EXACT",
            ["worked-example"],
            ("reader_core/example.py",),
            note=f"{type(exc).__name__}: {exc}",
        )


def _stage_clusters() -> dict[str, Any]:
    from reader_core import clusters

    try:
        res = clusters.verify_clusters(max_mass=9, print_text=True)
        return _stage_rec(
            "clusters",
            "PASS",
            "LIVE_EXACT",
            ["finite-ambiguity-table"],
            ("reader_core/clusters.py",),
            summary_metrics={
                "patterns_tested": res["patterns_tested"],
                "totals": res["totals"],
                "max_single": res["max_single"],
                "max_proper_product": res["max_proper_product"],
                "max_overall": res["max_overall"],
            },
            note="Two independent algorithms recount the dyadic ambiguity table through mass 9.",
        )
    except Exception as exc:
        print(f"FAIL clusters: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return _stage_rec(
            "clusters",
            "FAIL",
            "LIVE_EXACT",
            ["finite-ambiguity-table"],
            ("reader_core/clusters.py",),
            note=f"{type(exc).__name__}: {exc}",
        )


def _stage_low() -> dict[str, Any]:
    from reader_core import low_ranks

    try:
        res = low_ranks.verify_low_ranks(HERE, print_text=True, verify_cluster_table=True)
        return _stage_rec(
            "low",
            "PASS",
            "REGENERATED_AND_WITNESS",
            ["finite-ambiguity-table", "ranks-1-to-8"],
            ("data/low_ranks.json", "reader_core/low_ranks.py", "reader_core/clusters.py"),
            summary_metrics=res,
            note="Includes full clusters (1..9) recount, rank-5 mod-16 sign maps and H=2G Grams, rank-6 extensions, rank-7 (T<=32; set 0 primary, sets 1-2 extra), rank-8 (T<=128; set 0 primary, sets 1-2 extra).",
        )
    except Exception as exc:
        print(f"FAIL low: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return _stage_rec(
            "low",
            "FAIL",
            "REGENERATED_AND_WITNESS",
            ["ranks-1-to-8"],
            ("data/low_ranks.json", "reader_core/low_ranks.py"),
            note=f"{type(exc).__name__}: {exc}",
        )


def _stage_rank9(cutoff: int, workers: int, only_indices: list[int] | None, stage_name: str) -> dict[str, Any]:
    from reader_core import rank9

    try:
        res = rank9.verify_rank9(HERE, cutoff=cutoff, workers=workers, only_indices=only_indices, print_text=True)
        status = "INCOMPLETE" if res["partial"] else "PASS"
        note = (
            f"Partial subset run ({res['rows_checked']}/208); not a complete proof check."
            if res["partial"]
            else (
                "Full direct two-cusp check (T=0..240 inclusive) across all 208 matrices, with duality, SNF/2-adic ranks, short-vector span/graph, and K_20 distinction."
                if res["two_cusp_sufficient"]
                else f"Quick partial cutoff (T=0..{cutoff} inclusive); does NOT satisfy the two-cusp bound 960."
            )
        )
        return _stage_rec(
            stage_name,
            status,
            "REGENERATED_AND_WITNESS",
            ["rank9-208-two-cusp"] if res["two_cusp_sufficient"] else ["rank9-208-partial"],
            ("data/rank9_bank208.json", "data/rank9_provenance.json", "reader_core/rank9.py", "reader_core/theta.py", "reader_core/linalg.py"),
            summary_metrics=res,
            note=note,
        )
    except Exception as exc:
        print(f"FAIL {stage_name}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return _stage_rec(
            stage_name,
            "FAIL",
            "REGENERATED_AND_WITNESS",
            ["rank9-208-two-cusp" if cutoff >= 240 else "rank9-208-partial"],
            ("data/rank9_bank208.json", "reader_core/rank9.py"),
            note=f"{type(exc).__name__}: {exc}",
        )


def _stage_damage() -> dict[str, Any]:
    from reader_core import damage_tests

    try:
        res = damage_tests.run_all(HERE, print_text=True)
        return _stage_rec(
            "damage",
            "PASS" if res["all_passed"] else "FAIL",
            "ADVERSE_TEST",
            ["fault-rejection", "integrity-guards"],
            ("reader_core/damage_tests.py",),
            summary_metrics={"passed": res["passed"], "total": res["total"], "tests": res["tests"]},
            note="Mathematical corruption tests after hash bypass, interface guards, collision check, and integrity checks.",
        )
    except Exception as exc:
        print(f"FAIL damage: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return _stage_rec(
            "damage",
            "FAIL",
            "ADVERSE_TEST",
            ["fault-rejection", "integrity-guards"],
            ("reader_core/damage_tests.py",),
            note=f"{type(exc).__name__}: {exc}",
        )


def _write_receipt(out_str: str, payload: dict[str, Any]) -> None:
    p = _check_outside_pkg(out_str, "--json-out")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _status_to_exit(statuses: list[str]) -> int:
    if any(s == "FAIL" for s in statuses):
        return 1
    if any(s in ("INCOMPLETE", "OPTIONAL_SKIPPED") for s in statuses):
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Portable offline reader for genera sharing one theta series (ranks 1..9).")
    ap.add_argument(
        "stage",
        choices=("identity", "example", "clusters", "low", "quick", "full", "damage", "all", "prereqs"),
    )
    ap.add_argument("--workers", type=int, default=1, choices=range(1, 17), metavar="N", help="Bounded worker processes for rank-9 full enumeration (default 1).")
    ap.add_argument("--only-indices", type=int, nargs="+", metavar="I", help="For 'full' only: check listed 0..207 indices (marks stage INCOMPLETE, exit 3).")
    ap.add_argument("--skip-full", action="store_true", help="For 'all' only: explicitly skip rank-9 T<=240 stage (marks INCOMPLETE, exit 3).")
    ap.add_argument("--json-out", help="Write deterministic public JSON receipt strictly outside the package directory.")
    args = ap.parse_args(argv)

    if args.json_out:
        _check_outside_pkg(args.json_out, "--json-out")
    if args.only_indices is not None and args.stage != "full":
        ap.error("--only-indices applies only to stage 'full'")
    if args.skip_full and args.stage != "all":
        ap.error("--skip-full applies only to stage 'all'")
    if args.workers != 1 and args.stage not in ("full", "all"):
        ap.error("--workers applies only to stages 'full' and 'all'")

    if args.stage == "prereqs":
        info = {
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "assertions_enabled": __debug__,
            "cpu_count": os.cpu_count(),
            "dependencies": "Python 3.10+ standard library only (no compiler or third-party packages required)",
        }
        print(json.dumps(info, indent=2, sort_keys=True))
        if args.json_out:
            _write_receipt(args.json_out, info)
        return 0

    stages: list[dict[str, Any]] = []
    if args.stage == "identity":
        stages.append(_stage_identity("identity"))
    else:
        ident = _stage_identity("identity")
        stages.append(ident)
        if ident["status"] == "PASS":
            if args.stage == "example":
                stages.append(_stage_example())
            elif args.stage == "clusters":
                stages.append(_stage_clusters())
            elif args.stage == "low":
                stages.append(_stage_low())
            elif args.stage == "quick":
                ex = _stage_example()
                stages.append(ex)
                if ex["status"] == "PASS":
                    lw = _stage_low()
                    stages.append(lw)
                    if lw["status"] == "PASS":
                        stages.append(_stage_rank9(cutoff=60, workers=1, only_indices=None, stage_name="rank9_quick60"))
            elif args.stage == "full":
                if args.only_indices is not None:
                    stages.append(_stage_rank9(cutoff=240, workers=args.workers, only_indices=args.only_indices, stage_name="rank9_full240"))
                else:
                    ex = _stage_example()
                    stages.append(ex)
                    if ex["status"] == "PASS":
                        lw = _stage_low()
                        stages.append(lw)
                        if lw["status"] == "PASS":
                            stages.append(_stage_rank9(cutoff=240, workers=args.workers, only_indices=None, stage_name="rank9_full240"))
            elif args.stage == "damage":
                stages.append(_stage_damage())
            elif args.stage == "all":
                ex = _stage_example()
                stages.append(ex)
                if ex["status"] == "PASS":
                    lw = _stage_low()
                    stages.append(lw)
                    if lw["status"] == "PASS":
                        if args.skip_full:
                            stages.append(
                                _stage_rec(
                                    "rank9_full240",
                                    "OPTIONAL_SKIPPED",
                                    "REGENERATED_AND_WITNESS",
                                    ["rank9-208-two-cusp"],
                                    (),
                                    note="Skipped explicitly via --skip-full; full two-cusp check is INCOMPLETE.",
                                )
                            )
                        else:
                            stages.append(_stage_rank9(cutoff=240, workers=args.workers, only_indices=None, stage_name="rank9_full240"))
                stages.append(_stage_damage())
            stages.append(_stage_identity("identity_after"))

    statuses = [s["status"] for s in stages]
    overall = (
        "FAIL"
        if "FAIL" in statuses
        else "INCOMPLETE"
        if any(s in ("INCOMPLETE", "OPTIONAL_SKIPPED") for s in statuses)
        else "PASS"
    )
    receipt = {
        "schema": "genera-theta-reader-v1",
        "overall_status": overall,
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "assertions_enabled": __debug__,
        "timing_policy": "mutable timestamps and host-specific absolute paths omitted from receipt",
        "stages": stages,
    }
    if args.json_out:
        _write_receipt(args.json_out, receipt)
    print(f"RESULT {args.stage}: {overall}", flush=True)
    if args.stage == "identity" and overall != "PASS":
        return 2
    return _status_to_exit(statuses)


if __name__ == "__main__":
    raise SystemExit(main())
