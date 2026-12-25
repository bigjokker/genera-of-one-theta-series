"""Verify SHA-256 digests listed in SHA256SUMS next to this script.

Python 3.10+, standard library only, offline, read-only.
Rejects omitted, repeated, malformed, escaping, absolute, drive-letter, backslash,
symlink, missing, altered, and unlisted files inside the package directory, excluding
root .git metadata and __pycache__ bytecode caches.
A passing check confirms byte identity only; it proves no theorem.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

if not __debug__:
    raise SystemExit("Assertions are required; run Python without -O or -OO.")
if sys.version_info < (3, 10):
    raise SystemExit(f"Python 3.10+ required; found {sys.version_info[0]}.{sys.version_info[1]}")

REQUIRED: set[str] = {
    # STAMP_REQUIRED_BEGIN
    ".gitattributes",
    ".gitignore",
    "CITATION.cff",
    "LICENSE.md",
    "LICENSES/CC-BY-4.0.txt",
    "LICENSES/MIT.txt",
    "README.md",
    "VERIFY.md",
    "data/low_ranks.json",
    "data/rank9_bank208.json",
    "data/rank9_provenance.json",
    "expected_output.txt",
    "integrity.py",
    "paper.pdf",
    "paper.tex",
    "reader.py",
    "reader_core/__init__.py",
    "reader_core/clusters.py",
    "reader_core/damage_tests.py",
    "reader_core/example.py",
    "reader_core/linalg.py",
    "reader_core/low_ranks.py",
    "reader_core/rank9.py",
    "reader_core/theta.py",
    # STAMP_REQUIRED_END
}


def _unsafe_reason(rel: str) -> str | None:
    if not rel:
        return "empty path"
    if "\\" in rel:
        return "backslash not allowed"
    if rel.startswith("/") or (len(rel) >= 2 and rel[1] == ":"):
        return "absolute or drive path"
    if any(part in ("", ".", "..") for part in rel.split("/")):
        return "unsafe path component"
    return None


def main() -> int:
    root = Path(__file__).resolve().parent
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file():
        print("FAIL integrity: SHA256SUMS not found", file=sys.stderr)
        return 2
    errors: list[str] = []
    seen: set[str] = set()
    checked = 0
    for lineno, line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"([0-9a-fA-F]{64})  (.+)", line)
        if match is None:
            errors.append(f"line {lineno}: malformed entry")
            continue
        digest, rel = match.groups()
        unsafe = _unsafe_reason(rel)
        if unsafe is not None:
            errors.append(f"line {lineno}: unsafe path {rel!r} ({unsafe})")
            continue
        if rel in seen:
            errors.append(f"line {lineno}: repeated path {rel!r}")
            continue
        if rel not in REQUIRED:
            errors.append(f"line {lineno}: unexpected path {rel!r}")
            continue
        seen.add(rel)
        target = root / rel
        if target.is_symlink():
            errors.append(f"line {lineno}: symlink not allowed {rel!r}")
            continue
        resolved = target.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            errors.append(f"line {lineno}: escaping path {rel!r}")
            continue
        if not resolved.is_file():
            errors.append(f"line {lineno}: missing file {rel}")
            continue
        actual = hashlib.sha256(resolved.read_bytes()).hexdigest()
        if actual != digest.lower():
            errors.append(f"line {lineno}: digest mismatch for {rel}")
            continue
        checked += 1
    errors.extend(f"omitted entry: {name}" for name in sorted(REQUIRED - seen))

    present: set[str] = set()
    for dp, dn, fn in os.walk(root):
        if Path(dp) == root:
            dn[:] = [d for d in dn if d != ".git"]
            fn[:] = [f for f in fn if f != ".git"]
        for d in dn:
            if (Path(dp) / d).is_symlink():
                errors.append(f"symlink directory in package: {d}")
        dn[:] = [d for d in dn if d != "__pycache__"]
        for name in fn:
            p = Path(dp) / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                errors.append(f"symlink present in package: {rel}")
            present.add(rel)
    for extra in sorted(present - REQUIRED - {"SHA256SUMS"}):
        errors.append(f"unlisted file in package: {extra}")

    if errors:
        for err in errors:
            print(f"FAIL integrity: {err}", file=sys.stderr)
        return 2
    print(f"PASS integrity: {checked} files verified (hash identity only; proves no theorem)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
