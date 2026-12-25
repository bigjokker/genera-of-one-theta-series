# Verification guide

This guide maps each stage of `reader.py` to what it verifies, what requires the paper's proof,
and which exit codes it returns.

Every command runs offline from any working directory (paths with spaces are supported), with
Python 3.10+, `-I -B`, and assertions enabled. Disabled assertions (`-O`, `-OO`) exit with code `1`.
Nothing is written inside the package directory; `--json-out` must point strictly outside it.

## File identity versus mathematical proof

`integrity.py` verifies every file against `SHA256SUMS`, excluding only the root `.git` metadata
directory/file and `__pycache__` bytecode caches. It rejects omitted, repeated, malformed,
escaping, absolute, drive-letter, backslash, symlink, missing, altered, and unlisted files.

A passing `identity` check confirms byte identity only. It proves no theorem.

## Exit codes and statuses

- JSON receipt statuses: `PASS`, `FAIL`, `INCOMPLETE`, `OPTIONAL_SKIPPED`.
- Exit codes:
  - `0`: `PASS` (all requested stages passed).
  - `1`: `FAIL` (failed check, disabled assertions, corrupt input, or uncaught fault).
  - `2`: Usage error, `--json-out` inside the package, or failed standalone `identity` stage.
  - `3`: `INCOMPLETE` (partial `--only-indices` subset on `full`, or `--skip-full` on `all`).

Every stage other than standalone `identity` runs `identity` before and `identity_after` after to
confirm the package remained untouched.

## Proof-to-command map

| Paper component | Stage | Kind | What is computed |
| --- | --- | --- | --- |
| Byte identity | `identity` | `IDENTITY_ONLY` | Matches `SHA256SUMS` against package contents. |
| Worked hand spotlight | `example` | `LIVE_EXACT` | Rank-5 row-B (`c=3`) worked example (`L_2, L_3`: basis, index `512`, `det G = 2016`, first rows `(3,2,4,2,2)` and `(3,2,5,0,6)`, even outside row/col 1, `rank(G mod 2) = 1, 2`, `H = 2G` strings `[0,1,3,1]` and `[0,2,1,2]`, Q-preserving sign-map involution on all vectors with `|coord| <= 7`, `a(0..40)` equal with `a(0..10) = [1,0,0,2,2,2,2,8,4,10,16]`), rank-5 mod-16 even/odd flips, rank-7 set-0 `M1..M4` through `T=8`, rank-9 duality `0<->2` and fixed point `73`, row-0 short vectors through `T=23` (span det `8,632,918`), `K_20` separation vs `K_21` collision `(4, 31)`, two-cusp arithmetic `964 > 960`. |
| Finite upper bounds (ranks 1–9) | `clusters` | `LIVE_EXACT` | Recounts connected dyadic ambiguity table through mass 9 by two independent algorithms (multigraded series and direct backtracking), including interior unmarked sites and disjoint-group products. Maxima `[1,1,1,1,2,2,4,6,9]`; totals `[1,3,11,34,108,336,1049,3267,10179]`. |
| Ranks 1–8 witnesses and bounds | `low` | `REGENERATED_AND_WITNESS` | Runs `clusters` internally (same two algorithms through mass 9), plus rank-5 (`12,288` signed mod-16 transitions and `H = 2G` Grams for rows A/B), rank-6 (`H_5 ⊕ [2]`), rank-7 (set 0 primary + sets 1–2 extra: 3 sets × 4, `det = 442368`, `level = 48`, `T = 0..32`, set-0 indecomposability), rank-8 (set 0 primary + sets 1–2 extra: 3 sets × 6, `det = 7340032`, `level = 224`, `T = 0..128`, set-0 indecomposability). |
| Rank 9 partial check | `quick` | `REGENERATED_AND_WITNESS` | `example` + `low` + all 208 rank-9 matrices: evenness, positivity, `det = 24^9`, exact level dividing `576`, ordinary-inverse `576 H^{-1}` even integral, `|det Z| = 1`, `Z^t (576 H^{-1}) Z = H_partner`, involution (fixed `73, 74, 77, 87`), dyadic ranks via exact SNF over `Z` and unit-pivot mod `2^28` (and `2^36` on row 0), short vectors `T <= 23` (cross-checked by rational `LDL^T`), connectedness, span det > 0, `K_T` at `17, 18, 20, 21, 23` (both trace and explicit ordered sum), unweighted `J_T`, and theta through `T=60` inclusive (sum `4,877`, explicitly **not** sufficient for the two-cusp bound). |
| Rank 9 full two-cusp check | `full` | `REGENERATED_AND_WITNESS` | `quick` plus all 208 matrices counted through `T = 240` inclusive (241 coefficients each, common sum `2,397,965`, grand total `498,776,720`). Combined with the paper's two-cusp modular argument, proves one common ordinary theta series across all 208 lattices. |
| Hostile / negative tests | `damage` | `ADVERSE_TEST` | Re-hashed disposable copies testing changed scale, odd diagonal, omitted sign, omitted zero, repeated matrix, wrong dual permutation, wrong dual basis entry, non-unimodular `Z`, wrong trace normalization, cutoff tie (header and math-level `K_21` collision), missing local string, inadequate modular bounds (rank 9 `239`, rank 9 `60`, rank 7 `31`), bool/float/truncated JSON, damaged rank-5 flip, same-genus rank-7 swap, insufficient 2-adic precision (`5 <= max_valuation`), disabled assertions (`-O`, `-OO`), inside-package `--json-out`, partial `--only-indices` exit `3`, bad usage/flag exit `2`, `--skip-full` exit-`3` policy, and `integrity.py` fault checks (including `.git` allowed and symlink privilege handling). |
| Full suite | `all` | `REGENERATED_AND_WITNESS` + `ADVERSE_TEST` | Runs `identity`, `example`, `low` (which runs `clusters` internally), `rank9_full240`, `damage`, and `identity_after`. |
| Environment summary | `prereqs` | `INFO` | Reports Python version, platform, assertion state, CPU count, and stdlib-only policy. |

## Precision at the prime 2

Each rank-9 matrix has `det(H) = 24^9 = 2^{27} * 3^9`, so the sum of its 2-adic invariant-factor
valuations is `27` (and therefore every individual valuation is at most `27`; in fact at most `5`
here). The modular unit-pivot check works modulo `2^{28}` (strictly exceeding `27`), so whenever no
odd entry remains and a factor of `2` is divided out, the active modulus retains at least one bit
(in fact at least `23` bits) and every odd pivot stays invertible without truncation. Choosing
precision `<= max_i v_2(s_i)` (e.g., `5`) exhausts the modulus and is rejected. An independent exact
integral Smith normal form over `Z` (with no modulus) verifies both 2-adic and 3-adic invariant
factors.

## Mathematical inputs and scope

- The modular two-cusp theorem (Section 5.1 of the paper: equality of all 208 rank-9 series from
  agreement through `T = 240` at infinity and, via the duality involution, at zero), the
  single-cusp bounds in ranks 7 (`T = 32`) and 8 (`T = 128`), and the spectrum-plus-dyadic-ranks
  genus theorem (Section 2 of the paper) are mathematical inputs verified in the paper, not
  re-proved by this script.
- This reader verifies the positive existence result (208 pairwise nonisometric indecomposable
  rank-9 lattices in eight genera sharing one theta series). Exactness of 208 on that series is
  outside this reader's scope.
- Public JSON receipts omit mutable timestamps and host-specific absolute paths.

## Two checks outside the reader

- The last remark of Section 3 gives a small table for nine example lattices. Multiply their one- and
  two-variable theta polynomials, dropping degrees eight and above after each multiplication. Evaluating
  each coordinate from −3 through 3 suffices. The displayed argument proves equal residue distributions
  for every modulus. This illustration plays no role in the upper-bound computation.
- To rebuild the paper, run `tectonic paper.tex` in a **separate folder** containing a copy of
  `paper.tex`. Tectonic may download TeX packages on first use. The release build used
  `SOURCE_DATE_EPOCH=1798156800`. Other TeX environments can give different PDF bytes.
  Run integrity checks on the original extracted files.

## Measured times and memory

Measured on Windows (AMD64, Python 3.11.9, standard library only):

| Command | Cores | Time | Peak commit | Peak working set |
| --- | ---: | ---: | ---: | ---: |
| `reader.py quick` | 1 | 16.9 s | 33 MiB | 61 MiB |
| `reader.py full --workers 1` | 1 | 115.2 s | 33 MiB | 57 MiB |
| `reader.py full --workers 4` | 4 | 43.8 s | 88 MiB | 178 MiB |
| `reader.py damage` | 1 | 47.9 s | 50 MiB | 84 MiB |

Linux (Ubuntu 24.04 under WSL2, Python 3.12.16): `reader.py all --workers 1` passed in `96.8 s`
(peak `78 MB`, including Linux unprivileged symlink rejection inside `damage`). Timings depend on
host load. Mathematical outputs are deterministic.
