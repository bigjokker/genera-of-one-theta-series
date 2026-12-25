# How many genera can one theta series meet?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25637875.svg)](https://doi.org/10.5281/zenodo.25637875)

**bigjokker · Computer-assisted research preprint · Version 1.0.0 · 25 December 2026**

[Read the paper](paper.pdf) · [Check the results](VERIFY.md) · [TeX source](paper.tex) · [Licenses](LICENSE.md) · [Cite this edition](CITATION.cff)

Two positive definite lattices can have the same number of vectors of every length without being isometric, and
even without lying in the same genus. A genus groups the lattices that are isometric over the p-adic integers at
every prime and over the reals. Let g(n) be the largest number of distinct genera that the positive definite
rational lattices of rank n with one common theta series can meet. The paper determines g(n) through rank eight and
shows that g(9) is 8 or 9.

## The answer

| Rank n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g(n) | 1 | 1 | 1 | 1 | 2 | 2 | 4 | 6 | 8 or 9 |

A single theta series fixes the rank, the determinant and the local isometry class at every odd prime.
For lattices with that series, the elementary divisors at 2 determine exactly which lattices lie in one genus.
Counting the remaining possibilities gives the upper bounds.

Explicit Gram matrices attain the bounds in ranks five to eight. In rank nine the paper exhibits **208 pairwise
nonisometric indecomposable even lattices** of determinant 24^9. They span **eight genera** and have one
common series. Section 5 proves equality in every degree by comparing at two cusps.

Why might nine be possible? Section 3 ends with nine different genera whose representatives give the same
counts for every residue modulo every integer. Their actual series already differ through degree seven.
Finding nine genera with one common series, or proving it impossible, remains open.

## A check by hand

Section 1.3 of the paper works the smallest case. Two sublattices of Z^5, defined by congruences modulo 4, 2 and 16,
carry the form (x1^2 + x2^2 + 3x3^2 + 7x4^2 + 12z^2)/8. A sign change that depends on the residues maps one onto the
other, so the two have the same theta series. In the bases given in the paper both Gram matrices have determinant
2016, all entries outside the first row and column are even, and the first rows are (3,2,4,2,2) and (3,2,5,0,6).
Their ranks modulo 2 are therefore 1 and 2, so the lattices lie in different genera.
`python -I -B reader.py example` repeats this calculation.

## Run the checks

Extract the archive, open a terminal in the extracted folder (the path may contain spaces) and run the commands below.
The checks use Python 3.10 or later and the standard library.

```sh
python -I -B integrity.py
python -I -B reader.py example
python -I -B reader.py quick
python -I -B reader.py all
```

`integrity.py` checks file digests only and proves no theorem. `example` repeats the hand example and a few small
checks from the paper. `all` recomputes the upper-bound table, the rank-five to rank-eight examples
and the checks on all 208 rank-nine matrices, including coefficients through exponent 240, dual maps,
short vectors and dyadic rank strings. It also runs 35 deliberate corruption tests.
It took about 97 s on Linux (Python 3.12, one core). On Windows (Python 3.11) `full --workers 1` takes about 115 s
and `damage` about 48 s. The reader writes nothing inside the folder, refuses to run with `-O` and returns exit code
0 (pass), 1 (fail), 2 (usage or file identity) or 3 (incomplete run). [VERIFY.md](VERIFY.md) says what each stage
proves or reproduces. [expected_output.txt](expected_output.txt) gives the deterministic output.

## What the proofs rest on

The local theorem uses one outside result, the classification of finite linking pairings by Kawauchi and Kojima
(Math. Ann. 253 (1980), Theorem 4.1). Section 5 derives the theta transformation needed here by Poisson summation.
The vanishing tests use the valence formula and the index of Gamma_0(N). Section 8 lists the dependencies.

## What is not claimed

The paper does not claim that the 208 rank-nine matrices are all the lattices with their theta series, and it does
not decide whether g(9) is 8 or 9. In ranks seven and eight it uses one attaining set of matrices each.

## Authorship, AI assistance and reuse

Please cite bigjokker, *How many genera can one theta series meet?*, version 1.0.0 (2026). The author used AI
assistance in the research, proofs, programming, testing, writing and internal review. This edition has no
independent human referee report.

The [licenses](LICENSE.md) cover the programs under MIT and the paper, its source, the guides, the data and the
expected output under CC BY 4.0.
