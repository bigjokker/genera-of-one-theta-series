# Licenses and provenance

Copyright © 2026 bigjokker for the original material in this package.

- **Programs and Git configuration** (`reader.py`, `integrity.py`, `reader_core/*.py`, `.gitattributes`,
  `.gitignore`): MIT License, see [LICENSES/MIT.txt](LICENSES/MIT.txt).
- **Paper, documentation, data and verification artifacts** (`paper.pdf`, `paper.tex`, `README.md`, `VERIFY.md`,
  `LICENSE.md`, `CITATION.cff`, `SHA256SUMS`, `data/*.json`, `expected_output.txt`): Creative Commons Attribution 4.0
  International, see [LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt).

## Reused material and dependencies

- All stages use only the Python 3.10+ standard library. No third-party package, compiler or external runtime
  resource is required or bundled.
- `integrity.py` and the command-line and receipt pattern of `reader.py` adapt the MIT-licensed reader layout of the
  author's earlier edition *Which lattices share a length spectrum? The Conway–Sloane family and the 105 pencil*,
  version 1.0.0 (2026), doi:10.5281/zenodo.25635302.
- The rank-nine data file `data/rank9_bank208.json` stores only the 208 symmetric upper triangles, the zero-based
  partner indices and the integral basis changes `Z`; `data/rank9_provenance.json` records the conversion.
- The paper cites published works for the outside results it uses; no part of them is reproduced here.

## AI assistance and review status

The author used AI assistance in the research, proofs, programming, testing, writing and internal review of all
material in this package. This edition has no independent human referee report.
