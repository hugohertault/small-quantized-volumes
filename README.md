# Every non-zero integer is a volume

Paper and numerical checks for

> H. Hertault, *Every non-zero integer is a volume: small volumes and negative degrees in the volume quantisation of
> Chamseddine, Connes and Mukhanov* (December 2026).

Archived on Zenodo: [doi:10.5281/zenodo.25094021](https://doi.org/10.5281/zenodo.25094021) (all versions).

In the two-sided higher Heisenberg relation of Chamseddine, Connes and Mukhanov
([arXiv:1411.0977](https://arxiv.org/abs/1411.0977)), the volume of a compact n-manifold M is `deg φ + deg ψ` for two maps
`φ, ψ : M → Sⁿ` whose Jacobians have a nowhere-vanishing sum. They proved that every integer m ≥ 5 is such a volume on a spin
four-manifold. The paper shows:

* **Theorem 1.** If M is closed, connected, oriented and parallelizable outside a point (every surface, every three-manifold,
  every spin four-manifold), the pairs of degrees that occur are exactly the pairs (a, b) with a + b ≠ 0. In particular every
  non-zero integer is a volume.
* **Theorem 2.** For a four-manifold whose w₂ is dual to an embedded sphere of square zero (for instance CP² # −CP²), every pair
  (a, b) with a, b ≥ 0 and a + b ≥ 1 occurs.

## Contents

| Path | What it is |
|---|---|
| `paper/small_volumes.tex`, `paper/small_volumes.pdf` | the paper |
| `checks/check_torus_one_quantum.py` | explicit pair of degrees (1, 0) on the torus T² (Section 5.1), 8 checks |
| `checks/check_sphere_negative.py` | explicit pairs of degrees (2, −1), (3, −2), (5, −4), (3, −1) on S², S³, S⁴ (Section 5.2), 14 checks |
| `checks/check_sphere_bundles.py` | explicit pairs of degrees (1, 0) on S² × S² and CP² # −CP² (Section 5.3), 8 checks |

## Running the checks

Python 3 with NumPy.

```
pip install numpy
python3 checks/check_torus_one_quantum.py
python3 checks/check_sphere_negative.py
python3 checks/check_sphere_bundles.py
```

Each script prints one `PASS`/`FAIL` line per check and a final count. All 30 checks pass; the three scripts take about two
minutes in total. The scripts check the explicit examples of Section 5; they do not replace the proofs.

## Building the paper

```
cd paper && pdflatex small_volumes.tex && pdflatex small_volumes.tex
```

## Contributors

* Hugo Hertault, author.
* Claude (Anthropic), AI assistant: proofs, verification code and drafting, under the author's direction.

## Licence

The code in `checks/` is released under the MIT licence (see `LICENSE`). The paper in `paper/` is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
