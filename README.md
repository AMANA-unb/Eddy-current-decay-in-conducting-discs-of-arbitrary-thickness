# Eddy-current decay in conducting discs of arbitrary thickness

Numerical data and scripts accompanying the manuscript by **Leonardo A. S. Inácio**, **Vinícius C. da Silva**, and **André von Borries Lopes** (Department of Mechanical Engineering, University of Brasília).

The aspect ratio is $\varepsilon = b/a$, where the conducting disc has radius $a$ and thickness $2b$. All tabulated decay times are scaled by $\mu_0 \sigma a^2$.

## Quick start

Reproduce Table 1, verify the benchmark comparisons, and check the analytical bounds across all 884 sampled aspect ratios (uses only the Python 3 standard library):

```bash
python reproduce.py
```

To also generate comparison plots of Figures 1 and 2 (requires Matplotlib):

```bash
python reproduce.py --plots
```

Outputs are written to `output/`.

## Repository layout

- `reproduce.py` — builds Table 1, checks the four benchmark comparisons, verifies the spectral bounds over the 884-point sweep, and optionally plots Figures 1 and 2.
- `spectral_benchmark.py` — driver to recompute the free-space spectral benchmark at any aspect ratio (e.g., $\varepsilon = 0.15, 0.30, 1.0, 3.0$).
- `codes/t02_integral_spectral.py` — radial–axial Jacobi–Legendre spectral solver for the free-space integral operator.
- `codes/t05_thin_disc.py` — Hurley–Siew matrix solver for the thin-disc limit ($q_* \simeq 2.75475474221511$).
- `codes/freefem/t01_t04_eddy_disc_freefem.edp` — axisymmetric FreeFEM++ finite-element script on a graded meridional triangular mesh.
- `data/` — archived datasets used in the manuscript:
  - `brandt_comparison.csv`: fundamental-mode benchmark comparison against Brandt (1998, *Phys. Rev. B* **58**, 6523).
  - `freefem_t01_t04_results.csv`: fundamental even-mode results from the FreeFEM++ P2 benchmark ($R_{\mathrm{out}} = 40a$).
  - `convergence.csv`: fundamental-mode mesh-resolution and exterior-radius sensitivity studies.
  - `sweep.csv`: 884 fundamental-mode reference decay times for $10^{-6} \le \varepsilon \le 10^3$.

## Re-running the benchmark solvers

### FreeFEM++

With FreeFEM++ (including ARPACK and the `Element_P3` module):

```bash
FreeFem++ codes/freefem/t01_t04_eddy_disc_freefem.edp -brandt 1 -Rout 40 -nev 10 -ncond 48 -nout 48 -parity 0 -out freefem_rerun.csv
```

For a single geometry, pass `-brandt 0 -eps 1.0` and set `-Rout`, `-ncond`, and `-nout` explicitly.

### Free-space spectral solver

Install the Python dependencies (`pip install -r requirements.txt`) and run:

```bash
python spectral_benchmark.py 0.15
python spectral_benchmark.py 0.30
python spectral_benchmark.py 1.0
python spectral_benchmark.py 3.0
```

## License

Code is released under the MIT License (see `LICENSE`).
