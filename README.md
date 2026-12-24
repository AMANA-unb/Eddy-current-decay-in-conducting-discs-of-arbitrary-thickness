# Eddy-current decay in conducting discs of arbitrary thickness

Numerical data and scripts for the manuscript by **Leonardo A. S. Inácio**, **Vinícius C. da Silva** and **André von Borries Lopes** (Universidade de Brasília).

The conductor has radius $a$ and thickness $2b$. We use $\varepsilon=b/a$ and $\hat{\tau}_1=\tau_1/(\mu_0\sigma a^2)$ for the longest decay time of axisymmetric azimuthal currents.

## Reproduce the results

Run these commands from the repository root with Python 3.10 or later. FreeFEM++ is needed only to rerun the four triangular-mesh benchmarks.

```bash
python -m pip install -r requirements.txt
python reproduce.py --plots
python verify_interpolation.py
```

**Use `output/sweep.csv` for the 884 decay times in the revised manuscript.** The script takes the 640 spectral times at $\varepsilon\leq 3$ from the original `data/sweep.csv` and the 244 recomputed finite-element times at $\varepsilon>3$ from `data/fem_q3.csv`. It matches aspect ratios exactly and checks that every sample occurs once.

| File in `output/` | Contents |
| --- | --- |
| `table1_benchmark.csv` | Table 1, including checks against the stored P2 times |
| `sweep.csv` | Combined series, ordered by aspect ratio |
| `sweep_bounds_and_interpolation.csv` | Both plate bounds, the Bessel bound $L_K$, signed margins and harmonic interpolation error |
| `figure1_decay_time.png`, `figure2_harmonic_error.png` | Comparison plots including the two complete lower bounds and the sampled maximum |

All 884 revised times satisfy the three bounds. The smallest margin above $L_K$ is $8.23\times10^{-8}$ at $\varepsilon=1000$. The largest sampled relative error of the harmonic interpolation is 6.76285% at $\varepsilon\simeq1.106$. The uniform bound of 19% uses the **exact** thin-disc constant. The numerical evaluation uses $q_*\simeq2.75475474221511$. The supplementary proof is in `Discos_Interpolation.tex`. The independent script `verify_interpolation.py` checks its scalar inequalities with rational arithmetic.

### Recompute the 244 long-cylinder cases

The original Q3 generator was unavailable. The new implementation in `codes/fem_q3.py` reads only the aspect ratios from the archived sweep. It solves the eigenproblem without using the bounds or the old times as inputs. For large runs, setting `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1` avoids nested parallelism. Choose fresh output filenames for each run.

```bash
python codes/fem_q3.py --sweep data/sweep.csv --out output/q3.csv --workers 3
python codes/fem_q3.py --sweep data/sweep.csv --n 16 --ratio 1.15 --radius-factor 2 --out output/q3_fine.csv --workers 3
python spectral_benchmark.py --check-q3 output/q3.csv --refined output/q3_fine.csv
```

For one geometry use `python codes/fem_q3.py --eps 1000 --out output/q3_1000.csv`. To check the archived revised values without rerunning the FEM, use `python spectral_benchmark.py --check-q3 data/fem_q3.csv`.

The even half-section is a square of side $R/a=\max(1024,32\varepsilon)$ in dimensionless coordinates. The potential vanishes on the axis and the two outer edges. The midplane carries the natural symmetry condition. The tensor-product cubic elements use 12 uniform radial cells in the conductor. The axial mesh and the exterior radial mesh grow geometrically away from the conductor interfaces with ratio 1.20. The rule uses ten Gauss points per coordinate. The mass matrix is restricted to the conductor.

The columns `Nr` and `Nz` count cells inside the conductor for Q3. The column `residual` gives the relative eigenpair residual for the symmetric reduced operator. We leave `relative_error` empty because the exact time is unknown. The checks write per-case comparisons to `output/q3_comparison.csv`.

| Comparison over all 244 cases | Maximum observed change |
| --- | ---: |
| Q3 versus refined Q3 with twice the exterior length, relative to refined Q3 | 1.56 × 10⁻⁸ or less |
| Q3 versus the independent 14 × 22 free-space calculation, relative to the latter | 1.78 × 10⁻⁸ or less |
| Spectral truncation from 12 × 15 to 14 × 22, absolute | 2.13 × 10⁻¹⁰ or less |

For provenance, `python reproduce.py --legacy` evaluates the original series alone. It deliberately exits with a failed check for the 52 times below $L_K$ starting at $\varepsilon\simeq230.409$. The diagnostic output goes to `output/legacy/`. The original data and the historical convergence study in `data/convergence.csv` are preserved.

### Table 1 and the independent solvers

Table 1 converts the archived eigenvalues in `data/brandt_comparison.csv` using $\hat{\tau}_1=\varepsilon/(\pi\Lambda_1)$. The P2 columns in `data/freefem_t01_t04_results.csv` have limited precision. Using the stored time directly instead of converting the stored $\Lambda_1$ changes the last displayed digit at 0.30 and 3.00. Both values are reported in the output.

Run the quadratic triangular benchmarks with FreeFEM++ including ARPACK and the `Element_P3` module. The selected element space is P2.

```bash
FreeFem++ codes/freefem/t01_t04_eddy_disc_freefem.edp -brandt 1 -Rout 40 -nev 10 -ncond 48 -nout 48 -parity 0 -out freefem_rerun.csv
```

For a single geometry pass `-brandt 0 -eps 1.0` and set `-Rout`, `-ncond` and `-nout` explicitly.

```bash
python spectral_benchmark.py 0.15
python spectral_benchmark.py 0.30
python spectral_benchmark.py 1.0
python spectral_benchmark.py 3.0
python spectral_benchmark.py 1000
```

The first four examples use `codes/t02_integral_spectral.py`. For $3<\varepsilon\leq1000$ the driver resolves the axial kernel in the separation coordinate and checks two spectral truncations independently of the FEM grid. Very thin discs require additional radial cut-off checks. The quick reproduction uses the archived spectral times. The thin-disc eigenproblem is in `codes/t05_thin_disc.py`.

## Licence

Code is released under the MIT License (see `LICENSE`).
