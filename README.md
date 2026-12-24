# Eddy-current decay in conducting discs of arbitrary thickness

Numerical data and scripts for the manuscript by **Leonardo Afonso da Silva Inácio**, **Vinícius Coutinho da Silva** and **André von Borries Lopes** (Universidade de Brasília).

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

All 884 revised times satisfy the three bounds. The smallest margin above $L_K$ is $8.23\times10^{-8}$ at $\varepsilon=1000$. The largest sampled relative error of the harmonic interpolation is 6.76285% at $\varepsilon\simeq1.106$. The uniform error bound of 19% uses the **exact** thin-disc constant. The numerical evaluation uses $q_*\simeq2.75475474221511$. The supplementary proof is in `Discos_Interpolation.tex`. The independent script `verify_interpolation.py` checks its scalar inequalities with rational arithmetic.

### Recompute the 244 long-cylinder cases

The original Q3 mesh generator was unavailable. The independent implementation in `codes/fem_q3.py` reads only the aspect ratios from the archived sweep. It solves the eigenproblem without using the bounds or the old times as inputs. For large runs, setting `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1` avoids nested parallelism. Choose fresh output filenames for each run.

```bash
python codes/fem_q3.py --sweep data/sweep.csv --out output/q3.csv --workers 3
python codes/fem_q3.py --sweep data/sweep.csv --n 16 --ratio 1.15 --radius-factor 2 --out output/q3_fine.csv --workers 3
python spectral_benchmark.py --check-q3 output/q3.csv --refined output/q3_fine.csv
```

For one geometry use `python codes/fem_q3.py --eps 1000 --out output/q3_1000.csv`. To check the archived revised values without rerunning the FEM, use `python spectral_benchmark.py --check-q3 data/fem_q3.csv`.

For even modes we discretise the half-section on a square of dimensionless side $R/a=\max(1024,32\varepsilon)$. The potential vanishes on the axis and the two outer edges. The midplane carries the natural symmetry condition. The tensor-product cubic elements use 12 uniform radial cells in the conductor. The axial mesh and the exterior radial mesh grow geometrically away from the conductor interfaces with ratio 1.20. We use ten Gauss points in each coordinate direction. The mass matrix is restricted to the conductor.

The columns `Nr` and `Nz` count cells inside the conductor for Q3. The column `residual` gives the relative eigenpair residual for the symmetric reduced operator. We leave `relative_error` empty because the exact time is unknown. The script writes the results for each aspect ratio to `output/q3_comparison.csv`.

| Comparison over all 244 cases | Maximum observed change |
| --- | ---: |
| Q3 versus refined Q3 with twice the exterior length, relative to refined Q3 | 1.56 × 10⁻⁸ or less |
| Q3 versus the independent 14 × 22 free-space calculation, relative to the latter | 1.78 × 10⁻⁸ or less |
| Spectral truncation from 12 × 15 to 14 × 22, absolute | 2.13 × 10⁻¹⁰ or less |

For provenance, `python reproduce.py --legacy` evaluates the original series alone. It deliberately exits with a failed check for the 52 times below $L_K$ starting at $\varepsilon\simeq230.409$. The diagnostic output goes to `output/legacy/`. The original data and the historical convergence study in `data/convergence.csv` are preserved.

### Table 1 and the independent calculations

The benchmark calculation uses quadratic triangular elements (P2) in FreeFEM++ 4.15. We ran the Debian package `4.15+dfsg-1` on x86-64 with ARPACK and the `Element_P3` module available. The script selects P2 throughout. The number of degrees of freedom can vary between builds because the mesh is generated at run time.

For each aspect ratio, `data/freefem_t01_t04_results.csv` records the fundamental even mode for two meshes. The first four rows give the results used in Table 1. The last four give the refinement check. Eigenvalues and times are exported to 14 significant figures.

| $\varepsilon$ | Degrees of freedom, $40a$ | P2 time, $40a$ | Degrees of freedom, $80a$ | P2 time, $80a$ |
| ---: | ---: | ---: | ---: | ---: |
| 0.15 | 6,165 | 0.0427405 | 22,571 | 0.0427419 |
| 0.30 | 7,827 | 0.0701883 | 29,177 | 0.0701899 |
| 1.00 | 16,389 | 0.1255965 | 63,085 | 0.1255989 |
| 3.00 | 22,833 | 0.1581165 | 86,361 | 0.1581212 |

The script converts the three sets of eigenvalues in `data/brandt_comparison.csv` using $\hat{\tau}_1=\varepsilon/(\pi\Lambda_1)$. At the seven decimal places shown in Table 1, the P2 column agrees with the times exported by FreeFEM++. The largest relative difference from the spectral calculation is 0.00417% for the Table 1 mesh and 0.00081% for the refined mesh with twice the exterior radius.

To repeat both calculations and check the meshes, residuals and decay times against the archived results, run the following commands from the repository root.

```bash
FreeFem++ -nw codes/freefem/t01_t04_eddy_disc_freefem.edp -brandt 1 -Rout 40 -nev 10 -ncond 48 -nout 48 -parity 0 -out freefem_40.csv
FreeFem++ -nw codes/freefem/t01_t04_eddy_disc_freefem.edp -brandt 1 -Rout 80 -nev 10 -ncond 96 -nout 96 -parity 0 -out freefem_80.csv
python reproduce.py --p2 freefem_40.csv --p2-refined freefem_80.csv --plots
```

For a single geometry, pass `-brandt 0 -eps 1.0` and specify `-Rout`, `-ncond` and `-nout`. The script writes ten modes per geometry with the settings above. The comparison selects the first even mode and reports any change in the number of degrees of freedom or relative difference in decay time greater than $10^{-10}$.

### Free-space spectral calculation

```bash
python spectral_benchmark.py 0.15
python spectral_benchmark.py 0.30
python spectral_benchmark.py 1.0
python spectral_benchmark.py 3.0
python spectral_benchmark.py 1000
```

The first four examples use `codes/t02_integral_spectral.py`. For $3<\varepsilon\leq1000$ the driver resolves the axial kernel in the separation coordinate and checks two spectral truncations independently of the FEM grid. Very thin discs require additional radial cut-off checks. The command `python reproduce.py` uses the archived spectral times. The thin-disc eigenproblem is in `codes/t05_thin_disc.py`.

## Licence

The code is distributed under the [MIT licence](LICENSE).
