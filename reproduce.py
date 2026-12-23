#!/usr/bin/env python3
"""Reproduce Table 1, check spectral bounds across the sweep, and optionally plot Figures 1 and 2.

Uses only the Python 3 standard library unless --plots is passed (which requires Matplotlib).
"""

import argparse
import csv
import math
from pathlib import Path

Q_STAR = 2.75475474221511
J01 = 2.4048255576957727


def plate_decay_time(k: float, eps: float) -> float:
    """Dimensionless fundamental decay time of an infinite plate at radial wavenumber k."""
    ke = k * eps
    if ke < 1e-12:
        x = math.sqrt(ke) * (1.0 - ke / 6.0)
    else:
        lo = 0.0
        hi = 0.5 * math.pi - 1e-14
        while hi * math.tan(hi) < ke:
            hi = 0.5 * (hi + 0.5 * math.pi)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if mid * math.tan(mid) < ke:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-15:
                break
        x = 0.5 * (lo + hi)
    return 1.0 / (k * k + (x / eps) ** 2)


def harmonic_interpolation(eps: float) -> float:
    return 1.0 / (Q_STAR / eps + J01 * J01)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_table1(data_dir: Path, out_dir: Path) -> list[dict[str, float]]:
    rows = read_csv_rows(data_dir / "brandt_comparison.csv")
    table = []
    for r in rows:
        eps = float(r["epsilon"])
        tau_sp = eps / (math.pi * float(r["Lambda_spectral"]))
        tau_ff = eps / (math.pi * float(r["Lambda_FreeFEM_P2"]))
        tau_br = eps / (math.pi * float(r["Lambda_published_Brandt1998"]))
        rel_ff = abs(tau_sp - tau_ff) / tau_sp
        table.append({
            "epsilon": eps,
            "tau_spectral": tau_sp,
            "tau_fem": tau_ff,
            "tau_brandt": tau_br,
            "rel_diff_spectral_fem": rel_ff,
        })

    out_file = out_dir / "table1_benchmark.csv"
    with out_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)

    print("Table 1 (dimensionless fundamental decay time):")
    print("  eps  |  Spectral  |    FEM     |  Brandt    | rel diff")
    for row in table:
        print(
            f" {row['epsilon']:4.2f}  | {row['tau_spectral']:.7f}  | "
            f"{row['tau_fem']:.7f}  | {row['tau_brandt']:.7f}  | {row['rel_diff_spectral_fem']:.2e}"
        )
    max_diff = max(row["rel_diff_spectral_fem"] for row in table)
    assert max_diff < 5e-5, f"Benchmark discrepancy exceeded 5e-5: {max_diff:.2e}"
    return table


def check_sweep(data_dir: Path, out_dir: Path) -> list[dict[str, float]]:
    rows = read_csv_rows(data_dir / "sweep.csv")
    results = []
    violations = 0
    prev_tau = -1.0

    for r in rows:
        eps = float(r["epsilon"])
        tau = float(r["T"])
        t_lo = plate_decay_time(Q_STAR, eps)
        t_hi = plate_decay_time(J01, eps)
        tau_h = harmonic_interpolation(eps)
        err_pct = 100.0 * (1.0 - tau_h / tau)

        if not (t_lo < tau <= t_hi):
            violations += 1
        assert tau > prev_tau, f"Non-monotonic decay time at eps={eps}"
        prev_tau = tau

        results.append({
            "epsilon": eps,
            "tau1": tau,
            "lower_bound": t_lo,
            "upper_bound": t_hi,
            "tau_harmonic": tau_h,
            "rel_underestimation_pct": err_pct,
        })

    out_file = out_dir / "sweep_bounds_and_interpolation.csv"
    with out_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    peak = max(results, key=lambda d: d["rel_underestimation_pct"])
    print(f"\nSweep check ({len(results)} aspect ratios):")
    print(f"  Bound violations : {violations}")
    print(
        f"  Max harmonic underestimation : {peak['rel_underestimation_pct']:.2f}% "
        f"at eps = {peak['epsilon']:.4f}"
    )
    assert violations == 0, f"Found {violations} bound violations!"
    return results


def make_plots(table1: list[dict[str, float]], sweep: list[dict[str, float]], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    sub = [r for r in sweep if r["epsilon"] >= 1e-3]
    eps = [r["epsilon"] for r in sub]
    tau = [r["tau1"] for r in sub]
    lo = [r["lower_bound"] for r in sub]
    hi = [r["upper_bound"] for r in sub]
    tau_h = [r["tau_harmonic"] for r in sub]
    err = [r["rel_underestimation_pct"] for r in sub]

    # Figure 1
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.fill_between(eps, lo, hi, alpha=0.2, label="Analytical bounds")
    ax.plot(eps, tau, lw=1.8, label="Reference decay time")
    ax.plot(eps, tau_h, "--", lw=1.4, label="Harmonic interpolation")
    ax.axhline(1.0 / (J01 ** 2), ls=":", color="0.4", lw=1.0, label=r"$j_{0,1}^{-2}$")
    ax.scatter(
        [r["epsilon"] for r in table1],
        [r["tau_brandt"] for r in table1],
        color="k", s=24, zorder=5, label="Brandt (1998)",
    )
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1e3)
    ax.set_xlabel(r"$\varepsilon = b/a$")
    ax.set_ylabel(r"$\hat{\tau}_1$")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "figure1_decay_time.png", dpi=200)
    plt.close(fig)

    # Figure 2
    peak = max(sub, key=lambda d: d["rel_underestimation_pct"])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(eps, err, lw=1.8)
    ax.scatter([peak["epsilon"]], [peak["rel_underestimation_pct"]], color="k", s=28, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1e3)
    ax.set_ylim(0, 7.5)
    ax.set_xlabel(r"$\varepsilon = b/a$")
    ax.set_ylabel(r"$100(1 - \hat{\tau}_{\mathrm{h}}/\hat{\tau}_1)$ (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "figure2_harmonic_error.png", dpi=200)
    plt.close(fig)
    print(f"Saved comparison plots to {out_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table 1 and numerical curves for Figures 1 and 2.")
    parser.add_argument("--plots", action="store_true", help="Generate PNG comparison plots (requires Matplotlib).")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    out_dir = root / "output"
    out_dir.mkdir(exist_ok=True)

    table1 = build_table1(data_dir, out_dir)
    sweep = check_sweep(data_dir, out_dir)
    if args.plots:
        make_plots(table1, sweep, out_dir)


if __name__ == "__main__":
    main()
