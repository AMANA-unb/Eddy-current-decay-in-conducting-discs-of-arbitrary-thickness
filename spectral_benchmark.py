#!/usr/bin/env python3
"""Recompute a free-space spectral benchmark for a given aspect ratio epsilon."""

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "codes"))

from t02_integral_spectral import solve_spectral  # noqa: E402


def lookup_truncation(eps: float) -> tuple[int, int]:
    sweep_path = ROOT / "data" / "sweep.csv"
    with sweep_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if math.isclose(float(row["epsilon"]), eps, rel_tol=1e-9, abs_tol=1e-12):
                return int(row["Nr"]), int(row["Nz"])
    return (28, 12 if eps > 1.0 else 8)


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python spectral_benchmark.py <epsilon>")
        sys.exit(1)

    eps = float(sys.argv[1])
    nr, nz = lookup_truncation(eps)
    res = solve_spectral(eps, Nr=nr, Nz=nz, n_modes=1, parity="even")

    tau1 = float(res["T"][0])
    lam1 = float(res["lambda"][0])
    q1 = float(res["q"][0])
    cap_lambda1 = float(res["Lambda"][0])

    print(f"epsilon = {eps:g}  (Nr={nr}, Nz={nz})")
    print(f"  tau_1    = {tau1:.10f}")
    print(f"  lambda_1 = {lam1:.10f}")
    print(f"  q_1      = {q1:.10f}")
    print(f"  Lambda_1 = {cap_lambda1:.10f}")


if __name__ == "__main__":
    main()
