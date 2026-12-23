"""Compute the thin-disc limit eigenvalues q_n^(0) from the Hurley-Siew matrix."""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.linalg import eigh


def build_g_matrix(n_basis: int) -> np.ndarray:
    m = np.arange(n_basis, dtype=np.float64)[:, None]
    n = np.arange(n_basis, dtype=np.float64)[None, :]
    num = np.sqrt((m + 1.0) * (n + 1.0))
    den = np.pi * ((m + n + 2.0) ** 2 - 0.25) * (0.25 - (m - n) ** 2)
    return num / den


def main(out_dir: str = "output") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows = []
    for n_basis in [16, 32, 64, 128, 256, 512, 1024]:
        t0 = time.perf_counter()
        g_mat = build_g_matrix(n_basis)
        evals, evecs = eigh(g_mat)
        order = np.argsort(evals)[::-1]
        mu = evals[order[:10]]
        vecs = evecs[:, order[:10]]
        q0 = 1.0 / mu
        dt = time.perf_counter() - t0

        for k in range(10):
            res = np.linalg.norm(g_mat @ vecs[:, k] - mu[k] * vecs[:, k]) / mu[k]
            rows.append({
                "N": n_basis,
                "mode": k + 1,
                "mu_0": mu[k],
                "q_0": q0[k],
                "residual": res,
                "runtime_s": dt,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_path / "thin_disc.csv", index=False)
    q_star = df[(df["N"] == 1024) & (df["mode"] == 1)]["q_0"].iloc[0]
    print(f"q_* (N=1024) = {q_star:.14f}")


if __name__ == "__main__":
    main()
