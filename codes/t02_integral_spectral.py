"""Radial-axial spectral solver for the free-space eddy-current eigenproblem.

Direct Gauss-Legendre implementation of Eqs. (5.2)-(5.4) of the manuscript.
"""

import time
import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_legendre, jv, roots_legendre


def integral_W(x: float, degrees: list[int], z: np.ndarray, wz: np.ndarray,
               t: np.ndarray, wt: np.ndarray, chi_z: np.ndarray, norms: np.ndarray) -> np.ndarray:
    """Compute W_nl(x) = int_{-1}^1 int_{-1}^1 chi_n(z) chi_l(z') exp(-x|z-z'|) dz' dz.

    Splits the square along z' = z so the integrand is smooth, and integrates z' < z
    (then adds the transpose by symmetry).
    """
    n_ax = len(degrees)
    mat = np.zeros((n_ax, n_ax), dtype=np.float64)

    for i in range(len(z)):
        # Integrate z' from a to z[i]; for z[i] - z' > 35/x, exp(-x*(z[i]-z')) < 1e-15
        a = max(-1.0, float(z[i]) - 35.0 / max(float(x), 1e-12))
        length = float(z[i]) - a
        zp = a + length * t

        chi_zp = np.array([norms[j] * eval_legendre(p, zp) for j, p in enumerate(degrees)])
        weights = np.exp(-x * (z[i] - zp)) * wt * length * wz[i]
        mat += np.outer(chi_z[:, i], chi_zp @ weights)

    return mat + mat.T


def solve_spectral(
    eps: float,
    Nr: int = 28,
    Nz: int = 8,
    n_modes: int = 1,
    parity: str = "even",
    xi_max: float = 350.0,
    n_quad_z: int = 24,
) -> dict:
    """Compute the slowest axisymmetric decay times for aspect ratio eps = b/a."""
    t0 = time.perf_counter()
    degrees = [2 * k for k in range(Nz)] if parity == "even" else [2 * k + 1 for k in range(Nz)]
    norms = np.sqrt((2.0 * np.array(degrees, dtype=np.float64) + 1.0) / 2.0)

    # 1. Composite Gauss-Legendre grid for the Hankel integral on [0, xi_max]
    n_panels = max(35, int(np.ceil(xi_max / 3.0)))
    edges = np.linspace(0.0, xi_max, n_panels + 1)
    nodes, weights = roots_legendre(16)
    xi = np.concatenate([0.5 * (b - a) * nodes + 0.5 * (b + a) for a, b in zip(edges[:-1], edges[1:])])
    w_xi = np.concatenate([0.5 * (b - a) * weights for a, b in zip(edges[:-1], edges[1:])])

    # Eq. (5.3): radial Hankel transform psi_hat_m(xi)
    psi_hat = np.array([
        ((-1.0) ** m) * 2.0 * np.sqrt(m + 1.0) * jv(2 * m + 2, xi) / xi
        for m in range(Nr)
    ])

    # 2. Evaluate W_nl(eps * xi) at every quadrature point xi
    z, wz = roots_legendre(n_quad_z)
    t, wt = roots_legendre(n_quad_z)
    t = 0.5 * (t + 1.0)
    wt = 0.5 * wt
    chi_z = np.array([norms[j] * eval_legendre(p, z) for j, p in enumerate(degrees)])

    w_all = np.empty((len(xi), Nz, Nz), dtype=np.float64)
    for k, x in enumerate(eps * xi):
        w_all[k] = integral_W(x, degrees, z, wz, t, wt, chi_z, norms)

    # 3. Eq. (5.4): assemble symmetric Galerkin matrix M and solve M c = tau c
    m_tensor = np.zeros((Nr, Nz, Nr, Nz), dtype=np.float64)
    for n in range(Nz):
        for l in range(n, Nz):
            block = 0.5 * eps * ((psi_hat * (w_xi * w_all[:, n, l])) @ psi_hat.T)
            m_tensor[:, n, :, l] = block
            m_tensor[:, l, :, n] = block.T

    m_mat = m_tensor.reshape(Nr * Nz, Nr * Nz)
    evals, evecs = eigh(m_mat)
    tau = evals[::-1][:n_modes]
    vecs = evecs[:, ::-1][:, :n_modes]
    lam = 1.0 / tau
    q_vals = eps * lam

    residuals = np.array([
        np.linalg.norm(m_mat @ vecs[:, k] - tau[k] * vecs[:, k]) / abs(tau[k])
        for k in range(n_modes)
    ])

    return {
        "T": tau,
        "lambda": lam,
        "q": q_vals,
        "Lambda": q_vals / np.pi,
        "residuals": residuals,
        "runtime_s": time.perf_counter() - t0,
        "n_dof": Nr * Nz,
    }
