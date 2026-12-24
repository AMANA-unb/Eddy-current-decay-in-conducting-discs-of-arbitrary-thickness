#!/usr/bin/env python3
"""Recompute the fundamental free-space eigenvalue independently of the FEM mesh."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import eigvalsh
from scipy.special import eval_legendre, jv, roots_legendre

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "codes"))
from t02_integral_spectral import solve_spectral  # noqa: E402


@lru_cache(maxsize=2)
def _cylinder_rule(nr, nz, cutoff, ng, nd):
    """Quadrature for (5.4), with radial cut-off 2*pi*cutoff."""
    # Geometric panels resolve the layer near xi = 0 for long cylinders.
    t, w = roots_legendre(ng)
    edge = np.r_[0., np.geomspace(.000125, np.pi/2, 16),
                 np.arange(2, 4*cutoff + 1)*np.pi/2]
    a, h = edge[:-1, None], np.diff(edge)[:, None]/2
    xi, wt = (a + h*(1+t)).ravel(), (h*w).ravel()
    m = np.arange(nr)[:, None]
    psi = 2*(-1)**m*np.sqrt(m+1)*jv(2*m+2, xi)/xi
    ir, iz = np.triu_indices(nr), np.triu_indices(nz)
    radial = psi[ir[0]]*psi[ir[1]]*wt

    # Integrate over axial separation d = |z-z'|. At fixed d the integrand
    # in z is a polynomial of degree at most 4*nz-4.
    n = np.arange(nz)[:, None, None]
    z, wz = roots_legendre(2*nz+2)

    def basis(y):
        return np.sqrt((4*n+1)/2)*eval_legendre(2*n, y)

    def corr(d):
        y = (1-d[:, None]/2)*z - d[:, None]/2
        p = np.einsum("ijk,ljk,k->ilj", basis(y), basis(y+d[:, None]), wz)
        return p[iz]*(2-d)

    t, w = roots_legendre(nd)
    d = 1+t
    small = corr(d)*w
    # For x=epsilon*xi > 25, set u=x*d and cut off at u=50.
    # The remaining integral is polynomial in 1/x, evaluated at Chebyshev nodes.
    t, w = roots_legendre(45+2*nz)
    u = 25*(1+t)
    wu = 25*w*np.exp(-u)
    nodes = (1+np.cos(np.linspace(0, np.pi, 4*nz+2)))/2
    values = np.array([corr(v*u/25)@wu for v in nodes])
    large = BarycentricInterpolator(nodes, values, axis=0)
    return xi, radial, ir, iz, d, small, large


def cylinder_time(eps, fine=True):
    """Free-space Ritz estimate for 3 < epsilon <= 1000. No FEM input."""
    if not 3 < eps <= 1000:
        raise ValueError("Cylinder check requires 3 < epsilon <= 1000")
    rule = (14, 22, 250, 12, 100) if fine else (12, 15, 165, 10, 70)
    nr, nz = rule[:2]
    xi, radial, ir, iz, d, small, large = _cylinder_rule(*rule)
    x = eps*xi
    low = x <= 25
    W = np.empty((len(iz[0]), len(x)))
    W[:, low] = small@np.exp(-d[:, None]*x[low])
    W[:, ~low] = large(25/x[~low]).T/x[~low]
    blocks = (eps/2)*(radial@W.T)

    def symmetry(n, indices):
        index = np.empty((n, n), int)
        index[indices] = index[indices[::-1]] = np.arange(len(indices[0]))
        return index

    A = blocks[symmetry(nr, ir)[:, None, :, None], symmetry(nz, iz)[None, :, None, :]]
    size = nr*nz
    return float(eigvalsh(A.reshape(size, size), subset_by_index=[size-1]*2)[0])


def check_q3(path, refined):
    """Compare independent spectral truncations with all 244 recomputed times."""
    def read_times(filename):
        with filename.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        times = {float(r["epsilon"]): float(r["T"]) for r in rows}
        if len(times) != 244 or len(rows) != len(times) or not all(
                r["method"] == "FEM_Q3" and r["element_order"] == "3"
                and r["mode"] == "1" and r["parity"] == "even" for r in rows):
            raise ValueError(f"Expected 244 distinct fundamental Q3 results in {filename}")
        if not all(np.isfinite(x) and x > 0 for x in times.values()):
            raise ValueError("Invalid Q3 decay time")
        return times

    q3 = read_times(path)
    fine = read_times(refined) if refined else None
    if fine and q3.keys() != fine.keys():
        raise ValueError("The FEM grids do not match")
    rows = []
    for eps in sorted(q3):
        a, b = cylinder_time(eps, False), cylinder_time(eps, True)
        row = dict(epsilon=eps, fem=q3[eps], spectral_12x15=a, spectral_14x22=b,
                   spectral_change=abs(a-b), relative_gap=abs(q3[eps]-b)/b)
        if fine:
            row.update(fem_refined=fine[eps], relative_change=abs(q3[eps]-fine[eps])/fine[eps])
        rows.append(row)
    if not all(np.isfinite(list(r.values())).all() for r in rows):
        raise ArithmeticError("Non-finite comparison")
    out = ROOT / "output" / "q3_comparison.csv"
    if any(out.resolve() == p.resolve() for p in (path, refined) if p):
        raise ValueError("Input and output paths must be distinct")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    limits = dict(spectral_change=3e-10, relative_gap=2e-8)
    if fine:
        limits["relative_change"] = 2e-8
    for key, limit in limits.items():
        r = max(rows, key=lambda x: x[key])
        print(f"Maximum {key} = {r[key]:.8g} at epsilon={r['epsilon']:.9g}")
        if r[key] >= limit:
            raise ArithmeticError(f"{key} reaches or exceeds {limit:g}. See {out}")
    print(f"Wrote {len(rows)} comparisons to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('epsilon', type=float, nargs='?')
    parser.add_argument('--check-q3', type=Path, metavar='CSV',
                        help='compare a 244-row FEM CSV with two spectral resolutions')
    parser.add_argument('--refined', type=Path, metavar='CSV',
                        help='also compare with a refined FEM run')
    args = parser.parse_args()
    eps = args.epsilon
    if args.check_q3 and eps is None:
        check_q3(args.check_q3, args.refined)
        return
    if eps is None or args.check_q3 or args.refined:
        parser.error('give either epsilon or --check-q3 CSV [--refined CSV]')
    if not 1e-6 <= eps <= 1000:
        parser.error('Valid range: 1e-6 <= epsilon <= 1000')
    if eps < 0.15:
        print("Thin-disc estimate only. Check radial cut-off convergence.", file=sys.stderr)
    if eps <= 3:
        nr, nz = 28, (8 if eps <= 1 else 12)
        tau = float(solve_spectral(eps, Nr=nr, Nz=nz)['T'][0])
    else:
        nr, nz = 14, 22
        tau = cylinder_time(eps)
        diff = abs(tau-cylinder_time(eps, fine=False))
        print(f"Absolute change from 12x15 to 14x22 = {diff:.3e}")
    print(f"epsilon = {eps:g}  (Nr={nr}, Nz={nz})")
    print(f"  tau_1    = {tau:.12g}")
    print(f"  lambda_1 = {1/tau:.12g}")
    print(f"  q_1      = {eps/tau:.12g}")
    print(f"  Lambda_1 = {eps/(np.pi*tau):.12g}")


if __name__ == "__main__":
    main()
