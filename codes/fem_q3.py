"""Independent tensor-product Q3 finite-element solver for a conducting disc.

Lengths are in units of a. Work on 0<r<R, 0<z<R with homogeneous Dirichlet
data at r=0, r=R and z=R, and the natural even condition at z=0. The upper
half of the conductor is [0,1] x [0,eps]. Only this rectangle carries mass.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigsh
from numpy.polynomial.legendre import leggauss

def graded(length, n, ratio):
    """Increasing geometrical mesh counting from the conductor boundary."""
    t = np.log(ratio)
    m = int(np.ceil(np.log1p(n * length * (ratio - 1.0)) / t))
    return length * (np.expm1(t*np.arange(m+1)) / np.expm1(t*m))


def axis(interior, exterior, radial):
    """Assemble cubic Lagrange trial functions on one coordinate axis."""
    edges = np.r_[interior, interior[-1] + exterior[1:]]
    n = 3 * (len(edges)-1) + 1
    boundary = 3 * (len(interior)-1) + 1
    mass = np.zeros((n,n))
    stiffness = np.zeros((n,n))
    nodes = np.linspace(-1.,1.,4)
    t, weights = leggauss(10)
    basis = np.linalg.inv(np.vander(nodes, increasing=True))
    v = np.vander(t, 4, increasing=True) @ basis
    dv = np.vander(t, 3, increasing=True) @ (np.arange(1,4)[:,None] * basis[1:])
    for e, (a, b) in enumerate(zip(edges, edges[1:])):
        k = slice(3*e, 3*e+4)
        h = (b-a)/2.
        x = a + (1.+t)*h
        w = (x if radial else 1.) * (weights*h)
        mass[k,k] += v.T @ (w[:,None]*v)
        stiffness[k,k] += dv.T @ (w[:,None]*dv)/h**2
        if radial:
            stiffness[k,k] += v.T @ ((weights*h/x)[:,None]*v)
        # Save before adding the exterior contribution at the shared node.
        if e == len(interior)-2:
            restricted = mass[int(radial):boundary,int(radial):boundary].copy()
    free = slice(int(radial), -1)
    # K U = M U D with U.T M U = I.
    d, u = eigh(stiffness[free,free], mass[free,free])
    L = np.linalg.cholesky(restricted)
    return d, u[:len(L)].T @ L


def solve(eps, n=12, ratio=1.2, radius_factor=1.):
    """Return decay time, residual, mesh sizes and exterior cut-off."""
    radius = radius_factor * max(1024., 32.*eps)
    if not (0 < eps < radius and radius > 1 and n >= 2 and ratio > 1):
        raise ValueError("Invalid geometry or mesh parameters")
    if not np.isfinite([radius, ratio]).all():
        raise ValueError("Non-finite input")
    ri = np.linspace(0., 1., n+1)
    zi = eps - graded(eps, n, ratio)[::-1]
    zi[0] = 0.
    dr, yr = axis(ri, graded(radius-1., n, ratio), True)
    dz, yz = axis(zi, graded(radius-eps, n, ratio), False)
    inv = 1./(dr[:,None] + dz[None,:])
    # Positive eigenvalues of K^{-1} B B^T are those of B^T K^{-1} B,
    # B B^T being the mass matrix restricted to the conductor. The inverse
    # of the Kronecker sum K is applied by separation of variables.
    nr, nz = yr.shape[1], yz.shape[1]
    def product(v):
        x = yr @ v.reshape(nr,nz) @ yz.T
        return (yr.T @ (inv*x) @ yz).ravel()
    A = LinearOperator((nr*nz, nr*nz), matvec=product, dtype=float)
    evals, ev = eigsh(A, k=1, which='LA', v0=np.ones(nr*nz), tol=1.e-12)
    time = evals[0]
    residual = np.linalg.norm(product(ev[:,0]) - time*ev[:,0])/time
    return time, residual, n, len(zi)-1, radius, len(dr)*len(dz)


def row(eps, n, ratio, radius_factor):
    tau, residual, nr, nz, radius, _ = solve(eps, n, ratio, radius_factor)
    if not (tau > 0 and residual < 1e-9):
        raise ArithmeticError(f"Unresolved eigenpair at epsilon={eps}")
    lam = 1./tau
    return dict(epsilon=eps, mode=1, parity="even", **{"lambda": lam},
                T=tau, q=eps*lam, Lambda=eps*lam/np.pi, method="FEM_Q3",
                Nr=nr, Nz=nz, element_order=3, outer_radius=radius,
                relative_error="", residual=residual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--eps", type=float, help="Single aspect ratio")
    args.add_argument("--sweep", type=Path, help="Read only epsilon > 3 from this CSV")
    parser.add_argument("--out", type=Path, required=True, help="New CSV to create")
    parser.add_argument("--n", type=int, default=12, help="Radial cells in the conductor")
    parser.add_argument("--ratio", type=float, default=1.2, help="Cell growth factor")
    parser.add_argument("--radius-factor", type=float, default=1.,
                        help="Multiplier for R = max(1024, 32 epsilon)")
    parser.add_argument("--workers", type=int, default=1)
    opts = parser.parse_args()
    if opts.out.exists() or opts.out.is_symlink():
        parser.error("Choose a new output file. Existing files are protected.")
    if opts.sweep is not None:
        with opts.sweep.open(newline="", encoding="utf-8-sig") as stream:
            grid = [float(r["epsilon"]) for r in csv.DictReader(stream)]
        grid = [e for e in grid if e > 3.]
        if not grid or len(set(grid)) != len(grid):
            parser.error("Expected distinct aspect ratios above 3.")
    else:
        grid = [opts.eps]
    run = partial(row, n=opts.n, ratio=opts.ratio, radius_factor=opts.radius_factor)
    if opts.workers == 1:
        rows = list(map(run, grid))
    else:
        with ProcessPoolExecutor(opts.workers) as pool:
            rows = list(pool.map(run, grid))
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    with opts.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} Q3 results to {opts.out}")


if __name__ == "__main__":
    main()
