#!/usr/bin/env python3
"""Reproduce Table 1 and audit all 884 decay times used for Figures 1 and 2."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import jn_zeros, kve

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
J = jn_zeros(0, 1)[0]
Q = 2.75475474221511


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def p2_cases(path, radius, divisions):
    """Extract the fundamental even mode from either archive or a FreeFEM++ run."""
    rows = [r for r in read(path)
            if r['mode'] == '1' and r['parity'] == 'even'
            and float(r['outer_radius']) == radius]
    cases = {float(r['epsilon']): r for r in rows}
    if len(rows) != 4 or set(cases) != {0.15, 0.30, 1.0, 3.0}:
        raise ValueError(f'Expected four P2 benchmarks for R/a = {radius} in {path}')
    for e, r in cases.items():
        lam, t, q, cap, res = (float(r[k]) for k in ('lambda', 'T', 'q', 'Lambda', 'residual'))
        if (r['method'] != 'FreeFEM_P2' or int(r['element_order']) != 2 or
                int(r['Nr']) != divisions or int(r['Nz']) != max(12, int(divisions * min(e, 2))) or
                int(r['ndof']) <= 0 or not 0 <= res < 1e-8 or not lam > 0 or
                not np.allclose([t*lam, q/(e*lam), np.pi*cap/q], 1, atol=0, rtol=2e-12)):
            raise ValueError(f'Inconsistent P2 record at epsilon={e} in {path}')
    return cases


def table1(out, fresh=None, refined=None):
    """Use the same conversion of Lambda for all three columns of Table 1."""
    rows = read(DATA / 'brandt_comparison.csv')
    archive = DATA / 'freefem_t01_t04_results.csv'
    p2 = p2_cases(archive, 40, 48)
    fine = p2_cases(archive, 80, 96)
    if len(rows) != 4 or {float(r['epsilon']) for r in rows} != set(p2):
        raise ValueError('Expected four matching benchmark aspect ratios')
    table = []
    print('Table 1 and the refined P2 calculation. Differences are relative to the spectral times.')
    print(' eps    Spectral   FEM (P2)    Brandt    rel. diff   refined T   rel. diff')
    for r in rows:
        e = float(r['epsilon'])
        sp, fem, br = (e / (np.pi * float(r[key])) for key in
                       ('Lambda_spectral', 'Lambda_FreeFEM_P2', 'Lambda_published_Brandt1998'))
        t = float(p2[e]['T'])
        t_ref = float(fine[e]['T'])
        if float(p2[e]['Lambda']) != float(r['Lambda_FreeFEM_P2']) or f'{t:.7f}' != f'{fem:.7f}':
            raise ValueError(f'Inconsistent P2 eigenvalue or decay time at epsilon={e}')
        diff, diff_ref = abs(fem / sp - 1), abs(t_ref / sp - 1)
        if not (diff < 5e-5 and diff_ref < 1e-5):
            raise ValueError(f'Check the spectral and P2 results at epsilon={e}')
        print(f'{e:5.2f}  {sp:.7f}  {fem:.7f}  {br:.7f}   {diff:.2e}   {t_ref:.7f}  {diff_ref:.2e}')
        table.append(dict(epsilon=e, tau_spectral=sp, tau_fem=fem, tau_brandt=br,
                          rel_diff_spectral_fem=diff, stored_T_p2=t, fem_minus_T_p2=fem-t,
                          ndof=int(p2[e]['ndof']), tau_refined=t_ref, rel_diff_refined=diff_ref))
    write(out / 'table1_benchmark.csv', table)
    for path, radius, n, stored in [(fresh, 40, 48, p2), (refined, 80, 96, fine)]:
        if path is None:
            continue
        test = p2_cases(path, radius, n)
        print(f'Checking {path} against the FreeFEM++ 4.15 results at R/a = {radius}')
        mismatch = []
        for e, r in test.items():
            change = abs(float(r['T']) / float(stored[e]['T']) - 1)
            same_size = int(r['ndof']) == int(stored[e]['ndof'])
            print(f"  epsilon={e:.2f}  DOFs={r['ndof']}  relative change={change:.3e}")
            if not same_size or change > 1e-10:
                mismatch.append(e)
        if mismatch:
            raise ValueError(f'Different mesh size or decay time at {mismatch}. Check the FreeFEM++ build.')
    return table


def plate(k, eps):
    """Solve z tan(z) = k epsilon on (0, pi/2) by vectorised bisection."""
    a, b = np.zeros_like(eps), np.full_like(eps, np.pi / 2)
    for _ in range(64):
        z = (a + b) / 2
        left = z * np.tan(z) < k * eps
        a, b = np.where(left, z, a), np.where(left, b, z)
    return 1 / (k*k + (z / eps)**2)


def sweep(legacy):
    """Replace only the Q3 rows in memory, without rounding or nearest-neighbour matching."""
    rows = read(DATA / 'sweep.csv')
    keys = {float(r['epsilon']) for r in rows if r['method'] == 'FEM_Q3'}
    if len(keys) != 244:
        raise ValueError('Expected 244 distinct archived FEM aspect ratios')
    if legacy:
        return rows
    revised = read(DATA / 'fem_q3.csv')
    by_eps = {float(r['epsilon']): r for r in revised}
    if len(revised) != 244 or set(by_eps) != keys:
        raise ValueError('Missing, duplicate or unexpected aspect ratios in fem_q3.csv')
    for r in revised:
        if (r.keys() != rows[0].keys() or r['method'] != 'FEM_Q3' or
                not 0 <= float(r['residual']) < np.inf):
            raise ValueError('Check the column names, method and residuals in fem_q3.csv')
    return [by_eps[float(r['epsilon'])] if r['method'] == 'FEM_Q3' else r for r in rows]


def audit(rows, out):
    eps, tau, lam = np.array([[float(r[k]) for k in ('epsilon', 'T', 'lambda')]
                              for r in rows]).T
    if (len(rows) != 884 or eps[0] != 1e-6 or eps[-1] != 1e3 or
            not np.all(np.diff(eps) > 0) or not np.all(np.isfinite(tau) & (tau > 0))):
        raise ValueError('Expected 884 positive times in increasing order of epsilon from 1e-6 to 1e3')
    if not all(r['mode'] == '1' and r['parity'] == 'even' for r in rows):
        raise ValueError('Expected the fundamental even mode')
    spectral = [r['method'].startswith('Spectral_') for r in rows[:640]]
    cubic = [r['method'] == 'FEM_Q3' and r['element_order'] == '3' for r in rows[640:]]
    if not (all(spectral) and all(cubic) and eps[639] == 3):
        raise ValueError('Expected 640 spectral samples up to epsilon=3 and 244 cubic FEM samples above it')

    write(out / 'sweep.csv', rows)
    q = np.array([float(r['q']) for r in rows])
    cap = np.array([float(r['Lambda']) for r in rows])
    lo, hi = plate(Q, eps), plate(J, eps)
    s = np.pi / (2 * eps)
    # Scaled Bessel functions cancel the common exponential, even for very thin discs.
    lk = 1 / (J*J + s*s + 2*s*kve(0, s) / kve(1, s))
    harmonic = 1 / (Q / eps + J*J)
    err = 100 * (1 - harmonic / tau)
    data = dict(epsilon=eps, tau1=tau, lower_bound=lo, upper_bound=hi, tau_harmonic=harmonic,
                rel_underestimation_pct=err, lower_K=lk, margin_plate=tau-lo,
                margin_K=tau-lk, margin_upper=hi-tau, method=[r['method'] for r in rows])
    write(out / 'sweep_bounds_and_interpolation.csv', [dict(zip(data, row)) for row in zip(*data.values())])

    checks = {
        'T lambda consistent with archived precision': np.abs(tau * lam - 1) < 2e-12,
        'q = epsilon lambda': np.abs(q / (eps * lam) - 1) < 2e-12,
        'Lambda = q / pi': np.abs(np.pi * cap / q - 1) < 2e-12,
        'T strictly increasing': np.r_[True, np.diff(tau) > 0],
        'T / epsilon strictly decreasing': np.r_[True, np.diff(tau / eps) < 0],
        'Plate bounds': (lo < tau) & (tau < hi),
        'K1 lower bound': lk <= tau,
        'Harmonic error in (0, 19%)': (0 < err) & (err < 19),
    }
    print(f'\nSweep ({len(spectral)} spectral and {len(cubic)} cubic FEM samples)')
    for name, passed in checks.items():
        bad = eps[~passed]
        first = f', first at epsilon={bad[0]:.10g}' if bad.size else ''
        print(f'  {name}: {bad.size} violations{first}')
    minimum = np.argmin(tau-lk)
    print(f'  Minimum T - L_K = {(tau-lk)[minimum]:+.10e} at epsilon={eps[minimum]:.10g}')
    peak = np.argmax(err)
    print(f'  Largest sampled harmonic error = {err[peak]:.8f}% at epsilon={eps[peak]:.10g}')
    return data, all(np.all(mask) for mask in checks.values())


def plots(table, data, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    def axes(title, top, ticks):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        fig.subplots_adjust(left=.11, bottom=.12, right=.91, top=.89)
        ax.set_xscale('log')
        ax.set(xlim=(1e-3, 1e3), ylim=(0, top), yticks=ticks)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.spines[:].set_visible(False)
        ax.tick_params(direction='inout', length=5)
        for point in [(1.055, 0), (0, 1)]:
            ax.annotate('', point, (0, 0), xycoords='axes fraction',
                        arrowprops=dict(arrowstyle='-|>', color='black', lw=1.1, shrinkA=0, shrinkB=0))
        ax.text(1.07, 0, r'$\varepsilon$', transform=ax.transAxes, va='center', fontsize=13)
        ax.text(0, 1.025, title, transform=ax.transAxes, ha='center' if title.startswith('$') else 'left',
                fontsize=12)
        return fig, ax

    blue, red = '#0492D2', '#CF123D'
    eps, tau, err = data['epsilon'], data['tau1'], data['rel_underestimation_pct']
    lo, hi, lk = data['lower_bound'], data['upper_bound'], data['lower_K']
    fig, ax = axes(r'$\hat{\tau}_1$', .19, [.05, .10, .15])
    ax.fill_between(eps, lk, hi, fc='#E3DFCD', lw=0)
    ax.fill_between(eps, lo, hi, fc='#DEF1F9', lw=0)
    ax.fill_between(eps, np.maximum(lo, lk), hi, fc='#ADCDCE', lw=0)
    ax.plot(eps, lo, color='#185779', lw=.95)
    ax.plot(eps, lk, color='#8D6632', lw=1)
    ax.text(10**1.95, .129, r'$L_{\mathrm{plate}}$', va='top', ha='center', color='#185779')
    ax.text(10**-.34, .033, r'$L_K$', va='center', color='#8D6632')
    ax.axhline(1/J**2, color='black', ls=':', lw=.9)
    ax.text(10**1.92, 1/J**2+.005, r'$j_{0,1}^{-2}$', ha='center')
    ax.plot(eps, data['tau_harmonic'], '--', color=red, lw=1.8)
    ax.plot(eps, tau, color=blue, lw=1.8)
    ax.scatter([r['epsilon'] for r in table], [r['tau_brandt'] for r in table],
               s=30, edgecolors='black', facecolors='white', zorder=5)
    fig.savefig(out / 'figure1_decay_time.png', dpi=200)
    plt.close(fig)

    fig, ax = axes('Underestimation (%)', 7.3, [0, 2, 4, 6])
    ax.plot(eps, err, color=red, lw=1.8)
    p = np.argmax(err)
    ax.scatter(eps[p], err[p], s=18, color='black', zorder=5)
    fig.savefig(out / 'figure2_harmonic_error.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plots', action='store_true', help='also write Figures 1 and 2')
    parser.add_argument('--legacy', action='store_true',
                        help='audit data/sweep.csv alone in output/legacy (expected to fail K1)')
    parser.add_argument('--p2', type=Path, help='check a fresh 40a FreeFEM++ CSV against Table 1')
    parser.add_argument('--p2-refined', type=Path, help='check a fresh 80a FreeFEM++ CSV')
    args = parser.parse_args()
    out = ROOT / 'output'
    if args.legacy:
        out /= 'legacy'
    out.mkdir(exist_ok=True, parents=True)
    table = table1(out, args.p2, args.p2_refined)
    print('Archived sweep' if args.legacy else 'Recomputed Q3 rows from data/fem_q3.csv')
    data, passed = audit(sweep(args.legacy), out)
    if args.plots:
        plots(table, data, out)
    print(f'Outputs written to {out}')
    if not passed:
        raise SystemExit('Sweep checks failed. Inspect the signed margins in the output CSV.')


if __name__ == '__main__':
    main()
