"""Independent recomputation of the simultaneous node-risk certification bounds of Section 6.7.

For every non-reference candidate in results/e2_eval.json (final policies at every checkpoint and the
constant-exposure comparator, recalibrated), the node-monitored breach count on the shared test sample
is k = ind * n_test.  Proposition 5.7 with error allocation delta / (2 J) gives the one-sided
Clopper-Pearson bound Beta^{-1}(1 - delta / (2 J); k + 1, N - k).  The script prints the range of the
bounds and the number of candidates certified at the budget alpha.

Usage: python -I check_certification.py [delta] [alpha]
"""
import json
import os
import sys

from scipy.stats import beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(delta=0.05, alpha=0.10):
    with open(os.path.join(ROOT, 'results', 'e2_eval.json')) as f:
        ev = json.load(f)
    N = ev['n_test']
    rows = [r for r in ev['rows'] if r['method'] != 'oracle']
    J = len(rows)
    q = 1.0 - delta / (2 * J)
    bounds = []
    for r in rows:
        k = int(round(r['calibrated']['ind'] * N))
        bounds.append(1.0 if k >= N else float(beta.ppf(q, k + 1, N - k)))
    certified = sum(b <= alpha for b in bounds)
    print(f'candidates J = {J}, test paths N = {N}, delta = {delta}')
    print(f'node-risk upper bounds: min {min(bounds):.5f}, max {max(bounds):.5f}')
    print(f'certified at alpha = {alpha}: {certified} of {J}')
    return min(bounds), max(bounds), certified


if __name__ == '__main__':
    args = [float(x) for x in sys.argv[1:]]
    main(*args)
