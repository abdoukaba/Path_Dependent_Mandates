"""Experiment E5: continuous-monitoring brackets at the budget level.

(i) Constant volatility and constant exposure (Brownian log-wealth with drift), threshold chosen so that
    the continuous drawdown probability is close to 10%: grid-only monitoring, frozen-floor bridge lower
    bound and tube upper bound on nested grids, against a two-mesh Crank-Nicolson reference.
(ii) Base Heston market at the calibrated reference policy: the same three quantities for coupled grid
    models K = 64 ... 2048."""
import math
import os
import sys
import time
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402
from run_e1 import Acc  # noqa: E402

A_CONST, SIGMA, MU = 0.65, 0.2, 0.05
KMAX = 4096
GRIDS_I = (16, 64, 256, 1024, 4096)
N_I, N_II = 200_000, 40_000
SEED_I, SEED_II = 20261301, 20261302


def main():
    t0 = time.time()
    s = A_CONST * SIGMA
    bdrift = MU * A_CONST - 0.5 * s * s
    target = 0.10
    dthr = brentq(lambda dd: R.drawdown_pde(bdrift, s, dd, 1.0, 600, 6000) - target, 0.08, 0.4, xtol=1e-6)
    dthr = round(dthr, 4)
    ref1 = R.drawdown_pde(bdrift, s, dthr, 1.0, 1000, 20000)
    ref2 = R.drawdown_pde(bdrift, s, dthr, 1.0, 2000, 80000)
    print('threshold %.4f PDE %.6f %.6f (%.0fs)' % (dthr, ref1, ref2, time.time() - t0), flush=True)
    acc = {}
    chunk = 1000
    for child in np.random.SeedSequence(SEED_I).spawn(N_I // chunk):
        rng = np.random.default_rng(child)
        dt = 1.0 / KMAX
        X = R.cumsum0(bdrift * dt + s * math.sqrt(dt) * rng.standard_normal((chunk, KMAX)))
        for m in GRIDS_I:
            Y = X[:, ::KMAX // m]
            v = np.full((chunk, m), s * s / m)
            dd = (np.maximum.accumulate(Y, 1) - Y).max(1)
            acc.setdefault('grid_%d' % m, Acc()).add((dd >= dthr).astype(float))
            acc.setdefault('bridge_%d' % m, Acc()).add(R.bridge_lower(Y, v, dthr))
            acc.setdefault('tube_%d' % m, Acc()).add(R.tube_upper(Y, v, dthr))
    part_i = dict(a=A_CONST, sigma=SIGMA, mu=MU, drift=bdrift, vol=s, d=dthr, pde=[ref1, ref2],
                  pde_meshes=[[1000, 20000], [2000, 80000]], grids=list(GRIDS_I), n=N_I,
                  res={k: v.result() for k, v in acc.items()})
    print('E5(i) done %.0fs' % (time.time() - t0), flush=True)
    th = np.array(C.load('calibration.json')['theta'])
    acc = {}
    for child in np.random.SeedSequence(SEED_II).spawn(N_II // 400):
        b = R.Batch.simulate(np.random.default_rng(child), 400, 2048, C.MARKET, C.POLICY)
        for K in (64, 256, 1024, 2048):
            bb = b if K == 2048 else b.coarsen(2048 // K)
            Y = R.log_wealth(bb, th)
            v = R.cell_variance(bb, th)
            dd = (np.maximum.accumulate(Y, 1) - Y).max(1)
            cs = R.cs_samples(R.decompose(bb, th, R.direction(bb, 'e0')), C.D_LIMIT, np.arange(K + 1))
            acc.setdefault('grid_%d' % K, Acc()).add((dd > C.D_LIMIT).astype(float))
            acc.setdefault('gridcs_%d' % K, Acc()).add(cs['P'])
            acc.setdefault('bridge_%d' % K, Acc()).add(R.bridge_lower(Y, v, C.D_LIMIT))
            acc.setdefault('tube_%d' % K, Acc()).add(R.tube_upper(Y, v, C.D_LIMIT))
    part_ii = dict(theta=th.tolist(), grids=[64, 256, 1024, 2048], n=N_II, res={k: v.result() for k, v in acc.items()})
    print('E5(ii) done %.0fs' % (time.time() - t0), flush=True)
    C.save('e5_brackets.json', dict(const=part_i, heston=part_ii, seeds=[SEED_I, SEED_II]))


if __name__ == '__main__':
    main()
