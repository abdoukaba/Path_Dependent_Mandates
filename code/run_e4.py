"""Experiment E4: monitoring and factor-discretization behaviour of the conditional drawdown gradient.

(a) rho = 0, mu = 0: nested monitoring grids inside the K = 2048 grid model, against the exact
    continuous-monitoring risk and gradient of the same grid model (variance clock), on the same paths.
(b) base market (rho = -0.7, mu = 0.05): nested monitoring grids, with the frozen-floor bridge lower
    bound and the tube upper bound of the continuous-monitoring risk of the K = 2048 grid model.
(c) factor discretization: fixed 64-interval monitoring grid, coupled grid models with K = 64 ... 2048
    (subsampled exact variance nodes, aggregated innovations).
(d) the regularization level eps of the direction (K = 256, daily monitoring)."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402
from run_e1 import Acc  # noqa: E402

KF = 2048
GRIDS = (16, 32, 64, 128, 256, 512, 1024, 2048)
N_A, N_B, N_C, N_D = 40_000, 40_000, 40_000, 100_000
CHUNK = 400
SEEDS = dict(a=20261201, b=20261202, c=20261203, d=20261204)


def batches(seed, n, K, mkt, chunk=CHUNK):
    for child in np.random.SeedSequence(seed).spawn(n // chunk):
        yield R.Batch.simulate(np.random.default_rng(child), chunk, K, mkt, C.POLICY)


def sub(m, K=KF):
    return np.arange(0, K + 1, K // m)


def part_a(th, t0):
    mkt = C.MARKET.copy(rho=0.0, mu=0.0)
    clock = R.DrawdownClock(C.D_LIMIT)
    acc = {}
    for b in batches(SEEDS['a'], N_A, KF, mkt):
        Pc, Gc = R.clock_gradient(b, th, clock)
        acc.setdefault('clock_P', Acc()).add(Pc)
        acc.setdefault('clock_G', Acc()).add(Gc)
        for kind in ('e0', 'eps'):
            dec = R.decompose(b, th, R.direction(b, kind, C.EPS))
            for m in GRIDS:
                cs = R.cs_samples(dec, C.D_LIMIT, sub(m))
                acc.setdefault('%s_%d_P' % (kind, m), Acc()).add(cs['P'])
                acc.setdefault('%s_%d_G' % (kind, m), Acc()).add(cs['CS'])
                acc.setdefault('%s_%d_dP' % (kind, m), Acc()).add(cs['P'] - Pc)
                acc.setdefault('%s_%d_dG' % (kind, m), Acc()).add(cs['CS'] - Gc)
                if kind == 'e0':
                    acc.setdefault('iters_%d' % m, Acc()).add(cs['iters'].astype(float))
    print('E4a done %.0fs' % (time.time() - t0), flush=True)
    return {k: v.result() for k, v in acc.items()}


def part_b(th, t0):
    mkt = C.MARKET
    acc = {}
    for b in batches(SEEDS['b'], N_B, KF, mkt):
        Y = R.log_wealth(b, th)
        v = R.cell_variance(b, th)
        acc.setdefault('bridge', Acc()).add(R.bridge_lower(Y, v, C.D_LIMIT))
        acc.setdefault('tube', Acc()).add(R.tube_upper(Y, v, C.D_LIMIT))
        prev = None
        for kind in ('e0', 'eps'):
            dec = R.decompose(b, th, R.direction(b, kind, C.EPS))
            for m in GRIDS:
                cs = R.cs_samples(dec, C.D_LIMIT, sub(m))
                acc.setdefault('%s_%d_P' % (kind, m), Acc()).add(cs['P'])
                acc.setdefault('%s_%d_G' % (kind, m), Acc()).add(cs['CS'])
                if kind == 'eps':
                    if prev is not None:
                        acc.setdefault('eps_%d_diffP' % m, Acc()).add(cs['P'] - prev[0])
                        acc.setdefault('eps_%d_diffG' % m, Acc()).add(cs['CS'] - prev[1])
                    prev = (cs['P'], cs['CS'])
    print('E4b done %.0fs' % (time.time() - t0), flush=True)
    return {k: v.result() for k, v in acc.items()}


def part_c(th, t0):
    mkt = C.MARKET
    acc = {}
    levels = (64, 128, 256, 512, 1024, 2048)
    for b in batches(SEEDS['c'], N_C, KF, mkt):
        res = {}
        for K in levels:
            bb = b if K == KF else b.coarsen(KF // K)
            dec = R.decompose(bb, th, R.direction(bb, 'e0'))
            cs = R.cs_samples(dec, C.D_LIMIT, np.arange(0, K + 1, K // 64))
            res[K] = (cs['P'], cs['CS'])
            acc.setdefault('K%d_P' % K, Acc()).add(cs['P'])
            acc.setdefault('K%d_G' % K, Acc()).add(cs['CS'])
        for K in levels:
            acc.setdefault('K%d_dP' % K, Acc()).add(res[K][0] - res[KF][0])
            acc.setdefault('K%d_dG' % K, Acc()).add(res[K][1] - res[KF][1])
    print('E4c done %.0fs' % (time.time() - t0), flush=True)
    return {k: v.result() for k, v in acc.items()}


def part_d(th, t0):
    mkt = C.MARKET
    idx = np.arange(C.K + 1)
    acc = {}
    for b in batches(SEEDS['d'], N_D, C.K, mkt, 2000):
        for eps in (0.0, 0.03, 0.1, 0.3, 1.0):
            w = R.direction(b, 'e0') if eps == 0 else R.direction(b, 'eps', eps)
            cs = R.cs_samples(R.decompose(b, th, w), C.D_LIMIT, idx)
            acc.setdefault('eps%g_G' % eps, Acc()).add(cs['CS'])
            acc.setdefault('eps%g_P' % eps, Acc()).add(cs['P'])
    print('E4d done %.0fs' % (time.time() - t0), flush=True)
    return {k: v.result() for k, v in acc.items()}


def main():
    t0 = time.time()
    th = np.array(C.load('calibration.json')['theta'])
    out = dict(theta=th.tolist(), KF=KF, grids=list(GRIDS), seeds=SEEDS, n=dict(a=N_A, b=N_B, c=N_C, d=N_D))
    which = sys.argv[1] if len(sys.argv) > 1 else 'abcd'
    for p in which:
        out[p] = dict(a=part_a, b=part_b, c=part_c, d=part_d)[p](th, t0)
        C.save('e4_monitoring_%s.json' % p, out[p])
    print('saved %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
