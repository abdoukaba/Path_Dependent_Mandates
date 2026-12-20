"""Experiment E6: a combined path-dependent mandate (maximum drawdown above d = 0.20, or a loss above x = 0.12
within any 21 trading days) and two single-family mandates (floor, rolling loss).

usage: python -I run_e6.py calib|cmp|greeks
  calib  - intercept of the reference shape calibrated so that the combined mandate has risk alpha;
  cmp    - per-path costs, estimator comparison for the combined mandate (independent reference), breach
           attribution, CS against LR for single-family mandates;
  greeks - threshold and budget Greeks of the combined mandate by CS, with a recalibration reference."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402
from run_e1 import Acc  # noqa: E402

D_DD, X_ROLL, W_ROLL, H_FLOOR = 0.20, 0.12, 21, 0.15
MANDATE = [('dd', D_DD), ('roll', X_ROLL, W_ROLL)]
SINGLES = {'floor': [('floor', H_FLOOR)], 'roll': [('roll', X_ROLL, W_ROLL)], 'dd': [('dd', D_DD)]}
SEED_CAL, SEED_CMP, SEED_REF, SEED_GRK = 20261501, 20261502, 20261503, 20261504
N_CAL, N_CMP, N_REF, N_GRK = 200_000, 100_000, 1_000_000, 200_000
CHUNK = 2000
IDX = np.arange(C.K + 1)


def batches(seed, n, mkt=C.MARKET):
    for child in np.random.SeedSequence(seed).spawn(n // CHUNK):
        yield R.Batch.simulate(np.random.default_rng(child), CHUNK, C.K, mkt, C.POLICY)


def calibrate(mandate, target, th0, seed=SEED_CAL, n=N_CAL, tol=1e-6):
    for _ in range(10):
        th = np.concatenate([[th0], C.SHAPE])
        s = np.zeros(3)
        for b in batches(seed, n):
            cs = R.cs_mandate(R.decompose(b, th, R.direction(b, 'e0')), mandate, IDX)
            s += [cs['P'].sum(), cs['CS'][:, 0].sum(), R.growth_cond(b, th).sum()]
        P, g, L = s / n
        step = (P - target) / g
        if abs(step) < tol:
            return th0, P, L
        th0 -= step
    return th0, P, L


def stage_calib():
    t0 = time.time()
    th0, P, L = calibrate(MANDATE, C.ALPHA, C.THETA0_GUESS)
    C.save('e6_calibration.json', dict(theta=[th0] + C.SHAPE.tolist(), risk=P, growth=L, mandate=MANDATE, n=N_CAL,
                                       seed=SEED_CAL, seconds=time.time() - t0))
    print('calibrated', th0, P, '%.0fs' % (time.time() - t0))


def estimators(b, th, rng):
    a, dadx = C.POLICY.exposure(th, b.q)
    out = {}
    for kind in ('star', 'e0'):
        cs = R.cs_mandate(R.decompose(b, th, R.direction(b, kind, a_ref=a)), MANDATE, IDX)
        out['CS_' + kind] = cs['CS']
        out['MW_' + kind] = cs['MW']
        if kind == 'star':
            out['_P'] = cs['P']
            out['_ind'] = cs['breach'].astype(float)
            out['_iters'] = cs['iters'].astype(float)
            out['_fam1'] = (cs['breach'] & (cs['family'] == 1)).astype(float)
    Y = R.cumsum0(R.increments(b, a))
    ind = R.mandate_breach(Y, MANDATE)
    out['LR'] = ind[:, None] * R.lr_score(b, th, a, dadx)
    marg, gm, _ = R.pathwise_mandate(b, th, IDX, MANDATE)
    for w in (0.01, 0.03):
        F = 1.0 / (1.0 + np.exp(-marg / w))
        out['SM_%g' % w] = (F * (1 - F) / w)[:, None] * gm
    for h in (0.1, 0.3):
        G = np.empty((b.n, 4))
        for k in range(4):
            e = np.zeros(4)
            e[k] = h
            G[:, k] = (R.mandate_breach(R.log_wealth(b, th + e), MANDATE).astype(float)
                       - R.mandate_breach(R.log_wealth(b, th - e), MANDATE)) / (2 * h)
        out['FD_%g' % h] = G
    delta = rng.choice([-1.0, 1.0], size=4)
    hs = 0.3
    out['SPSA_0.3'] = ((R.mandate_breach(R.log_wealth(b, th + hs * delta), MANDATE).astype(float)
                        - R.mandate_breach(R.log_wealth(b, th - hs * delta), MANDATE)) / (2 * hs))[:, None] * delta[None, :]
    return out


def costs(th):
    rng = np.random.default_rng(1)
    srng = np.random.default_rng(2)
    T = {}
    for rep in range(10):
        t = time.perf_counter()
        b = R.Batch.simulate(rng, 1000, C.K, C.MARKET, C.POLICY)
        T.setdefault('sim', []).append(time.perf_counter() - t)
        a, dadx = C.POLICY.exposure(th, b.q)
        steps = {
            'cs_star': lambda: R.cs_mandate(R.decompose(b, th, R.direction(b, 'star', a_ref=a)), MANDATE, IDX),
            'cs_e0': lambda: R.cs_mandate(R.decompose(b, th, R.direction(b, 'e0')), MANDATE, IDX),
            'lr': lambda: R.mandate_breach(R.log_wealth(b, th), MANDATE)[:, None] * R.lr_score(b, th),
            'sm': lambda: R.pathwise_mandate(b, th, IDX, MANDATE),
            'fd': lambda: [R.mandate_breach(R.log_wealth(b, th + s * e), MANDATE) for e in np.eye(4) for s in (-1, 1)],
            'spsa': lambda: [R.mandate_breach(R.log_wealth(b, th + s * 0.3 * srng.choice([-1., 1.], 4)), MANDATE)
                             for s in (-1, 1)]}
        for k, f in steps.items():
            t = time.perf_counter()
            f()
            T.setdefault(k, []).append(time.perf_counter() - t)
    return {k: 1e6 * float(np.min(v[1:])) / 1000 for k, v in T.items()}


def stage_cmp():
    t0 = time.time()
    th = np.array(C.load('e6_calibration.json')['theta'])
    cost = costs(th)
    print('costs', cost, flush=True)
    rng = np.random.default_rng(SEED_CMP + 9)
    acc = {}
    for b in batches(SEED_CMP, N_CMP):
        for k, G in estimators(b, th, rng).items():
            acc.setdefault(k, Acc()).add(G)
    print('comparison %.0fs' % (time.time() - t0), flush=True)
    ref = Acc()
    refP = Acc()
    for b in batches(SEED_REF, N_REF):
        a, _ = C.POLICY.exposure(th, b.q)
        cs = R.cs_mandate(R.decompose(b, th, R.direction(b, 'star', a_ref=a)), MANDATE, IDX)
        ref.add(cs['CS'])
        refP.add(cs['P'])
    print('reference %.0fs' % (time.time() - t0), flush=True)
    single = {}
    ref_th = np.array(C.load('calibration.json')['theta'])
    for name, mand in SINGLES.items():
        accs = {}
        for b in batches(SEED_CMP + 100, 50_000):
            a, dadx = C.POLICY.exposure(ref_th, b.q)
            cs = R.cs_mandate(R.decompose(b, ref_th, R.direction(b, 'star', a_ref=a)), mand, IDX)
            ind = R.mandate_breach(R.cumsum0(R.increments(b, a)), mand)
            accs.setdefault('CS', Acc()).add(cs['CS'])
            accs.setdefault('LR', Acc()).add(ind[:, None] * R.lr_score(b, ref_th, a, dadx))
            accs.setdefault('P', Acc()).add(cs['P'])
            accs.setdefault('ident', Acc()).add((cs['breach'] == ind).astype(float))
        single[name] = {k: v.result() for k, v in accs.items()}
    print('singles %.0fs' % (time.time() - t0), flush=True)
    C.save('e6_estimators.json', dict(theta=th.tolist(), mandate=MANDATE, costs=cost, n_cmp=N_CMP, n_ref=N_REF,
                                      est={k: v.result() for k, v in acc.items()}, ref=ref.result(), refP=refP.result(),
                                      single=single, single_theta=ref_th.tolist(), seeds=[SEED_CMP, SEED_REF],
                                      seconds=time.time() - t0))


COLS = ['P', 'CS_th', 'CS_d', 'CS_x', 'L_th']


def stage_greeks():
    t0 = time.time()
    th = np.array(C.load('e6_calibration.json')['theta'])
    S = np.zeros(len(COLS))
    SS = np.zeros((len(COLS), len(COLS)))
    n = 0
    for b in batches(SEED_GRK, N_GRK):
        a, dadx = C.POLICY.exposure(th, b.q)
        cs = R.cs_mandate(R.decompose(b, th, R.direction(b, 'star', a_ref=a)), MANDATE, IDX)
        X = np.column_stack([cs['P'], cs['CS'][:, 0], cs['CS_c0'], cs['CS_c1'], R.growth_grad(b, th, a, dadx)[:, 0]])
        S += X.sum(0)
        SS += X.T @ X
        n += X.shape[0]
    mean = S / n
    cov = (SS / n - np.outer(mean, mean)) * n / (n - 1)
    print('greek samples %.0fs' % (time.time() - t0), flush=True)
    ref = {}
    h = 0.005
    for name, (al, dd, xx) in dict(a_plus=(C.ALPHA + h, D_DD, X_ROLL), a_minus=(C.ALPHA - h, D_DD, X_ROLL),
                                   d_plus=(C.ALPHA, D_DD + h, X_ROLL), d_minus=(C.ALPHA, D_DD - h, X_ROLL),
                                   x_plus=(C.ALPHA, D_DD, X_ROLL + h), x_minus=(C.ALPHA, D_DD, X_ROLL - h)).items():
        mand = [('dd', dd), ('roll', xx, W_ROLL)]
        th0, P, L = calibrate(mand, al, th[0], seed=SEED_GRK + 1, n=N_GRK)
        ref[name] = dict(theta0=th0, growth=L, risk=P)
        print(name, ref[name], '%.0fs' % (time.time() - t0), flush=True)
    C.save('e6_greeks.json', dict(theta=th.tolist(), cols=COLS, mean=mean.tolist(), cov=cov.tolist(), n=n, ref=ref,
                                  step=h, n_ref=N_GRK, seeds=[SEED_GRK, SEED_GRK + 1], seconds=time.time() - t0))


if __name__ == '__main__':
    dict(calib=stage_calib, cmp=stage_cmp, greeks=stage_greeks)[sys.argv[1]]()
