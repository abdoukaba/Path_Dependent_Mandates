"""Robustness checks and the certification pipeline.  None of these stages changes the result files of
the main experiments.

  e0greeks  sensitivities of Section 6.6 along the endpoint direction e0 (covered for every nu > 1) on
            the same 400,000 paths as Table 9, with the correlations used by the delta method.
  nu        second market with nu > 2 (omega = 0.25, nu = 3.84): calibration, estimator comparison and
            an endpoint-direction reference.
  sweep     sensitivity of the estimator comparison to the lower exposure bound a_- and to rho.
  budget    risk budgets alpha = 1% and 5%: estimator comparison with out-of-sample tuning of the
            smoothed indicator and finite differences, against an endpoint-direction reference.
  root      cost of computing M_pi by Dinkelbach's iteration versus generic bisection on F(z).
  cert      calibration with a margin and certification by Proposition 5.7 (node and tube statistic).

usage: python -I run_rev2.py e0greeks|nu|sweep|budget|root|cert [scale]
'scale' (default 1) divides every sample size, for smoke tests.
Writes results/rev2_<stage>.json."""
import math
import os
import sys
import time
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402
from run_e1 import Acc  # noqa: E402

CHUNK = 2000
SCALE = 1
COST = C.load('costs.json')


def N(n):
    return max(CHUNK, (n // SCALE) // CHUNK * CHUNK)


def batches(seed, n, mkt=C.MARKET, pol=C.POLICY, K=C.K, chunk=CHUNK):
    for child in np.random.SeedSequence(seed).spawn(n // chunk):
        yield R.Batch.simulate(np.random.default_rng(child), chunk, K, mkt, pol)


def calibrate(seed, n, target, d, mkt=C.MARKET, pol=C.POLICY, th0=C.THETA0_GUESS, K=C.K, tol=2e-7):
    """Intercept of the reference shape with mean Phi(M) = target along e0 (common random numbers)."""
    idx = np.arange(K + 1)
    chunk = CHUNK if K <= 256 else 500
    for _ in range(25):
        th = np.concatenate([[th0], C.SHAPE])
        s = np.zeros(3)
        for b in batches(seed, n, mkt, pol, K, chunk):
            cs = R.cs_samples(R.decompose(b, th, R.direction(b, 'e0')), d, idx)
            s += [cs['P'].sum(), cs['CS'][:, 0].sum(), R.growth_cond(b, th).sum()]
        P, g, L = s / n
        step = (P - target) / g
        th0 -= float(np.clip(step, -1.0, 1.0))
        if abs(step) < tol:
            break
    return th0, P, L


def cost(name):
    return COST['sim'] + COST[name]


def comparison(b, th, d, idx, widths, steps):
    a, dadx = b.pol.exposure(th, b.q)
    out = {}
    for kind in ('e0', 'eps', 'star'):
        cs = R.cs_samples(R.decompose(b, th, R.direction(b, kind, C.EPS, a)), d, idx)
        out['CS_' + kind] = cs['CS']
        if kind != 'eps':
            out['MW_' + kind] = cs['MW']
        if kind == 'e0':
            out['_P'] = cs['P']
            out['_absM'] = np.abs(cs['M'])
            out['_iters'] = cs['iters'].astype(float)
    Y = R.cumsum0(R.increments(b, a))
    ind = (np.maximum.accumulate(Y, 1) - Y).max(1) > d
    out['_ind'] = ind.astype(float)
    out['LR'] = ind[:, None] * R.lr_score(b, th, a, dadx)
    D, gD, _ = R.pathwise_dd(b, th, idx)
    for w in widths:
        out['SM_%g' % w] = R.smoothed_indicator(D, gD, d, w)[1]
    for h in steps:
        out['FD_%g' % h] = R.fd_central(b, th, idx, d, h)
    return out


def summarize(acc, ref):
    """trVar, bias (noise-corrected), max |z| and the cost-weighted quantities of Table 3."""
    rm, rse = np.array(ref['mean']), np.array(ref['se'])
    res = {}
    for k, a in acc.items():
        r = a.result()
        if k.startswith('_'):
            res[k] = r
            continue
        m, se = np.array(r['mean']), np.array(r['se'])
        diff = m - rm
        z = diff / np.sqrt(se ** 2 + rse ** 2)
        b2 = max(0.0, float((diff ** 2 - se ** 2 - rse ** 2).sum()))
        r.update(bias=math.sqrt(b2), maxz=float(np.abs(z).max()))
        res[k] = r
    return res


def cost_of(k):
    base = k.split('_')[0]
    if base == 'CS' or base == 'MW':
        return cost('cs_' + k.split('_')[1])
    return cost(dict(LR='lr', SM='sm', FD='fd')[base])


def rmse_1s(r, c):
    n1 = 1e6 / c
    return math.sqrt(r.get('bias', 0.0) ** 2 + r['trvar'] / n1)


# ----------------------------------------------------------------------------------------- stages
def stage_e0greeks():
    import run_e3 as E3
    t0 = time.time()
    th = np.array(C.load('calibration.json')['theta'])
    idx = np.arange(C.K + 1)
    S = np.zeros(6)
    SS = np.zeros((6, 6))
    n = 0
    for b in E3.batches(E3.SEED, N(E3.N)):
        a, dadx = C.POLICY.exposure(th, b.q)
        cs = R.cs_samples(R.decompose(b, th, R.direction(b, 'e0'), drho=True), C.D_LIMIT, idx)
        X = np.column_stack([cs['P'], cs['CS'][:, 0], cs['CS_d'], cs['CS_rho'],
                             R.growth_grad(b, th, a, dadx)[:, 0], (a * b.J).sum(1)])
        S += X.sum(0)
        SS += X.T @ X
        n += b.n
    mean = S / n
    cov = (SS / n - np.outer(mean, mean)) * n / (n - 1)
    old = C.load('e3_greeks.json')
    oc = old['cols']
    om, ocov = np.array(old['mean']), np.array(old['cov'])
    i, j = oc.index('CS_th'), oc.index('CS_d')
    C.save('rev2_e0greeks.json', dict(cols=['P', 'CS_th', 'CS_d', 'CS_rho', 'L_th', 'L_rho'], mean=mean.tolist(),
                                       cov=cov.tolist(), n=n, theta=th.tolist(), seed=E3.SEED,
                                       corr_star_th_d=float(ocov[i, j] / math.sqrt(ocov[i, i] * ocov[j, j])),
                                       seconds=time.time() - t0))
    print('e0greeks', mean, '%.0fs' % (time.time() - t0))


def stage_nu():
    t0 = time.time()
    mkt = C.MARKET.copy(omega=0.25)
    d, idx = C.D_LIMIT, np.arange(C.K + 1)
    th0, P, L = calibrate(20261901, N(200_000), C.ALPHA, d, mkt)
    th = np.concatenate([[th0], C.SHAPE])
    print('nu=%.2f calibrated %.4f risk %.4f %.0fs' % (mkt.nu, th0, P, time.time() - t0), flush=True)
    acc = {}
    for b in batches(20261902, N(200_000), mkt):
        for k, G in comparison(b, th, d, idx, (0.002, 0.01, 0.03), (0.1, 0.3)).items():
            acc.setdefault(k, Acc()).add(G)
    print('comparison %.0fs' % (time.time() - t0), flush=True)
    ref = Acc()
    for b in batches(20261903, N(1_000_000), mkt):
        ref.add(R.cs_samples(R.decompose(b, th, R.direction(b, 'e0')), d, idx)['CS'])
    rr = ref.result()
    res = summarize(acc, rr)
    C.save('rev2_nu.json', dict(market=mkt.as_dict(), theta=th.tolist(), cal_risk=P, cal_growth=L, ref=rr,
                                est=res, costs={k: cost_of(k) for k in res if not k.startswith('_')},
                                rmse1s={k: rmse_1s(res[k], cost_of(k)) for k in res if not k.startswith('_')},
                                seeds=[20261901, 20261902, 20261903], seconds=time.time() - t0))
    print('nu done %.0fs' % (time.time() - t0))


def stage_sweep():
    t0 = time.time()
    d, idx = C.D_LIMIT, np.arange(C.K + 1)
    configs = [('base', 0.1, -0.7), ('amin_0.02', 0.02, -0.7), ('amin_0.005', 0.005, -0.7),
               ('rho_-0.5', 0.1, -0.5), ('rho_-0.9', 0.1, -0.9), ('rho_-0.97', 0.1, -0.97)]
    out = {}
    for ic, (name, amin, rho) in enumerate(configs):
        pol = R.Policy(amin=amin, amax=C.POLICY.amax, lam_f=C.POLICY.lam_f, lam_s=C.POLICY.lam_s,
                       vref=C.POLICY.vref, scale=C.POLICY.scale)
        mkt = C.MARKET.copy(rho=rho)
        th0, P, L = calibrate(20262001 + 10 * ic, N(100_000), C.ALPHA, d, mkt, pol)
        th = np.concatenate([[th0], C.SHAPE])
        acc = {}
        for b in batches(20262002 + 10 * ic, N(100_000), mkt, pol):
            a, dadx = pol.exposure(th, b.q)
            for kind in ('e0', 'eps', 'star'):
                cs = R.cs_samples(R.decompose(b, th, R.direction(b, kind, C.EPS, a)), d, idx)
                acc.setdefault('CS_' + kind, Acc()).add(cs['CS'])
                acc.setdefault('MW_' + kind, Acc()).add(cs['MW'])
                if kind == 'e0':
                    acc.setdefault('_P', Acc()).add(cs['P'])
                    acc.setdefault('_absM', Acc()).add(np.abs(cs['M']))
                    acc.setdefault('_iters', Acc()).add(cs['iters'].astype(float))
                    acc.setdefault('_mina', Acc()).add(a.min(1))
            Y = R.cumsum0(R.increments(b, a))
            ind = (np.maximum.accumulate(Y, 1) - Y).max(1) > d
            acc.setdefault('LR', Acc()).add(ind[:, None] * R.lr_score(b, th, a, dadx))
        out[name] = dict(amin=amin, rho=rho, theta=th.tolist(), cal_risk=P, cal_growth=L,
                         est={k: v.result() for k, v in acc.items()})
        print(name, th0, '%.0fs' % (time.time() - t0), flush=True)
    C.save('rev2_sweep.json', dict(configs=out, seconds=time.time() - t0))


def stage_budget():
    t0 = time.time()
    d, idx = C.D_LIMIT, np.arange(C.K + 1)
    widths, steps = (0.002, 0.005, 0.01, 0.03), (0.1, 0.3)
    out = {}
    for ia, alpha in enumerate((0.01, 0.05)):
        s0 = 20262101 + 10 * ia
        th0, P, L = calibrate(s0, N(200_000), alpha, d)
        th = np.concatenate([[th0], C.SHAPE])
        # tuning sample: biases of the biased estimators against CS on the same paths
        tune = {}
        for b in batches(s0 + 1, N(100_000)):
            for k, G in comparison(b, th, d, idx, widths, steps).items():
                tune.setdefault(k, Acc()).add(G)
        tr = summarize(tune, tune['CS_e0'].result())
        pick = {}
        for fam in ('SM', 'FD'):
            cands = [k for k in tr if k.startswith(fam + '_')]
            pick[fam] = min(cands, key=lambda k: rmse_1s(tr[k], cost_of(k)))
        acc = {}
        for b in batches(s0 + 2, N(200_000)):
            for k, G in comparison(b, th, d, idx, widths, steps).items():
                acc.setdefault(k, Acc()).add(G)
        ref = Acc()
        for b in batches(s0 + 3, N(1_000_000)):
            ref.add(R.cs_samples(R.decompose(b, th, R.direction(b, 'e0')), d, idx)['CS'])
        rr = ref.result()
        res = summarize(acc, rr)
        out[str(alpha)] = dict(theta=th.tolist(), cal_risk=P, cal_growth=L, ref=rr, est=res, picked=pick,
                               tune={k: dict(bias=tr[k].get('bias'), trvar=tr[k]['trvar']) for k in tr
                                     if not k.startswith('_')},
                               rmse1s={k: rmse_1s(res[k], cost_of(k)) for k in res if not k.startswith('_')},
                               costs={k: cost_of(k) for k in res if not k.startswith('_')})
        print('alpha', alpha, th0, P, pick, '%.0fs' % (time.time() - t0), flush=True)
    C.save('rev2_budget.json', dict(budgets=out, seeds=[20262101, 20262111], seconds=time.time() - t0))


def bisect_root(U, A, d, tol=1e-10):
    """Generic root finding of F(z) = max_{i<=j}(U_i - U_j - d - z (A_j - A_i)) by bisection (one
    running-maximum pass per evaluation), as in numerical smoothing without the fractional structure."""
    def F(z):
        S = U + z[:, None] * A
        return (np.maximum.accumulate(S, axis=1) - S).max(axis=1) - d
    lo = np.full(U.shape[0], -50.0)
    hi = np.full(U.shape[0], 50.0)
    evals = 0
    while np.max(hi - lo) > tol:
        mid = 0.5 * (lo + hi)
        f = F(mid)
        evals += 1
        pos = f > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return 0.5 * (lo + hi), evals


def stage_root():
    th = np.array(C.load('calibration.json')['theta'])
    rng = np.random.default_rng(20262201)
    T = {'dinkelbach': [], 'bisection': []}
    err = []
    iters = []
    for rep in range(6):
        b = R.Batch.simulate(rng, 1000, C.K, C.MARKET, C.POLICY)
        dec = R.decompose(b, th, R.direction(b, 'e0'))
        U, A = dec['U'], dec['A']
        t = time.perf_counter()
        M, _, _, it = R.frac_max(U, A, C.D_LIMIT)
        T['dinkelbach'].append(time.perf_counter() - t)
        t = time.perf_counter()
        Mb, ev = bisect_root(U, A, C.D_LIMIT)
        T['bisection'].append(time.perf_counter() - t)
        err.append(float(np.abs(M - Mb).max()))
        iters.append(float(it.mean()))
    us = {k: 1e6 * float(np.min(v[1:])) / 1000 for k, v in T.items()}
    C.save('rev2_root.json', dict(us_per_path=us, ratio=us['bisection'] / us['dinkelbach'], max_abs_diff=max(err),
                                  dinkelbach_mean_iters=float(np.mean(iters)), bisection_evals=ev,
                                  seed=20262201))
    print(us, us['bisection'] / us['dinkelbach'], max(err))


def cp_upper(k, n, q):
    return 1.0 if k >= n else float(beta_dist.ppf(q, k + 1, n - k))


def stage_cert(allow=0.0, test_seed=20262401, fname='rev2_cert.json'):
    """Calibrate the reference shape to node-risk targets (Newton with the CS derivative) and to a tube-
    statistic target (secant method), with margins chosen so that the bounds of Proposition 5.7 on the
    test sample can be at most alpha; then evaluate the bounds on independent test paths.  Three candidate
    policies per K, simultaneous over all six statements (delta = 0.05)."""
    t0 = time.time()
    d, alpha, delta = C.D_LIMIT, C.ALPHA, 0.05
    n_cal, n_test = N(100_000), N(60_000)
    Jc = 3
    q = 1.0 - delta / (2 * Jc)
    lg = math.log(4 * Jc / delta)
    out = {}
    for K in (256, 1024):
        idx = np.arange(K + 1)
        chunk = 2000 if K == 256 else 500
        seed_cal = 20262301 + K

        def stats(th0, seed, n):
            th = np.concatenate([[th0], C.SHAPE])
            acc = {k: [] for k in ('P', 'ind', 'tube', 'low', 'L')}
            for b in batches(seed, n, K=K, chunk=chunk):
                a, _ = C.POLICY.exposure(th, b.q)
                cs = R.cs_samples(R.decompose(b, th, R.direction(b, 'e0')), d, idx)
                Y = R.cumsum0(R.increments(b, a))
                v = R.cell_variance(b, th)
                acc['P'].append(cs['P'])
                acc['ind'].append(cs['breach'])
                acc['tube'].append(R.tube_upper(Y, v, d))
                acc['low'].append(R.bridge_lower(Y, v, d))
                acc['L'].append(R.growth_cond(b, th, a))
            return {k: np.concatenate(v) for k, v in acc.items()}

        def bern(s):
            m, v = s['tube'].mean(), s['tube'].var(ddof=1)
            return m + math.sqrt(2 * v * lg / n_test) + 7 * lg / (3 * (n_test - 1))

        lo, hi = 0.0, alpha
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if cp_upper(int(round(mid * n_test)), n_test, q) > alpha:
                hi = mid
            else:
                lo = mid
        node_target = lo
        th10, _, _ = calibrate(seed_cal, n_cal, alpha, d, K=K)
        if allow > 0:
            # allowance for the Monte Carlo error of the calibration sample itself
            s10 = stats(th10, seed_cal, n_cal)
            node_target -= allow * float(s10['P'].std(ddof=1)) / math.sqrt(n_cal)
            tube_target = alpha - allow * float(s10['tube'].std(ddof=1)) / math.sqrt(n_cal)
        else:
            tube_target = alpha
        thm, _, _ = calibrate(seed_cal, n_cal, node_target, d, th0=th10, K=K)
        # secant on the tube bound (the bound uses the calibration mean and variance with test size n_test)
        x0, x1 = thm, thm - 0.5
        f0 = bern(stats(x0, seed_cal, n_cal)) - tube_target
        f1 = bern(stats(x1, seed_cal, n_cal)) - tube_target
        for _ in range(8):
            x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
            x0, f0 = x1, f1
            x1 = x2
            f1 = bern(stats(x1, seed_cal, n_cal)) - tube_target
            if abs(f1) < 2e-4:
                break
        tht = x1
        print(K, 'thetas', th10, thm, tht, '%.0fs' % (time.time() - t0), flush=True)
        res = {}
        for name, th0 in dict(node10=th10, node_margin=thm, tube_margin=tht).items():
            s = stats(th0, test_seed + K, n_test)
            k = int(s['ind'].sum())
            res[name] = dict(theta0=float(th0), node_P=float(s['P'].mean()), node_ind=k / n_test,
                             node_ub=cp_upper(k, n_test, q), bridge=float(s['low'].mean()),
                             tube=float(s['tube'].mean()), tube_ub=bern(s), growth=float(s['L'].mean()),
                             growth_se=float(s['L'].std(ddof=1) / math.sqrt(n_test)))
            print(K, name, res[name], '%.0fs' % (time.time() - t0), flush=True)
        out[str(K)] = dict(node_target=node_target, tube_target=tube_target, allow=allow, results=res, n_cal=n_cal, n_test=n_test, Jc=Jc, delta=delta)
    C.save(fname, dict(cert=out, seeds=[20262301, test_seed], seconds=time.time() - t0))


if __name__ == '__main__':
    if len(sys.argv) > 2:
        SCALE = int(sys.argv[2])
    dict(e0greeks=stage_e0greeks, nu=stage_nu, sweep=stage_sweep, budget=stage_budget, root=stage_root,
         cert=stage_cert,
         cert2=lambda: stage_cert(allow=2.0, test_seed=20262501, fname='rev2_cert2.json'))[sys.argv[1]]()
