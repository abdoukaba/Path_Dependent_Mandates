"""Reference, re-evaluation and timing checks.  None of these stages changes the result files of the main
experiments.

  ref     E1 reference recomputed along the endpoint direction e0 (whose second moment is covered by
          Corollary 4.6 for every nu > 1) on the same 2,000,000 reference paths as the loading-adapted
          reference, with the paired difference e* - e0 and tail diagnostics (Hill index of the largest
          absolute samples, largest share of the sum of squares, split-half variance stability).
  eval2   E2 final policies (2,400 iterations, all methods and seeds, calibrated intercepts) re-evaluated on
          an independent test set of 60,000 paths with per-path pairing: method-mean growth differences
          from CS with evaluation, training-seed and combined standard errors.
  timing  five independent repetitions of the cost protocol of costs.py for the E1 pipelines (does not
          overwrite costs.json).

usage: python -I run_rev.py ref|eval2|timing|boot|matrix
Writes results/rev_ref.json, results/rev_eval2.json, results/rev_timing.json."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402
import run_e1 as E1  # noqa: E402

TOP = 4000


def hill(x, k):
    """Hill estimator of the tail index from the k largest of the positive sample x."""
    s = np.sort(x)[::-1][:k + 1]
    return float(1.0 / np.mean(np.log(s[:k] / s[k])))


def stage_ref():
    t0 = time.time()
    th = np.array(C.load('calibration.json')['theta'])
    K, d, mkt = C.K, C.D_LIMIT, C.MARKET
    idx = np.arange(K + 1)
    kinds = ('star', 'e0')
    S = {k: np.zeros(4) for k in kinds + ('diff',)}
    SS = {k: np.zeros(4) for k in kinds + ('diff',)}
    half = {k: [np.zeros(4), np.zeros(4), 0] for k in kinds}
    top = {k: np.zeros(0) for k in kinds}
    n = 0
    for ib, b in enumerate(E1.batches(E1.SEED_REF, E1.N_REF, K, mkt)):
        a, _ = C.POLICY.exposure(th, b.q)
        G = {}
        for k in kinds:
            G[k] = R.cs_samples(R.decompose(b, th, R.direction(b, k, C.EPS, a if k == 'star' else None)),
                                d, idx)['CS']
            S[k] += G[k].sum(0); SS[k] += (G[k] ** 2).sum(0)
            if ib % 2 == 0:
                half[k][0] += G[k].sum(0); half[k][1] += (G[k] ** 2).sum(0); half[k][2] += b.n
            x = np.abs(G[k][:, 0])
            top[k] = np.sort(np.concatenate([top[k], x]))[-TOP:]
        Dd = G['star'] - G['e0']
        S['diff'] += Dd.sum(0); SS['diff'] += (Dd ** 2).sum(0)
        n += b.n
        if ib % 100 == 99:
            print('  %d paths %.0fs' % (n, time.time() - t0), flush=True)
    out = dict(n=n, theta=th.tolist(), seconds=time.time() - t0)
    for k in S:
        m = S[k] / n; v = SS[k] / n - m * m
        out[k] = dict(mean=m.tolist(), se=np.sqrt(v / n).tolist(), var=v.tolist())
    for k in kinds:
        h0, h1, nh = half[k]
        v_even = h1 / nh - (h0 / nh) ** 2
        v_odd = (SS[k] - h1) / (n - nh) - ((S[k] - h0) / (n - nh)) ** 2
        out[k]['var_split'] = [v_even.tolist(), v_odd.tolist()]
        out[k]['hill'] = {str(kk): hill(top[k], kk) for kk in (500, 1000, 2000)}
        out[k]['max_share'] = float(top[k][-1] ** 2 / SS[k][0])
        out[k]['top100_share'] = float((top[k][-100:] ** 2).sum() / SS[k][0])
    C.save('rev_ref.json', out)
    print(out)


def stage_eval2(seed=9301, n=60_000, chunk=2000):
    t0 = time.time()
    rows = C.load('e2_eval.json')['rows']
    methods = ('CS', 'CSind', 'LR', 'SM', 'FD', 'SPSA')
    pol = {m: [np.array(r['cal']) for r in rows if r['method'] == m and r['iters'] == 2400] for m in methods}
    pol['oracle'] = [np.array(r['cal']) for r in rows if r['method'] == 'oracle']
    names = list(pol)
    Gsum = {m: np.zeros(len(pol[m])) for m in names}                    # per-policy growth sums
    D = {m: [0.0, 0.0] for m in names}                                  # per-path (method mean - CS mean)
    SG2 = {m: 0.0 for m in names}                                       # sum of squared growth samples
    MP = {m: [0.0, 0.0] for m in names}                                 # sums of path means and their squares
    for child in np.random.SeedSequence(seed).spawn(n // chunk):
        b = R.Batch.simulate(np.random.default_rng(child), chunk, C.K, C.MARKET, C.POLICY)
        mean_path = {}
        for m in names:
            g = np.column_stack([R.growth_cond(b, th) for th in pol[m]])  # (paths, policies)
            Gsum[m] += g.sum(0)
            mean_path[m] = g.mean(1)
            SG2[m] += float((g * g).sum())
            MP[m][0] += mean_path[m].sum(); MP[m][1] += float((mean_path[m] ** 2).sum())
        for m in names:
            dd = mean_path[m] - mean_path['CS']
            D[m][0] += dd.sum(); D[m][1] += (dd * dd).sum()
    out = dict(seed=seed, n=n, methods={}, seconds=None, growth='factor-conditional E[Y_T | variance path]')
    gCS = Gsum['CS'] / n

    def interaction(m):
        # crossed design g_ip = mu + a_i + b_p + (ab)_ip: residual mean square of the two-way layout
        npol = len(pol[m])
        if npol < 2:
            return 0.0
        gi = Gsum[m] / n
        gbar = gi.mean()
        ss = SG2[m] - n * float((gi ** 2).sum()) - npol * MP[m][1] + npol * n * gbar ** 2
        return max(ss, 0.0) / ((n - 1) * (npol - 1))

    sab = {m: interaction(m) for m in names}
    for m in names:
        g = Gsum[m] / n
        md = D[m][0] / n
        se_eval = float(np.sqrt((D[m][1] / n - md * md) / n))
        if m == 'oracle':
            se_train = float(np.sqrt(gCS.var(ddof=1) / len(gCS)))
        elif m == 'CS':
            se_train = 0.0
        else:
            se_train = float(np.sqrt(g.var(ddof=1) / len(g) + gCS.var(ddof=1) / len(gCS)))
        npol = len(g)
        vp = MP[m][1] / n - (MP[m][0] / n) ** 2                             # variance of path means
        va = g.var(ddof=1) / npol if npol > 1 else 0.0
        se_abs = float(np.sqrt(max(va + vp / n - sab[m] / (npol * n), 0.0)))
        corr = 0.0 if m == 'CS' else sab['CS'] / (len(gCS) * n) + (sab[m] / (npol * n) if m != 'oracle' else 0.0)
        se_crossed = float(np.sqrt(max(se_eval ** 2 + se_train ** 2 - corr, 0.0)))
        out['methods'][m] = dict(mean_growth=float(g.mean()), n_policies=npol, diff_from_CS=float(md),
                                 se_eval=se_eval, se_train=se_train,
                                 se_combined=float(np.sqrt(se_eval ** 2 + se_train ** 2)),
                                 se_crossed=se_crossed, se_abs=se_abs, sigma_ab2=sab[m])
    from scipy.stats import norm
    comp = ['CSind', 'LR', 'SM', 'FD', 'SPSA']
    p = np.array([2 * norm.sf(abs(out['methods'][m]['diff_from_CS']) / out['methods'][m]['se_crossed']) for m in comp])
    order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[k])); adj[k] = run
    for m, pv, pa in zip(comp, p, adj):
        out['methods'][m]['p'] = float(pv); out['methods'][m]['p_holm'] = float(pa)
    out['seconds'] = time.time() - t0
    C.save('rev_eval2.json', out)
    for m, v in out['methods'].items():
        print('%-7s growth %.2f (%.2f) bp  diff %+.3f  se eval %.3f train %.3f sum %.3f crossed %.4f  p_holm %s' % (
            m, 1e4 * v['mean_growth'], 1e4 * v['se_abs'], 1e4 * v['diff_from_CS'], 1e4 * v['se_eval'], 1e4 * v['se_train'],
            1e4 * v['se_combined'], 1e4 * v['se_crossed'], v.get('p_holm')))


def stage_timing(repeats=5):
    import costs  # noqa: F401  (reuses its pipeline definitions through a patched save)
    saved = []
    orig = C.save
    C.save = lambda name, obj: saved.append(obj)
    try:
        for _ in range(repeats):
            costs.main()
    finally:
        C.save = orig
    keys = [k for k in saved[0] if not k.startswith('_')]
    out = dict(repeats=repeats, costs={k: [s[k] for s in saved] for k in keys})
    out['spread'] = {k: float(max(v) / min(v)) for k, v in out['costs'].items()}
    C.save('rev_timing.json', out)
    for k in keys:
        print('%-14s %s  max/min %.2f' % (k, ['%.0f' % x for x in out['costs'][k]], out['spread'][k]))




def stage_boot(seed=9301, n=60_000, chunk=2000, B=2000, boot_seed=20261026):
    """Two-way (pigeonhole) bootstrap of the Table 11 differences: paths are resampled by independent Poisson(1)
    weights, common to all policies, and policies are resampled with replacement within each method.  Uses the same
    test paths as stage_eval2.  Conditional on the tuned hyperparameters and on the shared calibration sample."""
    t0 = time.time()
    rows = C.load('e2_eval.json')['rows']
    methods = ('CS', 'CSind', 'LR', 'SM', 'FD', 'SPSA')
    pol = {m: [np.array(r['cal']) for r in rows if r['method'] == m and r['iters'] == 2400] for m in methods}
    cols = [(m, k) for m in methods for k in range(len(pol[m]))]
    rw = np.random.default_rng(boot_seed)
    S = np.zeros((B, len(cols)))
    Wtot = np.zeros(B)
    S0 = np.zeros(len(cols))
    for child in np.random.SeedSequence(seed).spawn(n // chunk):
        b = R.Batch.simulate(np.random.default_rng(child), chunk, C.K, C.MARKET, C.POLICY)
        g = np.column_stack([R.growth_cond(b, pol[m][k]) for m, k in cols])
        W = rw.poisson(1.0, size=(B, chunk)).astype(float)
        S += W @ g
        Wtot += W.sum(1)
        S0 += g.sum(0)
    Mb = S / Wtot[:, None]                                  # (B, policies): path-resampled policy means
    m0 = S0 / n
    idx = {m: np.array([i for i, c in enumerate(cols) if c[0] == m]) for m in methods}
    rp = np.random.default_rng(boot_seed + 1)
    Dstar = {m: np.empty(B) for m in methods if m != 'CS'}
    for bi in range(B):
        means = {m: Mb[bi, rp.choice(idx[m], len(idx[m]))].mean() for m in methods}
        for m in Dstar:
            Dstar[m][bi] = means[m] - means['CS']
    out = dict(B=B, seed=seed, boot_seed=boot_seed, n=n, conditional_on='tuned hyperparameters, shared calibration sample',
               methods={}, seconds=None)
    comp = ['CSind', 'LR', 'SM', 'FD', 'SPSA']
    praw = []
    for m in comp:
        d0 = m0[idx[m]].mean() - m0[idx['CS']].mean()
        ds = Dstar[m]
        p = min(1.0, 2 * min((ds >= 0).mean(), (ds <= 0).mean()))
        praw.append(p)
        out['methods'][m] = dict(diff=float(d0), boot_se=float(ds.std(ddof=1)), ci=[float(np.quantile(ds, 0.025)),
                                 float(np.quantile(ds, 0.975))], p=float(p))
    order = np.argsort(praw); run = 0.0
    adj = np.empty(len(praw))
    for r_, k in enumerate(order):
        run = max(run, min(1.0, (len(praw) - r_) * praw[k])); adj[k] = run
    for m, a in zip(comp, adj):
        out['methods'][m]['p_holm'] = float(a)
    out['seconds'] = time.time() - t0
    C.save('rev_boot.json', out)
    for m, v in out['methods'].items():
        print('%-6s diff %+.3f bp  boot se %.3f  CI [%.3f, %.3f]  p %.4f  holm %.4f' % (
            m, 1e4 * v['diff'], 1e4 * v['boot_se'], 1e4 * v['ci'][0], 1e4 * v['ci'][1], v['p'], v['p_holm']))


def stage_matrix(seed=9301, n=60_000, chunk=2000):
    """Policy-by-path factor-conditional growth of all final E2 policies on the Table 11 test paths, saved as
    results/rev_policy_path.npz (float32, compressed) for independent verification of the crossed-design analysis."""
    rows = C.load('e2_eval.json')['rows']
    methods = ('CS', 'CSind', 'LR', 'SM', 'FD', 'SPSA', 'oracle')
    cols = [(r['method'], r['seed']) for r in rows if (r['method'] != 'oracle' and r['iters'] == 2400) or r['method'] == 'oracle']
    cols = [c for c in cols if c[0] in methods]
    th = {(r['method'], r['seed']): np.array(r['cal']) for r in rows}
    G = np.empty((n, len(cols)), dtype=np.float32)
    k = 0
    for child in np.random.SeedSequence(seed).spawn(n // chunk):
        b = R.Batch.simulate(np.random.default_rng(child), chunk, C.K, C.MARKET, C.POLICY)
        G[k:k + chunk] = np.column_stack([R.growth_cond(b, th[c]) for c in cols]).astype(np.float32)
        k += chunk
    np.savez_compressed(C.path('rev_policy_path.npz'), growth=G, method=np.array([c[0] for c in cols]),
                        seed=np.array([c[1] for c in cols]), test_seed=seed)
    print('saved', G.shape)


if __name__ == '__main__':
    dict(ref=stage_ref, eval2=stage_eval2, timing=stage_timing, boot=stage_boot, matrix=stage_matrix)[sys.argv[1]]()
