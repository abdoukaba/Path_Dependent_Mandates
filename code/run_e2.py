"""Experiment E2: risk-constrained learning of a four-parameter volatility-timing policy at matched
virtual computational budgets, compared at equal validated risk.

Stages (each saves its own results file):
  tune  - every method, every hyperparameter on its grid, two tuning seeds, 600 iterations; selection by
          growth after recalibration to the budget on a tuning validation set;
  train - 30 seeds per method with the selected hyperparameters, 2,400 iterations, checkpoints 150/600/2400,
          plus one long large-batch CS run (reference optimum);
  eval  - every checkpoint policy: intercept recalibrated to R = alpha on a validation set (40,000 paths),
          then risk (conditional smoothing, indicator, continuous-monitoring brackets) and growth on an
          independent test set (60,000 paths); raw (unrecalibrated) policies are evaluated as well.
usage: python -I run_e2.py tune|train|eval [workers]"""
import os
import sys
import time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402
import learn as L  # noqa: E402

N_CS = 256
BETA = 0.1
TUNE_SEEDS = (901, 902)
TUNE_ITERS = 600
MAIN_SEEDS = tuple(range(1, 31))
ITERS = 2400
CHECKPOINTS = (150, 600, 2400)
ORACLE = dict(n_cs=2048, iters=4000, seed=999)
SEED_TUNE_VAL, SEED_VAL, SEED_TEST = 9001, 9101, 9201
N_TUNE_VAL, N_VAL, N_TEST = 20_000, 40_000, 60_000
CHUNK = 2000
ETAS = (30.0, 100.0, 300.0)
GRID = dict(CS=[dict(eta=e) for e in ETAS], CSind=[dict(eta=e) for e in ETAS], LR=[dict(eta=e) for e in ETAS],
            SM=[dict(eta=e, w=w) for e in ETAS for w in (0.003, 0.01, 0.03)],
            FD=[dict(eta=e, h=h) for e in ETAS for h in (0.03, 0.1, 0.3)],
            SPSA=[dict(eta=e, h=h) for e in ETAS for h in (0.03, 0.1, 0.3)])


def _train(args):
    method, seed, hp, iters, checkpoints, n_cs = args
    costs = C.load('costs.json')
    hp = dict(hp, beta=BETA)
    t = time.time()
    out = L.train(method, seed, hp, iters, set(checkpoints), costs, n_cs=n_cs)
    out['wall_seconds'] = time.time() - t
    return out


def eval_batches(seed, n):
    for child in np.random.SeedSequence(seed).spawn(n // CHUNK):
        yield R.Batch.simulate(np.random.default_rng(child), CHUNK, C.K, C.MARKET, C.POLICY)


def recalibrate(thetas, seed, n, maxit=8, tol=1e-6):
    """Newton recalibration of the intercepts of several policies on common validation paths."""
    idx = np.arange(C.K + 1)
    th = np.array(thetas, dtype=float).copy()
    done = np.zeros(len(th), dtype=bool)
    hist = []
    for it in range(maxit):
        S = np.zeros((len(th), 2))
        for b in eval_batches(seed, n):
            for k in np.where(~done)[0]:
                cs = R.cs_samples(R.decompose(b, th[k], R.direction(b, 'e0')), C.D_LIMIT, idx)
                S[k] += [cs['P'].sum(), cs['CS'][:, 0].sum()]
        S /= n
        step = np.where(done, 0.0, (S[:, 0] - C.ALPHA) / np.maximum(S[:, 1], 1e-3))
        step = np.clip(step, -1.0, 1.0)
        th[:, 0] = np.clip(th[:, 0] - step, L.LOWER[0] - 4, L.UPPER[0] + 4)
        done |= np.abs(step) < tol
        hist.append(float(np.abs(step).max()))
        if done.all():
            break
    return th, hist


def test_metrics(thetas, seed, n, full):
    """Risk and growth of several policies on common test paths."""
    idx = np.arange(C.K + 1)
    m = len(thetas)
    cols = ['P', 'ind', 'growth', 'bridge', 'tube']
    S = np.zeros((m, len(cols)))
    SS = np.zeros((m, len(cols)))
    for b in eval_batches(seed, n):
        for k, th in enumerate(thetas):
            a, _ = C.POLICY.exposure(th, b.q)
            cs = R.cs_samples(R.decompose(b, th, R.direction(b, 'e0')), C.D_LIMIT, idx)
            x = [cs['P'], cs['breach'].astype(float), R.growth_cond(b, th, a)]
            if full[k]:
                Y = R.cumsum0(R.increments(b, a))
                v = a * a * b.I
                x += [R.bridge_lower(Y, v, C.D_LIMIT), R.tube_upper(Y, v, C.D_LIMIT)]
            else:
                x += [np.zeros(b.n), np.zeros(b.n)]
            X = np.column_stack(x)
            S[k] += X.sum(0)
            SS[k] += (X * X).sum(0)
    mean = S / n
    se = np.sqrt((SS / n - mean ** 2) / n)
    return [dict(zip(cols, mean[k].tolist()), se=dict(zip(cols, se[k].tolist()))) for k in range(m)]


def _eval(args):
    thetas, full, seed_val, n_val, seed_test, n_test = args
    t = time.time()
    cal, hist = recalibrate(thetas, seed_val, n_val)
    raw = test_metrics([np.array(x) for x in thetas], seed_test, n_test, [False] * len(thetas))
    calm = test_metrics(list(cal), seed_test, n_test, full)
    return dict(cal=cal.tolist(), newton=hist, raw=raw, calibrated=calm, wall_seconds=time.time() - t)


def run_pool(fn, tasks, workers):
    with Pool(workers) as pool:
        out = []
        for i, r in enumerate(pool.imap(fn, tasks)):
            out.append(r)
            print('  task %d/%d done' % (i + 1, len(tasks)), flush=True)
    return out


def stage_tune(workers):
    tasks = [(m, s, hp, TUNE_ITERS, (TUNE_ITERS,), N_CS) for m in L.METHODS for hp in GRID[m] for s in TUNE_SEEDS]
    runs = run_pool(_train, tasks, workers)
    thetas = [r['checkpoints'][str(TUNE_ITERS)]['theta'] for r in runs]
    groups = [list(range(i, min(i + 12, len(thetas)))) for i in range(0, len(thetas), 12)]
    ev = run_pool(_eval, [([thetas[i] for i in g], [False] * len(g), SEED_TUNE_VAL, N_TUNE_VAL, SEED_TUNE_VAL,
                           N_TUNE_VAL) for g in groups], workers)
    flat = [(e['cal'][k], e['calibrated'][k]) for e in ev for k in range(len(e['cal']))]
    score = {}
    for r, (cal, met) in zip(runs, flat):
        key = (r['method'], tuple(sorted(r['hp'].items())))
        score.setdefault(key, []).append(met['growth'])
    best = {}
    for m in L.METHODS:
        cands = [(np.mean(v), k) for k, v in score.items() if k[0] == m]
        g, k = max(cands)
        best[m] = {kk: vv for kk, vv in k[1] if kk != 'beta'}
    C.save('e2_tune.json', dict(best=best, score=[[k[0], dict(k[1]), v] for k, v in score.items()],
                                runs=[dict(method=r['method'], seed=r['seed'], hp=r['hp'],
                                           theta=r['checkpoints'][str(TUNE_ITERS)]['theta']) for r in runs]))
    print('best', best)


def stage_train(workers):
    best = C.load('e2_tune.json')['best']
    tasks = [('CS', ORACLE['seed'], best['CS'], ORACLE['iters'], (ORACLE['iters'],), ORACLE['n_cs'])]
    tasks += [(m, s, best[m], ITERS, CHECKPOINTS, N_CS) for s in MAIN_SEEDS for m in L.METHODS]
    runs = run_pool(_train, tasks, workers)
    C.save('e2_train.json', dict(oracle=runs[0], runs=runs[1:], best=best, n_cs=N_CS, iters=ITERS,
                                 checkpoints=CHECKPOINTS, beta=BETA))


def stage_eval(workers):
    tr = C.load('e2_train.json')
    items = [('oracle', -1, ORACLE['iters'], tr['oracle']['checkpoints'][str(ORACLE['iters'])]['theta'])]
    for r in tr['runs']:
        for c in CHECKPOINTS:
            items.append((r['method'], r['seed'], c, r['checkpoints'][str(c)]['theta']))
    items.append(('init', -1, 0, L.THETA_INIT.tolist()))
    groups = [items[i:i + 10] for i in range(0, len(items), 10)]
    tasks = [([it[3] for it in g], [it[2] in (ITERS, ORACLE['iters'], 0) for it in g], SEED_VAL, N_VAL, SEED_TEST,
              N_TEST) for g in groups]
    ev = run_pool(_eval, tasks, workers)
    rows = []
    for g, e in zip(groups, ev):
        for k, it in enumerate(g):
            rows.append(dict(method=it[0], seed=it[1], iters=it[2], theta=it[3], cal=e['cal'][k],
                             raw=e['raw'][k], calibrated=e['calibrated'][k]))
    C.save('e2_eval.json', dict(rows=rows, n_val=N_VAL, n_test=N_TEST, seeds=[SEED_VAL, SEED_TEST]))


if __name__ == '__main__':
    stage = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t0 = time.time()
    dict(tune=stage_tune, train=stage_train, eval=stage_eval)[stage](workers)
    print('%s done in %.0fs' % (stage, time.time() - t0))
