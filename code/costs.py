"""Per-path costs of every estimator pipeline (virtual clock).  Run alone on an idle machine:

    python -I costs.py

Each pipeline is timed on batches of 1,000 paths (K = 256), single-threaded, 15 repetitions after
one warm-up; the minimum time per path over the repetitions is recorded (it is the least affected by
background load).  These costs define the matched budgets of the learning experiment (learn_*) and the
work-normalized variances of the estimator comparison."""
import os
import platform
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402
import learn as L  # noqa: E402


def main():
    mkt, pol, K = C.MARKET, C.POLICY, C.K
    idx = np.arange(K + 1)
    theta = np.concatenate([[C.THETA0_GUESS], C.SHAPE])
    d, h = C.D_LIMIT, C.H_TERMINAL
    n = 1000
    rng = np.random.default_rng(2026)
    srng = np.random.default_rng(99)

    def cs(kind):
        def f(b):
            a_ref = pol.exposure(theta, b.q)[0] if kind == 'star' else None
            return R.cs_samples(R.decompose(b, theta, R.direction(b, kind, C.EPS, a_ref)), d, idx)
        return f

    def lr(b):
        Y = R.log_wealth(b, theta)
        D = (np.maximum.accumulate(Y, 1) - Y).max(1)
        return (D > d)[:, None] * R.lr_score(b, theta)

    def sm(b):
        D, gD, _ = R.pathwise_dd(b, theta, idx)
        return R.smoothed_indicator(D, gD, d, 0.01)

    def fd(b):
        R.monitored_dd(b, theta, idx)
        return R.fd_central(b, theta, idx, d, 0.1)

    def sp(b):
        R.monitored_dd(b, theta, idx)
        return R.spsa(b, theta, idx, d, 0.1, srng)

    def term_factor(b):
        return R.terminal_factor(b, theta, h)

    def term_cs(b):
        return R.terminal_cs(R.decompose(b, theta, R.direction(b, 'e0')), h)

    def term_lr(b):
        Y = R.log_wealth(b, theta)
        return (Y[:, -1] < -h)[:, None] * R.lr_score(b, theta)

    def brackets(b):
        Y = R.log_wealth(b, theta)
        v = R.cell_variance(b, theta)
        return R.bridge_lower(Y, v, d), R.tube_upper(Y, v, d)

    def learner(m):
        hp = dict(w=0.01, h=0.1)
        return lambda b: L.step(m, b, theta, idx, d, hp, srng)

    pipes = dict(cs_e0=cs('e0'), cs_eps=cs('eps'), cs_star=cs('star'), lr=lr, sm=sm, fd=fd, spsa=sp,
                 term_factor=term_factor, term_cs=term_cs, term_lr=term_lr, brackets=brackets)
    for m in L.METHODS:
        pipes['learn_' + m] = learner(m)
    times = {k: [] for k in pipes}
    times['sim'] = []
    for rep in range(16):
        t = time.perf_counter()
        b = R.Batch.simulate(rng, n, K, mkt, pol)
        times['sim'].append(time.perf_counter() - t)
        for k, f in pipes.items():
            t = time.perf_counter()
            f(b)
            times[k].append(time.perf_counter() - t)
    out = {k: 1e6 * float(np.min(v[1:])) / n for k, v in times.items()}
    out['_median'] = {k: 1e6 * float(np.median(v[1:])) / n for k, v in times.items()}
    out['_protocol'] = dict(n_per_batch=n, K=K, reps=15, warmup=1, statistic='minimum over repetitions',
                            unit='microseconds per path', python=sys.version.split()[0], numpy=np.__version__,
                            platform=platform.platform(), processor=platform.processor(),
                            threads='OMP/MKL/OPENBLAS_NUM_THREADS=1')
    C.save('costs.json', out)
    for k, v in out.items():
        if not k.startswith('_'):
            print('%-14s %8.1f us/path (median %8.1f)' % (k, v, out['_median'][k]))


if __name__ == '__main__':
    main()
