"""Risk-constrained policy learning (experiment E2): stochastic primal-dual iterations

    theta <- Proj(theta + eta_t (g_L - lambda g_R)),   lambda <- max(0, lambda + beta_t (R_hat - alpha)),

where g_L is the factor-conditional pathwise growth gradient (common to all methods) and (R_hat, g_R)
come from the method under test.  Every method receives the same virtual cost per iteration."""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402

LOWER = np.array([-6.0, -6.0, -6.0, -4.0])
UPPER = np.array([4.0, 6.0, 6.0, 4.0])
THETA_INIT = np.array([-1.0, 0.0, 0.0, 0.0])
METHODS = ('CS', 'CSind', 'LR', 'SM', 'FD', 'SPSA')
PIPE = dict(CS='step_cs', CSind='step_cs', LR='step_lr', SM='step_sm', FD='step_fd', SPSA='step_spsa')


def step(method, b, theta, idx, d, hp, rng):
    """Returns (R_hat, g_R, g_L) for one batch."""
    pol = b.pol
    a, dadx = pol.exposure(theta, b.q)
    gL = R.growth_grad(b, theta, a, dadx).mean(axis=0)
    if method in ('CS', 'CSind'):
        w = R.direction(b, 'star', a_ref=a)
        cs = R.cs_samples(R.decompose(b, theta, w), d, idx)
        Rh = cs['P'].mean() if method == 'CS' else cs['breach'].mean()
        return Rh, cs['CS'].mean(axis=0), gL
    if method == 'LR':
        Y = R.cumsum0(R.increments(b, a))
        ind = (np.maximum.accumulate(Y, 1) - Y).max(1) > d
        return ind.mean(), (ind[:, None] * R.lr_score(b, theta, a, dadx)).mean(axis=0), gL
    if method == 'SM':
        D, gD, _ = R.pathwise_dd(b, theta, idx)
        F, G = R.smoothed_indicator(D, gD, d, hp['w'])
        return (D > d).mean(), G.mean(axis=0), gL
    if method == 'FD':
        ind = R.monitored_dd(b, theta, idx) > d
        return ind.mean(), R.fd_central(b, theta, idx, d, hp['h']).mean(axis=0), gL
    if method == 'SPSA':
        ind = R.monitored_dd(b, theta, idx) > d
        return ind.mean(), R.spsa(b, theta, idx, d, hp['h'], rng).mean(axis=0), gL
    raise ValueError(method)


def paths_per_iteration(method, costs, n_cs=512):
    """Equal virtual cost per iteration: n_m c_m = n_cs c_CS (c includes simulation and growth)."""
    c = lambda m: costs['sim'] + costs['learn_' + m]  # noqa: E731
    return max(16, int(round(n_cs * c('CS') / c(method))))


def train(method, seed, hp, iters, checkpoints, costs, n_cs=512, record_every=25):
    mkt, pol, K, d, alpha = C.MARKET, C.POLICY, C.K, C.D_LIMIT, C.ALPHA
    idx = np.arange(K + 1)
    rng = np.random.default_rng([seed, METHODS.index(method), 7])
    theta = THETA_INIT.copy()
    lam = 0.0
    n = paths_per_iteration(method, costs, n_cs)
    out = dict(method=method, seed=seed, hp=hp, n_per_iter=n, checkpoints={}, trace=[])
    for t in range(1, iters + 1):
        b = R.Batch.simulate(rng, n, K, mkt, pol)
        Rh, gR, gL = step(method, b, theta, idx, d, hp, rng)
        eta = hp['eta'] * (1.0 + t / 100.0) ** -0.6
        beta = hp['beta'] * (1.0 + t / 100.0) ** -0.6
        theta = np.clip(theta + eta * (gL - lam * gR), LOWER, UPPER)
        lam = max(0.0, lam + beta * (Rh - alpha))
        if t % record_every == 0:
            out['trace'].append([t, float(Rh), float(lam)] + theta.tolist())
        if t in checkpoints:
            out['checkpoints'][str(t)] = dict(theta=theta.tolist(), lam=float(lam),
                                              virtual_seconds=1e-6 * t * n * (costs['sim'] + costs['learn_' + method]))
    return out
