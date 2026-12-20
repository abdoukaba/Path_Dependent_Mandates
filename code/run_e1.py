"""Experiment E1: estimators of the gradient of a monitored drawdown mandate (and of a terminal shortfall
mandate) under correlated Heston variance, at the calibrated reference policy.

Common paths for all estimators (n = 200,000, K = 256, daily monitoring); an independent reference run
(n = 2,000,000) with the lowest-variance unbiased estimator; per-path costs from costs.json.
Also: total variance of LR and CS against the number of cells K."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402

SEED_CMP, SEED_REF, SEED_K = 20261101, 20261102, 20261103
N_CMP, N_REF, N_K = 200_000, 2_000_000, 50_000
CHUNK = 2000


class Acc:
    def __init__(self):
        self.n = 0
        self.s = None
        self.ss = None

    def add(self, G):
        G = np.asarray(G, dtype=float)
        if G.ndim == 1:
            G = G[:, None]
        if self.s is None:
            self.s = np.zeros(G.shape[1])
            self.ss = np.zeros(G.shape[1])
        self.n += G.shape[0]
        self.s += G.sum(0)
        self.ss += (G * G).sum(0)

    def result(self):
        m = self.s / self.n
        v = (self.ss / self.n - m * m) * self.n / (self.n - 1)
        return dict(n=self.n, mean=m.tolist(), var=v.tolist(), se=np.sqrt(v / self.n).tolist(), trvar=float(v.sum()))


def batches(seed, n, K, mkt, chunk=CHUNK):
    for child in np.random.SeedSequence(seed).spawn(n // chunk):
        yield R.Batch.simulate(np.random.default_rng(child), chunk, K, mkt, C.POLICY)


def dd_estimators(b, th, idx, d, rng):
    a, dadx = C.POLICY.exposure(th, b.q)
    out = {}
    for kind in ('e0', 'eps', 'star'):
        cs = R.cs_samples(R.decompose(b, th, R.direction(b, kind, C.EPS, a)), d, idx)
        out['CS_' + kind] = cs['CS']
        out['MW_' + kind] = cs['MW']
        if kind == 'e0':
            out['_P'] = cs['P']
            out['_ind'] = cs['breach'].astype(float)
            out['_iters'] = cs['iters'].astype(float)
            out['_absM'] = np.abs(cs['M'])
    Y = R.cumsum0(R.increments(b, a))
    ind = (np.maximum.accumulate(Y, 1) - Y).max(1) > d
    out['LR'] = ind[:, None] * R.lr_score(b, th, a, dadx)
    D, gD, _ = R.pathwise_dd(b, th, idx)
    for w in (0.002, 0.01, 0.03):
        out['SM_%g' % w] = R.smoothed_indicator(D, gD, d, w)[1]
    for h in (0.03, 0.1, 0.3):
        out['FD_%g' % h] = R.fd_central(b, th, idx, d, h)
    for h in (0.03, 0.1, 0.3):
        out['SPSA_%g' % h] = R.spsa(b, th, idx, d, h, rng)
    return out


def terminal_estimators(b, th, hT):
    m = b.mkt
    a, dadx = C.POLICY.exposure(th, b.q)
    out = {}
    P, G = R.terminal_factor(b, th, hT)
    out['FACTOR'] = G
    out['_P'] = P
    for kind in ('e0', 'star'):
        tc = R.terminal_cs(R.decompose(b, th, R.direction(b, kind, C.EPS, a)), hT)
        out['CS_' + kind] = tc['CS']
        out['MW_' + kind] = tc['MW']
    Y = R.cumsum0(R.increments(b, a))
    YT = Y[:, -1]
    out['LR'] = (YT < -hT)[:, None] * R.lr_score(b, th, a, dadx)
    gYT = R.feature_sum(dadx * (m.mu * b.dt - a * b.I + m.rho * b.J + m.rb * b.sI * b.zeta), b.q)
    for w in (0.002, 0.01, 0.03):
        F = 1.0 / (1.0 + np.exp((YT + hT) / w))
        out['SM_%g' % w] = -(F * (1 - F) / w)[:, None] * gYT
    for h in (0.03, 0.1, 0.3):
        G = np.empty((b.n, 4))
        for k in range(4):
            e = np.zeros(4)
            e[k] = h
            G[:, k] = ((R.log_wealth(b, th + e)[:, -1] < -hT).astype(float)
                       - (R.log_wealth(b, th - e)[:, -1] < -hT)) / (2 * h)
        out['FD_%g' % h] = G
    return out


def main():
    t0 = time.time()
    th = np.array(C.load('calibration.json')['theta'])
    K, d, hT, mkt = C.K, C.D_LIMIT, C.H_TERMINAL, C.MARKET
    idx = np.arange(K + 1)
    rng = np.random.default_rng(SEED_CMP + 7)
    acc_dd, acc_t = {}, {}
    for b in batches(SEED_CMP, N_CMP, K, mkt):
        for name, G in dd_estimators(b, th, idx, d, rng).items():
            acc_dd.setdefault(name, Acc()).add(G)
        for name, G in terminal_estimators(b, th, hT).items():
            acc_t.setdefault(name, Acc()).add(G)
    print('comparison done %.0fs' % (time.time() - t0), flush=True)
    ref_dd, ref_t, ref_aux = Acc(), Acc(), {}
    for b in batches(SEED_REF, N_REF, K, mkt):
        a, _ = C.POLICY.exposure(th, b.q)
        cs = R.cs_samples(R.decompose(b, th, R.direction(b, 'star', a_ref=a)), d, idx)
        ref_dd.add(cs['CS'])
        ref_aux.setdefault('P', Acc()).add(cs['P'])
        P, G = R.terminal_factor(b, th, hT)
        ref_t.add(G)
        ref_aux.setdefault('PT', Acc()).add(P)
    print('reference done %.0fs' % (time.time() - t0), flush=True)
    vsK = {}
    for KK in (64, 256, 1024):
        ix = np.arange(KK + 1)
        accs = {}
        chunk = CHUNK if KK <= 256 else 500
        for b in batches(SEED_K + KK, N_K, KK, mkt, chunk):
            a, dadx = C.POLICY.exposure(th, b.q)
            Y = R.cumsum0(R.increments(b, a))
            ind = (np.maximum.accumulate(Y, 1) - Y).max(1) > d
            accs.setdefault('LR', Acc()).add(ind[:, None] * R.lr_score(b, th, a, dadx))
            for kind in ('e0', 'eps', 'star'):
                cs = R.cs_samples(R.decompose(b, th, R.direction(b, kind, C.EPS, a)), d, ix)
                accs.setdefault('CS_' + kind, Acc()).add(cs['CS'])
                accs.setdefault('MW_' + kind, Acc()).add(cs['MW'])
            accs.setdefault('P', Acc()).add(ind.astype(float))
        vsK[str(KK)] = {k: v.result() for k, v in accs.items()}
        print('K=%d done %.0fs' % (KK, time.time() - t0), flush=True)
    C.save('e1_estimators.json', dict(
        theta=th.tolist(), d=d, hT=hT, K=K, n_cmp=N_CMP, n_ref=N_REF, seeds=[SEED_CMP, SEED_REF, SEED_K],
        drawdown={k: v.result() for k, v in acc_dd.items()}, terminal={k: v.result() for k, v in acc_t.items()},
        ref_drawdown=ref_dd.result(), ref_terminal=ref_t.result(),
        ref_aux={k: v.result() for k, v in ref_aux.items()}, vsK=vsK, seconds=time.time() - t0))
    print('saved %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
