"""Experiment E3: risk-budget Greeks of the calibrated reference policy.

At theta* with R_{D,pi}(theta*) = alpha: estimates of d R / d theta_0, d R / d d (threshold), d R / d rho
(correlation) by conditional smoothing (CS), the likelihood ratio (LR), common-random-number finite
differences of the indicator (FD) and a smoothed indicator (SM); the implied Greeks of the calibrated
intercept and of the optimal growth; and an independent reference obtained by recalibrating the
intercept on perturbed budgets, thresholds and correlations (common random numbers)."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402

SEED, SEED_REF = 20261401, 20261402
N, N_REF = 400_000, 400_000
CHUNK = 2000
H_TH, H_D, H_RHO, W_SM = 0.1, 0.01, 0.05, 0.01
DA, DD, DRHO = 0.005, 0.005, 0.02


def batches(seed, n, mkt=C.MARKET):
    for child in np.random.SeedSequence(seed).spawn(n // CHUNK):
        yield R.Batch.simulate(np.random.default_rng(child), CHUNK, C.K, mkt, C.POLICY)


def samples(b, th, idx, d):
    """Per-path samples: columns named in COLS."""
    m = b.mkt
    a, dadx = C.POLICY.exposure(th, b.q)
    cs = R.cs_samples(R.decompose(b, th, R.direction(b, 'star', a_ref=a), drho=True), d, idx)
    Y = R.cumsum0(R.increments(b, a))
    D = (np.maximum.accumulate(Y, 1) - Y).max(1)
    ind = D > d
    lr = R.lr_score(b, th, a, dadx)
    lr_rho = R.lr_score_rho(b, th)
    # FD of the indicator in theta_0, d and rho (common random numbers)
    e = np.array([H_TH, 0, 0, 0])
    fd_th = ((R.monitored_dd(b, th + e, idx) > d).astype(float) - (R.monitored_dd(b, th - e, idx) > d)) / (2 * H_TH)
    fd_d = ((D > d + H_D).astype(float) - (D > d - H_D)) / (2 * H_D)
    bp = b.with_market(m.copy(rho=m.rho + H_RHO))
    bm = b.with_market(m.copy(rho=m.rho - H_RHO))
    fd_rho = ((R.monitored_dd(bp, th, idx) > d).astype(float) - (R.monitored_dd(bm, th, idx) > d)) / (2 * H_RHO)
    # smoothed indicator, pathwise in theta_0, d and rho (rho-derivative at fixed zeta)
    Dp, gD, _ = R.pathwise_dd(b, th, idx)
    F, gF = R.smoothed_indicator(Dp, gD, d, W_SM)
    kern = F * (1 - F) / W_SM
    _, ii, jj = R.drawdown_pair(Y)
    yr = R.cumsum0(a * (b.J - (m.rho / m.rb) * b.sI * b.zeta))
    r = np.arange(b.n)
    sm_rho = kern * (yr[r, ii] - yr[r, jj])
    gL = R.growth_grad(b, th, a, dadx)
    return np.column_stack([
        cs['P'], ind, cs['CS'][:, 0], cs['CS_d'], cs['CS_rho'],
        ind * lr[:, 0], ind * lr_rho, fd_th, fd_d, fd_rho,
        gF[:, 0], -kern, sm_rho, gL[:, 0], (a * b.J).sum(1)])


COLS = ['P', 'ind', 'CS_th', 'CS_d', 'CS_rho', 'LR_th', 'LR_rho', 'FD_th', 'FD_d', 'FD_rho',
        'SM_th', 'SM_d', 'SM_rho', 'L_th', 'L_rho']


def recalibrate(seed, n, target, d, rho, th0, idx):
    """Solve mean Phi(M) = target for the intercept (CRN); returns theta0 and the mean growth there."""
    mkt = C.MARKET.copy(rho=rho)
    for it in range(10):
        th = np.concatenate([[th0], C.SHAPE])
        s = np.zeros(3)
        for b in batches(seed, n, mkt):
            cs = R.cs_samples(R.decompose(b, th, R.direction(b, 'e0')), d, idx)
            s += [cs['P'].sum(), cs['CS'][:, 0].sum(), R.growth_cond(b, th).sum()]
        P, g, L = s / n
        step = (P - target) / g
        if abs(step) < 2e-7:
            return th0, L, P
        th0 -= step
    return th0, L, P


def main():
    t0 = time.time()
    th = np.array(C.load('calibration.json')['theta'])
    idx = np.arange(C.K + 1)
    d = C.D_LIMIT
    S = np.zeros(len(COLS))
    SS = np.zeros((len(COLS), len(COLS)))
    n = 0
    for b in batches(SEED, N):
        X = samples(b, th, idx, d)
        S += X.sum(0)
        SS += X.T @ X
        n += X.shape[0]
    mean = S / n
    cov = (SS / n - np.outer(mean, mean)) * n / (n - 1)
    print('main estimates done %.0fs' % (time.time() - t0), flush=True)
    ref = {}
    base_rho = C.MARKET.rho
    for name, (target, dd, rho) in dict(a_plus=(C.ALPHA + DA, d, base_rho), a_minus=(C.ALPHA - DA, d, base_rho),
                                        d_plus=(C.ALPHA, d + DD, base_rho), d_minus=(C.ALPHA, d - DD, base_rho),
                                        r_plus=(C.ALPHA, d, base_rho + DRHO), r_minus=(C.ALPHA, d, base_rho - DRHO),
                                        center=(C.ALPHA, d, base_rho)).items():
        th0, L, P = recalibrate(SEED_REF, N_REF, target, dd, rho, th[0], idx)
        ref[name] = dict(theta0=th0, growth=L, risk=P)
        print(name, ref[name], '%.0fs' % (time.time() - t0), flush=True)
    C.save('e3_greeks.json', dict(theta=th.tolist(), cols=COLS, mean=mean.tolist(), cov=cov.tolist(), n=n,
                                  steps=dict(h_theta=H_TH, h_d=H_D, h_rho=H_RHO, w_sm=W_SM),
                                  ref=ref, ref_steps=dict(alpha=DA, d=DD, rho=DRHO), n_ref=N_REF,
                                  seeds=[SEED, SEED_REF], seconds=time.time() - t0))


if __name__ == '__main__':
    main()
