"""Calibrate the intercept of the reference policy to the risk budget (R_{D,pi} = alpha, d = 0.20)."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmlib as R  # noqa: E402
import config as C  # noqa: E402

SEED = 20261001
N = 200_000
CHUNK = 2000


def batches(seed=SEED, n=N, K=C.K, mkt=C.MARKET):
    ss = np.random.SeedSequence(seed)
    for child in ss.spawn(n // CHUNK):
        yield R.Batch.simulate(np.random.default_rng(child), CHUNK, K, mkt, C.POLICY)


def main():
    t0 = time.time()
    idx = np.arange(C.K + 1)
    th0 = C.THETA0_GUESS
    hist = []
    for it in range(8):
        th = np.concatenate([[th0], C.SHAPE])
        s = np.zeros(2)
        ss = np.zeros(2)
        for b in batches():
            cs = R.cs_samples(R.decompose(b, th, R.direction(b, 'e0')), C.D_LIMIT, idx)
            x = np.stack([cs['P'], cs['CS'][:, 0]], axis=1)
            s += x.sum(0)
            ss += (x * x).sum(0)
        m = s / N
        se = np.sqrt((ss / N - m * m) / N)
        hist.append(dict(theta0=th0, risk=m[0], risk_se=se[0], dR=m[1], dR_se=se[1]))
        print(hist[-1], '%.0fs' % (time.time() - t0), flush=True)
        step = (m[0] - C.ALPHA) / m[1]
        th0 -= step
        if abs(step) < 1e-6:
            break
    C.save('calibration.json', dict(theta=[hist[-1]['theta0']] + C.SHAPE.tolist(), history=hist, n=N, seed=SEED,
                                    d=C.D_LIMIT, alpha=C.ALPHA, K=C.K))


if __name__ == '__main__':
    main()
