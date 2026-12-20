"""Independent recomputation of the re-evaluation table (Table SM13, Section SM3.7 of the supplement) from the saved policy-by-path matrix (results/rev_policy_path.npz).

Recomputes, per method, the mean growth, the paired difference from CS, its evaluation, training and crossed-design
standard errors (two-way random-effects layout, interaction removed once) and the Holm-adjusted normal p-values, and
compares them with results/rev_eval2.json.  usage: python -I audit_reevaluation.py"""
import json
import math
import os
import numpy as np
from scipy.stats import norm

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


def main():
    d = np.load(os.path.join(RES, 'rev_policy_path.npz'))
    G, meth = d['growth'].astype(float), d['method']
    ref = json.load(open(os.path.join(RES, 'rev_eval2.json')))['methods']
    N = G.shape[0]
    cols = {m: np.where(meth == m)[0] for m in np.unique(meth)}
    gcs = G[:, cols['CS']]
    pm_cs = gcs.mean(1)

    def sab(g):
        n = g.shape[1]
        r = g - g.mean(0, keepdims=True) - g.mean(1, keepdims=True) + g.mean()
        return (r * r).sum() / ((N - 1) * (n - 1))

    out, pr = {}, {}
    for m in ('CSind', 'LR', 'SM', 'FD', 'SPSA'):
        g = G[:, cols[m]]
        dpath = g.mean(1) - pm_cs
        D = dpath.mean()
        se_eval = dpath.std() / math.sqrt(N)
        se_train = math.sqrt(g.mean(0).var(ddof=1) / g.shape[1] + gcs.mean(0).var(ddof=1) / gcs.shape[1])
        se_x = math.sqrt(se_eval ** 2 + se_train ** 2 - sab(g) / (g.shape[1] * N) - sab(gcs) / (gcs.shape[1] * N))
        out[m] = dict(diff=D, se_eval=se_eval, se_train=se_train, se_crossed=se_x)
        pr[m] = 2 * norm.sf(abs(D) / se_x)
    keys = list(pr)
    order = sorted(keys, key=lambda k: pr[k])
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(keys) - i) * pr[k]))
        out[k]['p_holm'] = run
    worst = 0.0
    for m, v in out.items():
        r = ref[m]
        for a, b in (('diff', 'diff_from_CS'), ('se_eval', 'se_eval'), ('se_train', 'se_train'), ('se_crossed', 'se_crossed'), ('p_holm', 'p_holm')):
            dev = abs(v[a] - r[b]) / max(abs(r[b]), 1e-12)
            worst = max(worst, dev)
        print('%-6s diff %+.4f bp  se crossed %.4f bp  Holm p %.4f   (recorded %+.4f, %.4f, %.4f)' % (
            m, 1e4 * v['diff'], 1e4 * v['se_crossed'], v['p_holm'], 1e4 * r['diff_from_CS'], 1e4 * r['se_crossed'], r['p_holm']))
    print('largest relative deviation from the recorded values: %.2e (float32 storage)' % worst)


if __name__ == '__main__':
    main()
