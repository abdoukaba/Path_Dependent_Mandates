"""Consistency checks of rmlib (run: python -I test_core.py)."""
import math
import sys
import time
import numpy as np
from scipy.stats import norm

sys.path.insert(0, __file__.rsplit('\\', 1)[0] if '\\' in __file__ else __file__.rsplit('/', 1)[0])
import rmlib as R  # noqa: E402

rng = np.random.default_rng(12345)

print('1. Dinkelbach versus brute force')
worst = 0.0
for t in range(300):
    m = rng.integers(3, 40)
    U = np.cumsum(rng.normal(0, 0.1, m)) + rng.normal(0, 0.02)
    U[0] = 0.0
    A = np.concatenate([[0.0], np.cumsum(rng.uniform(0.001, 0.2, m - 1))])
    d = rng.uniform(0.0, 0.3)
    Mb, arg = R.brute_frac_max(U, A, d)
    Mz, ii, jj, it = R.frac_max(U[None, :], A[None, :], d)
    worst = max(worst, abs(Mb - Mz[0]))
    assert (ii[0], jj[0]) == arg or abs(Mb - Mz[0]) < 1e-12, (arg, ii, jj)
print('   max |M_dinkelbach - M_brute| = %.2e over 300 problems' % worst)

mkt = R.Market()
pol = R.Policy()
theta = np.array([0.3, -1.2, -0.6, 0.0])
K = 64
n = 40000
t0 = time.time()
b = R.Batch.simulate(rng, n, K, mkt, pol)
print('2. batch n=%d K=%d simulated in %.2fs; nu = %.3f; min V = %.2e' % (n, K, time.time() - t0, mkt.nu, b.V.min()))
idx = np.arange(K + 1)
Y = R.log_wealth(b, theta)
D, i, j = R.drawdown_pair(Y)
assert np.allclose(D, (np.maximum.accumulate(Y, 1) - Y).max(1))
a, _ = pol.exposure(theta, b.q)
print('   exposure range [%.3f, %.3f], mean %.3f; E Y_T = %.4f' % (a.min(), a.max(), a.mean(), Y[:, -1].mean()))
for dthr in (0.10, 0.15, 0.20):
    print('   P(DD_pi > %.2f) = %.4f' % (dthr, (D > dthr).mean()))
d = 0.15
for kind in ('e0', 'eps', 'star'):
    w = R.direction(b, kind, eps=0.1, a_ref=a)
    dec = R.decompose(b, theta, w)
    Yd = dec['U'] + dec['A'] * dec['Z'][:, None]
    cs = R.cs_samples(dec, d, idx)
    agree = np.mean(cs['breach'] == (D > d))
    print('   %-4s: max|U+AZ-Y| = %.1e, breach identity holds on %.6f of paths, mean Phi(M) = %.4f, '
          'Dinkelbach iterations mean %.2f max %d' % (kind, np.abs(Yd - Y).max(), agree, cs['P'].mean(),
                                                      cs['iters'].mean(), cs['iters'].max()))
    s = R.summarize(cs['CS'])
    s2 = R.summarize(cs['MW'])
    print('         CS mean', np.round(s['mean'], 4), 'se', np.round(s['se'], 4), 'trVar %.4f' % s['trvar'])
    print('         MW mean', np.round(s2['mean'], 4), 'se', np.round(s2['se'], 4), 'trVar %.4f' % s2['trvar'])
G = (D > d)[:, None] * R.lr_score(b, theta)
s = R.summarize(G)
print('   LR   mean', np.round(s['mean'], 4), 'se', np.round(s['se'], 4), 'trVar %.3f' % s['trvar'])
Dp, gD, _ = R.pathwise_dd(b, theta, idx)
for wd in (0.002, 0.01):
    F, Gs = R.smoothed_indicator(Dp, gD, d, wd)
    s = R.summarize(Gs)
    print('   SM(%.3f) mean' % wd, np.round(s['mean'], 4), 'se', np.round(s['se'], 4), 'trVar %.3f' % s['trvar'])
for h in (0.05, 0.2):
    s = R.summarize(R.fd_central(b, theta, idx, d, h))
    print('   FD(%.2f) mean' % h, np.round(s['mean'], 4), 'se', np.round(s['se'], 4), 'trVar %.3f' % s['trvar'])

print('3. central differences of the smoothed risk E Phi(M) (common paths, h = 1e-4)')
w = R.direction(b, 'e0')
fd = []
for k in range(4):
    e = np.zeros(4)
    e[k] = 1e-4
    pp = R.cs_samples(R.decompose(b, theta + e, w), d, idx)['P'].mean()
    pm = R.cs_samples(R.decompose(b, theta - e, w), d, idx)['P'].mean()
    fd.append((pp - pm) / 2e-4)
print('   FD of E Phi(M):', np.round(fd, 4))

print('4. terminal shortfall h = 0.15')
h = 0.15
Pf, Gf = R.terminal_factor(b, theta, h)
dec = R.decompose(b, theta, R.direction(b, 'e0'))
tc = R.terminal_cs(dec, h)
print('   P(Y_T < -h): indicator %.4f, Phi(M) %.4f, factor %.4f' % ((Y[:, -1] < -h).mean(), tc['P'].mean(), Pf.mean()))
for name, GG in (('G_factor', Gf), ('CS', tc['CS']), ('MW', tc['MW'])):
    s = R.summarize(GG)
    print('   %-8s mean' % name, np.round(s['mean'], 4), 'trVar %.5f' % s['trvar'])

print('5. drawdown clock versus PDE')
clock = R.DrawdownClock(0.15)
for sv in (0.01, 0.04, 0.09, 0.2):
    # operational time sv: X = W_s - s/2 over [0, sv]  <=> drift -1/2, unit variance, horizon sv
    pde = R.drawdown_pde(-0.5, 1.0, 0.15, T=sv, nx=1500, nt=15000)
    print('   s=%.2f: spectral %.6f  PDE %.6f' % (sv, clock.p([sv])[0], pde))

print('6. clock benchmark (rho = 0, mu = 0) versus grid monitoring and brackets')
m0 = mkt.copy(rho=0.0, mu=0.0)
b0 = R.Batch(b.V, b.zeta, m0, pol)
Pc, Gc = R.clock_gradient(b0, theta, clock)
Y0 = R.log_wealth(b0, theta)
v = R.cell_variance(b0, theta)
low = R.bridge_lower(Y0, v, 0.15)
upp = R.tube_upper(Y0, v, 0.15)
D0 = (np.maximum.accumulate(Y0, 1) - Y0).max(1)
print('   grid %.4f <= bridge %.4f <= clock %.4f <= tube %.4f' % ((D0 > 0.15).mean(), low.mean(), Pc.mean(), upp.mean()))
dec0 = R.decompose(b0, theta, R.direction(b0, 'eps'))
cs0 = R.cs_samples(dec0, 0.15, idx)
print('   CS grid gradient', np.round(cs0['CS'].mean(0), 4), ' clock gradient', np.round(Gc.mean(0), 4))
