"""Core model, policy and estimators for

    Sensitivities of Path-Dependent Portfolio Mandates under Correlated Stochastic Volatility.

Grid model G_K (Section 2 of the paper): exact CIR variance nodes V_l, trapezoidal integrated
variance I_l, factor increment J_l = (V_{l+1} - V_l - kappa vbar dt + kappa I_l) / omega, exposure
frozen on each cell, orthogonal innovations zeta_l ~ N(0, 1).  Log-wealth increment

    dY_l = mu a_l dt - a_l^2 I_l / 2 + a_l (rho J_l + rhobar sqrt(I_l) zeta_l).

Inside a cell the continuous-time grid model is the affine interpolation plus a Brownian bridge of
variance a_l^2 I_l.  All estimators below target derivatives of probabilities of this model.
Arrays: paths are rows (n, K) or (n, K+1); features are stored feature-major (p, n, K).
"""
import math
import numpy as np
from scipy.signal import lfilter
from scipy.special import expit, ndtr

SQ2PI = math.sqrt(2.0 * math.pi)


class Market:
    def __init__(self, kappa=3.0, vbar=0.04, omega=0.4, v0=0.04, rho=-0.7, mu=0.05, T=1.0):
        self.kappa, self.vbar, self.omega, self.v0 = kappa, vbar, omega, v0
        self.rho, self.mu, self.T = rho, mu, T

    @property
    def rb(self):
        return math.sqrt(1.0 - self.rho ** 2)

    @property
    def nu(self):
        return 2.0 * self.kappa * self.vbar / self.omega ** 2

    def copy(self, **kw):
        d = dict(kappa=self.kappa, vbar=self.vbar, omega=self.omega, v0=self.v0, rho=self.rho,
                 mu=self.mu, T=self.T)
        d.update(kw)
        return Market(**d)

    def as_dict(self):
        return dict(kappa=self.kappa, vbar=self.vbar, omega=self.omega, v0=self.v0, rho=self.rho,
                    mu=self.mu, T=self.T, nu=self.nu)


class Policy:
    """a_theta(t) = amin + (amax - amin) sigma(theta . q_t), q = (1, fast EWMA, slow EWMA, time).

    The EWMA features use the exponential trapezoidal recursion on the exact variance nodes, started at
    V_0; the feature of cell l uses V_0, ..., V_l only."""

    P = 4

    def __init__(self, amin=0.1, amax=2.0, lam_f=12.0, lam_s=2.0, vref=0.04, scale=0.04):
        self.amin, self.amax, self.lam_f, self.lam_s = amin, amax, lam_f, lam_s
        self.vref, self.scale = vref, scale

    def as_dict(self):
        return dict(amin=self.amin, amax=self.amax, lam_f=self.lam_f, lam_s=self.lam_s,
                    vref=self.vref, scale=self.scale)

    @staticmethod
    def ewma(V, lam, dt):
        n, K1 = V.shape
        K = K1 - 1
        e = math.exp(-lam * dt)
        tr = 0.5 * (V[:, :-1] + V[:, 1:])
        s = lfilter([1.0 - e], [1.0, -e], tr[:, :K - 1], axis=1)
        out = np.empty((n, K))
        out[:, 0] = V[:, 0]
        out[:, 1:] = (e ** np.arange(1, K))[None, :] * V[:, :1] + s
        return out

    def features(self, V, T):
        n, K1 = V.shape
        K = K1 - 1
        dt = T / K
        q = np.empty((4, n, K))
        q[0] = 1.0
        q[1] = np.tanh((self.ewma(V, self.lam_f, dt) - self.vref) / self.scale)
        q[2] = np.tanh((self.ewma(V, self.lam_s, dt) - self.vref) / self.scale)
        q[3] = (np.arange(K) * dt / T - 0.5)[None, :]
        return q

    def exposure(self, theta, q):
        x = theta[0] * q[0]
        for k in range(1, q.shape[0]):
            x = x + theta[k] * q[k]
        s = expit(x)
        a = self.amin + (self.amax - self.amin) * s
        dadx = (self.amax - self.amin) * s * (1.0 - s)
        return a, dadx


# ----------------------------------------------------------------------------------- simulation
def cir_nodes(rng, n, K, mkt):
    """Exact CIR transition draws on K equal cells (noncentral chi-square, df = 2 nu > 1)."""
    dt = mkt.T / K
    e = math.exp(-mkt.kappa * dt)
    c = mkt.omega ** 2 * (1.0 - e) / (4.0 * mkt.kappa)
    df = 4.0 * mkt.kappa * mkt.vbar / mkt.omega ** 2
    assert df > 1.0
    V = np.empty((n, K + 1))
    V[:, 0] = mkt.v0
    shape = 0.5 * (df - 1.0)
    for l in range(K):
        g = rng.standard_normal(n) + np.sqrt(V[:, l] * (e / c))
        V[:, l + 1] = c * (2.0 * rng.standard_gamma(shape, n) + g * g)
    return V


def factor_increments(V, mkt):
    K = V.shape[1] - 1
    dt = mkt.T / K
    I = 0.5 * dt * (V[:, :-1] + V[:, 1:])
    J = (V[:, 1:] - V[:, :-1] - mkt.kappa * mkt.vbar * dt + mkt.kappa * I) / mkt.omega
    return I, J


class Batch:
    """Factor path, features and orthogonal innovations of one batch (theta-independent)."""

    def __init__(self, V, zeta, mkt, pol):
        self.V, self.zeta, self.mkt, self.pol = V, zeta, mkt, pol
        self.n, self.K = zeta.shape
        self.dt = mkt.T / self.K
        self.I, self.J = factor_increments(V, mkt)
        self.sI = np.sqrt(self.I)
        self.q = pol.features(V, mkt.T)

    @classmethod
    def simulate(cls, rng, n, K, mkt, pol):
        V = cir_nodes(rng, n, K, mkt)
        zeta = rng.standard_normal((n, K))
        return cls(V, zeta, mkt, pol)

    def with_market(self, mkt):
        """Same factor path and innovations under another rho or mu (factor increments unchanged)."""
        b = Batch.__new__(Batch)
        b.__dict__.update(self.__dict__)
        b.mkt = mkt
        return b

    def coarsen(self, m):
        """Coupled grid model with K/m cells: subsampled exact nodes, aggregated innovations."""
        n, K = self.zeta.shape
        assert K % m == 0
        V = self.V[:, ::m]
        zeta = self.zeta.reshape(n, K // m, m).sum(axis=2) / math.sqrt(m)
        return Batch(V, zeta, self.mkt, self.pol)


def cumsum0(x):
    """Cumulative sum along axis 1 with a leading zero column."""
    out = np.zeros((x.shape[0], x.shape[1] + 1))
    np.cumsum(x, axis=1, out=out[:, 1:])
    return out


def increments(b, a):
    m = b.mkt
    return m.mu * a * b.dt - 0.5 * a * a * b.I + a * (m.rho * b.J + m.rb * b.sI * b.zeta)


def log_wealth(b, theta):
    a, _ = b.pol.exposure(theta, b.q)
    return cumsum0(increments(b, a))


def segment_sum(x, q, i, j):
    """For each row r: sum_{i_r <= l < j_r} x[r, l] q[k, r, l], k = 0..p-1; returns (n, p)."""
    n, K = x.shape
    lidx = np.arange(K)[None, :]
    xm = np.where((lidx >= i[:, None]) & (lidx < j[:, None]), x, 0.0)
    return np.stack([(xm * q[k]).sum(axis=1) for k in range(q.shape[0])], axis=1)


def feature_sum(x, q):
    return np.stack([(x * q[k]).sum(axis=1) for k in range(q.shape[0])], axis=1)


# ------------------------------------------------------------------------------------ drawdown
def drawdown_pair(Y):
    """Maximum drawdown of each row of Y and a maximizing pair (i <= j)."""
    n, m = Y.shape
    runmax = np.maximum.accumulate(Y, axis=1)
    dd = runmax - Y
    j = np.argmax(dd, axis=1)
    r = np.arange(n)
    D = dd[r, j]
    idx = np.maximum.accumulate(np.where(Y == runmax, np.arange(m)[None, :], 0), axis=1)
    i = idx[r, j]
    return D, i, j


def frac_max(U, A, d, tol=1e-13, maxit=200):
    """Dinkelbach iteration for M = max_{i<j} (U_i - U_j - d) / (A_j - A_i), row-wise, started at the
    anchor pair (0, last).  Returns M, the maximizing pair (ii, jj) and the iterations used per row."""
    n, m = U.shape
    r = np.arange(n)
    ar = np.arange(m)[None, :]
    z = (U[:, 0] - U[:, -1] - d) / (A[:, -1] - A[:, 0])
    ii = np.zeros(n, dtype=np.int64)
    jj = np.full(n, m - 1, dtype=np.int64)
    iters = np.zeros(n, dtype=np.int64)
    act = r.copy()
    for _ in range(maxit):
        Ua, Aa, za = U[act], A[act], z[act]
        S = Ua + za[:, None] * Aa
        runmax = np.maximum.accumulate(S, axis=1)
        val = runmax - S
        j = np.argmax(val, axis=1)
        ra = np.arange(act.size)
        best = val[ra, j] - d
        imax = np.maximum.accumulate(np.where(S == runmax, ar, 0), axis=1)
        i = imax[ra, j]
        iters[act] += 1
        num = Ua[ra, i] - Ua[ra, j] - d
        den = Aa[ra, j] - Aa[ra, i]
        go = (best > tol * (1.0 + abs(d) + np.abs(za))) & (j > i)
        newz = np.where(go, num / np.where(den > 0, den, 1.0), za)
        go &= newz > za
        sel = act[go]
        z[sel] = newz[go]
        ii[sel] = i[go]
        jj[sel] = j[go]
        act = sel
        if act.size == 0:
            break
    return z, ii, jj, iters


def brute_frac_max(U, A, d):
    m = U.shape[0]
    best = -np.inf
    arg = None
    for i in range(m):
        for j in range(i + 1, m):
            v = (U[i] - U[j] - d) / (A[j] - A[i])
            if v > best:
                best, arg = v, (i, j)
    return best, arg


# ------------------------------------------------------------------------------------ directions
def direction(b, kind, eps=0.1, a_ref=None):
    n, K = b.n, b.K
    if kind == 'e0':
        return np.full((n, K), 1.0 / math.sqrt(K))
    if kind == 'eps':
        w = np.sqrt(b.dt + (eps * b.dt) ** 2 / b.I)
    elif kind == 'star':
        w = a_ref * b.sI
    else:
        raise ValueError(kind)
    return w / np.sqrt((w * w).sum(axis=1, keepdims=True))


def decompose(b, theta, w, drho=False):
    """Y_k = U_k + A_k Z with Z = sum_l w_l zeta_l.  Stores per-cell theta-derivative weights so that
    gradients at a pair are segment sums (see cs_samples)."""
    m = b.mkt
    a, dadx = b.pol.exposure(theta, b.q)
    Z = (w * b.zeta).sum(axis=1)
    zp = b.zeta - w * Z[:, None]
    noise = m.rho * b.J + m.rb * b.sI * zp
    U = cumsum0(m.mu * a * b.dt - 0.5 * a * a * b.I + a * noise)
    dA = m.rb * a * b.sI * w
    out = dict(Z=Z, U=U, A=cumsum0(dA), a=a, dadx=dadx, q=b.q,
               xU=dadx * (m.mu * b.dt - a * b.I + noise), xA=dadx * m.rb * b.sI * w)
    if drho:
        # derivative in rho at fixed (V, zeta_perp, Z): d rhobar / d rho = -rho / rhobar
        out['rU'] = cumsum0(a * (b.J - (m.rho / m.rb) * b.sI * zp))
        out['rA'] = -(m.rho / m.rb ** 2) * out['A']     # A = rhobar * S with S rho-free
    return out


def cs_samples(dec, d, idx):
    """Conditional smoothing (CS) and one-direction Malliavin weight (MW) on the monitoring nodes idx."""
    U, A, Z = dec['U'], dec['A'], dec['Z']
    n = U.shape[0]
    r = np.arange(n)
    M, ii, jj, iters = frac_max(U[:, idx], A[:, idx], d)
    i, j = idx[ii], idx[jj]
    den = A[r, j] - A[r, i]
    dUij = -segment_sum(dec['xU'], dec['q'], i, j)      # grad (U_i - U_j)
    dAji = segment_sum(dec['xA'], dec['q'], i, j)       # grad (A_j - A_i)
    gM = (dUij - M[:, None] * dAji) / den[:, None]
    phi = np.exp(-0.5 * M * M) / SQ2PI
    breach = Z < M
    out = dict(M=M, i=i, j=j, den=den, phi=phi, P=ndtr(M), breach=breach, iters=iters,
               CS=phi[:, None] * gM, MW=-(breach * Z)[:, None] * gM, gM=gM, CS_d=-phi / den)
    if 'rU' in dec:
        rM = (dec['rU'][r, i] - dec['rU'][r, j] - M * (dec['rA'][r, j] - dec['rA'][r, i])) / den
        out['CS_rho'] = phi * rM
    return out


# ------------------------------------------------------------------------------------ competitors
def lr_score(b, theta, a=None, dadx=None):
    """Score of the conditional law of the log-wealth increments given the factor path."""
    m = b.mkt
    if a is None:
        a, dadx = b.pol.exposure(theta, b.q)
    core = (b.zeta ** 2 - 1.0) + b.zeta * (m.mu * b.dt - a * b.I + m.rho * b.J) / (m.rb * b.sI)
    return feature_sum(dadx / a * core, b.q)


def lr_score_rho(b, theta):
    """Score in rho of the same conditional law: mean a rho J, standard deviation a rhobar sqrt(I)."""
    m = b.mkt
    a, _ = b.pol.exposure(theta, b.q)
    s = a * m.rb * b.sI
    return (b.zeta * (a * b.J) / s + (b.zeta ** 2 - 1.0) * (-a * (m.rho / m.rb) * b.sI) / s).sum(axis=1)


def pathwise_dd(b, theta, idx):
    """Monitored drawdown, its pathwise theta-gradient at the realized maximizing pair, and Y."""
    m = b.mkt
    a, dadx = b.pol.exposure(theta, b.q)
    Y = cumsum0(increments(b, a))
    D, ii, jj = drawdown_pair(Y[:, idx])
    i, j = idx[ii], idx[jj]
    x = dadx * (m.mu * b.dt - a * b.I + m.rho * b.J + m.rb * b.sI * b.zeta)
    return D, -segment_sum(x, b.q, i, j), Y


def smoothed_indicator(D, gD, d, w):
    F = expit((D - d) / w)
    return F, (F * (1.0 - F) / w)[:, None] * gD


def monitored_dd(b, theta, idx):
    Y = log_wealth(b, theta)[:, idx]
    return (np.maximum.accumulate(Y, axis=1) - Y).max(axis=1)


def fd_central(b, theta, idx, d, h):
    p = len(theta)
    G = np.empty((b.n, p))
    for k in range(p):
        e = np.zeros(p)
        e[k] = h
        G[:, k] = ((monitored_dd(b, theta + e, idx) > d).astype(float)
                   - (monitored_dd(b, theta - e, idx) > d)) / (2.0 * h)
    return G


def spsa(b, theta, idx, d, h, rng):
    p = len(theta)
    delta = rng.choice([-1.0, 1.0], size=(b.n, p))
    # one Rademacher direction per path, common random numbers on the two branches
    Dp = np.empty(b.n)
    Dm = np.empty(b.n)
    for s in np.unique(delta, axis=0):
        rows = np.all(delta == s, axis=1)
        if rows.any():
            sub = subset(b, rows)
            Dp[rows] = monitored_dd(sub, theta + h * s, idx)
            Dm[rows] = monitored_dd(sub, theta - h * s, idx)
    diff = ((Dp > d).astype(float) - (Dm > d)) / (2.0 * h)
    return diff[:, None] * delta


def subset(b, rows):
    s = Batch.__new__(Batch)
    s.__dict__.update(b.__dict__)
    s.V, s.zeta, s.I, s.J, s.sI = b.V[rows], b.zeta[rows], b.I[rows], b.J[rows], b.sI[rows]
    s.q = b.q[:, rows]
    s.n = int(rows.sum())
    return s


def growth_grad(b, theta, a=None, dadx=None):
    """E[grad Y_T | factor path]: pathwise gradient of log-growth with the zeta term integrated out."""
    m = b.mkt
    if a is None:
        a, dadx = b.pol.exposure(theta, b.q)
    return feature_sum(dadx * (m.mu * b.dt - a * b.I + m.rho * b.J), b.q)


def growth_cond(b, theta, a=None):
    """E[Y_T | factor path]."""
    m = b.mkt
    if a is None:
        a, _ = b.pol.exposure(theta, b.q)
    return (m.mu * a * b.dt - 0.5 * a * a * b.I + a * m.rho * b.J).sum(axis=1)


# ------------------------------------------------------------------------------------ terminal
def terminal_factor(b, theta, h):
    """Full factor-conditional terminal shortfall probability and gradient (closed form)."""
    m = b.mkt
    a, dadx = b.pol.exposure(theta, b.q)
    mean = (m.mu * a * b.dt - 0.5 * a * a * b.I + a * m.rho * b.J).sum(axis=1)
    s = m.rb * np.sqrt((a * a * b.I).sum(axis=1))
    qv = (-h - mean) / s
    gmean = feature_sum(dadx * (m.mu * b.dt - a * b.I + m.rho * b.J), b.q)
    gs = m.rb ** 2 * feature_sum(dadx * a * b.I, b.q) / s[:, None]
    gq = -gmean / s[:, None] - qv[:, None] * gs / s[:, None]
    return ndtr(qv), (np.exp(-0.5 * qv * qv) / SQ2PI)[:, None] * gq


def terminal_cs(dec, h):
    U, A, Z = dec['U'], dec['A'], dec['Z']
    K = U.shape[1] - 1
    M = (-h - U[:, -1]) / A[:, -1]
    n = U.shape[0]
    zero = np.zeros(n, dtype=np.int64)
    last = np.full(n, K, dtype=np.int64)
    gUK = segment_sum(dec['xU'], dec['q'], zero, last)
    gAK = segment_sum(dec['xA'], dec['q'], zero, last)
    gM = (-gUK - M[:, None] * gAK) / A[:, -1][:, None]
    phi = np.exp(-0.5 * M * M) / SQ2PI
    breach = Z < M
    return dict(M=M, P=ndtr(M), breach=breach, CS=phi[:, None] * gM, MW=-(breach * Z)[:, None] * gM)


# ------------------------------------------------------------------------------------ monitoring
def bridge_lower(Y, v, d):
    """Frozen-floor bridge lower bound of P(continuous drawdown >= d | nodes); v = cell variances."""
    runmax = np.maximum.accumulate(Y, axis=1)
    node_breach = (runmax - Y).max(axis=1) >= d
    L = runmax[:, :-1] - d
    x0 = np.maximum(Y[:, :-1] - L, 0.0)
    x1 = np.maximum(Y[:, 1:] - L, 0.0)
    with np.errstate(divide='ignore'):
        logsurv = np.log1p(-np.exp(-2.0 * x0 * x1 / v)).sum(axis=1)
    return np.where(node_breach, 1.0, -np.expm1(logsurv))


def tube_upper(Y, v, d):
    """Tube upper bound of P(continuous drawdown >= d | nodes) for affine-plus-bridge cells."""
    u = np.maximum(Y[:, :-1], Y[:, 1:])
    lo = np.minimum(Y[:, :-1], Y[:, 1:])
    Mx = np.maximum.accumulate(u, axis=1)
    mn = np.minimum.accumulate(lo[:, ::-1], axis=1)[:, ::-1]
    w = np.maximum(u - mn, Mx - lo)
    s = d - w
    over = (s <= 0).any(axis=1)
    tail = 2.0 * np.exp(-np.maximum(s, 0.0) ** 2 / (2.0 * v)).sum(axis=1)
    return np.where(over, 1.0, np.minimum(1.0, tail))


def cell_variance(b, theta):
    a, _ = b.pol.exposure(theta, b.q)
    return a * a * b.I


# ------------------------------------------------------------------------------------ clock
class DrawdownClock:
    """p_D(s) = P(sup_{u<=v<=s} (X_u - X_v) >= d), X_s = W_s - s/2: spectral series (mu = -1/2)."""

    def __init__(self, d, nterms=400):
        from scipy.optimize import brentq
        ks = []
        for n in range(nterms):
            lo = (n + 0.5) * math.pi / d + 1e-12
            hi = (n + 1.0) * math.pi / d - 1e-12
            ks.append(brentq(lambda k: k * math.cos(k * d) + 0.5 * math.sin(k * d), lo, hi, xtol=1e-14))
        k = np.array(ks)
        self.d = d
        self.lam = 0.5 * (k * k + 0.25)
        self.c = 2.0 * k * math.exp(d / 2.0) * np.sin(k * d) / (2.0 * d * self.lam + 0.5)

    def p(self, s):
        s = np.asarray(s, dtype=float)
        return 1.0 - np.exp(-np.outer(s, self.lam)) @ self.c

    def dp(self, s):
        s = np.asarray(s, dtype=float)
        return np.exp(-np.outer(s, self.lam)) @ (self.c * self.lam)


def clock_gradient(b, theta, clock):
    """Exact continuous-monitoring risk and its conditional gradient for rho = 0, mu = 0."""
    a, dadx = b.pol.exposure(theta, b.q)
    AT = (a * a * b.I).sum(axis=1)
    gAT = feature_sum(2.0 * a * dadx * b.I, b.q)
    return clock.p(AT), clock.dp(AT)[:, None] * gAT


def drawdown_pde(b, s, d, T=1.0, nx=2000, nt=40000, rannacher=4):
    """Continuous drawdown risk of X_t = b t + s W_t over [0, T]: Crank-Nicolson with implicit-Euler start."""
    from scipy.linalg import solve_banded
    dx = d / nx
    dtt = T / nt
    u = np.ones(nx + 1)
    u[-1] = 0.0
    al = 0.5 * s * s / dx ** 2
    c = b / (2 * dx)
    n = nx
    lo = np.full(n, al + c)
    di = np.full(n, -2 * al)
    up = np.full(n, al - c)
    up0 = 2 * al

    def apply(v):
        w = di * v[:n]
        w[1:] += lo[1:] * v[:n - 1]
        w[:-1] += up[:-1] * v[1:n]
        w[0] += (up0 - up[0]) * v[1]
        return w

    def step(v, th):
        ab = np.zeros((3, n))
        ab[0, 1:] = -th * dtt * up[:-1]
        ab[0, 1] = -th * dtt * up0
        ab[1, :] = 1 - th * dtt * di
        ab[2, :-1] = -th * dtt * lo[1:]
        rhs = v[:n] + (1 - th) * dtt * apply(v)
        out = np.zeros(nx + 1)
        out[:n] = solve_banded((1, 1), ab, rhs)
        return out

    for k in range(nt):
        u = step(u, 1.0 if k < rannacher else 0.5)
    return 1.0 - u[0]


def summarize(G):
    G = np.asarray(G, dtype=float)
    if G.ndim == 1:
        G = G[:, None]
    n = G.shape[0]
    mean = G.mean(axis=0)
    var = G.var(axis=0, ddof=1)
    return dict(n=int(n), mean=mean.tolist(), var=var.tolist(), se=np.sqrt(var / n).tolist(),
                trvar=float(var.sum()))


# ------------------------------------------------------------------------------- pair-type mandates
# A mandate is a list of families; the breach event is the union over families of
#   ('dd', d):        Y_s - Y_t > d for some nodes s < t           (maximum drawdown)
#   ('floor', h):     Y_0 - Y_t > h for some node t > 0            (floor / shortfall from start)
#   ('roll', x, w):   Y_s - Y_t > x for some nodes s < t <= s + w  (rolling loss over at most w cells)
# On the decomposition Y = U + A Z each family is a half-line {Z < M_k}; the mandate is {Z < max_k M_k}.

def _windowed_max(S, w):
    """For each column t: max over columns s in [t-w, t] of S and its argmax (row-wise)."""
    n, m = S.shape
    pad = np.concatenate([np.full((n, w), -np.inf), S], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(pad, w + 1, axis=1)   # (n, m, w+1)
    k = np.argmax(win, axis=2)
    return np.take_along_axis(win, k[:, :, None], axis=2)[:, :, 0], np.arange(m)[None, :] - w + k


def frac_max_window(U, A, c, w, tol=1e-13, maxit=200):
    """Dinkelbach for max over s < t <= s + w of (U_s - U_t - c) / (A_t - A_s)."""
    n, m = U.shape
    r = np.arange(n)
    t0 = min(w, m - 1)
    z = (U[:, 0] - U[:, t0] - c) / (A[:, t0] - A[:, 0])
    ii = np.zeros(n, dtype=np.int64)
    jj = np.full(n, t0, dtype=np.int64)
    iters = np.zeros(n, dtype=np.int64)
    act = r.copy()
    for _ in range(maxit):
        Ua, Aa, za = U[act], A[act], z[act]
        S = Ua + za[:, None] * Aa
        wm, ws = _windowed_max(S, w)
        val = wm - S
        j = np.argmax(val, axis=1)
        ra = np.arange(act.size)
        i = ws[ra, j]
        best = val[ra, j] - c
        iters[act] += 1
        num = Ua[ra, i] - Ua[ra, j] - c
        den = Aa[ra, j] - Aa[ra, i]
        go = (best > tol * (1.0 + abs(c) + np.abs(za))) & (j > i)
        newz = np.where(go, num / np.where(den > 0, den, 1.0), za)
        go &= newz > za
        sel = act[go]
        z[sel] = newz[go]
        ii[sel] = i[go]
        jj[sel] = j[go]
        act = sel
        if act.size == 0:
            break
    return z, ii, jj, iters


def family_max(U, A, fam):
    """Endpoint M_k of one family on monitoring-node arrays U, A (column 0 is time 0)."""
    n, m = U.shape
    if fam[0] == 'dd':
        return frac_max(U, A, fam[1])
    if fam[0] == 'floor':
        ratio = (U[:, :1] - U[:, 1:] - fam[1]) / (A[:, 1:] - A[:, :1])
        j = np.argmax(ratio, axis=1) + 1
        return ratio[np.arange(n), j - 1], np.zeros(n, dtype=np.int64), j, np.ones(n, dtype=np.int64)
    if fam[0] == 'roll':
        return frac_max_window(U, A, fam[1], fam[2])
    raise ValueError(fam)


def cs_mandate(dec, mandate, idx):
    """CS and MW for a pair-type mandate; also d R / d c_k for every family threshold."""
    U, A, Z = dec['U'][:, idx], dec['A'][:, idx], dec['Z']
    n = U.shape[0]
    r = np.arange(n)
    res = [family_max(U, A, fam) for fam in mandate]
    Ms = np.stack([x[0] for x in res], axis=1)
    k = np.argmax(Ms, axis=1)
    M = Ms[r, k]
    ii = np.stack([x[1] for x in res], axis=1)[r, k]
    jj = np.stack([x[2] for x in res], axis=1)[r, k]
    i, j = idx[ii], idx[jj]
    den = dec['A'][r, j] - dec['A'][r, i]
    dUij = -segment_sum(dec['xU'], dec['q'], i, j)
    dAji = segment_sum(dec['xA'], dec['q'], i, j)
    gM = (dUij - M[:, None] * dAji) / den[:, None]
    phi = np.exp(-0.5 * M * M) / SQ2PI
    breach = Z < M
    out = dict(M=M, family=k, P=ndtr(M), breach=breach, CS=phi[:, None] * gM, MW=-(breach * Z)[:, None] * gM,
               iters=np.stack([x[3] for x in res], axis=1).sum(axis=1))
    for f in range(len(mandate)):
        out['CS_c%d' % f] = np.where(k == f, -phi / den, 0.0)
    return out


def path_losses(Y, mandate):
    """Per family: margin (loss - threshold) of a path array Y on monitoring nodes and the maximizing pair."""
    n, m = Y.shape
    r = np.arange(n)
    out = []
    for fam in mandate:
        if fam[0] == 'dd':
            D, i, j = drawdown_pair(Y)
            out.append((D - fam[1], i, j))
        elif fam[0] == 'floor':
            j = np.argmin(Y[:, 1:], axis=1) + 1
            out.append((Y[:, 0] - Y[r, j] - fam[1], np.zeros(n, dtype=np.int64), j))
        else:
            wm, ws = _windowed_max(Y, fam[2])
            loss = wm - Y
            j = np.argmax(loss, axis=1)
            out.append((loss[r, j] - fam[1], ws[r, j], j))
    return out


def mandate_breach(Y, mandate):
    return np.max(np.stack([x[0] for x in path_losses(Y, mandate)], axis=1), axis=1) > 0


def pathwise_mandate(b, theta, idx, mandate):
    """Largest family margin, its pathwise gradient at the realized active pair, and the breach indicator."""
    m = b.mkt
    a, dadx = b.pol.exposure(theta, b.q)
    Y = cumsum0(increments(b, a))
    fl = path_losses(Y[:, idx], mandate)
    marg = np.stack([x[0] for x in fl], axis=1)
    k = np.argmax(marg, axis=1)
    r = np.arange(b.n)
    i = idx[np.stack([x[1] for x in fl], axis=1)[r, k]]
    j = idx[np.stack([x[2] for x in fl], axis=1)[r, k]]
    x = dadx * (m.mu * b.dt - a * b.I + m.rho * b.J + m.rb * b.sI * b.zeta)
    return marg[r, k], -segment_sum(x, b.q, i, j), k
