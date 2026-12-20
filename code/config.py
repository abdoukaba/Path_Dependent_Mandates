"""Common configuration of all experiments (base market, policy class, mandate, seeds)."""
import json
import os
import numpy as np
import rmlib as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')

MARKET = R.Market(kappa=3.0, vbar=0.04, omega=0.4, v0=0.04, rho=-0.7, mu=0.05, T=1.0)
POLICY = R.Policy(amin=0.1, amax=2.0, lam_f=12.0, lam_s=2.0, vref=0.04, scale=0.04)
K = 256                 # simulation and monitoring grid (daily)
D_LIMIT = 0.20          # log-drawdown limit d
ALPHA = 0.10            # risk budget
H_TERMINAL = 0.15       # terminal shortfall threshold
SHAPE = np.array([-1.0, -0.5, 0.0])     # reference (theta_1, theta_2, theta_3)
THETA0_GUESS = -1.05
EPS = 0.1               # regularized direction


def path(name):
    return os.path.join(RESULTS, name)


def save(name, obj):
    with open(path(name), 'w') as f:
        json.dump(obj, f, indent=1)


def load(name):
    with open(path(name)) as f:
        return json.load(f)


def calibrate_intercept(batches, shape, target, d, idx, theta0=THETA0_GUESS, kind='e0', tol=1e-7, maxit=20):
    """Solve mean_n Phi(M_theta) = target for the intercept by Newton's method with the CS derivative
    (common random numbers on fixed batches).  Returns theta0, risk, d risk / d theta0."""
    th0 = theta0
    for _ in range(maxit):
        th = np.concatenate([[th0], shape])
        P = 0.0
        g = 0.0
        n = 0
        for b in batches:
            cs = R.cs_samples(R.decompose(b, th, R.direction(b, kind)), d, idx)
            P += cs['P'].sum()
            g += cs['CS'][:, 0].sum()
            n += b.n
        P /= n
        g /= n
        step = (P - target) / g
        th0 -= np.clip(step, -0.5, 0.5)
        if abs(step) < tol:
            break
    return th0, P, g
