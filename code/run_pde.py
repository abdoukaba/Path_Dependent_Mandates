"""Reflected-drawdown PDE surfaces of Section SM5 (constant exposure and variance, no costs).

The log-drawdown D = M - X of X_t = b t + sqrt(a^2 v) W_t, M its running maximum, is a Brownian motion
with drift -b reflected at 0.  Its survival function u(tau, x) = P(D stays below d on [0, tau] | D_0 = x)
solves  u_tau = (1/2) a^2 v u_xx - b u_x  on 0 < x < d,  u_x(tau, 0) = 0,  u(tau, d) = 0,  u(0, x) = 1,
and the breach probability over a remaining horizon tau from current drawdown x is 1 - u(tau, x).
Discretization: uniform grid, central differences, ghost-point Neumann condition at x = 0, Crank-Nicolson
in tau after `rannacher` implicit-Euler start-up steps (the initial and boundary data are incompatible at x = d).

Usage:  python -I run_pde.py          writes results/pde_surfaces.json and paper/figures/pde_{risk,gradient}.pdf
"""
import json
import os

import numpy as np
from scipy.linalg import solve_banded

HERE = os.path.dirname(os.path.abspath(__file__))
THETA, V, LAM, D, T = -0.3, 0.04, 2.0, 0.10, 1.0     # log exposure, variance, market-price parameter, limit, horizon
COARSE, FINE, RANNACHER, H_THETA = (240, 2400), (480, 9600), 2, 1e-3


def drift(theta):
    a = np.exp(theta)
    return LAM * a * V - 0.5 * a * a * V, a * a * V          # b = lambda a v - a^2 v / 2, diffusion a^2 v


def surface(theta, nx, nt, rannacher=RANNACHER):
    """Breach probability 1 - u on the grid (tau_k = k T/nt, x_j = j d/nx): array of shape (nt + 1, nx + 1)."""
    b, s2 = drift(theta)
    dx, dt = D / nx, T / nt
    al, c = 0.5 * s2 / dx ** 2, b / (2 * dx)
    n = nx                                                  # unknowns u_0..u_{nx-1}; u_nx = 0
    lo, di, up = np.full(n, al + c), np.full(n, -2 * al), np.full(n, al - c)
    up0 = 2 * al                                            # ghost point u_{-1} = u_1 (Neumann)

    def apply(v):
        w = di * v[:n]
        w[1:] += lo[1:] * v[:n - 1]
        w[:-1] += up[:-1] * v[1:n]
        w[0] += (up0 - up[0]) * v[1]
        return w

    def step(v, th):
        ab = np.zeros((3, n))
        ab[0, 1:] = -th * dt * up[:-1]
        ab[0, 1] = -th * dt * up0
        ab[1, :] = 1 - th * dt * di
        ab[2, :-1] = -th * dt * lo[1:]
        out = np.zeros(nx + 1)
        out[:n] = solve_banded((1, 1), ab, v[:n] + (1 - th) * dt * apply(v))
        return out

    u = np.ones(nx + 1)
    u[-1] = 0.0
    U = [u.copy()]
    for k in range(nt):
        u = step(u, 1.0 if k < rannacher else 0.5)
        U.append(u.copy())
    return 1.0 - np.array(U)


def main():
    Pc = surface(THETA, *COARSE)
    Pf = surface(THETA, *FINE)
    # common nodes: every 2nd space node and every 4th time node of the fine grid
    fx, ft = FINE[0] // COARSE[0], FINE[1] // COARSE[1]
    E = np.abs(Pf[::ft, ::fx] - Pc)
    err = float(E.max())                                    # attained next to the incompatible corner (tau = 0, x = d)
    k1, k5 = int(round(0.01 * COARSE[1] / T)), int(round(0.05 * COARSE[1] / T))
    err_001, err_005, err_T = float(E[k1:].max()), float(E[k5:].max()), float(E[-1].max())
    G = (surface(THETA + H_THETA, *COARSE) - surface(THETA - H_THETA, *COARSE)) / (2 * H_THETA)
    out = dict(theta=THETA, variance=V, market_price_parameter=LAM, threshold=D, horizon=T,
               coarse_nx=COARSE[0], coarse_nt=COARSE[1], fine_nx=FINE[0], fine_nt=FINE[1], rannacher_steps=RANNACHER,
               max_surface_refinement_error=err, max_refinement_error_tau_ge_001=err_001,
               max_refinement_error_tau_ge_005=err_005, max_refinement_error_at_T=err_T, terminal_risk=float(Pc[-1, 0]), terminal_risk_fine=float(Pf[-1, 0]),
               gradient_step=H_THETA, terminal_gradient=float(G[-1, 0]), max_gradient=float(G.max()),
               scope='constant exposure, no costs, reflected drawdown; numerical diagnostic')
    with open(os.path.join(HERE, '..', 'results', 'pde_surfaces_check.json' if os.environ.get('PDE_CHECK') else 'pde_surfaces.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    if os.environ.get('PDE_CHECK'):
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tau = np.linspace(0, T, COARSE[1] + 1)[::20]
    x = np.linspace(0, D, COARSE[0] + 1)
    X, TAU = np.meshgrid(x, tau)
    for name, Z, title, lab in (('pde_risk', Pc[::20], 'Drawdown breach probability', 'Breach probability'),
                                ('pde_gradient', G[::20], 'Sensitivity to log exposure', 'Derivative')):
        fig = plt.figure(figsize=(6.4, 4.8))
        ax = fig.add_subplot(projection='3d')
        sf = ax.plot_surface(X, TAU, Z, cmap='viridis', linewidth=0, antialiased=True)
        ax.set_xlabel('Current log drawdown'); ax.set_ylabel('Remaining horizon'); ax.set_title(title)
        ax.view_init(elev=25, azim=-130)
        fig.colorbar(sf, ax=ax, shrink=0.6, pad=0.1, label=lab)
        os.makedirs(os.path.join(HERE, '..', 'paper', 'figures'), exist_ok=True)
        fig.savefig(os.path.join(HERE, '..', 'paper', 'figures', name + '.pdf'), bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    main()
