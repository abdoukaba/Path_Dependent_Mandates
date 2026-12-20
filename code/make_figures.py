"""Figures of the paper (PDF) from results/*.json.  usage: python -I make_figures.py [results_dir] [paper_dir]"""
import json
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'results')
PAP = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), 'paper')
FIG = os.path.join(PAP, 'figures')
os.makedirs(FIG, exist_ok=True)

# validated categorical palette (light mode), fixed order
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
MARKERS = ['o', 's', '^', 'D', 'v', 'P']
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.linewidth': 0.6, 'lines.linewidth': 1.6, 'lines.markersize': 4.5,
                     'legend.frameon': False, 'font.family': 'serif', 'mathtext.fontset': 'cm',
                     'axes.spines.top': False, 'axes.spines.right': False})


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def grid_style(ax):
    ax.grid(True, which='major', color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def slope_line(ax, x, y0, s, label, above=False):
    xx = np.array([x[0], x[-1]], dtype=float)
    ax.plot(xx, y0 * (xx / xx[0]) ** s, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    xm = xx[0] ** 0.3 * xx[-1] ** 0.7
    ax.text(xm, (1.35 if above else 0.72) * y0 * (xm / xx[0]) ** s, label, color=INK2,
            va='bottom' if above else 'top', ha='left', fontsize=7.5)


def fig_monitoring():
    a, b, c = (load('e4_monitoring_%s.json' % x) for x in 'abc')
    if a is None or b is None or c is None:
        return
    grids = np.array([16, 32, 64, 128, 256, 512, 1024, 2048])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8))
    eP = np.array([-a['e0_%d_dP' % m]['mean'][0] for m in grids])
    sP = np.array([a['e0_%d_dP' % m]['se'][0] for m in grids])
    dPb = np.array([b['eps_%d_diffP' % m]['mean'][0] for m in grids[1:]])
    ax = axs[0]
    ax.errorbar(grids, eP, yerr=1.96 * sP, color=SERIES[0], marker=MARKERS[0], capsize=0, label=r'$\rho=0$: error vs. exact')
    ax.plot(grids[1:], dPb, color=SERIES[1], marker=MARKERS[1], label=r'$\rho=-0.7$: successive diff.')
    slope_line(ax, grids[1:], dPb[0] * 0.55, -0.5, r'$m^{-1/2}$')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlabel('monitoring intervals $m$')
    ax.set_title('(a) risk', loc='left', fontsize=8.5, color=INK)
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(x) for x in sorted(lab, key=lambda s: 0 if s.startswith(r'$\rho=0$') else 1)]
    shared = ([h[i] for i in order], [lab[i] for i in order])
    grid_style(ax)
    eG = np.array([-a['e0_%d_dG' % m]['mean'][0] for m in grids])
    sG = np.array([a['e0_%d_dG' % m]['se'][0] for m in grids])
    dGb = np.array([b['eps_%d_diffG' % m]['mean'][0] for m in grids[1:]])
    ax = axs[1]
    ax.errorbar(grids, eG, yerr=1.96 * sG, color=SERIES[0], marker=MARKERS[0], capsize=0, label=r'$\rho=0$: error vs. exact')
    ax.plot(grids[1:], dGb, color=SERIES[1], marker=MARKERS[1], label=r'$\rho=-0.7$: successive diff.')
    slope_line(ax, grids[1:], dGb[0] * 0.55, -0.5, r'$m^{-1/2}$')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlabel('monitoring intervals $m$')
    ax.set_title(r'(b) gradient, $\theta_0$-component', loc='left', fontsize=8.5, color=INK)
    grid_style(ax)
    Ks = np.array([64, 128, 256, 512, 1024])
    eK = np.array([abs(c['K%d_dP' % K]['mean'][0]) for K in Ks])
    sK = np.array([c['K%d_dP' % K]['se'][0] for K in Ks])
    eKg = np.array([abs(c['K%d_dG' % K]['mean'][0]) for K in Ks])
    ax = axs[2]
    ax.errorbar(Ks, eK, yerr=1.96 * sK, color=SERIES[2], marker=MARKERS[2], capsize=0, label='risk')
    ax.plot(Ks, eKg, color=SERIES[3], marker=MARKERS[3], label=r'gradient, $\theta_0$')
    slope_line(ax, Ks, eK[0] * 1.6, -1.0, r'$K^{-1}$', above=True)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlabel('simulation cells $K$')
    ax.set_title('(c) factor discretization', loc='left', fontsize=8.5, color=INK)
    ax.legend(loc='lower left', fontsize=7)
    grid_style(ax)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.1, 1, 1))
    fig.legend(*shared, loc='lower left', bbox_to_anchor=(0.06, 0.0), ncol=2, fontsize=7.5)
    fig.savefig(os.path.join(FIG, 'fig_monitoring.pdf'))
    plt.close(fig)


def fig_learning():
    T = load('e2_eval.json')
    tr = load('e2_train.json')
    if T is None or tr is None:
        return
    rows = T['rows']
    go = [r for r in rows if r['method'] == 'oracle'][0]['calibrated']['growth']
    methods = ['CS', 'CSind', 'LR', 'SM', 'FD', 'SPSA']
    names = dict(CS='CS', CSind='CS, indicator risk', LR='LR', SM='SM', FD='FD', SPSA='SPSA')
    budgets = sorted(set(r['iters'] for r in rows if r['method'] in methods))
    vs = {}
    for r in tr['runs']:
        for k, v in r['checkpoints'].items():
            vs.setdefault(int(k), []).append(v['virtual_seconds'])
    xs = np.array([np.mean(vs[B]) for B in budgets])
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for i, m in enumerate(methods):
        mean, err = [], []
        for B in budgets:
            g = np.array([1e4 * (go - r['calibrated']['growth']) for r in rows if r['method'] == m and r['iters'] == B])
            mean.append(g.mean())
            err.append(1.96 * g.std(ddof=1) / math.sqrt(len(g)))
        jitter = xs * (1 + 0.035 * (i - 2.5))
        ax.errorbar(jitter, mean, yerr=err, color=SERIES[i], marker=MARKERS[i], capsize=0, label=names[m])
    ax.set_xscale('log')
    ax.set_xlabel('virtual training budget per run (seconds)')
    ax.set_ylabel('regret at equal risk (bp)')
    ax.set_yscale('log')
    ax.legend(ncol=2, fontsize=7, loc='upper right')
    grid_style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_learning.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    fig_monitoring()
    fig_learning()
    print('figures written to', FIG)
