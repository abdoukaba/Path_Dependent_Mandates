"""Generate the LaTeX tables, the in-text numbers (paper/numbers.tex) and the figures from results/*.json.

usage: python -I make_tables.py [results_dir] [paper_dir]"""
import json
import math
import os
import sys
import numpy as np
from scipy.stats import t as student_t, norm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'results')
PAP = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), 'paper')
NUM = {}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def write(name, text):
    os.makedirs(PAP, exist_ok=True)
    with open(os.path.join(PAP, name), 'w', encoding='utf-8') as f:
        f.write(text)


def num(key, value):
    NUM[key] = value


def f(x, d=4):
    return ('%.' + str(d) + 'f') % x


def sci(x, d=2):
    if x == 0:
        return '0'
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if -2 <= e <= 3:
        return ('%.' + str(max(0, d - e)) + 'f') % x if e < d else '%.0f' % x
    return r'%s\times10^{%d}' % (('%.' + str(d - 1) + 'f') % m, e)


def g3(x):
    """Three significant digits, plain notation when reasonable."""
    if x == 0:
        return '0'
    e = int(math.floor(math.log10(abs(x))))
    if e >= 3:
        return '%.0f' % x
    if e >= 0:
        return ('%.' + str(2 - e) + 'f') % x
    if e >= -3:
        return ('%.' + str(2 - e) + 'f') % x
    return r'%.2f\times10^{%d}' % (x / 10 ** e, e)


# ------------------------------------------------------------------------------------------- E1
E1_DD_ROWS = [('CS_star', r'CS, $e^*$', 'cs_star'), ('CS_e0', r'CS, $e_0$', 'cs_e0'), ('CS_eps', r'CS, $e_\varepsilon$', 'cs_eps'),
              ('MW_star', r'MW, $e^*$', 'cs_star'), ('MW_e0', r'MW, $e_0$', 'cs_e0'), ('MW_eps', r'MW, $e_\varepsilon$', 'cs_eps'),
              ('LR', 'LR', 'lr'),
              ('SM_0.002', r'SM, $w=0.002$', 'sm'), ('SM_0.01', r'SM, $w=0.01$', 'sm'), ('SM_0.03', r'SM, $w=0.03$', 'sm'),
              ('FD_0.03', r'FD, $h=0.03$', 'fd'), ('FD_0.1', r'FD, $h=0.1$', 'fd'), ('FD_0.3', r'FD, $h=0.3$', 'fd'),
              ('SPSA_0.03', r'SPSA, $h=0.03$', 'spsa'), ('SPSA_0.1', r'SPSA, $h=0.1$', 'spsa'), ('SPSA_0.3', r'SPSA, $h=0.3$', 'spsa')]
E1_T_ROWS = [('FACTOR', r'$G_{\F^V}$', 'term_factor'), ('CS_star', r'CS, $e^*$', 'cs_star_t'), ('CS_e0', r'CS, $e_0$', 'term_cs'),
             ('MW_star', r'MW, $e^*$', 'cs_star_t'), ('MW_e0', r'MW, $e_0$', 'term_cs'), ('LR', 'LR', 'term_lr'),
             ('SM_0.002', r'SM, $w=0.002$', 'sm_t'), ('SM_0.01', r'SM, $w=0.01$', 'sm_t'), ('SM_0.03', r'SM, $w=0.03$', 'sm_t'),
             ('FD_0.03', r'FD, $h=0.03$', 'fd_t'), ('FD_0.1', r'FD, $h=0.1$', 'fd_t'), ('FD_0.3', r'FD, $h=0.3$', 'fd_t')]
UNBIASED = ('CS', 'MW', 'LR', 'FACTOR')


def e1_cost(costs, key):
    c = costs['sim']
    if key == 'cs_star_t':          # loading-adapted direction for the terminal mandate: decomposition + one ratio
        return c + costs['term_cs'] + (costs['cs_star'] - costs['cs_e0'])
    if key == 'sm_t':               # pathwise terminal gradient: as the drawdown version without the pair search
        return c + costs['sm']
    if key == 'fd_t':
        return c + costs['fd']
    return c + costs[key]


def e1_table(block, ref, rows, costs, label_ref):
    ref_mean = np.array(ref['mean'])
    ref_se = np.array(ref['se'])
    base = None
    out = []
    for key, name, ckey in rows:
        r = block[key]
        mean, se, var = np.array(r['mean']), np.array(r['se']), np.array(r['var'])
        trv = var.sum()
        cost = e1_cost(costs, ckey)
        unb = key.split('_')[0] in UNBIASED
        bias = mean - ref_mean
        bse = np.sqrt(se ** 2 + ref_se ** 2)
        zmax = np.max(np.abs(bias / bse))
        # squared bias corrected for the Monte Carlo noise of both means
        b2 = max(0.0, float((bias ** 2).sum() - (se ** 2 + ref_se ** 2).sum()))
        bnorm = math.sqrt(b2)
        rmse = math.sqrt((0.0 if unb else b2) + trv * cost / 1e6)
        if base is None:
            base = trv * cost
        out.append(dict(key=key, name=name, mean=mean, se=se, trv=trv, cost=cost, unb=unb, bias=bnorm, zmax=zmax,
                        eff=base / (trv * cost), rmse=rmse))
    return out


def e1():
    E = load('e1_estimators.json')
    costs = load('costs.json')
    if E is None:
        return
    # Reference along the endpoint direction e0 (second moment covered by Corollary 4.6 for every nu > 1),
    # recomputed on the same 2,000,000 reference paths (results/rev_ref.json); see run_rev.py ref.
    Rf = load('rev_ref.json')
    if Rf is not None:
        E['ref_drawdown'] = dict(n=Rf['n'], mean=Rf['e0']['mean'], se=Rf['e0']['se'], var=Rf['e0']['var'],
                                 trvar=float(sum(Rf['e0']['var'])))
    rd = e1_table(E['drawdown'], E['ref_drawdown'], E1_DD_ROWS, costs, 'dd')
    rt = e1_table(E['terminal'], E['ref_terminal'], E1_T_ROWS, costs, 'term')
    for tag, rows, ref in (('dd', rd, E['ref_drawdown']), ('term', rt, E['ref_terminal'])):
        lines = []
        for r in rows:
            bias = '---' if r['unb'] else ('n.d.' if r['bias'] == 0 else '$%s$' % g3(r['bias']))
            z = '%.1f' % r['zmax']
            lines.append('%s & $%s$ & %s & %s & %.0f & $%s$ & $%s$\\\\' % (
                r['name'], g3(r['trv']), bias, z, r['cost'], g3(r['eff']), g3(r['rmse'])))
            breaks = ('CS_eps', 'MW_eps', 'LR', 'SM_0.03', 'FD_0.3') if tag == 'dd' else ('FACTOR', 'CS_e0', 'MW_e0', 'LR', 'SM_0.03')
            if r['key'] in breaks:
                lines.append('\\midrule')
        write('tab_e1_%s.tex' % tag, '\n'.join(lines) + '\n')
        m = np.array(ref['mean'])
        s = np.array(ref['se'])
        for k in range(4):
            num('Eone%sRef%s' % (tag.capitalize(), 'abcd'[k]), f(m[k], 4))
            num('Eone%sRefSe%s' % (tag.capitalize(), 'abcd'[k]), f(s[k], 4))
    R = {r['key']: r for r in rd}
    T = {r['key']: r for r in rt}
    P = E['ref_aux']['P']
    num('EoneRisk', f(P['mean'][0], 4))
    num('EoneRiskSe', f(P['se'][0], 4))
    num('EoneRiskT', f(E['ref_aux']['PT']['mean'][0], 4))
    num('EoneNcmp', '{:,}'.format(E['n_cmp']).replace(',', '{,}'))
    num('EoneNref', '{:,}'.format(E['n_ref']).replace(',', '{,}'))
    num('EoneIters', '%.2f' % E['drawdown']['_iters']['mean'][0])
    num('EoneAbsM', '%.2f' % E['drawdown']['_absM']['mean'][0])
    num('EoneMWratioStar', '%.0f' % (R['MW_star']['trv'] / R['CS_star']['trv']))
    num('EoneMWratioZero', '%.0f' % (R['MW_e0']['trv'] / R['CS_e0']['trv']))
    num('EoneLRratio', '%.0f' % (R['LR']['trv'] / R['CS_star']['trv']))
    num('EoneLReff', g3(1 / R['LR']['eff']))
    best_b = min((r for r in rd if not r['unb']), key=lambda r: r['rmse'])
    num('EoneBestBiased', best_b['name'])
    num('EoneBestBiasedRmse', g3(best_b['rmse']))
    num('EoneCSRmse', g3(R['CS_star']['rmse']))
    num('EoneRmseRatio', '%.1f' % (best_b['rmse'] / R['CS_star']['rmse']))
    num('EoneFDRmseRatio', '%.1f' % (min(R[k]['rmse'] for k in ('FD_0.03', 'FD_0.1', 'FD_0.3')) / R['CS_star']['rmse']))
    num('EoneSPSARmseRatio', '%.1f' % (min(R[k]['rmse'] for k in ('SPSA_0.03', 'SPSA_0.1', 'SPSA_0.3')) / R['CS_star']['rmse']))
    num('EoneLRRmseRatio', '%.0f' % (R['LR']['rmse'] / R['CS_star']['rmse']))
    num('EoneSMbias', g3(R['SM_0.01']['bias']))
    num('EoneSMbiasPct', '%.0f' % (100 * R['SM_0.01']['bias'] / float(np.sqrt((np.array(E['ref_drawdown']['mean']) ** 2).sum()))))
    num('EoneSMwideBias', g3(R['SM_0.03']['bias']))
    num('EoneSMwideEff', '%.2f' % R['SM_0.03']['eff'])
    num('EoneSMwideRmseRatio', '%.1f' % (R['SM_0.03']['rmse'] / R['CS_star']['rmse']))
    zmax_unb = max(r['zmax'] for r in rd + rt if r['unb'])
    num('EoneZmaxUnbiased', '%.1f' % zmax_unb)
    num('EoneCSzeroEff', '%.2f' % R['CS_e0']['eff'])
    num('EoneCSepsEff', '%.2f' % R['CS_eps']['eff'])
    num('EoneTermMWratio', '%.0f' % (T['MW_e0']['trv'] / T['CS_e0']['trv']))
    num('EoneTermLRratio', '%.0f' % (T['LR']['trv'] / T['CS_e0']['trv']))
    num('EoneTermCSFactor', '%.2f' % (T['CS_star']['trv'] / T['FACTOR']['trv']))
    num('EoneTermCSzeroFactor', '%.2f' % (T['CS_e0']['trv'] / T['FACTOR']['trv']))
    # per-component supplement table
    lines = []
    for tag, rows, ref in (('drawdown', rd, E['ref_drawdown']), ('terminal', rt, E['ref_terminal'])):
        lines.append('\\multicolumn{5}{l}{\\emph{%s mandate}}\\\\' % ('Monitored drawdown' if tag == 'drawdown' else 'Terminal shortfall'))
        lines.append('reference & ' + ' & '.join('%s (%s)' % (f(ref['mean'][k], 4), f(ref['se'][k], 4)) for k in range(4)) + '\\\\')
        for r in rows:
            lines.append(r['name'] + ' & ' + ' & '.join('%s (%s)' % (f(r['mean'][k], 4), f(r['se'][k], 4)) for k in range(4)) + '\\\\')
        lines.append('\\midrule')
    write('tab_e1_comp.tex', '\n'.join(lines[:-1]) + '\n')
    lines = []
    for KK in ('64', '256', '1024'):
        b = E['vsK'][KK]
        lines.append('%s & %s & $%s$ & $%s$ & $%s$ & $%s$ & $%s$ & $%s$\\\\' % (
            KK, f(b['P']['mean'][0], 3), g3(b['LR']['trvar']), g3(b['LR']['trvar'] / int(KK)), g3(b['CS_e0']['trvar']),
            g3(b['CS_eps']['trvar']), g3(b['CS_star']['trvar']), g3(b['MW_e0']['trvar'])))
    write('tab_e1_vsK.tex', '\n'.join(lines) + '\n')
    num('EoneLRperK', g3(E['vsK']['1024']['LR']['trvar'] / 1024))
    return rd, rt


# ------------------------------------------------------------------------------------------- E4
def e4():
    a, b, c, d = (load('e4_monitoring_%s.json' % x) for x in 'abcd')
    if a is None:
        return
    grids = (16, 32, 64, 128, 256, 512, 1024, 2048)
    lines = []
    for m in grids:
        P, dP = a['e0_%d_P' % m], a['e0_%d_dP' % m]
        G, dG = a['e0_%d_G' % m], a['e0_%d_dG' % m]
        Ge = a['eps_%d_G' % m]
        lines.append('%d & %s & %s (%s) & %s & %s (%s) & %s & %s & %.2f\\\\' % (
            m, f(P['mean'][0], 4), f(dP['mean'][0], 4), f(dP['se'][0], 4), f(G['mean'][0], 4), f(dG['mean'][0], 4),
            f(dG['se'][0], 4), f(G['trvar'], 4), f(Ge['trvar'], 4), a['iters_%d' % m]['mean'][0]))
    write('tab_e4_clock.tex', '\n'.join(lines) + '\n')
    num('EfourClockP', f(a['clock_P']['mean'][0], 4))
    num('EfourClockPse', f(a['clock_P']['se'][0], 4))
    num('EfourClockG', f(a['clock_G']['mean'][0], 4))
    num('EfourClockGse', f(a['clock_G']['se'][0], 4))
    num('EfourClockTrvar', f(a['clock_G']['trvar'], 4))
    # empirical rates: slope of log|error| on log mesh over the four finest grids
    mesh = np.array([1.0 / m for m in grids])
    eP = np.array([abs(a['e0_%d_dP' % m]['mean'][0]) for m in grids])
    eG = np.array([abs(a['e0_%d_dG' % m]['mean'][0]) for m in grids])
    sP = np.polyfit(np.log(mesh[3:]), np.log(eP[3:]), 1)[0]
    sG = np.polyfit(np.log(mesh[3:]), np.log(eG[3:]), 1)[0]
    num('EfourRateP', '%.2f' % sP)
    num('EfourRateG', '%.2f' % sG)
    lines = []
    for m in grids:
        P, G, Ge = b['e0_%d_P' % m], b['e0_%d_G' % m], b['eps_%d_G' % m]
        diff = ''
        if m > 16:
            dP, dG = b['eps_%d_diffP' % m], b['eps_%d_diffG' % m]
            diff = '%s (%s) & %s (%s)' % (f(dP['mean'][0], 4), f(dP['se'][0], 4), f(dG['mean'][0], 4), f(dG['se'][0], 4))
        else:
            diff = '--- & ---'
        lines.append('%d & %s (%s) & %s (%s) & %s & %s & %s\\\\' % (
            m, f(P['mean'][0], 4), f(P['se'][0], 4), f(G['mean'][0], 4), f(G['se'][0], 4), diff, f(G['trvar'], 4), f(Ge['trvar'], 4)))
    write('tab_e4_base.tex', '\n'.join(lines) + '\n')
    num('EfourBridge', f(b['bridge']['mean'][0], 4))
    num('EfourBridgeSe', f(b['bridge']['se'][0], 4))
    num('EfourTube', f(b['tube']['mean'][0], 4))
    num('EfourTubeSe', f(b['tube']['se'][0], 4))
    num('EfourGridFine', f(b['e0_2048_P']['mean'][0], 4))
    num('EfourGridDaily', f(b['e0_256_P']['mean'][0], 4))
    lines = []
    for K in (64, 128, 256, 512, 1024, 2048):
        P, G, dP, dG = c['K%d_P' % K], c['K%d_G' % K], c['K%d_dP' % K], c['K%d_dG' % K]
        lines.append('%d & %s & %s (%s) & %s & %s (%s) & %s (%s)\\\\' % (
            K, f(P['mean'][0], 4), f(dP['mean'][0], 5), f(dP['se'][0], 5), f(G['mean'][0], 4), f(dG['mean'][0], 4),
            f(dG['se'][0], 4), f(dG['mean'][1], 4), f(dG['se'][1], 4)))
    write('tab_e4_disc.tex', '\n'.join(lines) + '\n')
    Ks = np.array([64, 128, 256, 512])
    ed = np.array([abs(c['K%d_dP' % K]['mean'][0]) for K in Ks])
    num('EfourDiscRate', '%.2f' % (-np.polyfit(np.log(Ks), np.log(ed), 1)[0]))
    eps_rows = []
    for e in ('0', '0.03', '0.1', '0.3', '1'):
        eps_rows.append((e, d['eps%s_G' % e]['trvar']))
    num('EfourEpsZero', f(eps_rows[0][1], 3))
    num('EfourEpsTenth', f(eps_rows[2][1], 3))
    num('EfourEpsOne', f(eps_rows[4][1], 3))
    write('tab_e4_eps.tex', ' & '.join('%s' % e for e, _ in eps_rows) + '\\\\\n' +
          ' & '.join(f(v, 4) for _, v in eps_rows) + '\\\\\n')
    return a, b, c


# ------------------------------------------------------------------------------------------- E5
def e5():
    E = load('e5_brackets.json')
    if E is None:
        return
    c = E['const']
    lines = []
    for m in c['grids']:
        r = c['res']
        cell = lambda k: '%s (%s)' % (f(r[k]['mean'][0], 4), f(r[k]['se'][0], 4))  # noqa: E731
        lines.append('%d & %s & %s & %s\\\\' % (m, cell('grid_%d' % m), cell('bridge_%d' % m), cell('tube_%d' % m)))
    write('tab_e5_const.tex', '\n'.join(lines) + '\n')
    num('EfiveD', f(c['d'], 4))
    num('EfivePDE', f(c['pde'][1], 4))
    num('EfivePDEdiff', sci(abs(c['pde'][1] - c['pde'][0]), 1))
    num('EfiveA', '%.2f' % c['a'])
    num('EfiveVol', f(c['vol'], 3))
    num('EfiveDrift', f(c['drift'], 4))
    h = E['heston']
    lines = []
    for K in h['grids']:
        r = h['res']
        lines.append('%d & %s (%s) & %s (%s) & %s (%s) & %s (%s)\\\\' % (
            K, f(r['grid_%d' % K]['mean'][0], 4), f(r['grid_%d' % K]['se'][0], 4), f(r['gridcs_%d' % K]['mean'][0], 4),
            f(r['gridcs_%d' % K]['se'][0], 4), f(r['bridge_%d' % K]['mean'][0], 4), f(r['bridge_%d' % K]['se'][0], 4),
            f(r['tube_%d' % K]['mean'][0], 4), f(r['tube_%d' % K]['se'][0], 4)))
    write('tab_e5_heston.tex', '\n'.join(lines) + '\n')
    r = h['res']
    num('EfiveHestonBridgeDaily', f(r['bridge_256']['mean'][0], 4))
    num('EfiveHestonTubeDaily', f(r['tube_256']['mean'][0], 4))
    num('EfiveHestonBridgeFine', f(r['bridge_2048']['mean'][0], 4))
    num('EfiveHestonTubeFine', f(r['tube_2048']['mean'][0], 4))
    return E


def costs_table():
    c = load('costs.json')
    if c is None:
        return
    names = [('sim', 'simulation of one path (variance nodes, innovations, features)'),
             ('cs_e0', r'CS and MW, endpoint direction'), ('cs_eps', r'CS and MW, regularized direction'),
             ('cs_star', r'CS and MW, loading-adapted direction'), ('lr', 'likelihood ratio (path, drawdown, score)'),
             ('sm', 'smoothed indicator (path, drawdown pair, pathwise gradient)'),
             ('fd', r'central finite differences, all four coordinates (eight extra paths)'),
             ('spsa', 'simultaneous perturbation (two extra paths)'), ('term_factor', 'terminal shortfall, factor conditioning'),
             ('term_cs', r'terminal shortfall, CS and MW (endpoint direction)'), ('term_lr', 'terminal shortfall, likelihood ratio'),
             ('brackets', 'frozen-floor and tube statistics')]
    lines = ['%s & %.1f\\\\' % (n, c[k]) for k, n in names]
    lines.append('\\midrule')
    for m in ('CS', 'CSind', 'LR', 'SM', 'FD', 'SPSA'):
        lines.append('learning iteration, %s (including growth gradient) & %.1f\\\\' % (
            {'CSind': 'CS with indicator risk'}.get(m, m), c['learn_' + m]))
    write('tab_costs.tex', '\n'.join(lines) + '\n')
    pr = c['_protocol']
    num('CostPython', pr['python'])
    num('CostNumpy', pr['numpy'])
    num('CostSim', '%.0f' % c['sim'])


def calibration():
    c = load('calibration.json')
    if c is None:
        return
    num('CalThetaStar', '%.4f' % c['theta'][0])
    num('CalRiskSe', '%.4f' % c['history'][-1]['risk_se'])
    num('CalN', '{:,}'.format(c['n']).replace(',', '{,}'))


def main():
    num('ReproHours', 'seven')
    calibration()
    costs_table()
    e1()
    e4()
    e5()
    if os.path.exists(os.path.join(HERE, 'make_tables_e23.py')):
        import importlib.util
        spec = importlib.util.spec_from_file_location('mt23', os.path.join(HERE, 'make_tables_e23.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.run(load, write, num, f, g3, sci, PAP)
    if os.path.exists(os.path.join(HERE, 'make_tables_rev.py')):
        import importlib.util
        spec = importlib.util.spec_from_file_location('mtrev', os.path.join(HERE, 'make_tables_rev.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.run(load, write, num, f, g3, sci, PAP)
    if os.path.exists(os.path.join(HERE, 'make_tables_rev2.py')):
        import importlib.util
        spec = importlib.util.spec_from_file_location('mtrev2', os.path.join(HERE, 'make_tables_rev2.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.run(load, write, num, f, g3, sci, PAP)
    import glob
    import re
    used = set()
    for fn in glob.glob(os.path.join(PAP, '*.tex')):
        if os.path.basename(fn) == 'numbers.tex':
            continue
        used |= set(re.findall(r'\\((?:Eone|Etwo|Ethree|Efour|Efive|Esix|Erev|ErevTwo|Cal|Cost|Repro)[A-Za-z]+)', open(fn, encoding='utf-8').read()))
    missing = sorted(used - set(NUM))
    if missing:
        print('WARNING: %d numbers without results, typeset as ??: %s' % (len(missing), ' '.join(missing)))
    lines = ['%% Generated by code/make_tables.py from results/*.json; do not edit.']
    for k in sorted(NUM):
        lines.append('\\newcommand{\\%s}{%s}' % (k, NUM[k]))
    for k in missing:
        lines.append('\\newcommand{\\%s}{\\textbf{??}}' % k)
    write('numbers.tex', '\n'.join(lines) + '\n')
    print('wrote %d numbers' % len(NUM))


if __name__ == '__main__':
    main()
