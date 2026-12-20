"""Tables and numbers of the robustness checks and the certification pipeline (results/rev2_*.json, produced by run_rev2.py)."""
import math

SWEEP = [('base', '$0.1$', '$-0.7$', '$1.5$'), ('amin_0.02', '$0.02$', '$-0.7$', '$1.5$'),
         ('amin_0.005', '$0.005$', '$-0.7$', '$1.5$'), ('rho_-0.5', '$0.1$', '$-0.5$', '$1.5$'),
         ('rho_-0.9', '$0.1$', '$-0.9$', '$1.5$'), ('rho_-0.97', '$0.1$', '$-0.97$', '$1.5$')]


def run(load, write, num, f, g3, sci, PAP):
    S = load('rev2_sweep.json')
    Nu = load('rev2_nu.json')
    lines = []
    rows = []
    if S is not None:
        for key, am, rh, nu in SWEEP:
            c = S['configs'][key]
            rows.append((am, rh, nu, c['theta'][0], c['est']))
    if Nu is not None:
        rows.append(('$0.1$', '$-0.7$', '$3.84$', Nu['theta'][0], Nu['est']))
    for am, rh, nu, th0, e in rows:
        cs = e['CS_e0']['trvar']
        lines.append('%s & %s & %s & $%.3f$ & $%s$ & $%.2f$ & $%.2f$ & $%.1f$ & $%.0f$ & $%.2f$\\\\' % (
            am, rh, nu, th0, g3(cs), e['CS_eps']['trvar'] / cs, e['CS_star']['trvar'] / cs,
            e['MW_e0']['trvar'] / cs, e['LR']['trvar'] / cs, e['_iters']['mean'][0]))
    if lines:
        write('tab_rev2_robust.tex', '\n'.join(lines) + '\n')
    if S is not None:
        C = S['configs']
        b = C['base']['est']['CS_e0']['trvar']
        num('ErevTwoFloorRatio', '%.1f' % (C['amin_0.005']['est']['CS_e0']['trvar'] / b))
        num('ErevTwoRhoRatio', '%.1f' % (C['rho_-0.97']['est']['CS_e0']['trvar'] / b))
        num('ErevTwoRhoMW', '%.0f' % (C['rho_-0.97']['est']['MW_e0']['trvar'] / C['rho_-0.97']['est']['CS_e0']['trvar']))
        num('ErevTwoStarMax', '%.2f' % max(c['est']['CS_star']['trvar'] / c['est']['CS_e0']['trvar'] for c in C.values()))
        num('ErevTwoMinExp', '%.2f' % min(c['est']['_mina']['mean'][0] for c in C.values()))
        num('ErevTwoEpsMax', '%.2f' % max(c['est']['CS_eps']['trvar'] / c['est']['CS_e0']['trvar'] for c in C.values()))
    if Nu is not None:
        e = Nu['est']
        num('ErevTwoNuThetaStar', '%.4f' % Nu['theta'][0])
        num('ErevTwoNuRefN', '{:,}'.format(Nu['ref']['n']).replace(',', '{,}'))
        num('ErevTwoNuN', '{:,}'.format(e['CS_e0']['n']).replace(',', '{,}'))
        num('ErevTwoNuMaxZ', '%.1f' % max(e[k]['maxz'] for k in ('CS_e0', 'CS_eps', 'CS_star', 'MW_e0', 'MW_star', 'LR')))
        r = Nu['rmse1s']
        smb = min((k for k in r if k.startswith('SM')), key=lambda k: r[k])
        fdb = min((k for k in r if k.startswith('FD')), key=lambda k: r[k])
        num('ErevTwoNuSMratio', '%.1f' % (r[smb] / r['CS_e0']))
        num('ErevTwoNuFDratio', '%.1f' % (r[fdb] / r['CS_e0']))
        num('ErevTwoNuLRratio', '%.0f' % (r['LR'] / r['CS_e0']))
        num('ErevTwoNuSMbest', smb.split('_')[1])
    Rt = load('rev2_root.json')
    if Rt is not None:
        u = Rt['us_per_path']
        num('ErevTwoRootDink', '%.1f' % u['dinkelbach'])
        num('ErevTwoRootBisect', '%.1f' % u['bisection'])
        num('ErevTwoRootRatio', '%.1f' % (u['bisection'] / u['dinkelbach']))
        num('ErevTwoRootDiff', sci(Rt['max_abs_diff']))
    Bd = load('rev2_budget.json')
    if Bd is not None:
        budget(Bd, write, num, g3)
    Ce = load('rev2_cert.json')
    Ce2 = load('rev2_cert2.json')
    if Ce is not None:
        # first run: margins without allowance for the calibration sample's own error (reported in the text)
        R1 = Ce['cert']['1024']['results']
        num('ErevTwoCertOneFineNode', '%.4f' % R1['node_margin']['node_ub'])
        num('ErevTwoCertOneFineTube', '%.4f' % R1['tube_margin']['tube_ub'])
    if Ce2 is not None:
        cert(Ce2, write, num)
    elif Ce is not None:
        cert(Ce, write, num)


def budget(Bd, write, num, g3):
    B = Bd['budgets']
    al = ['0.01', '0.05']
    unb = ('CS_', 'MW_', 'LR')

    def rm(v, k):
        r = v['est'][k]
        b2 = 0.0 if k.startswith(unb) else (r.get('bias') or 0.0) ** 2
        return math.sqrt(b2 + r['trvar'] * v['costs'][k] / 1e6)
    rows = [('CS, $e_0$', lambda v: 'CS_e0'), ('CS, $e^*$', lambda v: 'CS_star'), ('MW, $e_0$', lambda v: 'MW_e0'),
            ('LR', lambda v: 'LR'), ('SM, $w$ tuned', lambda v: v['picked']['SM']),
            ('FD, $h$ tuned', lambda v: v['picked']['FD'])]
    lines = []
    for name, kf in rows:
        cells = []
        for a in al:
            v = B[a]
            k = kf(v)
            base = rm(v, 'CS_e0')
            tag = ' (%s)' % k.split('_')[1] if k.startswith(('SM', 'FD')) else ''
            cells.append('$%s$%s & $%.1f$' % (g3(rm(v, k)), tag, rm(v, k) / base))
        lines.append(name + ' & ' + ' & '.join(cells) + '\\\\')
    write('tab_rev2_budget.tex', '\n'.join(lines) + '\n')
    for a, tag in zip(al, ('One', 'Five')):
        v = B[a]
        base = rm(v, 'CS_e0')
        num('ErevTwoBud%sTheta' % tag, '%.3f' % v['theta'][0])
        num('ErevTwoBud%sSM' % tag, '%.1f' % (rm(v, v['picked']['SM']) / base))
        num('ErevTwoBud%sFD' % tag, '%.1f' % (rm(v, v['picked']['FD']) / base))
        num('ErevTwoBud%sLR' % tag, '%.0f' % (rm(v, 'LR') / base))
        num('ErevTwoBud%sSMbest' % tag, '%.1f' % (min(rm(v, k) for k in v['est'] if k.startswith('SM')) / base))
        num('ErevTwoBud%sMaxZ' % tag, '%.1f' % max(v['est'][k]['maxz'] for k in v['est'] if k.startswith(unb)))


def cert(Ce, write, num):
    C = Ce['cert']
    names = [('node10', 'node risk $=\\alpha$'), ('node_margin', 'node margin'), ('tube_margin', 'tube margin')]
    lines = []
    for K in sorted(C, key=int):
        c = C[K]
        a = 0.10
        for i, (key, lab) in enumerate(names):
            r = c['results'][key]
            cert_ = []
            if r['node_ub'] <= a:
                cert_.append('node')
            if r['tube_ub'] <= a:
                cert_.append('continuous')
            lines.append('%s & %s & $%.3f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.1f$ (%.1f) & %s\\\\' % (
                '$%s$' % K if i == 0 else '', lab, r['theta0'], r['node_ind'], r['node_ub'], r['bridge'], r['tube'],
                r['tube_ub'], 1e4 * r['growth'], 1e4 * r['growth_se'], ', '.join(cert_) if cert_ else '---'))
        if K != sorted(C, key=int)[-1]:
            lines.append('\\midrule')
        R = c['results']
        tag = {'256': 'Daily', '1024': 'Fine'}[K]
        num('ErevTwoCert%sTarget' % tag, '%.4f' % c['node_target'])
        num('ErevTwoCert%sNodeCost' % tag, '%.1f' % (1e4 * (R['node10']['growth'] - R['node_margin']['growth'])))
        num('ErevTwoCert%sTubeCost' % tag, '%.0f' % (1e4 * (R['node10']['growth'] - R['tube_margin']['growth'])))
        num('ErevTwoCert%sTubeNode' % tag, '%.3f' % R['tube_margin']['node_ind'])
        num('ErevTwoCert%sTenUb' % tag, '%.4f' % R['node10']['node_ub'])
        num('ErevTwoCert%sTenTubeUb' % tag, '%.3f' % R['node10']['tube_ub'])
        num('ErevTwoCert%sTubeUb' % tag, '%.4f' % R['tube_margin']['tube_ub'])
        num('ErevTwoCert%sMarginUb' % tag, '%.4f' % R['node_margin']['node_ub'])
    num('ErevTwoCertNtest', '{:,}'.format(C['256']['n_test']).replace(',', '{,}'))
    num('ErevTwoCertNcal', '{:,}'.format(C['256']['n_cal']).replace(',', '{,}'))
    write('tab_rev2_cert.tex', '\n'.join(lines) + '\n')
