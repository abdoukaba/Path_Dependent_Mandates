"""Tables and numbers of experiments E2 (learning) and E3 (risk-budget Greeks); called by make_tables.py."""
import math
import numpy as np
from scipy.stats import t as student_t, beta as beta_dist

METHODS = ('CS', 'CSind', 'LR', 'SM', 'FD', 'SPSA')
NAMES = dict(CS='CS', CSind='CS, indicator risk', LR='LR', SM='SM', FD='FD', SPSA='SPSA')
BUDGETS = (150, 600, 2400)
ALPHA = 0.10


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj


def welch(x, y):
    x, y = np.asarray(x), np.asarray(y)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    t = (x.mean() - y.mean()) / math.sqrt(vx + vy)
    dof = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    return t, 2 * student_t.sf(abs(t), dof)


def e3(load, write, num, f, g3):
    E = load('e3_greeks.json')
    if E is None:
        return
    cols = E['cols']
    m = dict(zip(cols, E['mean']))
    C = np.array(E['cov'])
    n = E['n']
    idx = {c: i for i, c in enumerate(cols)}
    se = {c: math.sqrt(C[idx[c], idx[c]] / n) for c in cols}
    var = {c: C[idx[c], idx[c]] for c in cols}
    rows = []
    for label, keys in ((r'$\partial_{\theta_0}R$', ('CS_th', 'LR_th', 'FD_th', 'SM_th')),
                        (r'$\partial_dR$', ('CS_d', None, 'FD_d', 'SM_d')),
                        (r'$\partial_\rho R$', ('CS_rho', 'LR_rho', 'FD_rho', 'SM_rho'))):
        cells = []
        for k in keys:
            if k is None:
                cells.append('n/a & ---')
            else:
                ratio = var[k] / var[keys[0]]
                cells.append('%s (%s) & %s' % (f(m[k], 4), f(se[k], 4), '1' if k == keys[0] else g3(ratio)))
        rows.append(label + ' & ' + ' & '.join(cells) + '\\\\')
    write('tab_e3_sens.tex', '\n'.join(rows) + '\n')
    # implied Greeks with delta-method standard errors (CS)
    g0, rd, rr, l0, lr_ = m['CS_th'], m['CS_d'], m['CS_rho'], m['L_th'], m['L_rho']

    def dm(grad, keys):
        ii = [idx[k] for k in keys]
        S = C[np.ix_(ii, ii)] / n
        gv = np.array(grad)
        return math.sqrt(gv @ S @ gv)
    greeks = [
        (r'$\partial\theta_0^*/\partial\alpha$', 1 / g0, dm([-1 / g0 ** 2], ['CS_th']), 'a', 'theta0', 0.005),
        (r'$\partial\theta_0^*/\partial d$', -rd / g0, dm([rd / g0 ** 2, -1 / g0], ['CS_th', 'CS_d']), 'd', 'theta0', 0.005),
        (r'$\partial\theta_0^*/\partial\rho$', -rr / g0, dm([rr / g0 ** 2, -1 / g0], ['CS_th', 'CS_rho']), 'r', 'theta0', 0.02),
        (r'$\partial L^*/\partial\alpha$', l0 / g0, dm([-l0 / g0 ** 2, 1 / g0], ['CS_th', 'L_th']), 'a', 'growth', 0.005),
        (r'$\partial L^*/\partial d$', -l0 * rd / g0, dm([l0 * rd / g0 ** 2, -l0 / g0, -rd / g0], ['CS_th', 'CS_d', 'L_th']), 'd', 'growth', 0.005),
        (r'$\partial L^*/\partial\rho$', lr_ - l0 * rr / g0,
         dm([l0 * rr / g0 ** 2, -l0 / g0, -rr / g0, 1.0], ['CS_th', 'CS_rho', 'L_th', 'L_rho']), 'r', 'growth', 0.02)]
    ref = E['ref']
    # the same Greeks along the endpoint direction e0 (covered by Corollary 4.6 for every nu > 1), same paths
    G0 = load('rev2_e0greeks.json')
    e0vals = {}
    if G0 is not None:
        c0 = G0['cols']
        m0 = dict(zip(c0, G0['mean']))
        C0 = np.array(G0['cov'])
        i0 = {c: i for i, c in enumerate(c0)}

        def dm0(grad, keys):
            ii = [i0[k] for k in keys]
            S = C0[np.ix_(ii, ii)] / G0['n']
            gv = np.array(grad)
            return math.sqrt(gv @ S @ gv)
        a0, d0, r0, l00, lr0 = m0['CS_th'], m0['CS_d'], m0['CS_rho'], m0['L_th'], m0['L_rho']
        e0list = [(1 / a0, dm0([-1 / a0 ** 2], ['CS_th'])),
                  (-d0 / a0, dm0([d0 / a0 ** 2, -1 / a0], ['CS_th', 'CS_d'])),
                  (-r0 / a0, dm0([r0 / a0 ** 2, -1 / a0], ['CS_th', 'CS_rho'])),
                  (l00 / a0, dm0([-l00 / a0 ** 2, 1 / a0], ['CS_th', 'L_th'])),
                  (-l00 * d0 / a0, dm0([l00 * d0 / a0 ** 2, -l00 / a0, -d0 / a0], ['CS_th', 'CS_d', 'L_th'])),
                  (lr0 - l00 * r0 / a0, dm0([l00 * r0 / a0 ** 2, -l00 / a0, -r0 / a0, 1.0],
                                           ['CS_th', 'CS_rho', 'L_th', 'L_rho']))]
        num('EthreeCorrThD', '%.4f' % (C[idx['CS_th'], idx['CS_d']] / math.sqrt(C[idx['CS_th'], idx['CS_th']] * C[idx['CS_d'], idx['CS_d']])))
        num('EthreeZeroThetaD', f(e0list[1][0], 4))
        num('EthreeZeroThetaDSe', f(e0list[1][1], 4))
        num('EthreeZeroGrowthD', f(e0list[4][0], 4))
        num('EthreeZeroGrowthAlpha', f(e0list[3][0], 4))
        e0vals = dict(enumerate(e0list))
    lines = []
    for ig, (label, val, s, key, field, h) in enumerate(greeks):
        rv = (ref[key + '_plus'][field] - ref[key + '_minus'][field]) / (2 * h)
        if e0vals:
            v0, s0 = e0vals[ig]
            lines.append('%s & %s (%s) & %s (%s) & %s\\\\' % (label, f(val, 4), f(s, 4), f(v0, 4), f(s0, 4), f(rv, 4)))
        else:
            lines.append('%s & %s (%s) & %s\\\\' % (label, f(val, 4), f(s, 4), f(rv, 4)))
        tag = {'a': 'Alpha', 'd': 'D', 'r': 'Rho'}[key] + ('Theta' if field == 'theta0' else 'Growth')
        num('Ethree%s' % tag, f(val, 4))
        num('Ethree%sSe' % tag, f(s, 4))
        num('Ethree%sRef' % tag, f(rv, 4))
    write('tab_e3_greeks.tex', '\n'.join(lines) + '\n')
    num('EthreeThetaStar', f(E['theta'][0], 4))
    num('EthreeN', '{:,}'.format(n).replace(',', '{,}'))
    num('EthreeRisk', f(m['P'], 4))
    num('EthreeLRratio', '%.0f' % (var['LR_th'] / var['CS_th']))
    num('EthreeFDratioD', '%.0f' % (var['FD_d'] / var['CS_d']))
    num('EthreeFDratioRho', '%.0f' % (var['FD_rho'] / var['CS_rho']))
    num('EthreeLRratioRho', '%.0f' % (var['LR_rho'] / var['CS_rho']))
    num('EthreeShadowBp', '%.1f' % (1e4 * l0 / g0 * 0.01))


def e2(load, write, num, f, g3):
    T = load('e2_eval.json')
    tr = load('e2_train.json')
    tu = load('e2_tune.json')
    if T is None:
        return None
    rows = T['rows']
    n_test = T['n_test']
    oracle = [r for r in rows if r['method'] == 'oracle'][0]
    init = [r for r in rows if r['method'] == 'init'][0]
    go = oracle['calibrated']['growth']
    gi = init['calibrated']['growth']
    num('EtwoOracleGrowth', '%.1f' % (1e4 * go))
    num('EtwoInitGrowth', '%.1f' % (1e4 * gi))
    num('EtwoOracleGain', '%.1f' % (1e4 * (go - gi)))
    num('EtwoOracleTheta', ', '.join('%.2f' % x for x in oracle['cal']))
    res = {}
    for r in rows:
        if r['method'] in METHODS:
            res.setdefault((r['method'], r['iters']), []).append(r)
    lines = []
    summary = {}
    for B in BUDGETS:
        cs = np.array([1e4 * r['calibrated']['growth'] for r in res[('CS', B)]])
        pv = []
        for mth in METHODS[1:]:
            x = np.array([1e4 * r['calibrated']['growth'] for r in res[(mth, B)]])
            pv.append(welch(cs, x)[1])
        adj = dict(zip(METHODS[1:], holm(np.array(pv))))
        raw = dict(zip(METHODS[1:], pv))
        for mth in METHODS:
            rr = res[(mth, B)]
            g = np.array([1e4 * r['calibrated']['growth'] for r in rr])
            regret = 1e4 * go - g
            rawP = np.array([r['raw']['P'] for r in rr])
            calP = np.array([r['calibrated']['P'] for r in rr])
            feas = int((rawP <= ALPHA).sum())
            q = student_t.ppf(0.975, len(g) - 1)
            summary[(mth, B)] = dict(g=g.mean(), gse=g.std(ddof=1) / math.sqrt(len(g)), regret=regret.mean(),
                                     rse=regret.std(ddof=1) / math.sqrt(len(g)), rawP=rawP.mean(), feas=feas,
                                     calP=calP.mean(), n=len(g), med=np.median(regret))
            s = summary[(mth, B)]
            diff = '---' if mth == 'CS' else '%s' % f(cs.mean() - g.mean(), 2)
            p = '---' if mth == 'CS' else '%s' % ('%.3f' % adj[mth] if adj[mth] >= 0.001 else '<0.001')
            lines.append('%s & %s & %s (%s) & %s (%s) & %s & %s & %s & %d/%d\\\\' % (
                B if mth == 'CS' else '', NAMES[mth], f(s['g'], 1), f(s['gse'], 1), f(s['regret'], 2), f(s['rse'], 2),
                diff, p, f(s['rawP'], 3), s['feas'], s['n']))
        lines.append('\\midrule')
    write('tab_e2.tex', '\n'.join(lines[:-1]) + '\n')
    for B in BUDGETS:
        for mth in METHODS:
            s = summary[(mth, B)]
            word = {150: 'OneFifty', 600: 'SixHundred', 2400: 'TwentyFourHundred'}[B]
            num('Etwo%s%sRegret' % (mth, word), f(s['regret'], 1))
            num('Etwo%s%sGrowth' % (mth, word), f(s['g'], 1))
    # final policies: continuous-monitoring bracket and simultaneous bounds (Proposition 5.6)
    fin = [r for r in rows if r['method'] in METHODS and r['iters'] == BUDGETS[-1]]
    J = len(fin)
    delta = 0.05
    cp, eb, br, tb = [], [], [], []
    for r in fin:
        c = r['calibrated']
        k = int(round(c['ind'] * n_test))
        cp.append(1.0 if k >= n_test else beta_dist.ppf(1 - delta / (2 * J), k + 1, n_test - k))
        sd2 = (c['se']['tube'] ** 2) * n_test * n_test / (n_test - 1)
        L = math.log(4 * J / delta)
        eb.append(c['tube'] + math.sqrt(2 * sd2 * L / n_test) + 7 * L / (3 * (n_test - 1)))
        br.append(c['bridge'])
        tb.append(c['tube'])
    num('EtwoJ', str(J))
    num('EtwoCPmean', f(np.mean(cp), 4))
    num('EtwoCPmax', f(np.max(cp), 4))
    num('EtwoEBmean', f(np.mean(eb), 4))
    num('EtwoBridgeMean', f(np.mean(br), 4))
    num('EtwoTubeMean', f(np.mean(tb), 4))
    num('EtwoCalPmean', f(np.mean([r['calibrated']['P'] for r in fin]), 4))
    num('EtwoNtest', '{:,}'.format(n_test).replace(',', '{,}'))
    num('EtwoNval', '{:,}'.format(T['n_val']).replace(',', '{,}'))
    # tuning table
    if tu is not None:
        lines = []
        for mth in METHODS:
            for key_hp, score in sorted(((tuple(sorted(s[1].items())), s[2]) for s in tu['score'] if s[0] == mth),
                                        key=lambda z: z[0]):
                hp = dict(key_hp)
                desc = ', '.join('%s=%g' % (k, v) for k, v in hp.items() if k != 'beta')
                best = tu['best'][mth]
                mark = '$^\\star$' if all(abs(hp.get(k, -1) - v) < 1e-12 for k, v in best.items()) else ''
                lines.append('%s & %s & %s%s\\\\' % (NAMES[mth], desc, f(1e4 * np.mean(score), 1), mark))
        write('tab_e2_tune.tex', '\n'.join(lines) + '\n')
        for mth in METHODS:
            num('EtwoBest%s' % mth, ', '.join('%s=%g' % (k, v) for k, v in tu['best'][mth].items()))
    if tr is not None:
        ncs = tr['n_cs']
        npi = {}
        for r in tr['runs']:
            npi.setdefault(r['method'], r['n_per_iter'])
        num('EtwoNcs', str(ncs))
        for mth in METHODS:
            num('EtwoN%s' % mth, str(npi[mth]))
        vs = np.mean([r['checkpoints'][str(BUDGETS[-1])]['virtual_seconds'] for r in tr['runs']])
        num('EtwoVirtualSeconds', '%.1f' % vs)
        num('EtwoOracleN', str(tr['oracle']['n_per_iter']))
    # per-seed table at the largest budget
    lines = []
    seeds = sorted(set(r['seed'] for r in fin))
    for sd in seeds:
        cells = []
        for mth in METHODS:
            rr = [r for r in fin if r['method'] == mth and r['seed'] == sd]
            cells.append(f(1e4 * rr[0]['calibrated']['growth'], 1) if rr else '---')
        lines.append('%d & %s\\\\' % (sd, ' & '.join(cells)))
    write('tab_e2_seeds.tex', '\n'.join(lines) + '\n')
    return summary




E6_ROWS = [('CS_star', r'CS, $e^*$', 'cs_star'), ('CS_e0', r'CS, $e_0$', 'cs_e0'), ('MW_star', r'MW, $e^*$', 'cs_star'),
           ('MW_e0', r'MW, $e_0$', 'cs_e0'), ('LR', 'LR', 'lr'), ('SM_0.01', r'SM, $w=0.01$', 'sm'),
           ('SM_0.03', r'SM, $w=0.03$', 'sm'), ('FD_0.1', r'FD, $h=0.1$', 'fd'), ('FD_0.3', r'FD, $h=0.3$', 'fd'),
           ('SPSA_0.3', r'SPSA, $h=0.3$', 'spsa')]


def e6(load, write, num, f, g3):
    E = load('e6_estimators.json')
    G = load('e6_greeks.json')
    cal = load('e6_calibration.json')
    if cal is not None:
        num('EsixThetaStar', f(cal['theta'][0], 4))
    if E is not None:
        c = E['costs']
        ref = E['ref']
        rm, rs = np.array(ref['mean']), np.array(ref['se'])
        base = None
        lines = []
        rows = {}
        for key, name, ck in E6_ROWS:
            r = E['est'][key]
            m, s, v = np.array(r['mean']), np.array(r['se']), np.array(r['var'])
            trv = v.sum()
            cost = c['sim'] + c[ck]
            unb = key.split('_')[0] in ('CS', 'MW', 'LR')
            b2 = 0.0 if unb else max(0.0, float(((m - rm) ** 2 - s ** 2 - rs ** 2).sum()))
            z = float(np.max(np.abs(m - rm) / np.sqrt(s ** 2 + rs ** 2)))
            rmse = math.sqrt(b2 + trv * cost / 1e6)
            base = base or trv * cost
            rows[key] = dict(trv=trv, rmse=rmse, eff=base / (trv * cost))
            bias = '---' if unb else ('n.d.' if b2 == 0 else '$%s$' % g3(math.sqrt(b2)))
            lines.append('%s & $%s$ & %s & %.1f & %.0f & $%s$ & $%s$\\\\' % (name, g3(trv), bias, z, cost, g3(base / (trv * cost)), g3(rmse)))
            if key in ('CS_e0', 'MW_e0', 'LR', 'SM_0.03', 'FD_0.3'):
                lines.append('\\midrule')
        write('tab_e6_est.tex', '\n'.join(lines) + '\n')
        num('EsixRisk', f(E['refP']['mean'][0], 4))
        num('EsixFamShare', '%.0f' % (100 * E['est']['_fam1']['mean'][0] / E['est']['_ind']['mean'][0]))
        num('EsixIters', '%.2f' % E['est']['_iters']['mean'][0])
        num('EsixLRratio', '%.0f' % (rows['LR']['trv'] / rows['CS_star']['trv']))
        num('EsixMWratio', '%.0f' % (rows['MW_e0']['trv'] / rows['CS_e0']['trv']))
        bb = min((k for k in rows if k.split('_')[0] in ('SM', 'FD', 'SPSA')), key=lambda k: rows[k]['rmse'])
        num('EsixBestBiasedRatio', '%.1f' % (rows[bb]['rmse'] / rows['CS_star']['rmse']))
        num('EsixBestBiased', dict((k, n) for k, n, _ in E6_ROWS)[bb])
        num('EsixLRRmseRatio', '%.0f' % (rows['LR']['rmse'] / rows['CS_star']['rmse']))
        num('EsixRefa', f(rm[0], 4))
        sl = []
        for name, lab in (('dd', 'drawdown, $d=0.20$'), ('floor', 'floor, $h=0.15$'), ('roll', 'rolling loss, $x=0.12$, $21$ days')):
            s = E['single'][name]
            sl.append('%s & %s & %s & $%s$ & $%s$ & %s\\\\' % (lab, f(s['P']['mean'][0], 4), f(s['CS']['mean'][0], 4),
                      g3(s['CS']['trvar']), g3(s['LR']['trvar']), '%.0f' % (s['LR']['trvar'] / s['CS']['trvar'])))
            num('EsixIdent' + name.capitalize(), '%.6f' % s['ident']['mean'][0])
        write('tab_e6_single.tex', '\n'.join(sl) + '\n')
    if G is not None:
        cols = G['cols']
        m = dict(zip(cols, G['mean']))
        C = np.array(G['cov'])
        n = G['n']
        idx = {k: i for i, k in enumerate(cols)}

        def dm(grad, keys):
            ii = [idx[k] for k in keys]
            return math.sqrt(np.array(grad) @ (C[np.ix_(ii, ii)] / n) @ np.array(grad))
        g0, rd, rx, l0 = m['CS_th'], m['CS_d'], m['CS_x'], m['L_th']
        ref = G['ref']
        h = G['step']
        rv = lambda key, fld: (ref[key + '_plus'][fld] - ref[key + '_minus'][fld]) / (2 * h)  # noqa: E731
        items = [(r'$\partial R/\partial d$', rd, math.sqrt(C[idx['CS_d'], idx['CS_d']] / n), None),
                 (r'$\partial R/\partial x$', rx, math.sqrt(C[idx['CS_x'], idx['CS_x']] / n), None),
                 (r'$\partial\theta_0^*/\partial d$', -rd / g0, dm([rd / g0 ** 2, -1 / g0], ['CS_th', 'CS_d']), rv('d', 'theta0')),
                 (r'$\partial\theta_0^*/\partial x$', -rx / g0, dm([rx / g0 ** 2, -1 / g0], ['CS_th', 'CS_x']), rv('x', 'theta0')),
                 (r'$\partial L^*/\partial\alpha$', l0 / g0, dm([-l0 / g0 ** 2, 1 / g0], ['CS_th', 'L_th']), rv('a', 'growth')),
                 (r'$\partial L^*/\partial d$', -l0 * rd / g0, dm([l0 * rd / g0 ** 2, -l0 / g0, -rd / g0], ['CS_th', 'CS_d', 'L_th']), rv('d', 'growth')),
                 (r'$\partial L^*/\partial x$', -l0 * rx / g0, dm([l0 * rx / g0 ** 2, -l0 / g0, -rx / g0], ['CS_th', 'CS_x', 'L_th']), rv('x', 'growth'))]
        lines = []
        for lab, v, s, r in items:
            lines.append('%s & %s (%s) & %s\\\\' % (lab, f(v, 4), f(s, 4), '---' if r is None else f(r, 4)))
        write('tab_e6_greeks.tex', '\n'.join(lines) + '\n')
        num('EsixShadowBp', '%.1f' % (1e4 * 0.01 * l0 / g0))
        num('EsixDvalueBp', '%.1f' % (1e4 * 0.01 * (-l0 * rd / g0)))
        num('EsixXvalueBp', '%.1f' % (1e4 * 0.01 * (-l0 * rx / g0)))


def run(load, write, num, f, g3, sci, pap):
    e3(load, write, num, f, g3)
    e2(load, write, num, f, g3)
    e6(load, write, num, f, g3)
