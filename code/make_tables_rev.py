"""Tables and numbers of the reference, re-evaluation and timing checks (run_rev.py) and the budget sweep of E1; called by make_tables.py.

  tab_e1_budget.tex  RMSE of E1 gradient estimators at several computing budgets, with the smoothing width or the
                     difference step chosen separately at each budget among the tested values (recorded E1 data)
  tab_rev_ref.tex    E1 reference along the endpoint direction, paired difference from the loading-adapted
                     reference, and tail diagnostics
  tab_rev_e2.tex     paired re-evaluation of the E2 final policies on an independent test set
  tab_costs_rep.tex  five repetitions of the cost protocol"""
import math
import os
import sys

BUDGETS = (0.1, 1.0, 10.0, 100.0)


def run(load, write, num, f, g3, sci, PAP):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import make_tables as MT
    E = load('e1_estimators.json')
    costs = load('costs.json')
    if E is not None and costs is not None:
        ref = E['ref_drawdown']
        Rf = load('rev_ref.json')
        if Rf is not None:       # endpoint-direction reference, as in Table 3
            ref = dict(mean=Rf['e0']['mean'], se=Rf['e0']['se'])
        rows = {r['key']: r for r in MT.e1_table(E['drawdown'], ref, MT.E1_DD_ROWS, costs, 'dd')}

        def rmse(r, B):
            b2 = 0.0 if r['unb'] else r['bias'] ** 2
            return math.sqrt(b2 + r['trv'] * r['cost'] / (B * 1e6))

        groups = [('CS, $e^*$', ['CS_star']), ('CS, $e_0$', ['CS_e0']),
                  ('SM, $w$ tuned per budget', ['SM_0.002', 'SM_0.01', 'SM_0.03']),
                  ('FD, $h$ tuned per budget', ['FD_0.03', 'FD_0.1', 'FD_0.3']),
                  ('SPSA, $h$ tuned per budget', ['SPSA_0.03', 'SPSA_0.1', 'SPSA_0.3']), ('LR', ['LR'])]
        lines = []
        ratios = {}
        for name, keys in groups:
            cells = []
            for B in BUDGETS:
                best = min(keys, key=lambda k: rmse(rows[k], B))
                val = rmse(rows[best], B)
                tag = '' if len(keys) == 1 else ' (%s)' % best.split('_')[1]
                flag = '$^\\dagger$' if (not rows[best]['unb'] and rows[best]['bias'] == 0) else ''
                cells.append('$%s$%s%s' % (g3(val), tag, flag))
                ratios[(name, B)] = val / rmse(rows['CS_star'], B)
            lines.append(name + ' & ' + ' & '.join(cells) + '\\\\')
        write('tab_e1_budget.tex', '\n'.join(lines) + '\n')
        sm = 'SM, $w$ tuned per budget'
        num('ErevSMratioLow', '%.1f' % ratios[(sm, BUDGETS[0])])
        num('ErevSMratioHigh', '%.1f' % ratios[(sm, BUDGETS[-1])])
        num('ErevSMratioOne', '%.1f' % ratios[(sm, 1.0)])

    Rf = load('rev_ref.json')
    if Rf is not None:
        lines = []
        for key, name in (('star', 'CS, $e^*$ (published reference)'), ('e0', 'CS, $e_0$')):
            m, se = Rf[key]['mean'], Rf[key]['se']
            lines.append(name + ' & ' + ' & '.join('%s (%s)' % (f(m[k], 4), f(se[k], 4)) for k in range(4)) + '\\\\')
        m, se = Rf['diff']['mean'], Rf['diff']['se']
        lines.append('paired difference $e^*-e_0$ & ' + ' & '.join(
            '$%s$ ($%s$)' % (sci(m[k], 1), sci(se[k], 1)) for k in range(4)) + '\\\\')
        write('tab_rev_ref.tex', '\n'.join(lines) + '\n')
        lines = []
        for key, name in (('star', 'CS, $e^*$'), ('e0', 'CS, $e_0$')):
            h = Rf[key]['hill']
            v0, v1 = Rf[key]['var_split'][0][0], Rf[key]['var_split'][1][0]
            lines.append('%s & %.2f & %.2f & %.2f & $%s$ & $%s$ & %.3f\\\\' % (
                name, h['500'], h['1000'], h['2000'], sci(Rf[key]['max_share']), sci(Rf[key]['top100_share']), v0 / v1))
        write('tab_rev_tail.tex', '\n'.join(lines) + '\n')
        num('ErevN', '{:,}'.format(Rf['n']).replace(',', '{,}'))
        num('ErevHillStar', '%.1f' % Rf['star']['hill']['1000'])
        num('ErevHillZero', '%.1f' % Rf['e0']['hill']['1000'])
        dz = max(abs(Rf['diff']['mean'][k]) / Rf['diff']['se'][k] for k in range(4))
        num('ErevDiffZmax', '%.1f' % dz)

    E2 = load('rev_eval2.json')
    if E2 is not None:
        lines = []
        order = ['oracle', 'CS', 'CSind', 'LR', 'SM', 'FD', 'SPSA']
        names = dict(oracle='reference policy', CS='CS', CSind='CS, indicator risk', LR='LR', SM='SM', FD='FD', SPSA='SPSA')
        Bt = load('rev_boot.json')
        for m in order:
            v = E2['methods'][m]
            g = '%.2f (%.2f)' % (1e4 * v['mean_growth'], 1e4 * v['se_abs'])
            if m == 'CS':
                lines.append('%s & %s & --- & --- & --- & --- & --- & ---\\\\' % (names[m], g))
                continue
            ph = ('%.3f' % v['p_holm']) if 'p_holm' in v else '---'
            if Bt is not None and m in Bt['methods']:
                x = Bt['methods'][m]['p_holm']
                pb = '$<0.001$' if x < 0.001 else '%.3f' % x
            else:
                pb = '---'
            lines.append('%s & %s & $%+.2f$ & %.3f & %.3f & %.3f & %s & %s\\\\' % (
                names[m], g, 1e4 * v['diff_from_CS'], 1e4 * v['se_eval'], 1e4 * v['se_train'], 1e4 * v['se_crossed'], ph, pb))
        write('tab_rev_e2.tex', '\n'.join(lines) + '\n')
        if Bt is not None:
            num('ErevBootB', '{:,}'.format(Bt['B']).replace(',', '{,}'))
            num('ErevBootSM', '%.3f' % Bt['methods']['SM']['p_holm'])
            num('ErevBootMax', '%.3f' % max(Bt['methods'][m]['p_holm'] for m in ('LR', 'FD', 'SPSA')))
            dev = max(abs(Bt['methods'][m]['boot_se'] / E2['methods'][m]['se_crossed'] - 1) for m in ('LR', 'SM', 'FD', 'SPSA'))
            num('ErevBootSeDev', '%.0f' % (100 * dev))
            # Monte Carlo precision of the bootstrap p-values and stability of the Holm decisions
            Bn = Bt['B']
            comp = ['CSind', 'LR', 'SM', 'FD', 'SPSA']
            praw = {m: Bt['methods'][m]['p'] for m in comp}
            mcse = {m: math.sqrt(max(praw[m], 1.0 / Bn) * (1 - min(praw[m], 1 - 1.0 / Bn)) / Bn) for m in comp}
            up = {m: min(1.0, praw[m] + 1.96 * mcse[m]) for m in comp}
            order = sorted(comp, key=lambda m: up[m]); run = 0.0; hup = {}
            for i, m in enumerate(order):
                run = max(run, min(1.0, (len(comp) - i) * up[m])); hup[m] = run
            num('ErevBootPrawSM', '%.3f' % praw['SM'])
            num('ErevBootMCseSM', '%.4f' % mcse['SM'])
            num('ErevBootHolmUpper', '%.3f' % max(hup[m] for m in ('LR', 'SM', 'FD', 'SPSA')))
            num('ErevBootRes', '%.3f' % (2.0 / Bn))
        main4 = ('LR', 'SM', 'FD', 'SPSA')
        se_ev = [1e4 * E2['methods'][m]['se_eval'] for m in order if m not in ('CS', 'oracle')]
        num('ErevEvalSeMax', '%.2f' % max(se_ev))
        zs = [abs(E2['methods'][m]['diff_from_CS']) / E2['methods'][m]['se_crossed'] for m in main4]
        num('ErevEvalZmax', '%.1f' % max(zs))
        num('ErevEvalZmin', '%.1f' % min(zs))
        num('ErevHolmMax', '%.3f' % max(E2['methods'][m]['p_holm'] for m in main4))
        num('ErevHolmInd', '%.2f' % E2['methods']['CSind']['p_holm'])
        num('ErevEvalN', '{:,}'.format(E2['n']).replace(',', '{,}'))
        num('ErevAbsSeCS', '%.1f' % (1e4 * E2['methods']['CS']['se_abs']))
        corr = max(abs(E2['methods'][m]['se_combined'] - E2['methods'][m]['se_crossed']) / E2['methods'][m]['se_crossed']
                   for m in main4 + ('CSind',))
        num('ErevCrossCorrPct', '%.0f' % (100 * corr))
        rows = load('e2_eval.json')['rows']
        cs = [r['calibrated'] for r in rows if r['method'] == 'CS' and r['iters'] == 2400]
        g0 = sum(c['growth'] for c in cs) / len(cs)
        se0_eval = sum(c['se']['growth'] for c in cs) / len(cs)
        num('ErevOldGrowthCS', '%.1f' % (1e4 * g0))
        num('ErevOldEvalSe', '%.1f' % (1e4 * se0_eval))
        shift = 1e4 * (g0 - E2['methods']['CS']['mean_growth'])
        num('ErevShift', '%.1f' % shift)
        num('ErevShiftZ', '%.1f' % (shift / math.sqrt((1e4 * se0_eval) ** 2 + (1e4 * E2['methods']['CS']['se_abs']) ** 2)))

    T = load('rev_timing.json')
    if T is not None:
        keys = ['sim', 'cs_star', 'cs_e0', 'cs_eps', 'lr', 'sm', 'fd', 'spsa']
        lines = []
        for k in keys:
            v = T['costs'][k]
            lines.append('%s & %s & %.2f\\\\' % (k.replace('_', '\\_'), ' & '.join('%.0f' % x for x in v), T['spread'][k]))
        write('tab_costs_rep.tex', '\n'.join(lines) + '\n')
        num('ErevTimingSpread', '%.2f' % max(T['spread'][k] for k in keys))
        orig = load('costs.json')
        rel = {}
        for k in ('cs_e0', 'cs_eps', 'lr', 'sm', 'fd', 'spsa'):
            r = [(T['costs'][k][i] + T['costs']['sim'][i]) / (T['costs']['cs_star'][i] + T['costs']['sim'][i]) for i in range(T['repeats'])]
            r0 = (orig[k] + orig['sim']) / (orig['cs_star'] + orig['sim'])
            rel[k] = max(abs(x / r0 - 1) for x in r)
        num('ErevRelDev', '%.0f' % (100 * max(rel.values())))
        import statistics
        num('ErevAbsRatio', '%.1f' % (statistics.median(T['costs']['cs_star'][i] + T['costs']['sim'][i] for i in range(T['repeats'])) / (orig['cs_star'] + orig['sim'])))
        num('ErevTimingReps', '%d' % T['repeats'])
