"""Table checker.

1. Regenerates all tables and numbers from results/*.json into a temporary directory and compares them
   with paper/tab_*.tex and paper/numbers.tex (stale tables are reported).
2. Recomputes the derived entries independently (work-normalized efficiency and one-second RMSE of E1,
   Welch tests with Holm adjustment of E2, delta-method Greeks of E3) and compares them with the tables.
3. Checks that every numeric entry of every table appears, in row order, in the text of the compiled PDFs.

usage: python -I check_tables.py MAIN_PDF SUPPLEMENT_PDF"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from scipy.stats import ttest_ind

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
PAP = os.path.join(ROOT, 'paper')
FAIL = []


def fail(msg):
    FAIL.append(msg)
    print('FAIL:', msg)


def load(n):
    return json.load(open(os.path.join(RES, n)))


def tex_rows(name):
    rows = []
    for ln in open(os.path.join(PAP, name), encoding='utf-8'):
        ln = ln.strip()
        if not ln or ln.startswith('%') or ln.startswith('\\midrule'):
            continue
        rows.append(ln)
    return rows


NUMRE = re.compile(r'-?\d+(?:\.\d+)?(?:\\times10\^\{-?\d+\})?')


def numbers_in(row):
    row = re.sub(r'\\multicolumn\{\d+\}\{[^}]*\}', '', row)
    row = re.sub(r'\$[^$]*?(e_0|e\^\*|e_\\varepsilon|w=|h=|\\theta_0|\\partial_\{?\\theta_0\}?|\\partial_d|\\partial_\\rho)[^$]*?\$', '', row)
    out = []
    for tok in NUMRE.findall(row):
        out.append(tok)
    return out


def norm_pdf_text(txt):
    txt = txt.replace('\u2212', '-').replace('\u2013', '-').replace('\u00d7', 'x')
    return re.sub(r'\s+', '', txt)


def norm_tok(tok):
    tok = tok.replace('\\times10^{', 'x10').replace('}', '')
    return tok


def check_regeneration():
    tmp = tempfile.mkdtemp()
    for fn in os.listdir(PAP):
        if fn.endswith('.tex'):
            shutil.copy(os.path.join(PAP, fn), tmp)
    r = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'make_tables.py'), RES, tmp], capture_output=True, text=True)
    if r.returncode:
        fail('make_tables.py failed: ' + r.stderr[-500:])
        return
    n = 0
    for fn in sorted(os.listdir(tmp)):
        if fn.startswith('tab_') or fn == 'numbers.tex':
            a = open(os.path.join(tmp, fn), encoding='utf-8').read()
            p = os.path.join(PAP, fn)
            b = open(p, encoding='utf-8').read() if os.path.exists(p) else None
            n += 1
            if a != b:
                fail('stale or missing table %s' % fn)
    if '??' in open(os.path.join(tmp, 'numbers.tex'), encoding='utf-8').read():
        fail('numbers.tex contains placeholders (missing results)')
    print('regeneration: %d generated files compared' % n)
    shutil.rmtree(tmp)


def check_e1():
    E = load('e1_estimators.json')
    c = load('costs.json')
    keyc = {'CS_star': 'cs_star', 'CS_e0': 'cs_e0', 'CS_eps': 'cs_eps', 'MW_star': 'cs_star', 'MW_e0': 'cs_e0',
            'MW_eps': 'cs_eps', 'LR': 'lr', 'SM_0.002': 'sm', 'SM_0.01': 'sm', 'SM_0.03': 'sm', 'FD_0.03': 'fd',
            'FD_0.1': 'fd', 'FD_0.3': 'fd', 'SPSA_0.03': 'spsa', 'SPSA_0.1': 'spsa', 'SPSA_0.3': 'spsa'}
    ref = E['ref_drawdown']
    base = None
    rows = tex_rows('tab_e1_dd.tex')
    checked = 0
    for (k, ck), row in zip(keyc.items(), rows):
        r = E['drawdown'][k]
        trv = sum(r['var'])
        cost = c['sim'] + c[ck]
        if base is None:
            base = trv * cost
        unb = k.split('_')[0] in ('CS', 'MW', 'LR')
        b2 = sum((m - q) ** 2 - s ** 2 - t ** 2 for m, q, s, t in zip(r['mean'], ref['mean'], r['se'], ref['se']))
        b2 = 0.0 if unb else max(0.0, b2)
        rmse = math.sqrt(b2 + trv * cost / 1e6)
        cells = row.split('&')
        eff_tab = float(re.sub(r'[^0-9.eE\-]', '', cells[5].replace('\\times10^{', 'e').replace('}', '')))
        rmse_tab = float(re.sub(r'[^0-9.eE\-]', '', cells[6].replace('\\times10^{', 'e').replace('}', '')))
        if abs(eff_tab - base / (trv * cost)) > 0.006 * max(1, eff_tab) or abs(rmse_tab - rmse) > 0.006 * rmse:
            fail('E1 row %s: efficiency %s vs %.4g, rmse %s vs %.4g' % (k, eff_tab, base / (trv * cost), rmse_tab, rmse))
        checked += 2
    print('E1: %d derived entries recomputed' % checked)


def holm(p):
    m = len(p)
    idx = sorted(range(m), key=lambda i: p[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(idx):
        prev = max(prev, min(1.0, (m - rank) * p[i]))
        adj[i] = prev
    return adj


def check_e2():
    if not os.path.exists(os.path.join(RES, 'e2_eval.json')):
        fail('E2 results missing')
        return
    T = load('e2_eval.json')
    rows = [r for r in T['rows'] if r['method'] not in ('oracle', 'init')]
    methods = ['CS', 'CSind', 'LR', 'SM', 'FD', 'SPSA']
    tab = tex_rows('tab_e2.tex')
    checked = 0
    i = 0
    for B in (150, 600, 2400):
        g = {m: np.array([1e4 * r['calibrated']['growth'] for r in rows if r['method'] == m and r['iters'] == B]) for m in methods}
        p = [ttest_ind(g['CS'], g[m], equal_var=False).pvalue for m in methods[1:]]
        adj = holm(p)
        for j, m in enumerate(methods):
            cells = tab[i].split('&')
            i += 1
            mean_tab = float(cells[2].split('(')[0])
            if abs(mean_tab - g[m].mean()) > 0.051:
                fail('E2 %s %d growth %s vs %.2f' % (m, B, mean_tab, g[m].mean()))
            checked += 1
            if m != 'CS':
                ptab = cells[5].strip()
                pv = adj[j - 1]
                ok = (ptab == '<0.001' and pv < 0.001) or (ptab != '<0.001' and abs(float(ptab) - pv) < 0.0006)
                if not ok:
                    fail('E2 %s %d Holm p %s vs %.4f' % (m, B, ptab, pv))
                checked += 1
    print('E2: %d entries recomputed (Welch tests and Holm adjustment by scipy and an independent step-down)' % checked)


def check_e3():
    if not os.path.exists(os.path.join(RES, 'e3_greeks.json')):
        fail('E3 results missing')
        return
    E = load('e3_greeks.json')
    m = dict(zip(E['cols'], E['mean']))
    vals = [1 / m['CS_th'], -m['CS_d'] / m['CS_th'], -m['CS_rho'] / m['CS_th'], m['L_th'] / m['CS_th'],
            -m['L_th'] * m['CS_d'] / m['CS_th'], m['L_rho'] - m['L_th'] * m['CS_rho'] / m['CS_th']]
    tab = tex_rows('tab_e3_greeks.tex')
    for v, row in zip(vals, tab):
        t = float(row.split('&')[1].split('(')[0])
        if abs(t - v) > 0.00006 + 1e-4 * abs(v):
            fail('E3 Greek %s vs %.5f' % (t, v))
    n3 = len(vals)
    if os.path.exists(os.path.join(RES, 'rev2_e0greeks.json')):
        G = load('rev2_e0greeks.json')
        m = dict(zip(G['cols'], G['mean']))
        vals0 = [1 / m['CS_th'], -m['CS_d'] / m['CS_th'], -m['CS_rho'] / m['CS_th'], m['L_th'] / m['CS_th'],
                 -m['L_th'] * m['CS_d'] / m['CS_th'], m['L_rho'] - m['L_th'] * m['CS_rho'] / m['CS_th']]
        for v, row in zip(vals0, tab):
            t0 = float(row.split('&')[2].split('(')[0])
            if abs(t0 - v) > 0.00006 + 1e-4 * abs(v):
                fail('E3 e0 Greek %s vs %.5f' % (t0, v))
        n3 += len(vals0)
    print('E3: %d Greeks recomputed' % n3)


def check_cert():
    from scipy.stats import beta
    if not os.path.exists(os.path.join(RES, 'rev2_cert2.json')):
        return
    C = load('rev2_cert2.json')['cert']
    n = 0
    for K, c in C.items():
        q = 1 - c['delta'] / (2 * c['Jc'])
        for key, r in c['results'].items():
            k = int(round(r['node_ind'] * c['n_test']))
            ub = float(beta.ppf(q, k + 1, c['n_test'] - k))
            if abs(ub - r['node_ub']) > 1e-9:
                fail('cert %s %s: CP bound %.6f vs %.6f' % (K, key, r['node_ub'], ub))
            n += 1
    print('certification: %d Clopper-Pearson bounds recomputed' % n)


def check_pdf(pdf, tables):
    from pypdf import PdfReader
    txt = norm_pdf_text(' '.join(p.extract_text() for p in PdfReader(pdf).pages))
    n = 0
    for name in tables:
        for row in tex_rows(name):
            pos = 0
            for tok in numbers_in(row):
                t = norm_tok(tok)
                k = txt.find(t, pos)
                if k < 0:
                    fail('%s: entry %s of row "%s" not found in %s' % (name, t, row[:60], os.path.basename(pdf)))
                    break
                pos = k + len(t)
                n += 1
    print('%s: %d table entries found in order' % (os.path.basename(pdf), n))
    return n


def main():
    check_regeneration()
    check_e1()
    check_e2()
    check_e3()
    check_cert()
    main_tabs = ['tab_e1_dd.tex', 'tab_e4_clock.tex', 'tab_e4_base.tex',
                 'tab_e3_sens.tex', 'tab_e3_greeks.tex', 'tab_e2.tex', 'tab_e6_single.tex', 'tab_e6_est.tex', 'tab_e6_greeks.tex',
                 'tab_rev2_robust.tex', 'tab_rev2_budget.tex', 'tab_rev2_cert.tex']
    supp_tabs = ['tab_costs.tex', 'tab_e1_term.tex', 'tab_e4_disc.tex', 'tab_e5_const.tex', 'tab_e5_heston.tex', 'tab_e1_comp.tex', 'tab_e1_vsK.tex', 'tab_e4_eps.tex', 'tab_e2_tune.tex', 'tab_e2_seeds.tex', 'tab_e1_budget.tex', 'tab_rev_ref.tex', 'tab_rev_tail.tex', 'tab_costs_rep.tex', 'tab_rev_e2.tex']
    n = 0
    if len(sys.argv) > 2:
        n += check_pdf(sys.argv[1], main_tabs)
        n += check_pdf(sys.argv[2], supp_tabs)
    print('TOTAL table entries checked in the PDFs: %d; failures: %d' % (n, len(FAIL)))
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
