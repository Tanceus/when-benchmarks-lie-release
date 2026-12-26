"""Check every number of the paper against the released result files.

Usage: python check_numbers.py RESULTS_DIR main.tex [supplementary.tex ...] [--ref master.tex master_supp.tex]

--ref is for a version that holds only some of the tables: tables it lacks are looked up in the master, and its own
tables and all of its text are checked as usual.

1. Structure of each .tex file: environments, labels, references, citations, unused bibliography entries, table columns.
2. Every table cell is compared with results/*.csv at its printed precision; some are recomputed from finer files.
3. The speaker-identity numbers are rebuilt from the CSVs and searched for in the text.
4. Every decimal number in the running text is tied by its phrase to one result cell (text_numbers.py). A number in a new
   or reworded sentence is reported as NOT TIED until a rule is added for it. Settings and cited numbers are listed below.
Exit code 1 if anything fails.
"""
import pathlib, re, sys
import numpy as np, pandas as pd
from text_numbers import rules

RES = pathlib.Path(sys.argv[1]); ARGS = sys.argv[2:]; REF = ARGS[ARGS.index('--ref') + 1:] if '--ref' in ARGS else []; FILES = [pathlib.Path(p) for p in ARGS[:len(ARGS) - len(REF) - bool(REF)]]
CITED = ['falls from 0.892 to 0.780', 'falls from 0.105 to -0.037',   # Datta and Miranda Soberanis (2026)
         '84.7\\% accuracy per recording', '77.8\\% per subject']            # Omodunbi et al. (2025)
DESIGN = [r'\\rho=0\.2 ', r'[Bb]elow 0\.5\b', r'above 0\.5\b', r'reaches 0\.5\b', r't\\in\[0\.10,0\.90\]', r'steps of 0\.01', r't=0\.5\b', r'threshold 0\.5\b', r'\\lambda\\in\\\{0\.5', r'\\lambda=0\.5',
          r'learning rate 0\.3 ', r'cannot fall below 0\.002', r'learning rate 0\.05 ', r'p=0\.002 is the smallest possible']   # settings of the experiments, not results
fail = 0

def strip_comments(t): return '\n'.join(re.sub(r'(?<!\\)%.*', '', l) for l in t.split('\n'))
SRC = {f.name: strip_comments(f.read_text(encoding='utf-8')) for f in FILES}
for name, c in SRC.items():
    st = []
    for m in re.finditer(r'\\(begin|end)\{(\w+\*?)\}', c):
        if m[1] == 'begin': st.append(m[2])
        elif st.pop() != m[2]: raise SystemExit(f'{name}: environment mismatch at {m[0]}')
    lab = re.findall(r'\\label\{([^}]+)\}', c); refs = set(re.findall(r'\\ref\{([^}]+)\}', c))
    cites = {x.strip() for m in re.findall(r'\\cite\{([^}]+)\}', c) for x in m.split(',')}; bibs = set(re.findall(r'\\bibitem\{([^}]+)\}', c))
    for t in re.findall(r'\\begin\{tabular\}\{((?:@\{\}|\w)+)\}(.*?)\\end\{tabular\}', c, re.S):
        n = len(re.sub(r'@\{\}', '', t[0]))
        for r in t[1].split(r'\\')[:-1]:
            k = r.count('&') - r.count(r'\&') + 1 + sum(int(x) - 1 for x in re.findall(r'\\multicolumn\{(\d+)\}', r))
            if k != n: fail += 1; print(f'{name}: row with {k} of {n} columns', r[:80])
    prob = {'open environments': st, 'duplicate labels': [x for x in set(lab) if lab.count(x) > 1], 'undefined references': refs - set(lab),
            'undefined citations': cites - bibs, 'uncited bibliography entries': bibs - cites}
    print(f'{name}: {len(bibs)} references,', 'structure ok' if not any(prob.values()) else {k: v for k, v in prob.items() if v}); fail += sum(map(bool, prob.values()))
own = '\n'.join(SRC.values()); code = own + '\n' + '\n'.join(strip_comments(pathlib.Path(p).read_text(encoding='utf-8')) for p in REF)   # the version's own tables come first
R = lambda f: pd.read_csv(RES / f'{f}.csv'); N = bad = 0
flat = ' '.join(code.split())
def block(l):
    i = code.index('\\label{%s}' % l); return code[i:min(x for x in (code.find('\\end{table}', i), code.find('\\end{table*}', i)) if x > 0)]
def rows(l):
    out = []
    for r in block(l).split('\\\\'):
        r = re.sub(r'\\(top|mid|bottom)rule|\\cmidrule(\([lr]+\))?\{[^}]*\}|\\addlinespace', '', r).strip()
        if '&' in r and 'multicolumn' not in r: out.append([re.sub(r'\\textbf\{([^}]*)\}', r'\1', c).replace('$', '').replace('\\!', '').strip() for c in r.split('&')])
    return out
def ck(name, got, want):
    global N, bad
    assert len(got) == len(want), (name, got, want)
    for g, w in zip(got, want):
        N += 1; g = g.replace('+', '').replace('\\', '')
        if pd.isna(w): ok = g in ('---', '--')
        else: ok = abs(float(g) - w) <= .5 * 10 ** -len(g.split('.')[1] if '.' in g else '') + 1e-9
        if not ok: bad += 1; print('MISMATCH', name, g, w)
num = lambda c: re.findall(r'[-+]?\d+\.\d+', c)
K = ['logreg', 'svm', 'rf', 'xgb', 'stack']
t = rows('tab:internal')[1:]; d = R('tables/primary_table3_internal')
for r, (_, v) in zip(t, d.iterrows()): ck('internal ' + r[0], r[1:], v.iloc[1:4].astype(float))
v = R('primary_with_updrs').iloc[0]; ck('leaky', t[5][1:], [v.accuracy, v.f1, v.roc_auc]); assert len(t) == 6
d = R('tables/primary_table4_groupkfold'); pm = R('primary_groupkfold_permutation').p_two_sided
for i, r in enumerate(rows('tab:groupkfold')[1:]): ck('gkf ' + r[0], r[1:], [d.iloc[i, 1], d.iloc[i, 2], d.iloc[i, 1] - d.iloc[i, 2], pm[i]])
q = R('primary_groupkfold_folds'); pv = q.pivot(index='fold', columns='model', values='auc')[K[:4]]; q = q.drop_duplicates('fold').set_index('fold')
for i, r in enumerate(rows('tab:folds')[1:6]): ck(f'fold {i}', r[2:], [q.test_prevalence[i], *pv.loc[i]]); assert int(r[1]) == q.n_test_subjects[i]
ck('fold mean', rows('tab:folds')[6][3:], pv.mean())
d = R('tables/primary_table5_cross_corpus')
c = R('primary_calibration'); c = c[c.features == 'f13'].set_index(['corpus', 'model'])
t = rows('tab:calibration')
for r, k in zip(t[-6:-1], K): u, s_ = c.loc[('UCI test', k)], c.loc[('Sakar', k)]; ck('cal ' + k, r[1:], [u.brier_raw, s_.brier_raw, s_.brier_raw / u.brier_raw, u.ece_raw, s_.ece_raw])
ck('prev', t[-1][1:3], [u.brier_prevalence_only_target, s_.brier_prevalence_only_target])
a = R('primary_adaptation'); a = a[a.corpus == 'Sakar'].set_index('Method'); cols = ['acc', 'f1', 'auc', 'sens', 'spec', 'bal']
a.loc['Source-only network'] = R('robust_source_only_metrics').set_index('corpus').loc['Sakar']
want = ['Logistic Regression, unadapted', 'Source-only network', 'SVM (RBF), unadapted', 'CORAL', 'CC-CORAL', 'DANN (mean of seeds)', 'CORAL (uncentred ablation)', 'CC-CORAL (uncentred ablation)']
t = rows('tab:adapt')[1:]; assert len(t) == len(want), t
for r, w in zip(t, want): ck('adapt ' + w, r[1:], a.loc[w, cols].astype(float))
le = R('primary_lead_claim'); NM = {'LogReg': 'logreg', 'SVM': 'svm', 'CORAL': 'coral', 'CC-CORAL': 'cc_coral', 'DANN': 'dann'}
ab = R('primary_auc_tests')
def tst(x, y, corpus, d=ab):
    z = d[(d.corpus == corpus)]; r = z[(z.model_a == x) & (z.model_b == y)]; g = 1
    if not len(r): r = z[(z.model_a == y) & (z.model_b == x)]; g = -1
    r = r.iloc[0]; lo, hi = sorted([g * r.cboot_ci_lo, g * r.cboot_ci_hi]); return [g * r.delta_auc, lo, hi, r.cboot_p]
for r in rows('tab:lead')[1:]:
    z = le[(le.tuning == 'patient-grouped') & (le.corpus == r[0].split('/')[0].strip()) & le.test.str.startswith('best')].iloc[0]
    for cell, m, au in ((r[1], z.model_a, z.auc_a), (r[2], z.model_b, z.auc_b)): assert NM[re.sub(r'\s*\(?[\d.]+\)?$', '', cell).strip()] == m, (cell, m); ck('lead auc', num(cell), [au])
    ck('lead ' + r[0], [r[3], *num(r[4]), r[5]], [z.delta_auc, z.cboot_ci_lo, z.cboot_ci_hi, z.cboot_p])
t = rows('tab:stats')[1:]; ps = {}
for r in t:
    x, y = [NM[z.strip(' \\')] for z in r[0].split('vs.')]
    for j, cp in ((1, 'Sakar'), (4, 'Oxford')): w = tst(x, y, cp); ck(f'stats {x}-{y} {cp}', [r[j], *num(r[j + 1]), r[j + 2]], w); ps[(cp, x, y)] = w[3]
print('pairs in tab:stats', len(t), 'distinct', len({frozenset(r[0].split('vs.')) for r in t}))
cc = R('primary_cc_coral')
SL = R('robust_same_learner'); NM2 = {'CC-CORAL': 'cc_coral', 'CORAL': 'coral', 'DANN': 'dann'}
def holm(p):
    o = sorted(range(len(p)), key=lambda i: p[i]); out = [0] * len(p); run = 0
    for k, i in enumerate(o): run = max(run, min(1, p[i] * (len(p) - k))); out[i] = run
    return out
fam = SL[SL.protocol.str.contains('grouped') & (SL.covariance != 'uncentred')].copy(); assert len(fam) == 6; fam['h'] = holm(list(fam.cboot_p)); assert np.allclose(fam.h, fam.holm_p); fam = fam.set_index(['corpus', 'adapted'])
t = rows('tab:same')[1:]; assert len(t) == 6
for r_ in t:
    z = fam.loc[(r_[0], NM2[r_[1]])]; ck('same ' + r_[0] + r_[1], [r_[2], r_[3], r_[4], *num(r_[5]), r_[6], r_[7]], [z.auc_adapted, z.auc_unadapted, z.delta_auc, z.cboot_ci_lo, z.cboot_ci_hi, z.cboot_p, z.h])
    ref = tst(NM2[r_[1]], 'svm', r_[0]) if r_[1] != 'DANN' else None
    if ref: ck('same vs primary tests ' + r_[0] + r_[1], [r_[4], *num(r_[5]), r_[6]], ref)
# fragility: recomputed from the per-setting AUCs and the same-learner table
PS = R('robust_grid_settings'); PS['covariance'] = PS.covariance.fillna(''); GS = R('robust_grid_summary'); GS['covariance'] = GS.covariance.fillna('')
g1 = lambda m, c, cov='': GS[(GS.method == m) & (GS.corpus == c) & (GS.covariance == cov)].iloc[0]
rowt5 = R('tables/sensitivity_row_level_tuning').set_index('Learner'); prot = ['row-level', 'patient-grouped', 'library', 'grid median']
for r_ in rows('tab:fragility')[1:]:
    claim, c = r_[0], r_[1]
    if claim == 'CC-CORAL gain':
        want_ = []
        for k, p_ in enumerate(prot + ['patient-grouped']):
            z = SL[SL.protocol.str.startswith(p_) & (SL.corpus == c) & (SL.adapted == 'cc_coral') & (SL.covariance == ('uncentred' if k == 4 else 'centred'))].iloc[0]; want_ += [z.delta_auc, z.cboot_p]
        ck('frag gain ' + c, sum((num(x) for x in r_[2:]), []), want_)
        a_, b_ = g1('cc_coral', c, 'centred'), g1('svm', c)
        ck('frag gain check ' + c, [num(r_[i])[0] for i in (3, 4, 5)], [a_.at_grouped_tuning - b_.at_grouped_tuning, a_.at_defaults - b_.at_defaults, a_['median'] - b_['median']])
    else:
        m = {'CORAL AUC': 'coral', 'LogReg AUC': 'logreg'}[claim]; cv = 'centred' if m == 'coral' else ''; z = g1(m, c, cv)
        rl = rowt5.loc[{'coral': 'CORAL', 'logreg': 'Logistic Regression'}[m], c.lower() + '_row']
        ck('frag ' + claim + c, r_[2:6], [rl, z.at_grouped_tuning, z.at_defaults, z['median']])
        if m == 'coral': ck('frag unc ' + c, r_[6:], [g1(m, c, 'uncentred').at_grouped_tuning])
        else: assert r_[6] == '---'
if 'tab:fragshort' in own:   # the two CC-CORAL rows of the fragility table, turned round
    t = rows('tab:fragshort')[1:]; assert len(t) == 5
    for r_, k in zip(t, range(5)):
        for j, c in ((1, 'Sakar'), (2, 'Oxford')):
            z = SL[SL.protocol.str.startswith((prot + ['patient-grouped'])[k]) & (SL.corpus == c) & (SL.adapted == 'cc_coral') & (SL.covariance == ('uncentred' if k == 4 else 'centred'))].iloc[0]; ck('fragshort ' + r_[0] + c, num(r_[j]), [z.delta_auc, z.cboot_p])
# main results table: medians and quartiles recomputed from the settings (stacking from its own summary)
Gm = {'LogReg': 'logreg', 'SVM (RBF)': 'svm', 'Random Forest': 'rf', 'XGBoost': 'xgb', 'Stacking': 'stack', 'Source-only network': 'net', **NM2}
t = [x for x in rows('tab:main') if x[0] in Gm or x[0].split('^')[0] in Gm]; assert len(t) == 9, [x[0] for x in rows('tab:main')]; allv = {'Sakar': [], 'Oxford': []}
hd = R('tables/primary_table5_cross_corpus'); hd.index = ['logreg', 'svm', 'rf', 'xgb', 'stack']; ad_ = R('primary_auc_models').set_index(['corpus', 'model']).auc
for r_ in t:
    m = Gm[r_[0].split('^')[0]]; cv = 'centred' if m in ('coral', 'cc_coral') else ''
    for c, o_ in (('Sakar', 2), ('Oxford', 6)):
        z = g1(m, c, cv); w = PS[(PS.method == m) & (PS.corpus == c) & (PS.covariance == cv)].auc
        assert int(r_[1].replace('{,}', '')) == z.n_settings and (m == 'stack' or len(w) == z.n_settings), (m, len(w), z.n_settings)
        q = (z['median'], z.q1, z.q3) if m == 'stack' else (w.median(), w.quantile(.25), w.quantile(.75))
        ck(f'main {m} {c}', [r_[o_], r_[o_ + 1], *num(r_[o_ + 2]), r_[o_ + 3]], [z.at_defaults, *q, z.at_grouped_tuning]); allv[c] += [r_[o_], r_[o_ + 1], r_[o_ + 3]]
        ref = hd.loc[m].iloc[1 if c == 'Sakar' else 2] if m in hd.index else (ad_[(c, m)] if (c, m) in ad_.index else None)   # tuned column = headline AUC
        if ref is not None: ck(f'main tuned vs headline {m} {c}', [r_[o_ + 3]], [float(ref)])
bold = re.findall(r'\\textbf\{([\d.]+)\}', block('tab:main')); N += 1
if bold != [max(allv['Sakar']), max(allv['Oxford'])]: bad += 1; print('BOLD', bold, max(allv['Sakar']), max(allv['Oxford']))
DS = R('robust_dann_settings'); q = DS[(DS.corpus == 'Sakar') & np.isclose(DS.lr, 5e-4)].sort_values('grl_final'); nt = ' '.join(block('tab:main').split('^{\\ddagger}')[-1].split()).replace('\\!', '')
fig = [x for x in re.findall(r'[-+]?\d\.\d{2,3}', nt)]; ck('dann note', fig, [*q.auc_dann, q.auc_source_only.iloc[0], *q.delta_auc, *q.cboot_p_uncorrected]); assert 'uncorrected' in nt
# headline numbers of the primary tables against the grid at the tuned settings
for m in hd.index:
    for c, i_ in (('Sakar', 1), ('Oxford', 2)):
        d_ = abs(g1(m, c).at_grouped_tuning - float(hd.loc[m].iloc[i_])); N += 1
        if d_ > 1e-6: bad += 1; print('GRID AT TUNED SETTING DIFFERS', m, c, d_)
SF = R('stacking_audit_folds'); SM = R('stacking_audit_meta'); sf = SF[(SF.features == 'f18')].iloc[:6]
for r_, (_, z) in zip(rows('tab:stackfolds')[1:], sf.iterrows()): ck('stackfolds ' + r_[0], r_[1:], [z.heldout_class0, z.heldout_class1, z.auc_rf, z.auc_xgb, z.auc_svm])
sm = SM[SM.features == 'f18'].set_index('variant'); keys = ['as reported', 'row-level folds', 'planted', '>= 0']; t = rows('tab:stackmeta')[1:]; assert len(t) == 4
for r_, k in zip(t, keys): z = sm[sm.index.str.contains(k, regex=False)].iloc[0]; ck('stackmeta ' + k, r_[1:], [z.coef_rf, z.coef_xgb, z.coef_svm, z.auc_ran])
X4 = R('external_transfer').set_index(['target', 'learner', 'source']); bl = block('tab:external'); t = [x for x in rows('tab:external')]
for tg, ot in (('Sakar', 'Oxford'), ('Oxford', 'Sakar')):
    k0 = next(i for i, x in enumerate(t) if x[0] == f'UCI \\to {tg}'); A_, B_, D_ = t[k0:k0 + 3]; assert B_[0] == f'{ot} \\to {tg}' and D_[0] == 'Difference'
    for o_, m in ((1, 'logreg'), (3, 'svm')):
        u, w = X4.loc[(tg, m, 'UCI')], X4.loc[(tg, m, ot)]
        ck('ext uci', [A_[o_], *num(A_[o_ + 1])], [u.auc, u.cboot_ci_lo, u.cboot_ci_hi]); ck('ext other', [B_[o_], *num(B_[o_ + 1])], [w.auc, w.cboot_ci_lo, w.cboot_ci_hi])
        ck('ext diff', [D_[o_], *num(D_[o_ + 1])], [w.delta_vs_uci, w.delta_ci_lo, w.delta_ci_hi]); ck('ext diff = b - a', [D_[o_]], [w.auc - u.auc])
        ck('ext uci = main table default', [A_[o_]], [g1(m, tg).at_defaults])
pv_ = re.findall(r'multicolumn\{2\}\{c\}\{([\d.]+) \(([\d.]+)\)\}', bl); w4 = X4.dropna(subset=['delta_p']); w4 = w4.assign(h=holm(list(w4.delta_p))); assert len(pv_) == 4 and np.allclose(w4.h, w4.delta_holm_p)
for (a_, b_), (_, z) in zip(pv_, w4.iterrows()): ck('ext p', [a_, b_], [z.delta_p, z.h])
for r in rows('tab:centring')[1:]:
    cp, cv = r[0], 'uncentred' if 'ncentred' in r[1] else 'mean-centred (Algorithm 1)'; z = cc[(cc.corpus == cp) & (cc.covariance == cv)].set_index('model_b')
    ck(f'centring {cp} {cv}', [r[2], r[3], r[4], r[5], r[6], r[7]], [z.auc_b['coral'], z.auc_a['coral'], z.delta_auc['svm'], z.cboot_p['svm'], z.delta_auc['coral'], z.cboot_p['coral']])
sn = R('tables/sensitivity_row_level_tuning')
for r, (_, v) in zip(rows('tab:rowlevel')[-8:], sn.iterrows()): ck('rowlevel ' + r[0], r[1:], v.iloc[1:].astype(float))
# ---- speaker identity: rebuilt from the CSVs and searched for in the text
sec = ' '.join(code.split())
def has(t, what, table=None):
    global N, bad
    N += 1
    if t not in (' '.join(block(table).replace('\\!', '').split()) if table else sec): bad += 1; print('MISSING', what, '->', t)
p=R('p2_identity_probe').set_index('model').loc['xgb']
has(f'{p.accuracy*100:.1f}\\%','probe top-1'); has(f'{p.top5_accuracy*100:.1f}\\%','probe top-5'); has(f'{p.chance_accuracy_majority*100:.1f}\\% and {p.chance_top5_most_frequent*100:.1f}\\%','chance')
c=R('p2_updrs_crossing').iloc[-1]; has(f'Only {int(c.crosses_30)} of the 42','crossing'); has(f'The other {int(c.n_subjects_always_0+c.n_subjects_always_1)}, who','constant'); has(f'{100*(1-c.n_recordings_in_crossing_subjects/c.n_recordings):.0f}\\% of the recordings','share')
k=R('p2_nn1_vs_xgb'); a=k[(k.model=='nn1')].set_index('features'); f=a.loc['f18']; g=a.loc['acoustic16']
has(f'reaches {f.auc:.3f} AUC','1nn'); has(f'{100*f.nn_same_subject_rate:.1f}\\%','same patient'); has(f'{g.auc:.3f} and {100*g.nn_same_subject_rate:.1f}\\%','acoustic'); has(f"(XGBoost: {R('tables/primary_table3_internal').iloc[3, 3]:.3f})",'xgb')
o=R('p2_split_overlap').iloc[0]; has(f'only {int(o.n_distinct_folds)} of the {int(o.n_folds_total)} are distinct','folds')
A=R('p2_sgkf_repeated').groupby('learner').auc.mean(); B=R('p2_subject_split_repeated').groupby('learner').auc.mean(); P=R('p2_patient_level_auc').groupby('learner').patient_auc_majority_label.mean(); Q=R('p2_subject_split_patient_auc').groupby('learner').patient_auc_majority_label.mean(); T=R('p2_permutation_test').set_index('learner')
for m,l in zip(['logreg','svm','rf','xgb','stack'],['Logistic Regression','SVM (RBF)','Random Forest','XGBoost','Stacking']):
    pv=f'{T.p_two_sided[m]:.2f}' if m in T.index else '---'
    has(f'{l} & {A[m]:.3f} & {B[m]:.3f} & {P[m]:.3f} & {Q[m]:.3f} & {pv}','row','tab:leakage'); pass
al=pd.concat([A,B]); has(f'between {al.min():.2f} and {al.max():.2f}','range'); has(f'{T.null_q025.min():.2f}--{T.null_q975.max():.2f}','null range'); assert T.p_two_sided.min()>=.15,T.p_two_sided.min()
# ---- table of selected settings
if 'tab:models' in code:
    import ast
    h = R('p0_selected_hyperparams'); h = h[h.protocol.str.startswith('group (') & h.outer_fold.isna() & (h.model != 'stack')]; h = {(r.feature_set, r.model): ast.literal_eval(r.params) for r in h.itertuples()}; dt = R('primary_dann_tuning'); dt = dt[dt.selected].set_index('target')
    a, b = h['f18', 'xgb'], h['f13', 'xgb']; sec_ = sec; sec = ' '.join(block('tab:models').replace('\\!', '').replace('$', '').split())
    for m_ in ('logreg', 'svm', 'rf'): assert h['f18', m_] == h['f13', m_]
    assert {k: v for k, v in a.items() if k != 'max_depth'} == {k: v for k, v in b.items() if k != 'max_depth'}
    has(f"LogReg & \\ell_2, C=0.001, " if h['f18', 'logreg']['clf__C'] == .001 else '?', 'settings LogReg'); has(f"C={h['f18', 'svm']['clf__C']}, \\gamma={h['f18', 'svm']['clf__gamma']},", 'settings SVM')
    r_ = h['f18', 'rf']; has(f"{r_['n_estimators']} trees, max\\_depth ={r_['max_depth']}, min\\_split ={r_['min_samples_split']}", 'settings RF')
    has(f"{a['n_estimators']} trees, lr ={a['learning_rate']}, max\\_depth ={a['max_depth']} / {b['max_depth']}, subsample ={a['subsample']}", 'settings XGBoost')
    tx = {.001: '10^{-3}', .0005: '5\\times10^{-4}'}; has(f"Sakar: lr ={tx[dt.lr['Sakar']]}, \\lambda annealed 0\\to{dt.grl_final['Sakar']:.0f}; Oxford: lr ={tx[dt.lr['Oxford']]}, 0\\to{dt.grl_final['Oxford']:.0f}", 'settings DANN'); sec = sec_
# ---- every decimal number in the running text: tied to a result cell by its phrase (text_numbers.py), or a design setting, or cited
NUM = r'([+-]?\d+\.\d+)'
def compile_phrase(t): return re.compile(r'\s*'.join({'#': NUM, '@': r'(\d+)'}.get(w) or re.escape(w) for w in re.findall(r'[#@=,]|[^\s#@=,]+', t)))   # spaces around = , and numbers are free
PHRASES = [(t, compile_phrase(t), v) for t, v in rules(R)]; used = set(); BODY = {}
for name, c in SRC.items():
    b = c[c.index('\\begin{document}'):c.index('\\begin{thebibliography}')]
    b = re.sub(r'\\begin\{(tabular[x*]?)\}.*?\\end\{\1\}', '', b, flags=re.S)
    b = re.sub(r'\\includegraphics\[[^]]*\]|\\\\\[[^]]*\]|[\d.]+\\(text|column)width|\\setlength\{\\tabcolsep\}\{[^}]*\}|\\rule\{[^}]*\}\{[^}]*\}|\\(?:url|nolinkurl)\{[^}]*\}|\\href\{[^}]*\}|\bv\d+\.\d+\b|Opus \d\.\d', '', b).replace('\\!', '').replace('$', '').replace('~', ' ')
    BODY[name] = b = ' '.join(b.split()); seen = set()
    for t, rx, v in PHRASES:
        for m in rx.finditer(b):
            used.add(t)
            for k, x in enumerate(v, 1):
                g_ = m[k]; seen.add(m.start(k) + (g_[0] in '+-')); N += 1
                d = len(g_.partition('.')[2])
                if abs(float(g_) - float(x)) > .5 * 10 ** -d + 1e-9: bad += 1; print(f'WRONG {name}: {g_}, the result files give {x:.{d + 2}f} | {m[0][:150]}')
    n = 0
    for m in re.finditer(r'\d+\.\d+', b):
        n += 1; ctx = b[max(0, m.start() - 60):m.end() + 30]
        if m.start() in seen or any(re.search(p, ctx) for p in DESIGN) or any(x in ctx for x in CITED): continue
        bad += 1; print(f'NOT TIED TO A RESULT {name}: {m[0]} | {ctx}')
    print(f'{name}: {n} decimal numbers in the text, {len(seen)} tied to a result cell')
    if '\\begin{abstract}' in c:
        a = c[c.index('\\begin{abstract}') + 16:c.index('\\end{abstract}')]; a = re.sub(r'\\(emph|textbf|textit)\{([^}]*)\}', r'\2', a)
        print(f'{name}: abstract {len(a.split())} words')
for t, _, _ in PHRASES:
    if t not in used: print('note: phrase no longer in the text:', t)
tabs = [l for l in re.findall(r'\\label\{(tab:\w+)\}', own)]; print('tables in this version:', len(tabs), ' '.join(x[4:] for x in tabs))
print('table and identity numbers checked', N, '| mismatches', bad); fail += bad
print('RESULT:', 'ok' if not fail else f'{fail} problem(s)'); sys.exit(bool(fail))
