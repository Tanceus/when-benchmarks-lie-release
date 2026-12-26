"""Phrases of the paper that hold numbers, each tied to the result cells it must equal. Used by check_numbers.py.

rules(R) returns (phrase, values). In a phrase, # stands for a decimal number and @ for a whole number; $, \\! and line breaks are ignored.
"""
def rules(R):
    def g(m, c, col, cov=None):
        d = R('robust_grid_summary'); d = d[(d.method == m) & (d.corpus == c)]; d = d[d.covariance == cov] if cov else d
        assert len(d) == 1, (m, c, cov); return d[col].iloc[0]
    I = R('tables/primary_table3_internal').set_index('Learner'); K = R('tables/primary_table4_groupkfold').set_index('Learner')
    ran = lambda l: I.loc[l, 'ROC-AUC']; gkf = lambda l: K.loc[l, 'GroupKFold AUC']
    LR, SV, RF, XG = [next(x for x in I.index if x.lower().startswith(k)) for k in ('log', 'svm', 'random', 'xgb')]; ST = next(x for x in I.index if x.lower().startswith('stack'))
    drop = {l: ran(l) - gkf(l) for l in (LR, SV, RF, XG)}
    S = R('robust_same_learner'); S = S[S.role.str.startswith('main family')].set_index(['corpus', 'adapted'])
    s = lambda c, m, col='delta_auc': S.loc[(c, m), col]
    F = R('robust_fragility'); fr = lambda cl, c, cond, col='value': F[F.claim.str.startswith(cl) & (F.corpus == c) & F.condition.str.startswith(cond)][col].iloc[0]
    def pair(a, b, c, col, t='primary_auc_tests'):
        d = R(t); d = d[d.corpus == c]; x = d[(d.model_a == a) & (d.model_b == b)]; y = d[(d.model_a == b) & (d.model_b == a)]
        if len(x): return x[col].iloc[0]
        return y[col].iloc[0] if col == 'cboot_p' else -y[{'cboot_ci_lo': 'cboot_ci_hi', 'cboot_ci_hi': 'cboot_ci_lo'}.get(col, col)].iloc[0]
    M = R('primary_auc_models').set_index(['corpus', 'model']).auc; m = lambda c, k: M[(c, k)]
    P = R('primary_adaptation'); ad = lambda c, k, col, seed=None: P[(P.corpus == c) & (P.model == k) & (P.covariance != 'uncentred') & (P.Method.str.contains(f'seed {seed}') if seed else ~P.Method.str.contains('seed '))][col].iloc[0]
    seeds = lambda c, col: [ad(c, 'dann', col, x) for x in (42, 123, 456)]
    H = R('primary_threshold'); th = lambda r, col: H[(H.model == 'svm') & H.rule.str.startswith(r)][col].iloc[0]
    C = R('primary_calibration'); C = C[C.features == 'f13']; cal = lambda c, col: C[C.corpus.str.startswith(c)][col]
    i = R('p2_identity_probe').set_index('model').loc['xgb']; nn = R('p2_nn1_vs_xgb'); nn = nn[nn.model == 'nn1'].set_index('features')
    X = R('external_transfer').set_index(['target', 'learner', 'source']); x = lambda t, l, sc, col='auc': X.loc[(t, l, sc), col]
    LD = R('robust_logreg_default'); LD = LD[(LD.corpus == 'Sakar') & (LD.model_b == 'cc_coral') & LD.settings_b.str.startswith('patient')].iloc[0]
    D = R('robust_dann_settings'); D = D[(D.corpus == 'Sakar') & (D.lr == 5e-4)].sort_values('grl_final')
    Q = R('stacking_audit_meta').set_index(['features', 'variant']); q = lambda v, col='auc_ran': Q.loc['f18'][Q.loc['f18'].index.str.startswith(v)][col].iloc[0]
    QG = R('stacking_audit_grid').set_index('features').loc['f18']
    pp = R('primary_groupkfold_permutation').set_index('learner'); ks = R('tables/fig4_ks_uci_vs_sakar').set_index('feature')
    fo = R('primary_groupkfold_folds'); fo = lambda k, d=fo: d[d.model == k].auc
    cv_ = R('primary_groupkfold_folds'); cv_ = cv_[cv_.model == 'xgb']; ALL = int(cv_.n_test.sum()); POS = round((cv_.n_test * cv_.test_prevalence).sum())
    cr = R('p2_updrs_crossing').iloc[-1]; T = R('p2_permutation_test'); rep = [y for t in ('p2_sgkf_repeated', 'p2_subject_split_repeated') for y in R(t).groupby('learner').auc.mean()]
    pat = [y for t in ('p2_patient_level_auc', 'p2_subject_split_patient_auc') for y in R(t).groupby('learner').patient_auc_majority_label.mean()]
    L = R('primary_lead_claim'); ld = lambda t, c, k, col: L[(L.tuning == t) & (L.corpus == c) & L.test.str.startswith(k)][col].iloc[0]
    z = R('tables/sensitivity_row_level_tuning'); SVMROW = z[z.Learner.str.startswith('SVM')].random_row.iloc[0]
    SR = 'sensitivity_row_level_auc_tests'; cc, ps = 'CC-CORAL gain', 'cboot_p'
    U = R('robust_same_learner'); u = lambda pr, c, k, col, cov='uncentred': U[U.protocol.str.startswith(pr) & (U.corpus == c) & (U.adapted == k) & (U.covariance == cov)][col].iloc[0]
    hp = R('p0_selected_hyperparams'); hp = hp[hp.protocol.str.startswith('group (') & hp.outer_fold.isna()].inner_cv_auc.dropna(); dt = R('primary_dann_tuning'); best = [*hp, *dt[dt.selected].mean_auc_heldout_uci_patients]
    o = U[U.protocol.isin(['library defaults', 'grid median']) & (U.covariance != 'uncentred') & (U.adapted == 'dann')].cboot_p; assert len(o) == 4
    fo_new = R('stacking_audit_folds'); fo_new = fo_new[fo_new.fold.astype(str).str.startswith('outer mean') & (fo_new.features == 'f18')].auc_stack.iloc[0]
    dd = lambda c, w: (g('dann', c, 'at_defaults') - g('net', c, 'at_defaults')) if w == 'd' else (g('dann', c, 'median') - g('net', c, 'median'))
    sv, lr = (lambda c, col: g('svm', c, col)), (lambda c, col: g('logreg', c, col)); co = lambda c, col: g('coral', c, col, 'centred')
    return [
    # abstract, introduction, conclusion
    ("raised an SVM's AUC from # to # (p=#)", [m('Sakar', 'svm'), m('Sakar', 'cc_coral'), s('Sakar', 'cc_coral', ps)]),
    ("Holm correction over six tests (p=#)", [s('Sakar', 'cc_coral', 'holm_p')]), ("vanished at library defaults (#) and the hyperparameter-grid median (#)", [fr(cc, 'Sakar', 'library'), fr(cc, 'Sakar', 'grid')]),
    ("best Sakar AUC (#, no", [lr('Sakar', 'at_defaults')]), ("XGBoost fell from # on a random split to # on held-out patients, no better than chance (permutation p=#)", [ran(XG), gkf(XG), pp.p_two_sided['xgb']]),
    ("named the speaker of #\\% of recordings (guessing: #\\%)", [100 * i.accuracy, 100 * i.chance_uniform]), ("Stacking scored # on the random split", [ran(ST)]),
    ("collapsed from an AUC of # to #, and every other learner fell to between # and #", [ran(XG), gkf(XG), gkf(SV), gkf(LR)]), ("Our best AUC on Sakar, #,", [lr('Sakar', 'at_defaults')]),
    ("largest tuned gain, # for", [s('Sakar', 'cc_coral')]), ("highest Sakar AUC, #, belongs", [lr('Sakar', 'at_defaults')]), ("moves from # AUC (random split) to # (GroupKFold)", [ran(XG), gkf(XG)]),
    ("names the speaker for #\\% of recordings against a chance level of #\\%", [100 * i.accuracy, 100 * i.chance_uniform]), ("negative weights and scores # on the random split", [ran(ST)]), ("the same base learners stack to #", [q('control: same bases')]),
    ("moving its SVM from # to # AUC (p = #)", [m('Sakar', 'svm'), m('Sakar', 'cc_coral'), s('Sakar', 'cc_coral', ps)]), ("over six tests (p = #) and becomes a loss at library defaults (#) and at the grid median (#)", [s('Sakar', 'cc_coral', 'holm_p'), fr(cc, 'Sakar', 'library'), fr(cc, 'Sakar', 'grid')]),
    ("(# against #, p=#)", [m('Oxford', 'dann'), m('Oxford', 'logreg'), pair('dann', 'logreg', 'Oxford', ps)]), ("XGBoost reached #. With patients kept apart, in tuning and in testing, it reached #", [ran(XG), gkf(XG)]),
    ("identify the speaker in #\\% of held-out", [100 * i.accuracy]), ("held-out patients scored # on the random split", [ran(ST)]),
    # methods and captions
    ("(the best means run from # to #)", [min(best), max(best)]), ("The XGBoost refit in this test scores #", [pp.observed_in_test['xgb']]), ("The drop to GroupKFold is #--# absolute AUC for the tree ensembles and #--# for", [drop[RF], drop[XG], drop[LR], drop[SV]]),
    # results: internal, GroupKFold, stacking, identity
    ("XGBoost achieves # accuracy and # ROC-AUC", [I.loc[XG, 'Accuracy'], ran(XG)]), ("the same pipeline scores #, which", [R('primary_with_updrs').select_dtypes('number').filter(like='auc').iloc[0, 0]]), ("Stacking scores #, far", [ran(ST)]),
    ("differs from chance (p\\geq#, two-sided)", [pp.p_two_sided.min()]), ("bars reach #--# for the two tree", [ran(RF), ran(XG)]), ("start at only #--# and still lose # and #", [ran(LR), ran(SV), drop[LR], drop[SV]]),
    ("XGBoost ranges from # to # and Random Forest from # to #", [fo('xgb').min(), fo('xgb').max(), fo('rf').min(), fo('rf').max()]),
    ("Stacking scores # on the random split, although two of its base learners score # (Random Forest) and # (XGBoost)", [ran(ST), q('base learner alone: rf'), q('base learner alone: xgb')]), ("the unchanged code scores #. The # is", [q('control: planted'), ran(ST)]),
    ("names the right patient for #\\% of the test recordings of a random split (top five: #\\%). Chance level is 1/42, or #\\%", [100 * i.accuracy, 100 * i.top5_accuracy, 100 * i.chance_uniform]),
    ("nearest-neighbour rule reaches # AUC on the random split (XGBoost: #), and the nearest recording comes from the same patient #\\%", [nn.auc['f18'], ran(XG), 100 * nn.nn_same_subject_rate['f18']]),
    ("mean AUC between # and #", [min(rep), max(rep)]), ("significantly different from chance (p\\geq#", [T.p_two_sided.min()]), ("null range spans roughly #--#", [T.null_q025.min(), T.null_q975.max()]),
    # results: transfer, calibration, threshold
    ("DANN scores #, #, and #, against # for the source-only network at the same rate (#, #, and #; uncorrected p=#, #, and #)", [*D.auc_dann, D.auc_source_only.iloc[0], *D.delta_auc, *D.cboot_p_uncorrected]),
    ("reaches # at its library defaults and stays between # and # over", [lr('Sakar', 'at_defaults'), lr('Sakar', 'q1'), lr('Sakar', 'q3')]), ("tuned CC-CORAL at #, and the bootstrap cannot separate the two (#, 95\\% CI [#, #], p=#)", [m('Sakar', 'cc_coral'), LD.delta_auc, LD.cboot_ci_lo, LD.cboot_ci_hi, LD.cboot_p_uncorrected]),
    ("Oxford/Kaggle: # when tuned and, among defaults, #. Only at the grid median does the SVM lead (#)", [m('Oxford', 'logreg'), lr('Oxford', 'at_defaults'), sv('Oxford', 'median')]), ("the SVM alone runs from # to # on Sakar", [sv('Sakar', 'min'), sv('Sakar', 'max')]),
    ("do score above # (up to #, for CORAL)", [lr('Sakar', 'at_defaults'), co('Sakar', 'max')]), ("Brier ratio of the same models runs from # to #", [(cal('Sakar', 'brier_raw').values / cal('UCI', 'brier_raw').values).min(), (cal('Sakar', 'brier_raw').values / cal('UCI', 'brier_raw').values).max()]),
    ("the positive rate scores # on Sakar, and no model beats it. The same holds on Oxford/Kaggle (#)", [cal('Sakar', 'brier_prevalence_only_target').iloc[0], cal('Oxford', 'brier_prevalence_only_target').iloc[0]]),
    ("ECE rises from #--# on UCI to #--# on Sakar", [cal('UCI', 'ece_raw').min(), cal('UCI', 'ece_raw').max(), cal('Sakar', 'ece_raw').min(), cal('Sakar', 'ece_raw').max()]), ("corrected Brier score is #--#, still worse than the baseline, and ECE is #--#", [f(cal('Sakar', k)) for k in ('brier_isotonic', 'ece_isotonic') for f in (min, max)]),
    ("picks t^{*}=#, where F1 is # but specificity is # and balanced accuracy #:", [th('F1', c) for c in ('threshold', 'f1', 'specificity', 'bal_acc')]), ("picks t=#, only # higher, with F1 #, specificity #, and balanced accuracy #", [th('Youden', 'threshold'), th('Youden', 'threshold') - th('F1', 'threshold'), *[th('Youden', c) for c in ('f1', 'specificity', 'bal_acc')]]),
    ("The default t=# gives F1 # and balanced accuracy #", [th('default', c) for c in ('threshold', 'f1', 'bal_acc')]),
    # results: adaptation
    ("raises the AUC of the SVM from # to #, a gain of # with an uncorrected p-value of # and a Holm-corrected one of #. In every other test p\\geq# before", [m('Sakar', 'svm'), m('Sakar', 'cc_coral'), s('Sakar', 'cc_coral'), s('Sakar', 'cc_coral', ps), s('Sakar', 'cc_coral', 'holm_p'), sorted(S.cboot_p)[1]]),
    ("does not improve on the SVM (# on Sakar, # on Oxford/Kaggle), and CC-CORAL lowers the point estimate on Oxford/Kaggle (#)", [s('Sakar', 'coral'), s('Oxford', 'coral'), s('Oxford', 'cc_coral')]), ("(sensitivity # and #)", [ad('Sakar', 'cc_coral', 'sens'), ad('Sakar', 'svm', 'sens')]),
    ("UCI alone: # on Sakar (p=#) and # on Oxford/Kaggle (p=#)", [s('Sakar', 'dann'), s('Sakar', 'dann', ps), s('Oxford', 'dann'), s('Oxford', 'dann', ps)]), ("Its three seeds score #, #, and # on Sakar, a spread of #", [*sorted(seeds('Sakar', 'auc')), max(seeds('Sakar', 'auc')) - min(seeds('Sakar', 'auc'))]),
    ("DANN (#) falls short of logistic regression (#) by # (p=#", [m('Oxford', 'dann'), m('Oxford', 'logreg'), pair('logreg', 'dann', 'Oxford', 'delta_auc'), pair('dann', 'logreg', 'Oxford', ps)]),
    ("ahead of CORAL on Sakar before correction (#, p=#), and no pair on Oxford/Kaggle can be told apart (p\\geq#)", [pair('cc_coral', 'coral', 'Sakar', 'delta_auc'), pair('cc_coral', 'coral', 'Sakar', ps), min(pair(a, b, 'Oxford', ps) for a, b in SEC)]),
    ("six main tests its corrected p-value is #. Counted as a best-against-best test, with one comparison per corpus, it would be #", [s('Sakar', 'cc_coral', 'holm_p'), min(1, 2 * ld('patient-grouped', 'Sakar', 'best adapted', ps))]),
    ("CC-CORAL scores # and the SVM #, a difference of # (p=#). At the grid median the two score # and # (#, p=#)", [g('cc_coral', 'Sakar', 'at_defaults', 'centred'), sv('Sakar', 'at_defaults'), fr(cc, 'Sakar', 'library'), fr(cc, 'Sakar', 'library', ps), g('cc_coral', 'Sakar', 'median', 'centred'), sv('Sakar', 'median'), fr(cc, 'Sakar', 'grid'), fr(cc, 'Sakar', 'grid', ps)]),
    ("shrink the tuned gain to # (p=#). Row-level tuning gives a larger gain over the SVM (#, p=#), but only because it leaves the SVM at #. An unadapted logistic regression then scores #", [fr(cc, 'Sakar', 'grouped tuning, unc'), fr(cc, 'Sakar', 'grouped tuning, unc', ps), fr(cc, 'Sakar', 'row'), fr(cc, 'Sakar', 'row', ps), pair('cc_coral', 'svm', 'Sakar', 'auc_b', SR), fr('LogReg', 'Sakar', 'row')]),
    ("source-only network by at most # (p\\geq#)", [max(dd(c, w) for c in ('Sakar', 'Oxford') for w in 'dm'), o.min()]),
    ("is # against # from UCI (#, p=#)", [x('Oxford', 'logreg', 'Sakar'), x('Oxford', 'logreg', 'UCI'), x('Oxford', 'logreg', 'Sakar', 'delta_vs_uci'), x('Oxford', 'logreg', 'Sakar', 'delta_p')]),
    ("Jitter(\\%)} is # on UCI and # on Sakar", [ks.mean_uci['Jitter(%)'], ks.mean_sakar['Jitter(%)']]), ("mean of HNR shifts from # to #", [ks.mean_uci['HNR'], ks.mean_sakar['HNR']]),
    ("because it misses @\\% of the PD recordings", [100 * (1 - th('default', 'recall'))]), ("ahead in @ of @ grid points on Sakar and in @ of @ on Oxford", [s(c, 'cc_coral', k) for c in ('Sakar', 'Oxford') for k in ('grid_settings_with_gain', 'grid_settings')]),
    ("not of rows (@ on Sakar, @ on Oxford/Kaggle)", [R('primary_auc_tests').set_index('corpus').n_subjects[c].iloc[0] for c in ('Sakar', 'Oxford')]), ("of the Sakar subjects (@) and scored on the remaining 70\\% (@)", [th('F1', 'n_tune_subjects'), th('F1', 'n_eval_subjects')]),
    ("Only @ of the @ patients ever cross", [cr.crosses_30, cr.n_subjects]), ("The other @, who contribute @\\% of the recordings", [cr.n_subjects_always_0 + cr.n_subjects_always_1, 100 * (1 - cr.n_recordings_in_crossing_subjects / cr.n_recordings)]),
    # discussion, guidelines
    ("The drop from # to # is consistent with", [ran(XG), gkf(XG)]), ("higher AUC on Sakar (# at library defaults) and Oxford (# after tuning)", [lr('Sakar', 'at_defaults'), m('Oxford', 'logreg')]), ("A single tuned comparison, with p=#,", [s('Sakar', 'cc_coral', ps)]),
    ("a Sakar AUC in the #--# range", [min(g(k, 'Sakar', 'at_defaults') for k in ('logreg', 'svm', 'rf', 'xgb')), lr('Sakar', 'at_defaults')]), ("Random splits overstate AUC by #--#", [min(drop.values()), max(drop.values())]),
    # supplementary
    ("XGBoost names the right patient for #\\% of the test recordings, and the right patient is among its top five guesses for #\\%. Chance level is 1/42, or #\\%; always guessing the most frequent patients gives #\\% and #\\%", [100 * v for v in (i.accuracy, i.top5_accuracy, i.chance_uniform, i.chance_accuracy_majority, i.chance_top5_most_frequent)]),
    ("rule reaches # AUC on the random split with the 18-feature set (XGBoost: #). The closest recording comes from the same patient #\\%", [nn.auc['f18'], ran(XG), 100 * nn.nn_same_subject_rate['f18']]), ("the two figures are # and #\\%", [nn.auc['acoustic16'], 100 * nn.nn_same_subject_rate['acoustic16']]),
    ("per patient leaves every learner at # or below", [max(pat)]), ("finds no learner significantly different from chance (p\\geq#)", [T.p_two_sided.min()]), ("a shift of # in t moves specificity from # to #", [th('Youden', 'threshold') - th('F1', 'threshold'), th('F1', 'specificity'), th('Youden', 'specificity')]), ("F1 is highest at t=#", [th('F1', 'threshold')]),
    ("(#), falls short of logistic regression (#) by # (p = #). With only 32 speakers, the interval [#,#]", [m('Oxford', 'dann'), m('Oxford', 'logreg'), pair('logreg', 'dann', 'Oxford', 'delta_auc'), pair('dann', 'logreg', 'Oxford', ps), pair('dann', 'logreg', 'Oxford', 'cboot_ci_lo'), pair('dann', 'logreg', 'Oxford', 'cboot_ci_hi')]),
    ("gives the same reading (p = # on Sakar, p = # on", [ld('patient-grouped', c, 'same', ps) for c in ('Sakar', 'Oxford')]), ("ahead of CORAL by # on Sakar (p=#, uncorrected) and level on Oxford/Kaggle (#, p=#)", [pair('cc_coral', 'coral', c, k) for c in ('Sakar', 'Oxford') for k in ('delta_auc', ps)]),
    ("above the tuned logistic regression (p = #) on Sakar, and its lead over DANN is borderline (p=#). No other pair on Sakar (p\\geq#) and no pair on Oxford/Kaggle (p\\geq#)", [pair('cc_coral', 'logreg', 'Sakar', ps), pair('cc_coral', 'dann', 'Sakar', ps), min(pair(a, b, 'Sakar', ps) for a, b in SEC[3:]), min(pair(a, b, 'Oxford', ps) for a, b in SEC)]),
    ("below the SVM at library defaults (# on Sakar, # on Oxford/Kaggle) and at the grid median (# and #)", [co(c, k) - sv(c, k) for k in ('at_defaults', 'median') for c in ('Sakar', 'Oxford')]), ("each time, but by at most #, and none of these four DANN differences can be told from zero (p\\geq#)", [max(dd(c, w) for c in ('Sakar', 'Oxford') for w in 'dm'), o.min()]),
    ("logistic regression scores # on Sakar, against # from UCI (#, p=#). The SVM barely moves on Sakar (#) and falls to #, chance level, from Sakar to Oxford/Kaggle (#, p=#)", [x('Sakar', 'logreg', 'Oxford'), x('Sakar', 'logreg', 'UCI'), x('Sakar', 'logreg', 'Oxford', 'delta_vs_uci'), x('Sakar', 'logreg', 'Oxford', 'delta_p'), x('Sakar', 'svm', 'Oxford', 'delta_vs_uci'), x('Oxford', 'svm', 'Sakar'), x('Oxford', 'svm', 'Sakar', 'delta_vs_uci'), x('Oxford', 'svm', 'Sakar', 'delta_p')]),
    ("On Sakar, F1 is #, #, and # across seeds, and specificity never drops below #", [*seeds('Sakar', 'f1'), min(seeds('Sakar', 'spec'))]), ("AUC runs from # to # on Sakar and from # to # on Oxford", [f(seeds(c, 'auc')) for c in ('Sakar', 'Oxford') for f in (min, max)]),
    ("raises the random-split AUC of the SVM from # to # and lowers its Sakar AUC from # to #. CORAL then ranks Sakar speakers worse than chance (#)", [ran(SV), SVMROW, m('Sakar', 'svm'), pair('cc_coral', 'svm', 'Sakar', 'auc_b', SR), pair('coral', 'svm', 'Sakar', 'auc_a', SR)]),
    ("on Sakar, DANN (#) against logistic regression (#), #, 95\\% CI [#,#], p=#; on Oxford/Kaggle, DANN (#) against the SVM (#), #, [#, #], p=#", [ld('row-level', c, 'best adapted', k) for c in ('Sakar', 'Oxford') for k in ('auc_a', 'auc_b', 'delta_auc', 'cboot_ci_lo', 'cboot_ci_hi', ps)]), ("improves on its own SVM on Sakar (#, p=#)", [fr(cc, 'Sakar', 'row'), fr(cc, 'Sakar', 'row', ps)]),
    ("differs from the SVM by # on Sakar (p=#) and # on Oxford/Kaggle (p=#)", [u('grid median', c, 'cc_coral', k) for c in ('Sakar', 'Oxford') for k in ('delta_auc', ps)]), ("drops to #, it gains # on Sakar (p=#, uncorrected), but at # it still trails logistic regression (#)", [u('row-level', 'Sakar', 'cc_coral', 'auc_unadapted'), u('row-level', 'Sakar', 'cc_coral', 'delta_auc'), u('row-level', 'Sakar', 'cc_coral', ps), u('row-level', 'Sakar', 'cc_coral', 'auc_adapted'), fr('LogReg', 'Sakar', 'row')]),
    ("on the random split is # and the highest is #", [QG.auc_ran_median, QG.auc_ran_max]), ("the stack averages # over five", [fo_new]),
    ("Chance level is 1/42, or #\\%; always guessing the most frequent patients gives #\\% and #\\%", [100 * v for v in (i.chance_uniform, i.chance_accuracy_majority, i.chance_top5_most_frequent)]),
    ("@,@ of the @,@ recordings (@\\%) are positive", [POS // 1000, POS % 1000, ALL // 1000, ALL % 1000, 100 * POS / ALL]), ("can show a gain (here p=#)", [s('Sakar', 'cc_coral', ps)]),
    ]
SEC = [('cc_coral', 'coral'), ('cc_coral', 'logreg'), ('cc_coral', 'dann'), ('coral', 'logreg'), ('dann', 'svm'), ('dann', 'logreg'), ('dann', 'coral'), ('svm', 'logreg')]
