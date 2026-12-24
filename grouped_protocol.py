#!/usr/bin/env python
"""Primary protocol: every hyper-parameter is chosen with GroupKFold(subject#) on the UCI training rows.

  Tables III, IV, V, VI, VII  learners, calibration, CORAL, CC-CORAL (Algorithm 1, centred), DANN (3 seeds)
  AUC tests                   subject-clustered bootstrap on Sakar and Oxford, every pair, same resamples
  Best vs best (secondary)    best adapted vs best unadapted model on each target corpus
  Permutation test            patient-level label permutation for the GroupKFold AUC of Table IV
  Sensitivity table           the same quantities with row-level (StratifiedKFold) tuning
  Target-label audit          every place where labels of a target corpus are read

No score is inverted and no model, score or hyper-parameter depends on a target label.
CORAL and CC-CORAL refit the group-tuned SVM on aligned source data, so "same learner unadapted" is that SVM.
The main tests (each adapted method vs its own unadapted learner, Holm-corrected) are in robustness.py.
Called by make_all.py. The two long steps can be run first: grouped_protocol.py --only dann | --only perm.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from itertools import combinations
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import leakage_mechanism as LM
import make_all as M
import pdv_common as C

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

BASE = ["logreg", "svm", "rf", "xgb"]
ADAPTED = ["coral", "cc_coral", "dann"]
TARGETS = {"sak": "Sakar", "oxf": "Oxford"}


def log(msg: str) -> None:
    print(f"[grouped {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# DANN: settings chosen on held-out UCI patients
# ---------------------------------------------------------------------------
def dann_grid(cfg: dict) -> List[Dict[str, float]]:
    g = cfg["grouped"]["dann_grid"]
    return [{"grl_final": float(a), "lr": float(b)} for a in g["grl_final"] for b in g["lr"]]


def dann_cv_fold(cfg: dict, D: dict, target: str, hp: Dict[str, float], fold: int) -> float:
    """AUC on held-out UCI patients. The target corpus enters through its unlabelled features only."""
    tr = D["tr"]
    X, y, g = D["uci"][cfg["features"]["f13"]].values[tr], D["y"][tr], D["g"][tr]
    a, b = list(C.group_cv(cfg).split(X, y, g))[fold]
    assert not set(g[a]) & set(g[b])
    sc = StandardScaler().fit(X[a])
    c1 = dict(cfg, dann=dict(cfg["dann"], torch_threads=cfg["grouped"]["dann_tune_threads"]))
    p = C.train_dann_predict(sc.transform(X[a]), y[a], sc.transform(D[target]["X"]), cfg["seed"], c1, hp,
                             X_eval=sc.transform(X[b]))
    return float(roc_auc_score(y[b], p))


def _dann_cv_job(cfg: dict, D: dict, target: str, hp: Dict[str, float], fold: int) -> float:
    name = f"gp_danncv_{target}_l{hp['grl_final']:g}_lr{hp['lr']:g}_f{fold}"
    out = C.checkpoint(cfg, name, lambda: dann_cv_fold(cfg, D, target, hp, fold), dann_cv_fold,
                       extra=[hp, cfg["grouped"]["dann_tune_threads"]])
    log(f"  {name}: {out:.3f}")
    return out


def dann_tune(cfg: dict, D: dict) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    grid, nf = dann_grid(cfg), cfg["cv"]["group_folds"]
    jobs = [(t, i, f) for t in TARGETS for i in range(len(grid)) for f in range(nf)]
    log(f"DANN tuning: {len(jobs)} runs")
    res = Parallel(n_jobs=C.workers(cfg))(delayed(_dann_cv_job)(cfg, D, t, grid[i], f) for t, i, f in jobs)
    val = {j: r for j, r in zip(jobs, res)}
    rows, best = [], {}
    for t, tn in TARGETS.items():
        means = [float(np.mean([val[(t, i, f)] for f in range(nf)])) for i in range(len(grid))]
        k = int(np.argmax(means))
        best[t] = grid[k]
        for i, hp in enumerate(grid):
            rows.append({"target": tn, **hp, "mean_auc_heldout_uci_patients": means[i],
                         **{f"fold{f}": val[(t, i, f)] for f in range(nf)}, "selected": i == k})
    return pd.DataFrame(rows), best


def dann_final(cfg: dict, D: dict, target: str, hp: Dict[str, float], sd: int) -> np.ndarray:
    d = cfg["dann"]
    if hp["grl_final"] == 1.0 and hp["lr"] == d["lr"]:
        return M.dann_run(cfg, D, target, sd, False)   # identical to the lambda=1 configuration

    def go() -> np.ndarray:
        log(f"  DANN {hp} {target} seed {sd}")
        X = D["uci"][cfg["features"]["f13"]].values[D["tr"]]
        sc = StandardScaler().fit(X)
        return C.train_dann_predict(sc.transform(X), D["y"][D["tr"]], sc.transform(D[target]["X"]), sd, cfg, hp)
    return C.checkpoint(cfg, f"gp_dann_{target}_l{hp['grl_final']:g}_lr{hp['lr']:g}_{sd}", go, extra=hp)


# ---------------------------------------------------------------------------
# GroupKFold AUC: permutation test
# ---------------------------------------------------------------------------
def _gkf_stat(key: str, cfg: dict, params: List[dict], X: np.ndarray, y: np.ndarray, g: np.ndarray) -> float:
    """Mean GroupKFold AUC with the per-fold settings that the nested search selected on the real labels."""
    aucs = []
    for (a, b), hp in zip(GroupKFold(n_splits=cfg["cv"]["group_folds"]).split(X, y, g), params):
        if len(np.unique(y[b])) < 2 or len(np.unique(y[a])) < 2:
            continue
        est = C.make_estimator(key, cfg["seed"], scaled=key in C.SCALED_KEYS).set_params(**hp)
        if key == "svm":
            est.set_params(clf__probability=False)
        elif key in ("rf", "xgb"):
            est.set_params(n_jobs=1)
        aucs.append(roc_auc_score(y[b], C.score(est.fit(X[a], y[a]), X[b])))
    return float(np.mean(aucs)) if aucs else float("nan")


def gkf_permutation(cfg: dict, D: dict, learners: Sequence[str] = BASE, part: Tuple[int, int] = (0, 1)
                    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """part=(i, n): only every n-th chunk, to fill the checkpoints side by side (the returned rows are then partial)."""
    G = cfg["grouped"]
    X, y, g = D["uci"][cfg["features"]["f18"]].values, D["y"], D["g"]
    order = np.lexsort((D["uci"]["test_time"].values, g))
    rng = np.random.default_rng(cfg["seed"])
    perms = [LM._block_permute(y, g, order, rng) for _ in range(G["n_perm"])]
    rows, null_rows = [], []
    for key in learners:
        folds = C.checkpoint(cfg, f"nested_{key}", lambda: M.nested_group(cfg, D, key), M.nested_group)
        params = [f[2] for f in folds]
        reported = float(np.mean([roc_auc_score(y[f[0]], f[1]) for f in folds]))
        obs = _gkf_stat(key, cfg, params, X, y, g)
        log(f"GroupKFold permutation test: {key} (reported {reported:.4f}, single-thread refit {obs:.4f})")
        null: List[float] = []
        step = cfg["leakage"]["permutation"]["chunk"]
        for i in range(part[0] * step, len(perms), step * part[1]):
            null += C.checkpoint(cfg, f"gp_perm_{key}_{i:04d}", lambda: Parallel(n_jobs=C.workers(cfg))(
                delayed(_gkf_stat)(key, cfg, params, X, yp, g) for yp in perms[i:i + step]),
                _gkf_stat, LM._block_permute, extra=[str(params), G["n_perm"]])
            log(f"  {key}: {min(i + step, len(perms))}/{len(perms)}")
        v = np.array(null)
        ok = v[np.isfinite(v)]
        hi, lo = (1 + np.sum(ok >= obs)) / (1 + len(ok)), (1 + np.sum(ok <= obs)) / (1 + len(ok))
        rows.append({"learner": key, "statistic": "mean fold AUC, GroupKFold(5)", "groupkfold_auc_table4": reported,
                     "observed_in_test": obs, "score": "decision_function" if key == "svm" else "predict_proba",
                     "n_perm": len(ok), "null_mean": ok.mean(), "null_sd": ok.std(ddof=1),
                     "null_q025": np.quantile(ok, .025), "null_q975": np.quantile(ok, .975),
                     "p_upper_null_ge_obs": hi, "p_lower_null_le_obs": lo, "p_two_sided": min(1.0, 2 * min(hi, lo)),
                     "settings": "per-fold settings from the nested search on the real labels, not re-tuned per permutation"})
        null_rows += [{"learner": key, "perm": i, "null_auc": x} for i, x in enumerate(v)]
    return pd.DataFrame(rows), pd.DataFrame(null_rows)


# ---------------------------------------------------------------------------
# Models on the target corpora
# ---------------------------------------------------------------------------
def coral_scores(cfg: dict, D: dict, pack: dict, target: str, center: bool = True) -> Dict[str, np.ndarray]:
    """Raw probabilities of the pack's SVM refitted on CORAL- and CC-CORAL-aligned UCI rows."""
    ys, reg = D["y"][D["tr"]], cfg["coral"]["reg"]
    Xs = pack["scaler"].transform(D["uci"][cfg["features"]["f13"]].values[D["tr"]])
    Xt = pack["scaler"].transform(D[target]["X"])
    fit = lambda X: clone(pack["models"]["svm"]).fit(X, ys).predict_proba(Xt)[:, 1]
    return {"coral": fit(C.CORAL(reg, center).fit(Xs, Xt).transform(Xs)),
            "cc_coral": fit(C.CCCoral(reg, center).fit(Xs, ys, Xt).transform(Xs, ys))}


def target_scores(cfg: dict, D: dict, pack: dict, dann_hp: Dict[str, Dict[str, float]], center: bool = True
                  ) -> Dict[str, Dict[str, Any]]:
    """{corpus: {model: probabilities}}; 'dann' maps to one array per seed."""
    out = {}
    for t in TARGETS:
        s: Dict[str, Any] = {k: M.predict(pack, k, D[t]["X"]) for k in C.MODEL_KEYS}
        s.update(coral_scores(cfg, D, pack, t, center))
        s["dann"] = {sd: dann_final(cfg, D, t, dann_hp[t], sd) for sd in cfg["dann"]["seeds"]}
        out[t] = s
    return out


def leaky_xgb(cfg: dict, D: dict) -> pd.DataFrame:
    """XGBoost with both UPDRS scores kept as features, patient-grouped tuning, same random split."""
    log("XGBoost with UPDRS features")
    X, y, tr, te = D["uci"][cfg["features"]["f18"] + cfg["features"]["updrs"]].values, D["y"], D["tr"], D["te"]
    est, bp, bs = C.tune("xgb", X[tr], y[tr], cfg, C.group_cv(cfg), D["g"][tr])
    m = C.metrics(y[te], est.predict_proba(X[te])[:, 1])
    return pd.DataFrame([{"model": "xgb", "features": "f18 + motor_UPDRS + total_UPDRS", "accuracy": m["acc"], "f1": m["f1"],
                          "roc_auc": m["auc"], "inner_cv_auc": bs, "params": str(bp)}])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def boot_aucs(cfg: dict, D: dict, s: Dict[str, Any], t: str) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """AUC per model and its subject-clustered bootstrap draws (same resamples for all models).
    DANN = mean AUC over its seeds, in the point estimate and in every resample."""
    y, g = D[t]["y"], D[t]["groups"]
    flat = {k: v for k, v in s.items() if k != "dann"}
    flat.update({f"dann_{sd}": v for sd, v in s["dann"].items()})
    draws, _, _ = C.cluster_bootstrap(y, flat, g, [], cfg["stats"]["n_boot"], cfg["seed"])
    dk = [f"dann_{sd}" for sd in s["dann"]]
    auc = {k: float(roc_auc_score(y, v)) for k, v in flat.items()}
    auc["dann"] = float(np.mean([auc[k] for k in dk]))
    draws["dann"] = np.mean([draws[k] for k in dk], axis=0)
    return auc, draws


def _diff_row(auc: Dict[str, float], draws: Dict[str, np.ndarray], a: str, b: str) -> Dict[str, Any]:
    d = draws[a] - draws[b]
    return {"model_a": a, "model_b": b, "auc_a": auc[a], "auc_b": auc[b], "delta_auc": auc[a] - auc[b],
            "cboot_ci_lo": np.percentile(d, 2.5), "cboot_ci_hi": np.percentile(d, 97.5), "cboot_p": C.boot_p_two_sided(d)}


def auc_tests(cfg: dict, D: dict, T: Dict[str, Dict[str, Any]], tuning: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """All pairs, per-model intervals, and the lead-claim test on each corpus."""
    pairs, models, lead = [], [], []
    main = {("cc_coral", "svm"): "main: CC-CORAL vs same learner unadapted",
            ("cc_coral", "coral"): "secondary: CC-CORAL vs raw CORAL"}
    keys = C.MODEL_KEYS + ADAPTED
    for t, tn in TARGETS.items():
        auc, dr = boot_aucs(cfg, D, T[t], t)
        n = {"tuning": tuning, "corpus": tn, "n_subjects": len(np.unique(D[t]["groups"])), "n_recordings": len(D[t]["y"]),
             "n_boot_valid": len(dr["svm"])}
        for a, b in combinations(keys[::-1], 2):
            pairs.append({**n, "role": main.get((a, b), ""), **_diff_row(auc, dr, a, b)})
        for k in keys:
            models.append({**n, "model": k, "adapted": k in ADAPTED, "auc": auc[k],
                           "cboot_ci_lo": np.percentile(dr[k], 2.5), "cboot_ci_hi": np.percentile(dr[k], 97.5)})
        ba, bu = max(ADAPTED, key=auc.get), max(C.MODEL_KEYS, key=auc.get)
        lead.append({**n, "test": "best adapted vs best unadapted (chosen on the full corpus)", **_diff_row(auc, dr, ba, bu)})
        d = np.max([dr[k] for k in ADAPTED], axis=0) - np.max([dr[k] for k in C.MODEL_KEYS], axis=0)
        lead.append({**n, "test": "same, best models re-chosen in every resample", "model_a": "best adapted",
                     "model_b": "best unadapted", "auc_a": auc[ba], "auc_b": auc[bu], "delta_auc": auc[ba] - auc[bu],
                     "cboot_ci_lo": np.percentile(d, 2.5), "cboot_ci_hi": np.percentile(d, 97.5),
                     "cboot_p": C.boot_p_two_sided(d)})
    return pd.DataFrame(pairs), pd.DataFrame(models), pd.DataFrame(lead)


# ---------------------------------------------------------------------------
# Target-label audit
# ---------------------------------------------------------------------------
_MM = "make_all.py"
AUDIT = [
    # (where, what the target labels are used for, changes a model / score / decision rule, status)
    ("make_all.py draft_protocol, p1_auc_tests, p1_coral_centering; pdv_common.maybe_flip (code before 2026-12-23)",
     "CORAL and CC-CORAL scores replaced by 1 - score when their AUC on the target labels was below 0.5",
     "yes: scores", "removed; function deleted, raw scores reported everywhere"),
    ("scripts/fixed_pipeline.py 561-563; scripts/cc_coral_and_stats.py 150-154 and 248",
     "same inversion in the original scripts (source of the July-2 draft's CORAL AUC)",
     "yes: scores", "original scripts left unchanged as a record; not used by the primary protocol"),
    ("scripts/diagnostics.py 228-245", "AUC of inverted CORAL scores, printed as a diagnostic", "no",
     "original script left unchanged; not used"),
    ("make_all.py draft_protocol (full-Sakar sweep); scripts/fixed_pipeline.py threshold_sweep; scripts/master_pipeline.py threshold_sweep",
     "decision threshold t* that maximises F1 on all Sakar labels, scored on the same recordings",
     "yes: decision rule", "removed from the threshold experiment; value kept only in the comparison with the July-2 draft"),
    ("make_all.py p1_threshold", "t* (F1 and Youden) chosen on 30% of the Sakar subjects, scored on the other 70%",
     "yes: decision rule only (scores and AUC unchanged)",
     "kept as a separate experiment that is labelled as using target labels; every other table uses the fixed threshold 0.5"),
    ("make_all.py draft_protocol, Table VI draft rule; scripts/cc_coral_and_stats.py 549-575",
     "model with the lowest Sakar Brier score (or highest Sakar AUC) picked for the calibration comparison",
     "yes: model selection", "not used by the primary protocol (Table VI scores the same models on every corpus)"),
    ("grouped_protocol.py auc_tests, lead claim", "'best adapted' and 'best unadapted' model named by AUC on the target labels",
     "no: names the two models to compare", "kept (requested test); second row re-chooses both models inside every resample"),
    ("make_all.py p1_calibration", "prevalence-only Brier baseline pi(1-pi) and BSS use the target's positive rate", "no: reference value",
     "kept; baseline with the UCI training prevalence is listed next to it"),
    ("scripts/dann_final.py experiments 2-4", "DANN variants (lambda = 2, flipped labels, no batch norm) were added after the Sakar metrics of "
     "the first DANN run had been seen", "indirect: choice of settings to report",
     "not used for the primary DANN, whose lambda and learning rate are chosen on held-out UCI patients"),
    ("scripts/dann_final.py 320-346", "'flipped labels' variant: Sakar labels inverted for scoring only; training never receives them", "no",
     "original script left unchanged; not used by the primary protocol"),
    ("make_all.py, grouped_protocol.py, robustness.py, all metrics", "accuracy, F1, AUC, Brier, ECE, bootstrap intervals and tests on Sakar and Oxford; also the AUC of every grid setting, from which no "
     "setting is chosen", "no: evaluation",
     "kept"),
    ("external_transfer.py", "Sakar labels train the models scored on Oxford, and Oxford labels those scored on Sakar; the labels of the corpus being scored "
     "are used for scoring only", "no",
     "kept; the only step that trains on an external corpus"),
]
AUDIT_CLEAR = [
    "Hyper-parameter search (LogReg, SVM, RF, XGBoost, stacking meta-learner, DANN lambda and learning rate): UCI labels only.",
    "CORAL, CC-CORAL: target features enter through their covariance; CC-CORAL classes are UCI labels.",
    "DANN: target rows carry a domain label only; their task loss is masked; fixed number of epochs, last-epoch weights, no early stopping.",
    "Feature scaling and isotonic calibration: fitted on UCI training rows only.",
    "The adaptation methods read the unlabelled features of the same target recordings that are scored afterwards (transductive setting).",
]


# ---------------------------------------------------------------------------
def run(cfg: dict, D: dict, S_row: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble all primary-protocol outputs. S_row: row-level state from make_all.draft_protocol."""
    res = C.rp(cfg["paths"]["results_dir"])
    f13, f18 = cfg["features"]["f13"], cfg["features"]["f18"]
    y, te, uci, g = D["y"], D["te"], D["uci"], D["g"]
    g18, g13 = M.get_pack(cfg, D, "f18", "group"), M.get_pack(cfg, D, "f13", "group")
    G: Dict[str, Any] = {"p18": g18, "p13": g13}

    log("Table III")
    G["uci18"] = {k: M.predict(g18, k, uci[f18].values[te]) for k in C.MODEL_KEYS}
    m3 = {k: C.metrics(y[te], G["uci18"][k]) for k in C.MODEL_KEYS}
    G["random_auc"] = {k: m3[k]["auc"] for k in C.MODEL_KEYS}
    C.write_table(pd.DataFrame([{"Learner": C.LABELS[k], "Accuracy": m3[k]["acc"], "F1": m3[k]["f1"], "ROC-AUC": m3[k]["auc"]}
                                for k in C.MODEL_KEYS]), "primary_table3_internal", cfg,
                  "Internal UCI performance on the random split (18 features). Patient-grouped tuning.", "tab:internal")

    C.checkpoint(cfg, "gp_leaky_xgb", lambda: leaky_xgb(cfg, D), leaky_xgb).to_csv(res / "primary_with_updrs.csv", index=False)

    log("Table IV + permutation test")
    perm, null = gkf_permutation(cfg, D)
    perm.to_csv(res / "primary_groupkfold_permutation.csv", index=False)
    null.to_csv(res / "primary_groupkfold_permutation_null.csv", index=False)
    pp = perm.set_index("learner")
    G["gkf_oof"], G["gkf_auc"], t4, folds = {}, {}, [], []
    for k in BASE:
        fl = C.checkpoint(cfg, f"nested_{k}", lambda: M.nested_group(cfg, D, k), M.nested_group)
        oof, aucs = np.zeros(len(y)), []
        for f, (b, p, hp, _) in enumerate(fl):
            oof[b] = p
            aucs.append(roc_auc_score(y[b], p))
            folds.append({"fold": f, "model": k, "n_test_subjects": len(np.unique(g[b])), "n_test": len(b),
                          "test_prevalence": float(y[b].mean()), "auc": aucs[-1], "params": str(hp)})
        G["gkf_oof"][k], G["gkf_auc"][k] = oof, float(np.mean(aucs))
        t4.append({"Learner": C.LABELS[k], "Random-split AUC": G["random_auc"][k], "GroupKFold AUC": G["gkf_auc"][k],
                   "SD over folds": float(np.std(aucs)), "Drop": G["random_auc"][k] - G["gkf_auc"][k],
                   "Permutation p": pp.loc[k, "p_two_sided"]})
    C.write_table(pd.DataFrame(t4), "primary_table4_groupkfold", cfg,
                  "Random-split vs. GroupKFold AUC, patient-grouped tuning (nested for GroupKFold).", "tab:groupkfold")
    pd.DataFrame(folds).to_csv(res / "primary_groupkfold_folds.csv", index=False)

    log("DANN tuning")
    tune, hp = dann_tune(cfg, D)
    tune.to_csv(res / "primary_dann_tuning.csv", index=False)
    log(f"  selected {hp}")

    log("Tables V and VII")
    T = target_scores(cfg, D, g13, hp)
    G["ext1"] = T["sak"]
    rows5 = [{"Learner": C.LABELS[k], **{f"{tn} AUC": roc_auc_score(D[t]["y"], T[t][k]) for t, tn in TARGETS.items()}}
             for k in C.MODEL_KEYS]
    C.write_table(pd.DataFrame(rows5), "primary_table5_cross_corpus", cfg,
                  "Cross-corpus AUC (13 features). Patient-grouped tuning.", "tab:transfer")
    unc = {t: coral_scores(cfg, D, g13, t, center=False) for t in TARGETS}
    rows7 = []
    for t, tn in TARGETS.items():
        yy = D[t]["y"]
        items = [(k, C.LABELS[k] + ", unadapted", "", [T[t][k]]) for k in C.MODEL_KEYS]
        items += [(k, C.LABELS[k], "mean-centred (Algorithm 1)", [T[t][k]]) for k in ("coral", "cc_coral")]
        items += [("dann", "DANN (mean of seeds)", "", list(T[t]["dann"].values()))]
        items += [("dann", f"DANN seed {sd}", "", [p]) for sd, p in T[t]["dann"].items()]
        items += [(k, C.LABELS[k] + " (uncentred ablation)", "uncentred", [unc[t][k]]) for k in ("coral", "cc_coral")]
        for k, lab, cov, ps in items:
            ms = [C.metrics(yy, p) for p in ps]
            rows7.append({"corpus": tn, "model": k, "Method": lab, "covariance": cov,
                          **{c: float(np.mean([m[c] for m in ms])) for c in ("acc", "f1", "auc", "sens", "spec", "bal")}})
    t7 = pd.DataFrame(rows7)
    t7.to_csv(res / "primary_adaptation.csv", index=False)
    C.write_table(t7[(t7.corpus == "Sakar") & (t7.covariance != "uncentred") & ~t7.Method.str.contains("seed ")
                     ].drop(columns=["corpus", "model", "covariance"]), "primary_table7_adaptation_sakar", cfg,
                  "Domain adaptation on Sakar (13 features), raw scores. Patient-grouped tuning.", "tab:adapt")

    log("Subject-clustered bootstrap tests")
    pairs, models, lead = auc_tests(cfg, D, T, "patient-grouped")
    Tu = {t: {**T[t], **unc[t]} for t in TARGETS}
    pu, mu, _ = auc_tests(cfg, D, Tu, "patient-grouped")
    ab = pu[pu.role != ""].assign(covariance="uncentred")
    pd.concat([pairs[pairs.role != ""].assign(covariance="mean-centred (Algorithm 1)"), ab], ignore_index=True).to_csv(
        res / "primary_cc_coral.csv", index=False)
    pairs.to_csv(res / "primary_auc_tests.csv", index=False)
    models.to_csv(res / "primary_auc_models.csv", index=False)

    log("Row-level tuning (sensitivity)")
    std = {"grl_final": 1.0, "lr": float(cfg["dann"]["lr"])}
    R = target_scores(cfg, D, S_row["p13"], {t: std for t in TARGETS})
    pr, mr, lr_ = auc_tests(cfg, D, R, "row-level")
    pr.to_csv(res / "sensitivity_row_level_auc_tests.csv", index=False)
    pd.concat([lead, lr_], ignore_index=True).to_csv(res / "primary_lead_claim.csv", index=False)
    a_g, a_r = models.set_index(["corpus", "model"]).auc, mr.set_index(["corpus", "model"]).auc
    sens = []
    for k in C.MODEL_KEYS + ADAPTED:
        r = {"model": k, "Learner": C.LABELS[k] + (" (settings fixed at lambda=1, lr=5e-4)" if k == "dann" else "")}
        r["random_row"], r["random_grouped"] = (S_row["V"].get(f"T3.{k}.auc", np.nan), G["random_auc"].get(k, np.nan))
        r["gkf_row"], r["gkf_grouped"] = (S_row["V"].get(f"T4.{k}.gkf_auc", np.nan), G["gkf_auc"].get(k, np.nan))
        for tn in TARGETS.values():
            r[f"{tn.lower()}_row"], r[f"{tn.lower()}_grouped"] = a_r[(tn, k)], a_g[(tn, k)]
        sens.append(r)
    C.write_table(pd.DataFrame(sens).drop(columns="model"), "sensitivity_row_level_tuning", cfg,
                  "AUC with row-level (row) and patient-grouped (grouped) hyper-parameter tuning.", "tab:rowlevel")

    log("Calibration and threshold")
    cal = M.p1_calibration(cfg, D, G, grouped=True)
    cal.to_csv(res / "primary_calibration.csv", index=False)
    th = M.p1_threshold(cfg, D, G)
    th.insert(0, "uses_target_labels", th["rule"] != "default 0.5")
    th.to_csv(res / "primary_threshold.csv", index=False)

    au = pd.DataFrame(AUDIT, columns=["where", "target_labels_used_for", "changes_model_score_or_rule", "status"])
    au.insert(0, "no", np.arange(1, len(au) + 1))
    au.to_csv(res / "target_label_audit.csv", index=False)
    G["cal"] = cal
    return G


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["dann", "perm", "calib"], required=True)
    ap.add_argument("--learners", nargs="+", choices=BASE, default=BASE, help="with --only perm")
    ap.add_argument("--part", default="0/1", help="with --only perm: i/n = every n-th chunk of permutations, from i")
    a = ap.parse_args()
    cfg = C.load_config()
    C.set_seeds(cfg["seed"])
    D = M.load_all(cfg)
    if a.only == "dann":
        _, hp = dann_tune(cfg, D)
        log(f"selected {hp}")
        for t in TARGETS:
            for sd in cfg["dann"]["seeds"]:
                dann_final(cfg, D, t, hp[t], sd)
                M.dann_run(cfg, D, t, sd, False)   # lambda = 1, used by the row-level sensitivity table
    elif a.only == "perm":
        i, n = map(int, a.part.split("/"))
        gkf_permutation(cfg, D, a.learners, (i, n))
    else:
        x18 = D["uci"][cfg["features"]["f18"]].values[D["te"]]
        M.p1_calibration(cfg, D, {"p13": M.get_pack(cfg, D, "f13", "group"),
                                  "uci18": {"xgb": M.predict(M.get_pack(cfg, D, "f18", "group"), "xgb", x18)}}, grouped=True)
    log(f"part '{a.only}' checkpointed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
