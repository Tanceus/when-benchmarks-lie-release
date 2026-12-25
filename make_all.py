#!/usr/bin/env python
"""Regenerate every table (CSV + LaTeX), figure and results/summary.md from config.yaml.

Sections
  PRIMARY  grouped_protocol.py: patient-grouped tuning for every learner and adaptation method, raw scores,
           no target labels in any model (tables and tests primary_*.csv; the paper uses these)
  Row-level tuning (July-2 draft's procedure; kept for the draft comparison and the sensitivity table):
  P0  draft protocol (same procedure as scripts/fixed_pipeline.py + scripts/cc_coral_and_stats.py)
      -> Tables III-VIII, with-UPDRS rows, diff against the July-2 draft.
  P1  4 DeLong + subject-clustered bootstrap (Sakar subjects), incl. CC-CORAL vs CORAL
      5 Wilcoxon UCI vs Sakar removed from the corrected Table VIII
      6 calibration: same model on every corpus + prevalence-only Brier baseline
      7 threshold tuned on a 30% stratified Sakar subject slice, reported on the other 70%
      8 hyper-parameter search with GroupKFold(subject#) inside the tuning loop
  P2  leakage_mechanism.py (called at the end unless --skip-p2)

Usage:  python make_all.py [--config config.yaml] [--quick] [--skip-p2] [--diff-only]
Interrupted runs resume from results/_checkpoints: run the same command again.
Side by side (optional): make_all.py --only models | --only dann | --only group, and leakage_mechanism.py;
then make_all.py to assemble all tables, figures and summary.md.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
import platform
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import pdv_common as C

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

V: Dict[str, float] = {}  # make_all values keyed like draft_values_2026-07-02.csv
T0 = time.time()


def log(msg: str) -> None:
    print(f"[make_all {time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Data and model packs
# ---------------------------------------------------------------------------
def load_all(cfg: dict) -> Dict[str, Any]:
    uci = C.load_uci(cfg)
    y = C.uci_label(uci, cfg)
    tr, te = train_test_split(np.arange(len(uci)), test_size=cfg["split"]["test_size"],
                              random_state=cfg["seed"], stratify=y)
    return {"uci": uci, "y": y, "g": uci["subject#"].values, "tr": tr, "te": te,
            "sak": C.load_sakar(cfg), "oxf": C.load_oxford(cfg)}


def train_pack(cfg: dict, D: dict, feats: List[str], tuning: str) -> Dict[str, Any]:
    """tuning='strat': StratifiedKFold inner CV (draft); 'group': GroupKFold(subject#) inner CV (P1.8)."""
    y, tr = D["y"], D["tr"]
    X = D["uci"][feats].values
    sc = StandardScaler().fit(X[tr])
    Xtr, Xtr_s = X[tr], sc.transform(X[tr])
    if tuning == "strat":
        cv, grp = C.strat_cv(cfg), None
    else:
        cv, grp = C.group_cv(cfg), D["g"][tr]
    models, params = {}, {}
    for k in ["logreg", "svm", "rf", "xgb"]:
        log(f"  tune {k} ({len(feats)} feats, {tuning})")
        est, bp, bs = C.tune(k, Xtr_s if k in C.SCALED_KEYS else Xtr, y[tr], cfg, cv, grp)
        models[k], params[k] = est, {"params": bp, "inner_cv_auc": bs}
    log(f"  fit stack ({len(feats)} feats, {tuning})")
    st = C.make_stack(models["rf"], models["xgb"], models["svm"], cfg)
    if tuning == "group":
        st.set_params(cv=list(C.group_cv(cfg).split(Xtr_s, y[tr], grp)))
    models["stack"] = st.fit(Xtr_s, y[tr])
    params["stack"] = {"params": "RF+XGB+SVM (tuned above), LogisticRegression meta", "inner_cv_auc": np.nan}
    return {"models": models, "params": params, "scaler": sc, "feats": feats, "tuning": tuning}


def get_pack(cfg: dict, D: dict, name: str, tuning: str) -> Dict[str, Any]:
    return C.checkpoint(cfg, f"pack_{name}_{tuning}",
                        lambda: train_pack(cfg, D, cfg["features"][name], tuning), train_pack)


def dann_run(cfg: dict, D: dict, target: str, sd: int, aggressive: bool) -> np.ndarray:
    """One DANN run on the UCI train split -> target corpus ('sak' or 'oxf')."""
    def go() -> np.ndarray:
        log(f"  DANN {'lambda=2' if aggressive else 'lambda=1'} {target} seed {sd}")
        X = D["uci"][cfg["features"]["f13"]].values[D["tr"]]
        sc = StandardScaler().fit(X)
        return C.train_dann_predict(sc.transform(X), D["y"][D["tr"]], sc.transform(D[target]["X"]), sd, cfg,
                                    cfg["dann"]["aggressive"] if aggressive else None)
    return C.checkpoint(cfg, f"dann_{'l2' if aggressive else 'l1'}_{target}_{sd}", go)


def iso_oof(cfg: dict, k: str, model: Any, Xin: np.ndarray, ytr: np.ndarray) -> np.ndarray:
    """Out-of-fold probabilities on the UCI train split, used to fit the isotonic map."""
    log(f"  isotonic OOF for {k}")
    skf = StratifiedKFold(n_splits=cfg["cv"]["inner_folds"], shuffle=True, random_state=cfg["seed"])
    oof = np.zeros(len(ytr))
    for a, b in skf.split(Xin, ytr):
        oof[b] = clone(model).fit(Xin[a], ytr[a]).predict_proba(Xin[b])[:, 1]
    return oof


def nested_group(cfg: dict, D: dict, k: str) -> List[Tuple[np.ndarray, np.ndarray, dict, float]]:
    """Outer GroupKFold x inner GroupKFold tuning; one (test_idx, prob, params, inner_auc) per outer fold."""
    log(f"  nested GroupKFold: {k}")
    X, y, g = D["uci"][cfg["features"]["f18"]].values, D["y"], D["g"]
    out = []
    for a, b in GroupKFold(n_splits=cfg["cv"]["group_folds"]).split(X, y, g):
        sc = StandardScaler().fit(X[a])
        Xa, Xb = (sc.transform(X[a]), sc.transform(X[b])) if k in C.SCALED_KEYS else (X[a], X[b])
        est, bp, bs = C.tune(k, Xa, y[a], cfg, C.group_cv(cfg), g[a])
        out.append((b, est.predict_proba(Xb)[:, 1], bp, bs))
    return out


def predict(pack: dict, k: str, X_raw: np.ndarray) -> np.ndarray:
    scaled = k in C.SCALED_KEYS or k == "stack"
    return pack["models"][k].predict_proba(pack["scaler"].transform(X_raw) if scaled else X_raw)[:, 1]


def sweep(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> pd.DataFrame:
    rows = []
    for t in grid:
        m = C.metrics(y, p, t)
        rows.append({"threshold": round(float(t), 2), "precision": m["prec"], "recall": m["sens"], "f1": m["f1"],
                     "youden_j": m["sens"] + m["spec"] - 1, "bal_acc": m["bal"]})
    return pd.DataFrame(rows)


def t_grid(cfg: dict) -> np.ndarray:
    th = cfg["threshold"]
    return np.round(np.arange(th["grid_min"], th["grid_max"] + 1e-9, th["step"]), 2)


# ---------------------------------------------------------------------------
# P0: draft protocol
# ---------------------------------------------------------------------------
def draft_protocol(cfg: dict, D: dict) -> Dict[str, Any]:
    log("P0 draft protocol: training 18-feature and 13-feature packs")
    f18, f13 = cfg["features"]["f18"], cfg["features"]["f13"]
    y, tr, te, uci = D["y"], D["tr"], D["te"], D["uci"]
    p18 = get_pack(cfg, D, "f18", "strat")
    p13 = get_pack(cfg, D, "f13", "strat")
    S: Dict[str, Any] = {"p18": p18, "p13": p13}

    # Table III
    X18te = uci[f18].values[te]
    S["uci18"] = {k: predict(p18, k, X18te) for k in C.MODEL_KEYS}
    S["uci13"] = {k: predict(p13, k, uci[f13].values[te]) for k in C.MODEL_KEYS}
    t3 = []
    for k in C.MODEL_KEYS:
        m = C.metrics(y[te], S["uci18"][k])
        V[f"T3.{k}.acc"], V[f"T3.{k}.f1"], V[f"T3.{k}.auc"] = m["acc"], m["f1"], m["auc"]
        t3.append({"Learner": C.LABELS[k], "Accuracy": m["acc"], "F1": m["f1"], "ROC-AUC": m["auc"]})

    # Table IV: GroupKFold with clones of the random-split-tuned models (fixed_pipeline.run_groupkfold)
    log("P0 Table IV: GroupKFold with clones of random-split-tuned models")
    X18, g = uci[f18].values, D["g"]
    S["gkf_oof"], S["gkf_folds"] = {}, {}
    for k in ["logreg", "svm", "rf", "xgb"]:
        oof, aucs = np.zeros(len(y)), []
        for a, b in GroupKFold(n_splits=cfg["cv"]["group_folds"]).split(X18, y, g):
            Xa, Xb = X18[a], X18[b]
            if k in C.SCALED_KEYS:
                s = StandardScaler().fit(Xa)
                Xa, Xb = s.transform(Xa), s.transform(Xb)
            p = clone(p18["models"][k]).fit(Xa, y[a]).predict_proba(Xb)[:, 1]
            oof[b] = p
            aucs.append(roc_auc_score(y[b], p))
        S["gkf_oof"][k], S["gkf_folds"][k] = oof, aucs
        V[f"T4.{k}.random_auc"], V[f"T4.{k}.gkf_auc"] = V[f"T3.{k}.auc"], float(np.mean(aucs))
    V["T4.xgb.drop"] = V["T4.xgb.random_auc"] - V["T4.xgb.gkf_auc"]

    # Table V
    sak, oxf = D["sak"], D["oxf"]
    S["ext1"] = {k: predict(p13, k, sak["X"]) for k in C.MODEL_KEYS}
    S["ext2"] = {k: predict(p13, k, oxf["X"]) for k in C.MODEL_KEYS}
    for k in C.MODEL_KEYS:
        V[f"T5.{k}.ext1_auc"] = roc_auc_score(sak["y"], S["ext1"][k])
        V[f"T5.{k}.ext2_auc"] = roc_auc_score(oxf["y"], S["ext2"][k])

    # Table VII: CORAL, CC-CORAL (uncentred, as in the draft code), DANN on Sakar; raw scores, no inversion
    log("P0 Table VII: CORAL / CC-CORAL / DANN on Sakar")
    Xs, ys = p13["scaler"].transform(uci[f13].values[tr]), y[tr]
    Xt = p13["scaler"].transform(sak["X"])
    reg = cfg["coral"]["reg"]
    co = C.CORAL(reg, center=False).fit(Xs, Xt)
    p_co = clone(p13["models"]["svm"]).fit(co.transform(Xs), ys).predict_proba(Xt)[:, 1]
    cc = C.CCCoral(reg, center=False).fit(Xs, ys, Xt)
    p_cc = clone(p13["models"]["svm"]).fit(cc.transform(Xs, ys), ys).predict_proba(Xt)[:, 1]
    S["ext1"]["coral"], S["ext1"]["cc_coral"] = p_co, p_cc
    S["dann"] = {}
    for sd in cfg["dann"]["seeds"]:
        S["dann"][sd] = dann_run(cfg, D, "sak", sd, False)
    S["ext1"]["dann"] = S["dann"][cfg["stats"]["dann_seed_for_tests"]]
    agg_rows = []
    for tname, tk, yT in [("Sakar", "sak", sak["y"]), ("Oxford", "oxf", oxf["y"])]:
        for sd in cfg["dann"]["seeds"]:
            p = dann_run(cfg, D, tk, sd, True)
            m = C.metrics(yT, p)
            agg_rows.append({"config": "lambda=2 (dann_final.py experiment 2)", "target": tname, "seed": sd,
                             "f1": m["f1"], "sens": m["sens"], "spec": m["spec"], "auc": m["auc"], "acc": m["acc"]})
    for sd in cfg["dann"]["seeds"]:
        m = C.metrics(sak["y"], S["dann"][sd])
        agg_rows.append({"config": "lambda=1 (fixed_pipeline.py)", "target": "Sakar", "seed": sd, "f1": m["f1"],
                         "sens": m["sens"], "spec": m["spec"], "auc": m["auc"], "acc": m["acc"]})
    S["dann_runs"] = pd.DataFrame(agg_rows)
    a2 = S["dann_runs"][S["dann_runs"].config.str.startswith("lambda=2") & (S["dann_runs"].target == "Sakar")]
    V["X.dann_lambda2.f1_mean"] = float(a2.f1.mean())  # dann_final.py reports the mean over the Sakar runs

    t7 = []
    rows7 = [("svm", "Baseline SVM", [S["ext1"]["svm"]]), ("coral", "CORAL", [S["ext1"]["coral"]]),
             ("cc_coral", "CC-CORAL", [S["ext1"]["cc_coral"]]),
             ("dann_mean", "DANN (mean)", list(S["dann"].values()))]
    for key, lab, plist in rows7:
        ms = [C.metrics(sak["y"], p) for p in plist]
        r = {c: float(np.mean([m[c] for m in ms])) for c in ["acc", "f1", "auc", "sens", "spec", "bal"]}
        for c, v in r.items():
            V[f"T7.{key}.{c}"] = v
        t7.append({"Method": lab, "Acc.": r["acc"], "F1": r["f1"], "AUC": r["auc"], "Sens.": r["sens"],
                   "Spec.": r["spec"], "Bal.": r["bal"]})
    V["T7.cc_minus_coral_auc"] = V["T7.cc_coral.auc"] - V["T7.coral.auc"]
    for sd, p in S["dann"].items():
        V[f"X.dann.f1_seed{sd}"] = C.metrics(sak["y"], p)["f1"]

    # Table VI (draft rule: lowest-Brier model per corpus; UCI uses 18-feature models)
    b_u = {k: C.metrics(y[te], S["uci18"][k]) for k in C.MODEL_KEYS}
    b_e = {k: C.metrics(sak["y"], S["ext1"][k]) for k in C.MODEL_KEYS}
    ku = min(b_u, key=lambda k: b_u[k]["brier"])
    ke = min(b_e, key=lambda k: b_e[k]["brier"])
    V["T6.uci.brier"], V["T6.uci.ece"] = b_u[ku]["brier"], b_u[ku]["ece"]
    V["T6.ext1.brier"], V["T6.ext1.ece"] = b_e[ke]["brier"], b_e[ke]["ece"]
    V["T6.degradation"] = V["T6.ext1.brier"] / V["T6.uci.brier"]
    t6 = pd.DataFrame([
        {"Setting": f"UCI internal ({C.LABELS[ku]}, 18 feat.)", "Brier (best)": V["T6.uci.brier"], "ECE": V["T6.uci.ece"]},
        {"Setting": f"Ext1 transfer ({C.LABELS[ke]}, 13 feat.)", "Brier (best)": V["T6.ext1.brier"], "ECE": V["T6.ext1.ece"]},
        {"Setting": "Degradation factor", "Brier (best)": V["T6.degradation"], "ECE": np.nan},
    ])

    # Table VIII (draft): McNemar, row bootstrap, Wilcoxon
    yt = sak["y"]
    pr = {k: (S["ext1"][k] >= 0.5).astype(int) for k in S["ext1"]}
    t8 = []
    for lab, a, b, key in [("McNemar: SVM vs. LogReg", "svm", "logreg", "svm_logreg"),
                           ("McNemar: SVM vs. CORAL", "svm", "coral", "svm_coral"),
                           ("McNemar: SVM vs. CC-CORAL", "svm", "cc_coral", "svm_cc_coral"),
                           ("McNemar: CORAL vs. DANN", "coral", "dann", "coral_dann")]:
        chi2, p, bb, cc_ = C.mcnemar_cc(yt, pr[a], pr[b])
        V[f"T8.mcnemar.{key}.p"] = p
        t8.append({"Test": lab, "Statistic": chi2, "p": p, "Detail": f"b={bb}, c={cc_}"})
    mu, lo, hi = C.row_bootstrap_auc(yt, S["ext1"]["svm"], cfg["stats"]["n_boot"], cfg["seed"])
    V["T8.boot_svm_auc.lo"], V["T8.boot_svm_auc.hi"] = lo, hi
    t8.append({"Test": "Bootstrap SVM AUC CI (Sakar, rows)", "Statistic": mu, "p": np.nan, "Detail": f"[{lo:.3f}, {hi:.3f}]"})
    ua = [roc_auc_score(y[te], S["uci13"][k]) for k in C.MODEL_KEYS]
    ea = [V[f"T5.{k}.ext1_auc"] for k in C.MODEL_KEYS]
    w, pw = stats.wilcoxon(ua, ea, alternative="two-sided")
    V["T8.wilcoxon.p"] = float(pw)
    t8.append({"Test": "Wilcoxon UCI-13 vs. Ext1 AUC (5 models)", "Statistic": float(w), "p": float(pw), "Detail": "n=5"})

    # Threshold sweep (SVM on Sakar, full sample, as in the draft)
    ts = sweep(yt, S["ext1"]["svm"], t_grid(cfg))
    i = int(ts["f1"].idxmax())
    V["X.threshold.tstar"], V["X.threshold.f1_at_tstar"] = ts.loc[i, "threshold"], ts.loc[i, "f1"]
    V["X.threshold.f1_at_05"] = float(ts.loc[np.isclose(ts["threshold"], 0.5), "f1"].iloc[0])
    S["sweep_full"] = ts

    # Fig 1 / Fig 3 / Fig 4 numbers
    t3a = [V[f"T3.{k}.auc"] for k in C.MODEL_KEYS]
    V["F1.random_auc.lo"], V["F1.random_auc.hi"] = min(t3a), max(t3a)
    gk = [V[f"T4.{k}.gkf_auc"] for k in ["logreg", "svm", "rf", "xgb"]]
    V["F1.gkf_auc.lo"], V["F1.gkf_auc.hi"] = min(gk), max(gk)
    xa = [V[f"T5.{k}.{e}_auc"] for k in C.MODEL_KEYS for e in ("ext1", "ext2")]
    V["F1.cross_auc.lo"], V["F1.cross_auc.hi"] = min(xa), max(xa)
    V["F3.svm.uci_auc"], V["F3.svm.gkf_auc"], V["F3.svm.sakar_auc"] = (
        V["T3.svm.auc"], V["T4.svm.gkf_auc"], V["T5.svm.ext1_auc"])
    V["F4.jitter_mean.uci"], V["F4.jitter_mean.sakar"] = uci["Jitter(%)"].mean(), sak["df"]["Jitter(%)"].mean()
    V["F4.hnr_mean.uci"], V["F4.hnr_mean.sakar"] = uci["HNR"].mean(), sak["df"]["HNR"].mean()
    ks = [{"feature": f, "ks_stat": stats.ks_2samp(uci[f], sak["df"][f]).statistic,
           "ks_p": stats.ks_2samp(uci[f], sak["df"][f]).pvalue, "mean_uci": uci[f].mean(),
           "mean_sakar": sak["df"][f].mean()} for f in f13]
    S["ks"] = pd.DataFrame(ks)
    V["F4.ks_n_sig"] = int((S["ks"]["ks_p"] < 0.001).sum())

    # Write draft-protocol tables
    C.write_table(pd.DataFrame(t3), "table3_internal_uci18", cfg,
                  "Internal UCI performance (18 features, leakage removed). Draft protocol.", "tab:internal")
    t4 = pd.DataFrame([{"Learner": C.LABELS[k], "Random-Split AUC": V[f"T4.{k}.random_auc"],
                        "GroupKFold AUC": V[f"T4.{k}.gkf_auc"],
                        "GroupKFold AUC SD": float(np.std(S["gkf_folds"][k])),
                        "GroupKFold pooled-OOF AUC": roc_auc_score(y, S["gkf_oof"][k])}
                       for k in ["logreg", "svm", "rf", "xgb"]])
    C.write_table(t4, "table4_groupkfold", cfg,
                  "Random-split vs. GroupKFold AUC (GroupKFold models = clones of random-split-tuned models).",
                  "tab:groupkfold")
    t5 = pd.DataFrame([{"Learner": C.LABELS[k], "Ext1 AUC (Sakar)": V[f"T5.{k}.ext1_auc"],
                        "Ext2 AUC (Oxford)": V[f"T5.{k}.ext2_auc"]} for k in C.MODEL_KEYS])
    C.write_table(t5, "table5_cross_corpus", cfg, "Cross-corpus AUC (13-feature interface). Draft protocol.",
                  "tab:transfer")
    C.write_table(t6, "table6_calibration_draft_rule", cfg,
                  "Calibration, draft rule (lowest-Brier model per corpus; raw ECE).", "tab:calibration", "{:.4f}")
    C.write_table(pd.DataFrame(t7), "table7_adaptation_sakar", cfg,
                  "Domain adaptation on Sakar (13 features), raw scores. Row-level tuning, uncentred CORAL as in the draft.",
                  "tab:adapt")
    C.write_table(pd.DataFrame(t8), "table8_stats_draft_superseded", cfg,
                  "Statistical tests as in the draft (superseded by table8_auc_tests).", "tab:stats_draft", "{:.4f}")
    ts.to_csv(C.rp(cfg["paths"]["tables_dir"]) / "threshold_sweep_svm_sakar_full.csv", index=False)
    S["ks"].to_csv(C.rp(cfg["paths"]["tables_dir"]) / "fig4_ks_uci_vs_sakar.csv", index=False)
    S["dann_runs"].to_csv(C.rp(cfg["paths"]["tables_dir"]) / "dann_runs.csv", index=False)

    hp = []
    for name, pk in [("f18", p18), ("f13", p13)]:
        for k, d in pk["params"].items():
            hp.append({"protocol": "draft (StratifiedKFold inner CV)", "feature_set": name, "model": k,
                       "params": str(d["params"]), "inner_cv_auc": d["inner_cv_auc"]})
    S["hp"] = pd.DataFrame(hp)
    return S


def with_updrs(cfg: dict, D: dict) -> pd.DataFrame:
    """P0.2: XGBoost with motor_UPDRS + total_UPDRS as features, and the March-2026 '0.995' run."""
    log("P0.2 with-UPDRS XGBoost rows")
    y, tr, te, uci = D["y"], D["tr"], D["te"], D["uci"]
    rows = []
    feats = cfg["features"]["f18"] + cfg["features"]["updrs"]
    X = uci[feats].values
    est, bp, bs = C.tune("xgb", X[tr], y[tr], cfg, C.strat_cv(cfg))
    m = C.metrics(y[te], est.predict_proba(X[te])[:, 1])
    V["X.leak_xgb_auc"] = m["auc"]
    rows.append({"run": "make_all draft protocol, random 80/20 split", "features": "f18 + motor_UPDRS + total_UPDRS (20)",
                 "n_test": len(te), "accuracy": m["acc"], "f1": m["f1"], "roc_auc": m["auc"], "params": str(bp)})

    mr = cfg["march_repro"]
    te_m = uci["subject#"].isin(mr["test_subjects"]).values
    cols = [c for c in uci.columns if c != "subject#"]
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", XGBClassifier(**mr["xgb"], eval_metric="logloss", random_state=cfg["seed"]))])
    pipe.fit(uci.loc[~te_m, cols].values, y[~te_m])
    m = C.metrics(y[te_m], pipe.predict_proba(uci.loc[te_m, cols].values)[:, 1])
    rows.append({"run": "reproduction of March-2026 setting: 9 held-out subjects " + str(mr["test_subjects"]),
                 "features": f"all columns except subject# ({len(cols)}), incl. test_time, motor_UPDRS, total_UPDRS",
                 "n_test": int(te_m.sum()), "accuracy": m["acc"], "f1": m["f1"], "roc_auc": m["auc"],
                 "params": str(mr["xgb"])})

    mp = C.rp(cfg["paths"]["march_model_comparison"])
    if mp.exists():
        mc = pd.read_csv(mp)
        r = mc[mc["model"] == "XGBoost"].iloc[0]
        rows.append({"run": f"file {mp.name} (2026-03-04, outside repo: ../results/tables/)",
                     "features": "per v22-v26 drafts: '22 features'", "n_test": np.nan, "accuracy": r["accuracy"],
                     "f1": r["f1"], "roc_auc": r["roc_auc"], "params": "parkinsons_ml_project config.yaml"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# P1
# ---------------------------------------------------------------------------
def p1_auc_tests(cfg: dict, D: dict, S: dict) -> pd.DataFrame:
    log("P1.4 DeLong + subject-clustered bootstrap on Sakar")
    sak = D["sak"]
    y, g = sak["y"], sak["groups"]
    sc = {k: S["ext1"][k] for k in ["svm", "logreg", "rf", "xgb", "stack", "coral", "cc_coral", "dann"]}
    pairs = [("svm", "logreg"), ("svm", "coral"), ("svm", "cc_coral"), ("coral", "dann"), ("cc_coral", "coral"), ("cc_coral", "dann"),
             ("logreg", "cc_coral"), ("logreg", "dann"), ("svm", "dann")]
    aucs, diffs, skipped = C.cluster_bootstrap(y, sc, g, pairs, cfg["stats"]["n_boot"], cfg["seed"])
    rows = []
    for a, b in pairs:
        dl = C.delong_paired(y, sc[a], sc[b])
        d = diffs[(a, b)]
        rows.append({"kind": "pair", "model_a": a, "model_b": b, "auc_a": dl["auc_a"], "auc_b": dl["auc_b"],
                     "delta_auc": dl["diff"], "delong_se": dl["se"], "delong_z": dl["z"], "delong_p": dl["p"],
                     "delong_ci_lo": dl["ci_lo"], "delong_ci_hi": dl["ci_hi"],
                     "cboot_ci_lo": np.percentile(d, 2.5), "cboot_ci_hi": np.percentile(d, 97.5),
                     "cboot_p": C.boot_p_two_sided(d), "n_boot_valid": len(d)})
    for k, s in sc.items():
        a = aucs[k]
        rows.append({"kind": "model", "model_a": k, "model_b": "", "auc_a": roc_auc_score(y, s),
                     "cboot_ci_lo": np.percentile(a, 2.5), "cboot_ci_hi": np.percentile(a, 97.5),
                     "n_boot_valid": len(a)})
    df = pd.DataFrame(rows)
    df.insert(0, "corpus", "Sakar (Ext1)")
    df["n_subjects"], df["n_recordings"], df["n_boot_skipped"] = len(np.unique(g)), len(y), skipped
    df["dann_seed"] = cfg["stats"]["dann_seed_for_tests"]

    nm = {"svm": "SVM", "logreg": "LogReg", "coral": "CORAL", "cc_coral": "CC-CORAL", "dann": "DANN"}
    t8 = []
    for _, r in df[df.kind == "pair"].iterrows():
        t8.append({"Comparison": f"{nm[r.model_a]} vs. {nm[r.model_b]}", "Delta AUC": r.delta_auc,
                   "DeLong p": r.delong_p, "Cluster-boot 95% CI": f"[{r.cboot_ci_lo:.3f}, {r.cboot_ci_hi:.3f}]",
                   "Cluster-boot p": r.cboot_p})
    r = df[(df.kind == "model") & (df.model_a == "svm")].iloc[0]
    t8.append({"Comparison": "SVM AUC (Sakar)", "Delta AUC": r.auc_a, "DeLong p": np.nan,
               "Cluster-boot 95% CI": f"[{r.cboot_ci_lo:.3f}, {r.cboot_ci_hi:.3f}]", "Cluster-boot p": np.nan})
    C.write_table(pd.DataFrame(t8), "table8_auc_tests", cfg,
                  "AUC comparisons on Sakar: DeLong test and subject-clustered bootstrap "
                  f"({cfg['stats']['n_boot']} resamples of {len(np.unique(g))} subjects).", "tab:stats", "{:.3f}")
    return df


def p1_coral_centering(cfg: dict, D: dict, S: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """CORAL and CC-CORAL on Sakar with mean-centred covariances (cov() in the paper's Algorithm 1) and as coded
    (uncentred X'X/(n-1)); the SVM is the same. Raw scores. Returns the pairwise tests and the per-model metrics."""
    log("P1.4 CORAL / CC-CORAL with mean-centred covariances")
    sak, p13, ys = D["sak"], S["p13"], D["y"][D["tr"]]
    y, g, reg = sak["y"], sak["groups"], cfg["coral"]["reg"]
    Xs = p13["scaler"].transform(D["uci"][cfg["features"]["f13"]].values[D["tr"]])
    Xt = p13["scaler"].transform(sak["X"])
    score = lambda X: clone(p13["models"]["svm"]).fit(X, ys).predict_proba(Xt)[:, 1]
    raw = {"as_coded": (S["ext1"]["coral"], S["ext1"]["cc_coral"]),
           "mean_centred": (score(C.CORAL(reg).fit(Xs, Xt).transform(Xs)),
                            score(C.CCCoral(reg).fit(Xs, ys, Xt).transform(Xs, ys)))}
    rows, mrows = [], []
    for cov, (co, cc) in raw.items():
        sc = {"svm": S["ext1"]["svm"], "logreg": S["ext1"]["logreg"], "dann": S["ext1"]["dann"], "coral": co, "cc_coral": cc}
        pairs = [("cc_coral", "coral"), ("cc_coral", "svm"), ("cc_coral", "logreg"), ("cc_coral", "dann"),
                 ("coral", "svm"), ("coral", "logreg"), ("coral", "dann")]
        aucs, diffs, _ = C.cluster_bootstrap(y, sc, g, pairs, cfg["stats"]["n_boot"], cfg["seed"])
        for a, b in pairs:
            dl, d = C.delong_paired(y, sc[a], sc[b]), diffs[(a, b)]
            rows.append({"corpus": "Sakar (Ext1)", "covariance": cov, "model_a": a, "model_b": b, "auc_a": dl["auc_a"],
                         "auc_b": dl["auc_b"], "delta_auc": dl["diff"], "delong_p": dl["p"],
                         "cboot_ci_lo": np.percentile(d, 2.5), "cboot_ci_hi": np.percentile(d, 97.5),
                         "cboot_p": C.boot_p_two_sided(d)})
        for k in ("coral", "cc_coral", "svm", "logreg", "dann"):
            adapted_cov = k in ("coral", "cc_coral")
            if not adapted_cov and cov != "as_coded":
                continue   # unadapted models and DANN do not depend on the covariance
            m = C.metrics(y, sc[k])
            mrows.append({"corpus": "Sakar (Ext1)", "covariance": cov if adapted_cov else "not_used", "model": k,
                          **{c: m[c] for c in ("acc", "f1", "auc", "sens", "spec", "bal")},
                          "auc_cboot_ci_lo": np.percentile(aucs[k], 2.5), "auc_cboot_ci_hi": np.percentile(aucs[k], 97.5)})
    return pd.DataFrame(rows), pd.DataFrame(mrows)


def iso_oof_group(cfg: dict, k: str, model: Any, Xin: np.ndarray, ytr: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """As iso_oof, with patient-disjoint folds (also inside the stacking model)."""
    log(f"  isotonic OOF for {k} (patient-grouped)")
    oof = np.zeros(len(ytr))
    for a, b in C.group_cv(cfg).split(Xin, ytr, grp):
        m = clone(model)
        if k == "stack":
            m.set_params(cv=list(C.group_cv(cfg).split(Xin[a], ytr[a], grp[a])))
        oof[b] = m.fit(Xin[a], ytr[a]).predict_proba(Xin[b])[:, 1]
    return oof


def p1_calibration(cfg: dict, D: dict, S: dict, grouped: bool = False) -> pd.DataFrame:
    """grouped: patient-disjoint folds for the isotonic map (primary protocol)."""
    log(f"P1.6 calibration: same model on every corpus ({'patient-grouped' if grouped else 'row-level'})")
    y, tr, te, uci = D["y"], D["tr"], D["te"], D["uci"]
    f13 = cfg["features"]["f13"]
    p13 = S["p13"]
    Xtr = uci[f13].values[tr]
    Xtr_s = p13["scaler"].transform(Xtr)
    pi_src = float(y[tr].mean())
    corpora = {"UCI test": (uci[f13].values[te], y[te]), "Sakar": (D["sak"]["X"], D["sak"]["y"]),
               "Oxford": (D["oxf"]["X"], D["oxf"]["y"])}
    nb = cfg["calibration"]["n_bins"]
    rows = []
    for k in C.MODEL_KEYS:
        Xin = Xtr_s if (k in C.SCALED_KEYS or k == "stack") else Xtr
        if grouped:
            oof = C.checkpoint(cfg, f"iso_oof_group_{k}", lambda: iso_oof_group(
                cfg, k, p13["models"][k], Xin, y[tr], D["g"][tr]), iso_oof_group, train_pack)
        else:
            oof = C.checkpoint(cfg, f"iso_oof_{k}", lambda: iso_oof(cfg, k, p13["models"][k], Xin, y[tr]), iso_oof, train_pack)
        iso = IsotonicRegression(out_of_bounds="clip").fit(oof, y[tr])
        if k == "svm":
            S["iso_svm"] = iso
        for cname, (Xr, yy) in corpora.items():
            p = predict(p13, k, Xr)
            pc = iso.transform(p)
            pi = float(yy.mean())
            bprev = pi * (1 - pi)
            bsrc = float(np.mean((pi_src - yy) ** 2))
            br, bi = float(np.mean((p - yy) ** 2)), float(np.mean((pc - yy) ** 2))
            rows.append({"model": k, "features": "f13", "corpus": cname, "n": len(yy), "prevalence": pi,
                         "auc": roc_auc_score(yy, p), "auc_isotonic": roc_auc_score(yy, pc), "brier_raw": br, "brier_isotonic": bi,
                         "ece_raw_draft_bins": C.ece_draft(yy, p, nb), "ece_raw": C.ece_closed(yy, p, nb),
                         "ece_isotonic": C.ece_closed(yy, pc, nb),
                         "brier_prevalence_only_target": bprev, "brier_prevalence_only_uci_train": bsrc,
                         "bss_raw_vs_target_prevalence": 1 - br / bprev,
                         "bss_isotonic_vs_target_prevalence": 1 - bi / bprev})
    df = pd.DataFrame(rows)
    p18x = S["uci18"]["xgb"]
    rows_ref = {"model": "xgb", "features": "f18", "corpus": "UCI test", "n": len(te), "prevalence": float(y[te].mean()),
                "auc": roc_auc_score(y[te], p18x), "brier_raw": float(np.mean((p18x - y[te]) ** 2)),
                "brier_isotonic": np.nan, "ece_raw_draft_bins": C.ece_draft(y[te], p18x, nb),
                "ece_raw": C.ece_closed(y[te], p18x, nb), "ece_isotonic": np.nan,
                "brier_prevalence_only_target": float(y[te].mean() * (1 - y[te].mean())),
                "brier_prevalence_only_uci_train": float(np.mean((pi_src - y[te]) ** 2))}
    rows_ref["bss_raw_vs_target_prevalence"] = 1 - rows_ref["brier_raw"] / rows_ref["brier_prevalence_only_target"]
    df = pd.concat([df, pd.DataFrame([rows_ref])], ignore_index=True)

    t6 = []
    for k in C.MODEL_KEYS:
        u = df[(df.model == k) & (df.features == "f13") & (df.corpus == "UCI test")].iloc[0]
        s = df[(df.model == k) & (df.features == "f13") & (df.corpus == "Sakar")].iloc[0]
        o = df[(df.model == k) & (df.features == "f13") & (df.corpus == "Oxford")].iloc[0]
        t6.append({"Learner": C.LABELS[k], "Brier UCI": u.brier_raw, "Brier Sakar": s.brier_raw,
                   "Sakar/UCI": s.brier_raw / u.brier_raw, "Prev.-only Sakar": s.brier_prevalence_only_target,
                   "BSS Sakar": s.bss_raw_vs_target_prevalence, "Brier Oxford": o.brier_raw,
                   "Prev.-only Oxford": o.brier_prevalence_only_target, "ECE UCI": u.ece_raw, "ECE Sakar": s.ece_raw})
    C.write_table(pd.DataFrame(t6), "primary_table6_calibration" if grouped else "table6_calibration_same_model", cfg,
                  "Calibration with the same 13-feature model on every corpus (raw probabilities) and the "
                  "prevalence-only Brier baseline pi(1-pi). " + ("Patient-grouped" if grouped else "Row-level") + " tuning.",
                  "tab:calibration_same", "{:.4f}")
    return df


def p1_threshold(cfg: dict, D: dict, S: dict) -> pd.DataFrame:
    log("P1.7 threshold: 30% Sakar subject slice -> 70%")
    sak = D["sak"]
    y, g = sak["y"], sak["groups"]
    subj = np.unique(g)
    scls = np.array([y[g == s][0] for s in subj])
    tune_s, _ = train_test_split(subj, train_size=cfg["threshold"]["tune_fraction"], stratify=scls,
                                 random_state=cfg["seed"])
    mt = np.isin(g, tune_s)
    me = ~mt
    grid = t_grid(cfg)
    rows = []
    for k in C.MODEL_KEYS:
        p = S["ext1"][k]
        sw = sweep(y[mt], p[mt], grid)
        t_f1 = float(sw.loc[sw["f1"].idxmax(), "threshold"])
        t_j = float(sw.loc[sw["youden_j"].idxmax(), "threshold"])
        for rule, t in [("default 0.5", 0.5), ("F1-max on 30% slice", t_f1), ("Youden-max on 30% slice", t_j)]:
            m = C.metrics(y[me], p[me], t)
            rows.append({"model": k, "rule": rule, "threshold": t, "eval_set": "70% slice",
                         "f1": m["f1"], "precision": m["prec"], "recall": m["sens"], "specificity": m["spec"],
                         "bal_acc": m["bal"], "acc": m["acc"]})
        if k == "svm":
            S["thr_svm"] = {"tune": sw, "eval": sweep(y[me], p[me], grid), "t_f1": t_f1}
    df = pd.DataFrame(rows)
    df["n_tune_subjects"], df["n_tune_recordings"] = len(tune_s), int(mt.sum())
    df["n_eval_subjects"], df["n_eval_recordings"] = len(subj) - len(tune_s), int(me.sum())
    df["split"] = f"subjects stratified by class, train_size={cfg['threshold']['tune_fraction']}, seed {cfg['seed']}"
    return df


def p1_group_tuned(cfg: dict, D: dict, S: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    log("P1.8 GroupKFold(subject#) inside the tuning loop")
    y, tr, te, uci, g = D["y"], D["tr"], D["te"], D["uci"], D["g"]
    f18, f13 = cfg["features"]["f18"], cfg["features"]["f13"]
    g18 = get_pack(cfg, D, "f18", "group")
    g13 = get_pack(cfg, D, "f13", "group")
    rows, hp = [], []
    for k in C.MODEL_KEYS:
        m = C.metrics(y[te], predict(g18, k, uci[f18].values[te]))
        rows.append({"part": "Table III (group-tuned)", "model": k, "setting": "UCI random-split test, f18",
                     "acc": m["acc"], "f1": m["f1"], "auc": m["auc"]})
        for nm, T in [("Sakar", D["sak"]), ("Oxford", D["oxf"])]:
            rows.append({"part": "Table V (group-tuned)", "model": k, "setting": f"{nm}, f13",
                         "auc": roc_auc_score(T["y"], predict(g13, k, T["X"]))})
    for name, pk in [("f18", g18), ("f13", g13)]:
        co = pk["models"]["stack"].final_estimator_.coef_[0]
        pk["params"]["stack"]["params"] += (f"; group-disjoint meta folds; meta coefficients rf={co[0]:.2f}, "
                                            f"xgb={co[1]:.2f}, svm={co[2]:.2f}")
        for k, d in pk["params"].items():
            hp.append({"protocol": "group (GroupKFold subject# inner CV)", "feature_set": name, "model": k,
                       "outer_fold": "", "params": str(d["params"]), "inner_cv_auc": d["inner_cv_auc"]})

    S["nested"] = {}
    for k in ["logreg", "svm", "rf", "xgb"]:
        aucs, oof = [], np.zeros(len(y))
        folds = C.checkpoint(cfg, f"nested_{k}", lambda: nested_group(cfg, D, k), nested_group)
        for f, (b, p, bp, bs) in enumerate(folds):
            oof[b] = p
            aucs.append(roc_auc_score(y[b], p))
            hp.append({"protocol": "nested GroupKFold (outer 5 x inner GroupKFold 5)", "feature_set": "f18",
                       "model": k, "outer_fold": f, "params": str(bp), "inner_cv_auc": bs,
                       "outer_fold_auc": aucs[-1]})
        S["nested"][k] = float(np.mean(aucs))
        rows.append({"part": "Table IV (nested, group-tuned)", "model": k, "setting": "GroupKFold 5, f18",
                     "auc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
                     "pooled_oof_auc": roc_auc_score(y, oof), "random_split_auc_group_tuned":
                         [r["auc"] for r in rows if r["part"] == "Table III (group-tuned)" and r["model"] == k][0]})
    df = pd.DataFrame(rows)
    t4g = pd.DataFrame([{"Learner": C.LABELS[k],
                         "Random-split AUC (draft tuning)": V[f"T4.{k}.random_auc"],
                         "GroupKFold AUC (draft)": V[f"T4.{k}.gkf_auc"],
                         "Random-split AUC (group tuning)": df[(df.part == "Table III (group-tuned)") & (df.model == k)].auc.iloc[0],
                         "Nested GroupKFold AUC": S["nested"][k]} for k in ["logreg", "svm", "rf", "xgb"]])
    C.write_table(t4g, "table4_group_tuned", cfg,
                  "AUC with GroupKFold(subject\\#) inside hyper-parameter tuning.", "tab:groupkfold_tuned")
    return df, pd.DataFrame(hp)


def groupkfold_folds(cfg: dict, D: dict, S: dict, hp: pd.DataFrame) -> pd.DataFrame:
    """Per-fold AUCs behind Table IV; both columns use the same GroupKFold test folds."""
    y, g = D["y"], D["g"]
    X = D["uci"][cfg["features"]["f18"]].values
    nested = hp[hp["outer_fold"].astype(str) != ""].set_index(["model", "outer_fold"])["outer_fold_auc"]
    rows = []
    for f, (_, b) in enumerate(GroupKFold(n_splits=cfg["cv"]["group_folds"]).split(X, y, g)):
        for k in ["logreg", "svm", "rf", "xgb"]:
            rows.append({"fold": f, "model": k, "n_test_subjects": len(np.unique(g[b])), "n_test": len(b),
                         "test_prevalence": float(y[b].mean()), "auc_random_split_tuning": S["gkf_folds"][k][f],
                         "auc_nested": float(nested[(k, f)])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figures(cfg: dict, D: dict, G: dict, cal: pd.DataFrame, ks: pd.DataFrame) -> List[str]:
    """All figures use the primary protocol (G = grouped_protocol.run)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fd = C.rp(cfg["paths"]["figures_dir"])
    fd.mkdir(parents=True, exist_ok=True)
    out = []

    def save(fig, stem):
        for ext in ("pdf", "png"):
            fig.savefig(fd / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        out.append(stem)

    ks4 = ["logreg", "svm", "rf", "xgb"]
    fig, ax = plt.subplots(figsize=(3.6, 2.0))
    w = 0.36
    xs = np.arange(4)
    series = [("Random split", [G["random_auc"][k] for k in ks4], "#4c72b0"),
              ("GroupKFold (patient-disjoint)", [G["gkf_auc"][k] for k in ks4], "#dd8452")]
    for i, (lab, vals, col) in enumerate(series):
        ax.bar(xs + (i - 0.5) * w, vals, w, label=lab, color=col)
        for x, v in zip(xs + (i - 0.5) * w, vals):
            ax.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=6)
    ax.axhline(0.5, ls="--", color="grey", lw=0.7)
    ax.set_xticks(xs, ["LogReg", "SVM", "RF", "XGBoost"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig2_random_vs_groupkfold")

    y, te = D["y"], D["te"]
    fig, ax = plt.subplots(figsize=(3.6, 2.0))
    sak_auc = roc_auc_score(D["sak"]["y"], G["ext1"]["xgb"])
    for lab, yy, pp in [(f"Random UCI (AUC={G['random_auc']['xgb']:.3f})", y[te], G["uci18"]["xgb"]),
                        (f"GroupKFold OOF (mean fold AUC={G['gkf_auc']['xgb']:.3f})", y, G["gkf_oof"]["xgb"]),
                        (f"Sakar (AUC={sak_auc:.3f})", D["sak"]["y"], G["ext1"]["xgb"])]:
        fpr, tpr, _ = roc_curve(yy, pp)
        ax.plot(fpr, tpr, lw=1, label=lab)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.7)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    h, lb = ax.get_legend_handles_labels()   # above the axes, so that it covers no curve
    ax.legend([h[0], h[2], h[1]], [lb[0], lb[2], lb[1]], fontsize=6.3, frameon=False, loc="lower center",
              bbox_to_anchor=(0.45, 0.98), ncol=2, columnspacing=0.8, handlelength=1.2)
    save(fig, "fig3_roc_regimes")

    fig, axes = plt.subplots(1, 2, figsize=(3.7, 1.45))
    fig.subplots_adjust(wspace=0.3)
    for ax, f in zip(axes, ["Jitter(%)", "HNR"]):
        a, b = D["uci"][f].values, D["sak"]["df"][f].values
        lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
        grid = np.linspace(lo, hi, 300)
        ax.plot(grid, gaussian_kde(a)(grid), label="UCI")
        ax.plot(grid, gaussian_kde(b)(grid), label="Sakar")
        p = float(ks.loc[ks.feature == f, "ks_p"].iloc[0])
        ax.set_title(f"{f}  KS p={p:.2e}", fontsize=7)
        ax.legend(fontsize=6, frameon=False)
    save(fig, "fig4_kde_uci_vs_sakar")

    c = cal[cal.features == "f13"]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    xs = np.arange(len(C.MODEL_KEYS))
    for i, (cor, col) in enumerate([("UCI test", "#4c72b0"), ("Sakar", "#dd8452"), ("Oxford", "#55a868")]):
        vals = [float(c[(c.model == k) & (c.corpus == cor)].brier_raw.iloc[0]) for k in C.MODEL_KEYS]
        ax.bar(xs + (i - 1) * 0.27, vals, 0.27, label=cor, color=col)
        prev = float(c[c.corpus == cor].brier_prevalence_only_target.iloc[0])
        ax.axhline(prev, color=col, ls=":", lw=0.8)
    ax.set_xticks(xs, ["LogReg", "SVM", "RF", "XGB", "Stack"])
    ax.set_ylabel("Brier (dotted: prevalence-only)")
    ax.legend(fontsize=5, frameon=False)
    save(fig, "fig5_brier_same_model")

    # Reliability of the SVM before and after the isotonic map fitted on UCI out-of-fold predictions
    f13, uci = cfg["features"]["f13"], D["uci"]
    fig, axes = plt.subplots(1, 2, figsize=(3.7, 1.75), sharey=True)
    fig.subplots_adjust(wspace=0.12)
    pu, ps = predict(G["p13"], "svm", uci[f13].values[te]), G["ext1"]["svm"]
    for ax, ttl, fn in ((axes[0], "Before", lambda p: p), (axes[1], "After isotonic", G["iso_svm"].transform)):
        for lab, yy, p, ls in (("UCI test", y[te], fn(pu), "-"), ("Sakar", D["sak"]["y"], fn(ps), "--")):
            b = np.clip((p * 10).astype(int), 0, 9)
            keep = [i for i in range(10) if (b == i).any()]
            ax.plot([p[b == i].mean() for i in keep], [yy[b == i].mean() for i in keep], ls, color="black", marker="o",
                    ms=2.5, lw=1, label=f"{lab} (Brier {np.mean((p - yy) ** 2):.3f})")
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
        ax.set(xlim=(0, 1), ylim=(0, 1.04), xlabel="Mean predicted probability", xticks=[0, 0.5, 1], xticklabels=["0", "0.5", "1"])
        ax.set_title(ttl, fontsize=7)
        ax.legend(fontsize=6, frameon=False, loc="lower right", borderaxespad=0.1, handlelength=1.6)
    axes[0].set_ylabel("Fraction positive")
    save(fig, "fig4_calibration")

    th = G["thr_svm"]
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    ax.plot(th["tune"].threshold, th["tune"].f1, label="30% tuning slice")
    ax.plot(th["eval"].threshold, th["eval"].f1, label="70% evaluation slice")
    ax.axvline(th["t_f1"], color="grey", ls="--", lw=0.7)
    ax.axvline(0.5, color="grey", ls=":", lw=0.7)
    ax.set_xlabel("threshold t (SVM, Sakar)")
    ax.set_ylabel("F1")
    ax.legend(fontsize=6, frameon=False)
    save(fig, "fig6_threshold_holdout_svm")
    return out


# ---------------------------------------------------------------------------
# P0.1 diff against the July-2 draft
# ---------------------------------------------------------------------------
_COL = {"acc": "Acc", "f1": "F1", "auc": "ROC-AUC", "sens": "Rec", "spec": "Spec", "bal": "Bal_Acc"}


def _getter(m: pd.DataFrame):
    def g(model: str, setting: str, col: str) -> float:
        s = m[(m["Model"] == model) & (m["Setting"] == setting)]
        return float(s[col].iloc[0]) if len(s) else float("nan")
    return g


def values_from_fixed(fixed_dir: Path, dann_txt: Optional[Path]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    mp = fixed_dir / "all_metrics_fixed.csv"
    if not mp.exists():
        return out
    m = pd.read_csv(mp)
    g = _getter(m)
    for k in C.MODEL_KEYS:
        for c in ("acc", "f1", "auc"):
            out[f"T3.{k}.{c}"] = g(k, "uci_18feat", _COL[c])
        out[f"T5.{k}.ext1_auc"] = g(k, "ext1_detection", "ROC-AUC")
        out[f"T5.{k}.ext2_auc"] = g(k, "ext2_detection", "ROC-AUC")
    for k in ["logreg", "svm", "rf", "xgb"]:
        out[f"T4.{k}.random_auc"] = out[f"T3.{k}.auc"]
        out[f"T4.{k}.gkf_auc"] = g(k, "groupkfold", "ROC-AUC")
    out["T4.xgb.drop"] = out["T4.xgb.random_auc"] - out["T4.xgb.gkf_auc"]
    for st, pre in [("uci_18feat", "T6.uci"), ("ext1_detection", "T6.ext1")]:
        u = m[(m.Setting == st) & m.Model.isin(C.MODEL_KEYS)]
        b = u.loc[u["Brier"].idxmin()]
        out[f"{pre}.brier"], out[f"{pre}.ece"] = float(b["Brier"]), float(b["ECE"])
    out["T6.degradation"] = out["T6.ext1.brier"] / out["T6.uci.brier"]
    for key, model, setting in [("svm", "svm", "ext1_detection"), ("coral", "coral", "ext1"),
                                ("cc_coral", "cc_coral", "ext1")]:
        for c in _COL:
            out[f"T7.{key}.{c}"] = g(model, setting, _COL[c])
    d = m[(m.Model == "dann") & m.Setting.str.match(r"ext1_seed\d+$")]
    for c in _COL:
        out[f"T7.dann_mean.{c}"] = float(d[_COL[c]].mean()) if len(d) else float("nan")
    out["T7.cc_minus_coral_auc"] = out["T7.cc_coral.auc"] - out["T7.coral.auc"]
    for sd in (42, 123, 456):
        out[f"X.dann.f1_seed{sd}"] = g("dann", f"ext1_seed{sd}", "F1")
    sp = fixed_dir / "statistical_tests.csv"
    if sp.exists():
        s = pd.read_csv(sp)
        for key, comp in [("svm_logreg", "SVM vs LogReg"), ("svm_coral", "SVM vs CORAL"),
                          ("svm_cc_coral", "SVM vs CC-CORAL"), ("coral_dann", "CORAL vs DANN")]:
            r = s[(s.test_type == "mcnemar") & (s.comparison == comp)]
            out[f"T8.mcnemar.{key}.p"] = float(r.p_value.iloc[0]) if len(r) else float("nan")
        r = s[(s.test_type == "bootstrap_roc_auc") & (s.comparison == "svm")]
        if len(r):
            lo, hi = re.findall(r"[-0-9.]+", r.detail.iloc[0].split("=")[1])[:2]
            out["T8.boot_svm_auc.lo"], out["T8.boot_svm_auc.hi"] = float(lo), float(hi)
        r = s[s.test_type == "wilcoxon"]
        out["T8.wilcoxon.p"] = float(r.p_value.iloc[0]) if len(r) else float("nan")
    tp = fixed_dir / "threshold_sweep.csv"
    if tp.exists():
        ts = pd.read_csv(tp)
        i = ts["f1"].idxmax()
        out["X.threshold.tstar"], out["X.threshold.f1_at_tstar"] = float(ts.threshold[i]), float(ts.f1[i])
        out["X.threshold.f1_at_05"] = float(ts.loc[np.isclose(ts.threshold, 0.5), "f1"].iloc[0])
    if dann_txt is not None and dann_txt.exists():
        mm = re.search(r"Aggressive \(lambda=2\.0\)\s*\|\s*([0-9.]+)", dann_txt.read_text(encoding="utf-8"))
        if mm:
            out["X.dann_lambda2.f1_mean"] = float(mm.group(1))
    t3a = [out[f"T3.{k}.auc"] for k in C.MODEL_KEYS]
    out["F1.random_auc.lo"], out["F1.random_auc.hi"] = min(t3a), max(t3a)
    gk = [out[f"T4.{k}.gkf_auc"] for k in ["logreg", "svm", "rf", "xgb"]]
    out["F1.gkf_auc.lo"], out["F1.gkf_auc.hi"] = min(gk), max(gk)
    xa = [out[f"T5.{k}.{e}_auc"] for k in C.MODEL_KEYS for e in ("ext1", "ext2")]
    out["F1.cross_auc.lo"], out["F1.cross_auc.hi"] = min(xa), max(xa)
    out["F3.svm.uci_auc"], out["F3.svm.gkf_auc"], out["F3.svm.sakar_auc"] = (
        out["T3.svm.auc"], out["T4.svm.gkf_auc"], out["T5.svm.ext1_auc"])
    return out


def values_from_master(master_csv: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not master_csv.exists():
        return out
    m = pd.read_csv(master_csv)
    g = _getter(m)
    for k in C.MODEL_KEYS:
        out[f"T5.{k}.ext1_auc"] = g(k, "ext1", "ROC-AUC")
        out[f"T5.{k}.ext2_auc"] = g(k, "ext2", "ROC-AUC")
    u = m[(m.Setting == "ext1") & m.Model.isin(C.MODEL_KEYS)]
    if len(u):
        b = u.loc[u["Brier"].idxmin()]
        out["T6.ext1.brier"], out["T6.ext1.ece"] = float(b["Brier"]), float(b["ECE"])
    for key, model in [("svm", "svm"), ("coral", "coral")]:
        for c in _COL:
            out[f"T7.{key}.{c}"] = g(model, "ext1", _COL[c])
    d = m[(m.Model == "dann") & m.Setting.str.match(r"ext1_seed\d+$")]
    for c in _COL:
        out[f"T7.dann_mean.{c}"] = float(d[_COL[c]].mean()) if len(d) else float("nan")
    for sd in (42, 123, 456):
        out[f"X.dann.f1_seed{sd}"] = g("dann", f"ext1_seed{sd}", "F1")
    out["X.leak_xgb_auc"] = g("xgb", "uci_22feat", "ROC-AUC")
    xa = [out[f"T5.{k}.{e}_auc"] for k in C.MODEL_KEYS for e in ("ext1", "ext2")]
    out["F1.cross_auc.lo"], out["F1.cross_auc.hi"] = min(xa), max(xa)
    out["F3.svm.sakar_auc"] = out["T5.svm.ext1_auc"]
    return out


def _ndp(text: str) -> int:
    m = re.search(r"\d+(?:\.(\d+))?", str(text))
    return len(m.group(1)) if m and m.group(1) else 0


def _match(val: float, row: pd.Series) -> Any:
    if val is None or not np.isfinite(val):
        return ""
    if row.cmp == "lt":
        return bool(val < row.draft_value)
    if row.cmp == "approx":
        return ""
    return bool(round(val + 0.0, _ndp(row.draft_text)) == round(float(row.draft_value), _ndp(row.draft_text)))


def build_diff(cfg: dict) -> pd.DataFrame:
    dv = pd.read_csv(C.rp(cfg["paths"]["draft_values"]))
    P = cfg["paths"]
    src = {
        "cached_fixed_2026-05-29": values_from_fixed(C.rp(P["cached_fixed_dir"]), C.rp(P["cached_dann_summary"])),
        "cached_master_2026-05-28": values_from_master(C.rp(P["cached_master_metrics"])),
        "rerun_orig_fixed": values_from_fixed(C.rp(P["rerun_dir"]) / "fixed",
                                              C.rp(P["rerun_dir"]) / "dann_final" / "dann_summary.txt"),
        "rerun_orig_master": values_from_master(C.rp(P["rerun_dir"]) / "all_metrics.csv"),
        "make_all": V,
    }
    rows = []
    for _, r in dv.iterrows():
        row = {"key": r.key, "location": r.location, "row": r.row, "column": r.column, "draft": r.draft_text}
        for s, vals in src.items():
            v = vals.get(r.key, np.nan)
            row[s] = v
            row[f"match_{s}"] = _match(v, r)
        mv = V.get(r.key, np.nan)
        row["delta_make_all_minus_draft"] = mv - r.draft_value if np.isfinite(mv) else np.nan
        row["note"] = "" if pd.isna(r.note) else r.note
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# summary.md
# ---------------------------------------------------------------------------
def _fmt(v: Any, nd: int = 4) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ""
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.{nd}f}"
    return str(v).replace("|", "/").replace("\n", " ")


def md(df: pd.DataFrame, nd: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_summary(cfg: dict, res: Path, figs: List[str], runtime: float, quick: bool) -> None:
    tdir = C.rp(cfg["paths"]["tables_dir"])

    def rd(p: Path) -> Optional[pd.DataFrame]:
        return pd.read_csv(p) if p.exists() else None

    import sklearn
    import torch
    import xgboost

    cfg_hash = hashlib.sha256((C.ROOT / "config.yaml").read_bytes()).hexdigest()[:12]
    L = [f"# Results summary{' (QUICK SMOKE RUN — not valid)' if quick else ''}", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by make_all.py (last pass {runtime / 60:.1f} min; finished steps are reused from checkpoints). "
         f"config.yaml sha256[:12]={cfg_hash}; seed={cfg['seed']}.",
         f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
         f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}, torch {torch.__version__}.", ""]

    L += ["## PRIMARY PROTOCOL: patient-grouped tuning (GroupKFold on subject# inside tuning), raw scores", ""]
    for title, fn, nd in [
        ("### Main comparison: each adapted method vs the same learner unadapted (Holm over the first 6 rows)", res / "robust_same_learner.csv", 4),
        ("### Transfer between the external corpora, next to transfer from UCI (library defaults)", res / "external_transfer.csv", 4),
        ("### Logistic regression at library defaults vs the adapted methods (uncorrected)", res / "robust_logreg_default.csv", 4),
        ("### Single DANN settings vs the source-only network (uncorrected)", res / "robust_dann_settings.csv", 4),
        ("### Source-only network (the unadapted base of DANN)", res / "robust_source_only_metrics.csv", 4),
        ("### Fragility of the main claims", tdir / "robust_fragility.csv", 4),
        ("### Fragility, with intervals", res / "robust_fragility.csv", 4),
        ("### Grid robustness: AUC over the full hyper-parameter grid and at library defaults", res / "robust_grid_summary.csv", 4),
        ("### Stacking audit: checks", res / "stacking_audit_checks.csv", 4),
        ("### Stacking audit: AUC per fold on held-out patients", res / "stacking_audit_folds.csv", 4),
        ("### Stacking audit: meta-learner coefficients and controls", res / "stacking_audit_meta.csv", 4),
        ("### Stacking audit: every combination of base-learner settings", res / "stacking_audit_grid.csv", 4),
        ("### Secondary: best adapted vs best unadapted", res / "primary_lead_claim.csv", 4),
        ("### Table III", tdir / "primary_table3_internal.csv", 4),
        ("### Table III, UPDRS scores kept", res / "primary_with_updrs.csv", 4),
        ("### Table IV", tdir / "primary_table4_groupkfold.csv", 4),
        ("### Table IV per fold", res / "primary_groupkfold_folds.csv", 4),
        ("### Permutation test of the GroupKFold AUC", res / "primary_groupkfold_permutation.csv", 4),
        ("### Table V", tdir / "primary_table5_cross_corpus.csv", 4),
        ("### Table VI (calibration)", tdir / "primary_table6_calibration.csv", 4),
        ("### Calibration, all corpora", res / "primary_calibration.csv", 4),
        ("### Table VII (Sakar) and the same on Oxford, incl. uncentred ablation", res / "primary_adaptation.csv", 4),
        ("### DANN settings: AUC on held-out UCI patients", res / "primary_dann_tuning.csv", 4),
        ("### CC-CORAL: main and secondary comparison", res / "primary_cc_coral.csv", 4),
        ("### All pairwise AUC tests", res / "primary_auc_tests.csv", 4),
        ("### AUC with interval per model", res / "primary_auc_models.csv", 4),
        ("### Threshold experiment", res / "primary_threshold.csv", 4),
        ("### Sensitivity: row-level tuning (appendix table)", tdir / "sensitivity_row_level_tuning.csv", 4),
        ("### Target-label audit", res / "target_label_audit.csv", 0),
    ]:
        d = rd(fn)
        if d is None:
            continue
        L += [title, "", f"Source: `{fn.relative_to(C.ROOT).as_posix()}`", "", md(d, nd), ""]
        if fn.name == "target_label_audit.csv":
            import grouped_protocol

            L += ["No target labels used in:", ""] + [f"- {x}" for x in grouped_protocol.AUDIT_CLEAR] + [""]
    L += ["# Row-level tuning and leakage experiments", "",
          "P0 and P1 below use row-level tuning (the July-2 draft's procedure) unless stated otherwise. P2 uses fixed settings.", ""]

    diff = rd(res / "p0_table_diff.csv")
    if diff is not None:
        L += ["## P0.1 Diff vs July-2 draft (research_paper_28_8.pdf)", ""]
        srcs = ["cached_fixed_2026-05-29", "cached_master_2026-05-28", "rerun_orig_fixed", "rerun_orig_master", "make_all"]
        cnt = []
        for s in srcs:
            mcol = diff[f"match_{s}"].map(lambda v: "" if pd.isna(v) else str(v))
            cnt.append({"source": s + (" (row-level tuning, no score inversion)" if s == "make_all" else ""), "values_available": int((mcol != "").sum()),
                        "match": int((mcol == "True").sum()), "mismatch": int((mcol == "False").sum())})
        L += [md(pd.DataFrame(cnt)), ""]
        L += ["The draft inverted CORAL scores with the Sakar labels; make_all reports them raw, so the draft's CORAL rows "
              "no longer match (AUC = 1 - inverted AUC).", ""]
        L += ["Match rule: value rounded to the draft's printed decimals equals the draft; 'p<0.001' rows: value < 0.001.", ""]
        mk = diff["match_make_all"].map(lambda v: "" if pd.isna(v) else str(v))
        mis = diff[mk != "True"]
        L += [f"### Mismatches (make_all vs draft): {int((mk == 'False').sum())} mismatched, "
              f"{int((mk == '').sum())} not compared (no value, or non-numeric draft text), of {len(diff)} draft values", ""]
        L += [md(mis[["key", "location", "row", "column", "draft", "make_all", "cached_fixed_2026-05-29",
                      "cached_master_2026-05-28", "rerun_orig_fixed", "rerun_orig_master", "note"]], 4), ""]
        ok = diff[mk == "True"]
        L += [f"### Matches (make_all vs draft): {len(ok)}", "", md(ok[["key", "draft", "make_all"]], 4), ""]

    for title, fn, nd in [
        ("## P0.2 XGBoost with UPDRS (source of '0.995')", res / "p0_xgb_with_updrs.csv", 4),
        ("## P0.3 Table III (row-level tuning)", tdir / "table3_internal_uci18.csv", 4),
        ("## Table IV (row-level tuning)", tdir / "table4_groupkfold.csv", 4),
        ("## Table IV per fold", res / "p0_groupkfold_folds.csv", 4),
        ("## Table V (row-level tuning)", tdir / "table5_cross_corpus.csv", 4),
        ("## Table VI (draft rule)", tdir / "table6_calibration_draft_rule.csv", 4),
        ("## Table VII (row-level tuning, uncentred, raw scores)", tdir / "table7_adaptation_sakar.csv", 4),
        ("## Table VIII as in draft (superseded)", tdir / "table8_stats_draft_superseded.csv", 4),
        ("## DANN runs (lambda=1 and lambda=2)", tdir / "dann_runs.csv", 4),
        ("## Fig 4 KS tests UCI vs Sakar", tdir / "fig4_ks_uci_vs_sakar.csv", 5),
        ("## Selected hyper-parameters", res / "p0_selected_hyperparams.csv", 4),
        ("## P1.4 DeLong + subject-clustered bootstrap (Sakar)", res / "p1_auc_tests.csv", 4),
        ("## P1.4 Corrected Table VIII", tdir / "table8_auc_tests.csv", 4),
        ("## P1.4 CORAL covariance: as coded vs mean-centred", res / "p1_coral_centering.csv", 4),
        ("## P1.4 CORAL covariance: metrics per model", res / "p1_coral_centering_metrics.csv", 4),
        ("## P1.6 Calibration, same model per corpus", res / "p1_calibration_same_model.csv", 4),
        ("## P1.6 Corrected Table VI", tdir / "table6_calibration_same_model.csv", 4),
        ("## P1.7 Threshold: tuned on 30% Sakar subjects, reported on 70%", res / "p1_threshold_holdout.csv", 4),
        ("## P1.8 GroupKFold(subject#) inside tuning", res / "p1_group_tuned.csv", 4),
        ("## P1.8 Table IV with group tuning", tdir / "table4_group_tuned.csv", 4),
        ("## P2.9 Identity probe (42-class subject#)", res / "p2_identity_probe.csv", 4),
        ("## P2.11 1-NN vs XGBoost, random split", res / "p2_nn1_vs_xgb.csv", 4),
        ("## P2.12 Permutation test (subject-block, SGKF)", res / "p2_permutation_test.csv", 4),
    ]:
        d = rd(fn)
        if d is None:
            continue
        L += [title, "", f"Source: `{fn.relative_to(C.ROOT).as_posix()}`", "", md(d, nd), ""]
        if fn.name == "p1_auc_tests.csv":
            L += ["Wilcoxon UCI vs Sakar (P1.5): removed; not computed for the corrected Table VIII.", ""]

    d = rd(res / "p2_updrs_crossing.csv")
    if d is not None:
        a = d[d["subject#"].astype(str) == "ALL"].iloc[0]
        L += ["## P2.10 total_UPDRS crossing 30", "", f"Source: `results/p2_updrs_crossing.csv`", "",
              md(pd.DataFrame([{"n_subjects": a.n_subjects, "n_crossing_30": a.crosses_30,
                                "n_always_0": a.n_subjects_always_0, "n_always_1": a.n_subjects_always_1,
                                "recordings_total": a.n_recordings,
                                "recordings_in_crossing_subjects": a.n_recordings_in_crossing_subjects,
                                "label_switches_total": a.n_label_switches_by_test_time}]), 0), "",
              md(d[d["subject#"].astype(str) != "ALL"].iloc[:, :10], 2), ""]
    d = rd(res / "p2_split_overlap.csv")
    if d is not None:
        L += ["## P2.12 Overlap between the repeats of each grouped split", "",
              "Source: `results/p2_split_overlap.csv`", "", md(d, 3), ""]
    for fn, title in (("p2_sgkf_repeated.csv", "## P2.12 StratifiedGroupKFold x10 (Table II hyper-parameters, 18 features)"),
                      ("p2_subject_split_repeated.csv", "## P2.12 companion: 10 random subject partitions "
                       "(Table II hyper-parameters, 18 features)")):
        d = rd(res / fn)
        if d is None:
            continue
        agg = d.groupby("learner").agg(n_folds=("auc", "size"), mean_fold_auc=("auc", "mean"),
                                       sd_fold_auc=("auc", "std"), min_fold_auc=("auc", "min"),
                                       max_fold_auc=("auc", "max")).reset_index()
        rm = d.groupby(["learner", "repeat"])["auc"].mean().groupby("learner").agg(["std", "min", "max"])
        rm.columns = ["sd_of_repeat_means", "min_repeat_mean", "max_repeat_mean"]
        agg = agg.merge(rm.reset_index(), on="learner")
        pr = d.drop_duplicates(["learner", "repeat"]).pivot(index="learner", columns="repeat",
                                                            values="pooled_oof_auc_repeat").reset_index()
        pr.columns = ["learner"] + [f"rep{c}" for c in pr.columns[1:]]
        L += [title, "", f"Source: `results/{fn}`", "", md(agg), "",
              "Pooled out-of-fold AUC per repeat:", "", md(pr), ""]
    for fn, title in (("p2_patient_level_auc.csv", "## P2.13 Patient-level AUC (mean predicted probability per subject, "
                       "SGKF OOF, 10 repeats)"),
                      ("p2_subject_split_patient_auc.csv", "## P2.13 companion: patient-level AUC, 10 random subject "
                       "partitions")):
        d = rd(res / fn)
        if d is None:
            continue
        agg = d.groupby("learner").agg(n_subjects=("n_subjects", "first"),
                                       n_pos_majority=("n_pos_subjects_majority", "first"),
                                       mean_auc_majority=("patient_auc_majority_label", "mean"),
                                       sd_auc_majority=("patient_auc_majority_label", "std"),
                                       min_auc_majority=("patient_auc_majority_label", "min"),
                                       max_auc_majority=("patient_auc_majority_label", "max"),
                                       n_pos_mean_updrs=("n_pos_subjects_mean_updrs", "first"),
                                       mean_auc_mean_updrs=("patient_auc_mean_updrs_label", "mean"),
                                       sd_auc_mean_updrs=("patient_auc_mean_updrs_label", "std")).reset_index()
        L += [title, "", f"Source: `results/{fn}`", "", md(agg), ""]

    L += ["## Definitions", "",
          "- Draft protocol: random stratified 80/20 split (seed 42); GridSearchCV with StratifiedKFold(5) inner CV, "
          "scoring ROC-AUC; 13-feature models for cross-corpus; same code paths as scripts/fixed_pipeline.py and "
          "scripts/cc_coral_and_stats.py.",
          "- GroupKFold AUC (draft): mean over 5 GroupKFold folds of clones of the random-split-tuned models.",
          "- Primary protocol: each GridSearchCV uses GroupKFold(5) on subject#; Table IV nests that search inside every outer "
          "GroupKFold fold. CORAL and CC-CORAL refit the group-tuned SVM on aligned UCI rows (ridge fixed). DANN: lambda and "
          "learning rate chosen by mean AUC on held-out UCI patients (GroupKFold, seed 42, single-thread PyTorch), then three "
          "seeds on the full UCI training rows; DANN AUC = mean over seeds, also inside each bootstrap resample.",
          "- All CORAL / CC-CORAL scores are raw. No score is inverted.",
          "- GroupKFold permutation test: subject-block label permutations, GroupKFold folds, per-fold settings from the search on "
          "the real labels (not re-tuned per permutation), single-thread fits, SVM scored with decision_function.",
          "- CORAL covariance: 'mean_centred' = sample covariance, cov() in the paper's Algorithm 1; 'as_coded' = "
          "X'X/(n-1) without subtracting the mean (scripts/cc_coral_and_stats.py lines 94-95). The row-level "
          "Tables VII and VIII use 'as_coded'; the primary protocol uses the mean-centred covariance.",
          "- Subject-clustered bootstrap: resample subjects (Sakar 252, Oxford 32 speaker codes) with replacement, "
          f"{cfg['stats']['n_boot']} resamples; percentile 95% CI; two-sided p = 2*min(P(d<=0), P(d>=0)) with +1 smoothing.",
          "- DeLong: paired test on the 756 Sakar recordings (recordings treated as independent).",
          "- Prevalence-only Brier: pi(1-pi) with pi = prevalence of the evaluated corpus; BSS = 1 - Brier/that.",
          "- ECE: 10 equal-width bins; 'ece_raw_draft_bins' reproduces the draft code (p = 1.0 not binned).",
          "- Threshold split: Sakar subjects split 30/70 stratified by subject class (class is constant per subject).",
          "- Group-tuned stacking: the meta-learner is fitted on subject-disjoint out-of-fold predictions; its "
          "coefficients are listed under 'Selected hyper-parameters' (negative = base ranking reversed).",
          "- Same learner unadapted: the SVM for CORAL and CC-CORAL; for DANN the same network trained on UCI rows only (no domain "
          "loss, no target rows in batch normalisation), same learning rate, epochs and seeds.",
          "- Holm: over the 6 main tests (3 adapted methods x 2 corpora) with patient-grouped tuning and mean-centred covariance.",
          "- Grid median: median AUC over all settings of the grid in config.yaml (SVM, CORAL, CC-CORAL 16; LogReg 6; RF 36; XGBoost 27; "
          "DANN 6, each the mean of 3 seeds; stacking 36 x 27 x 16 = 15552 combinations of base settings). A gain at the grid median is the "
          "difference of the two medians, recomputed in every bootstrap resample. 'median_paired_delta' is the median over settings of the "
          "difference at the same setting.",
          "- Library defaults: grouped.library_defaults in config.yaml. DANN has no library default (lambda = 1, Adam lr = 1e-3).",
          "- Row-level column for DANN and its network: fixed settings lambda = 1, lr = 5e-4 (DANN was not tuned at row level).",
          "- P2 learners use the hyper-parameters printed in the draft's Table II.",
          "- StratifiedGroupKFold(shuffle=True) orders subjects by class counts before assigning folds, so its shuffle "
          "only permutes subjects with tied counts and folds recur across seeds. The companion splits the 42 subjects "
          "with StratifiedKFold(shuffle=True) on their majority label (seeds 42-51).",
          "- XGBoost with subsample<1 gives thread-count-dependent results (row sampling is per thread); "
          "identical across repeats at a fixed thread count. All XGBoost numbers here use the library default "
          f"(all {os.cpu_count()} logical CPUs of this machine; joblib workers limit inner threads).",
          f"- DANN results also depend on the PyTorch thread count; fixed at {cfg['dann']['torch_threads']} "
          "(the library default on this machine, as in the original scripts).",
          "- Permutation test: subject-block permutation (each subject receives another subject's label sequence "
          "ordered by test_time, length-matched); statistic = mean fold AUC under StratifiedGroupKFold(5, seed 42); "
          "SVM scored with decision_function in this test.", ""]
    if figs:
        L += ["## Figures", ""] + [f"- `results/figures/{f}.pdf`" for f in figs] + \
             ["- `results/figures/p2_permutation_null.pdf`", ""]
    (res / "summary.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
def quick_cfg(cfg: dict) -> dict:
    q = copy.deepcopy(cfg)
    q["paths"]["results_dir"] = "results/_smoke"
    q["paths"]["tables_dir"] = "results/_smoke/tables"
    q["paths"]["figures_dir"] = "results/_smoke/figures"
    q["grids"] = {"logreg": {"clf__C": [1]}, "svm": {"clf__C": [1], "clf__gamma": ["scale"]},
                  "rf": {"n_estimators": [50], "max_depth": [None], "min_samples_split": [2]},
                  "xgb": {"n_estimators": [50], "max_depth": [3], "learning_rate": [0.1], "subsample": [0.8]}}
    q["stats"]["n_boot"] = 30
    q["dann"]["epochs"] = 2
    q["dann"]["aggressive"]["epochs"] = 2
    q["leakage"]["identity_probe"]["rf_trees"] = 20
    q["leakage"]["table2_params"]["rf"]["n_estimators"] = 30
    q["leakage"]["table2_params"]["xgb"]["n_estimators"] = 20
    q["leakage"]["sgkf"]["n_repeats"] = 2
    q["leakage"]["permutation"]["n_perm"] = 4
    q["grouped"] = {"dann_grid": {"grl_final": [1.0, 2.0], "lr": [5.0e-4]}, "dann_tune_threads": 1, "n_perm": 4}
    return q


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true", help="tiny grids/resamples; writes to results/_smoke")
    ap.add_argument("--skip-p2", action="store_true")
    ap.add_argument("--only", choices=["models", "dann", "group"],
                    help="fill the checkpoints of one independent part and exit (parts can run side by side)")
    ap.add_argument("--dann-seeds", type=int, nargs="+", help="with --only dann: only these seeds")
    ap.add_argument("--diff-only", action="store_true",
                    help="rebuild p0_table_diff.csv + summary.md from saved p0_make_all_values.csv (no training)")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    if args.quick:
        cfg = quick_cfg(cfg)
    C.set_seeds(cfg["seed"])
    res = C.rp(cfg["paths"]["results_dir"])
    res.mkdir(parents=True, exist_ok=True)
    vals_csv = res / "p0_make_all_values.csv"

    if args.diff_only:
        saved = pd.read_csv(vals_csv)
        runtime = float(saved.loc[saved.key == "_meta.runtime_s", "value"].iloc[0])
        V.update({k: float(v) for k, v in zip(saved.key, saved.value) if not k.startswith("_meta.")})
        log("P0.1 diff vs draft (diff-only, values from p0_make_all_values.csv)")
        build_diff(cfg).to_csv(res / "p0_table_diff.csv", index=False)
        figs = sorted(f.stem for f in C.rp(cfg["paths"]["figures_dir"]).glob("fig*.pdf"))
        write_summary(cfg, res, figs, runtime, args.quick)
        log(f"done -> {res / 'summary.md'}")
        return 0

    D = load_all(cfg)
    if args.only:
        if args.only == "models":
            get_pack(cfg, D, "f18", "strat")
            p13 = get_pack(cfg, D, "f13", "strat")
            Xtr = D["uci"][cfg["features"]["f13"]].values[D["tr"]]
            for k in C.MODEL_KEYS:
                Xin = p13["scaler"].transform(Xtr) if (k in C.SCALED_KEYS or k == "stack") else Xtr
                C.checkpoint(cfg, f"iso_oof_{k}", lambda: iso_oof(cfg, k, p13["models"][k], Xin, D["y"][D["tr"]]),
                             iso_oof, train_pack)
        elif args.only == "dann":
            for sd in args.dann_seeds or cfg["dann"]["seeds"]:
                for t, agg in [("sak", False), ("sak", True), ("oxf", True)]:
                    dann_run(cfg, D, t, sd, agg)
        else:
            get_pack(cfg, D, "f18", "group")
            get_pack(cfg, D, "f13", "group")
            for k in ["logreg", "svm", "rf", "xgb"]:
                C.checkpoint(cfg, f"nested_{k}", lambda: nested_group(cfg, D, k), nested_group)
        log(f"part '{args.only}' checkpointed")
        return 0
    S = draft_protocol(cfg, D)
    up = with_updrs(cfg, D)
    up.to_csv(res / "p0_xgb_with_updrs.csv", index=False)
    t3 = pd.read_csv(C.rp(cfg["paths"]["tables_dir"]) / "table3_internal_uci18.csv")
    r0 = up.iloc[0]
    t3 = pd.concat([t3, pd.DataFrame([{"Learner": "XGBoost + motor/total_UPDRS (leakage)", "Accuracy": r0.accuracy,
                                       "F1": r0.f1, "ROC-AUC": r0.roc_auc}])], ignore_index=True)
    C.write_table(t3, "table3_internal_uci18", cfg,
                  "Internal UCI performance (18 features, leakage removed; last row: UPDRS kept). Draft protocol.",
                  "tab:internal")

    p1_auc_tests(cfg, D, S).to_csv(res / "p1_auc_tests.csv", index=False)
    cen, cen_m = p1_coral_centering(cfg, D, S)
    cen.to_csv(res / "p1_coral_centering.csv", index=False)
    cen_m.to_csv(res / "p1_coral_centering_metrics.csv", index=False)
    p1_calibration(cfg, D, S).to_csv(res / "p1_calibration_same_model.csv", index=False)
    p1_threshold(cfg, D, S).to_csv(res / "p1_threshold_holdout.csv", index=False)
    gt, hp = p1_group_tuned(cfg, D, S)
    gt.to_csv(res / "p1_group_tuned.csv", index=False)
    pd.concat([S["hp"], hp], ignore_index=True).to_csv(res / "p0_selected_hyperparams.csv", index=False)

    groupkfold_folds(cfg, D, S, hp).to_csv(res / "p0_groupkfold_folds.csv", index=False)

    import grouped_protocol

    S["V"] = V
    G = grouped_protocol.run(cfg, D, S)
    if not args.quick:
        import robustness

        robustness.run(cfg, D, {k: S["p13"]["params"][k]["params"] for k in ("logreg", "svm")})
        import external_transfer

        external_transfer.run(cfg, D)
    figs = figures(cfg, D, G, G["cal"], S["ks"])

    if not args.skip_p2:
        log("P2 leakage_mechanism.run")
        import leakage_mechanism

        leakage_mechanism.run(cfg)

    runtime = time.time() - T0
    pd.DataFrame([{"key": k, "value": float(v)} for k, v in V.items()]
                 + [{"key": "_meta.runtime_s", "value": runtime}]).to_csv(vals_csv, index=False)
    log("P0.1 diff vs draft")
    build_diff(cfg).to_csv(res / "p0_table_diff.csv", index=False)
    write_summary(cfg, res, figs, runtime, args.quick)
    log(f"done -> {res / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
