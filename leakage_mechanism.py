#!/usr/bin/env python
"""P2: subject-identity leakage mechanism experiments on UCI Telemonitoring.

  9.  Identity probe: 42-class subject# prediction from the 16 acoustic features (random split).
  10. Patients whose total_UPDRS crosses 30 across visits.
  11. 1-NN baseline on the random split vs XGBoost AUC.
  12. StratifiedGroupKFold x10 repeats, all learners + subject-block permutation test.
      Companion (12c): ten random subject partitions, because SGKF repeats share most folds.
  13. Patient-level AUC (mean predicted probability per subject, n=42).

Writes results/p2_*.csv and results/figures/p2_*.{pdf,png}. Settings come from config.yaml.
Run standalone (python leakage_mechanism.py) or via make_all.py.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

import pdv_common as C

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def log(msg: str) -> None:
    print(f"[leakage {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 9. Identity probe
# ---------------------------------------------------------------------------
def identity_probe(cfg: dict, uci: pd.DataFrame) -> pd.DataFrame:
    seed = cfg["seed"]
    ip = cfg["leakage"]["identity_probe"]
    X = uci[cfg["features"]["acoustic16"]].values
    s = LabelEncoder().fit_transform(uci["subject#"].values)
    idx = np.arange(len(uci))
    tr, te = train_test_split(idx, test_size=ip["test_size"], random_state=seed, stratify=s)
    classes = np.arange(s.max() + 1)
    freq = np.bincount(s[tr], minlength=len(classes)) / len(tr)
    top5_subjects = np.argsort(freq)[::-1][:5]
    chance_acc = float(np.mean(s[te] == np.argmax(freq)))
    chance_top5 = float(np.mean(np.isin(s[te], top5_subjects)))

    models = {
        "rf": RandomForestClassifier(n_estimators=ip["rf_trees"], random_state=seed, n_jobs=-1),
        "logreg": Pipeline([("sc", StandardScaler()),
                            ("clf", LogisticRegression(max_iter=5000, random_state=seed))]),
        "xgb": XGBClassifier(**{k: v for k, v in cfg["leakage"]["table2_params"]["xgb"].items()},
                             random_state=seed, eval_metric="mlogloss", n_jobs=-1),
        "nn1": Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=1))]),
    }
    rows = []
    for name, m in models.items():
        log(f"identity probe: {name}")
        m.fit(X[tr], s[tr])
        pred = m.predict(X[te])
        top5 = np.nan
        if name != "nn1":
            top5 = top_k_accuracy_score(s[te], m.predict_proba(X[te]), k=5, labels=classes)
        rows.append({"model": name, "features": "acoustic16", "n_classes": len(classes), "n_train": len(tr),
                     "n_test": len(te), "accuracy": accuracy_score(s[te], pred), "top5_accuracy": top5,
                     "chance_accuracy_majority": chance_acc, "chance_top5_most_frequent": chance_top5,
                     "split": f"random stratified-by-subject {1 - ip['test_size']:.0%}/{ip['test_size']:.0%}, seed {seed}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 10. UPDRS crossing
# ---------------------------------------------------------------------------
def updrs_crossing(cfg: dict, uci: pd.DataFrame) -> pd.DataFrame:
    thr = cfg["label"]["threshold"]
    col = cfg["label"]["column"]
    rows = []
    for sid, g in uci.sort_values(["subject#", "test_time"]).groupby("subject#"):
        lab = (g[col] >= thr).astype(int).values
        rows.append({
            "subject#": sid, "n_recordings": len(g),
            "min_total_UPDRS": g[col].min(), "max_total_UPDRS": g[col].max(),
            "n_label1": int(lab.sum()), "n_label0": int(len(lab) - lab.sum()),
            "crosses_30": bool(g[col].min() < thr <= g[col].max()),
            "n_label_switches_by_test_time": int(np.sum(lab[1:] != lab[:-1])),
            "first_label": int(lab[0]), "last_label": int(lab[-1]),
        })
    df = pd.DataFrame(rows)
    cross = df["crosses_30"]
    agg = {
        "subject#": "ALL", "n_recordings": int(df["n_recordings"].sum()),
        "min_total_UPDRS": df["min_total_UPDRS"].min(), "max_total_UPDRS": df["max_total_UPDRS"].max(),
        "n_label1": int(df["n_label1"].sum()), "n_label0": int(df["n_label0"].sum()),
        "crosses_30": int(cross.sum()), "n_label_switches_by_test_time": int(df["n_label_switches_by_test_time"].sum()),
        "first_label": np.nan, "last_label": np.nan,
        "n_subjects": len(df), "n_subjects_always_0": int((df["n_label1"] == 0).sum()),
        "n_subjects_always_1": int((df["n_label0"] == 0).sum()),
        "n_recordings_in_crossing_subjects": int(df.loc[cross, "n_recordings"].sum()),
    }
    return pd.concat([df, pd.DataFrame([agg])], ignore_index=True)


# ---------------------------------------------------------------------------
# 11. 1-NN vs XGBoost on the random split
# ---------------------------------------------------------------------------
def nn1_vs_xgb(cfg: dict, uci: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    seed = cfg["seed"]
    idx = np.arange(len(uci))
    tr, te = train_test_split(idx, test_size=cfg["split"]["test_size"], random_state=seed, stratify=y)
    subj = uci["subject#"].values
    rows = []
    for fs in ("f18", "acoustic16"):
        X = uci[cfg["features"][fs]].values
        sc = StandardScaler().fit(X[tr])
        knn = KNeighborsClassifier(n_neighbors=1).fit(sc.transform(X[tr]), y[tr])
        pred = knn.predict(sc.transform(X[te]))
        nb = knn.kneighbors(sc.transform(X[te]), n_neighbors=1, return_distance=False)[:, 0]
        same = float(np.mean(subj[tr][nb] == subj[te]))
        rows.append({"model": "nn1", "features": fs, "hyperparameters": "k=1, euclidean, standardized",
                     "auc": roc_auc_score(y[te], pred), "accuracy": accuracy_score(y[te], pred),
                     "f1": f1_score(y[te], pred), "nn_same_subject_rate": same,
                     "auc_note": "hard 0/1 scores"})
    X = uci[cfg["features"]["f18"]].values
    log("1-NN vs XGB: tuning XGB with the draft protocol")
    est, params, _ = C.tune("xgb", X[tr], y[tr], cfg, C.strat_cv(cfg))
    p = est.predict_proba(X[te])[:, 1]
    rows.append({"model": "xgb", "features": "f18", "hyperparameters": f"draft-protocol GridSearch {params}",
                 "auc": roc_auc_score(y[te], p), "accuracy": accuracy_score(y[te], (p >= .5).astype(int)),
                 "f1": f1_score(y[te], (p >= .5).astype(int)), "nn_same_subject_rate": np.nan, "auc_note": ""})
    m = C.table2_estimator("xgb", cfg, n_jobs=-1).fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    rows.append({"model": "xgb", "features": "f18", "hyperparameters": "Table II",
                 "auc": roc_auc_score(y[te], p), "accuracy": accuracy_score(y[te], (p >= .5).astype(int)),
                 "f1": f1_score(y[te], (p >= .5).astype(int)), "nn_same_subject_rate": np.nan, "auc_note": ""})
    df = pd.DataFrame(rows)
    df.insert(0, "split", f"random stratified 80/20, seed {seed} (same as Table III)")
    return df


# ---------------------------------------------------------------------------
# 12. StratifiedGroupKFold x10 + 13. patient-level AUC
# ---------------------------------------------------------------------------
def _fit_fold(key: str, cfg: dict, X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray,
              svm_probability: bool = True) -> np.ndarray:
    m = C.table2_estimator(key, cfg, n_jobs=1, svm_probability=svm_probability)
    m.fit(X[tr], y[tr])
    return C.score(m, X[te])


def sgkf_repeated(cfg: dict, uci: pd.DataFrame, y: np.ndarray, learners: List[str]
                  ) -> Tuple[pd.DataFrame, Dict[Tuple[str, int], np.ndarray]]:
    seed = cfg["seed"]
    L = cfg["leakage"]["sgkf"]
    X = uci[cfg["features"]["f18"]].values
    g = uci["subject#"].values
    tasks = []
    for r in range(L["n_repeats"]):
        sgkf = StratifiedGroupKFold(n_splits=L["n_splits"], shuffle=True, random_state=seed + r)
        for f, (tr, te) in enumerate(sgkf.split(X, y, g)):
            for k in learners:
                tasks.append((k, r, f, tr, te))
    log(f"SGKF: {len(tasks)} fits")
    outs = Parallel(n_jobs=C.workers(cfg), verbose=0)(
        delayed(_fit_fold)(k, cfg, X, y, tr, te) for k, r, f, tr, te in tasks)
    rows = []
    oof: Dict[Tuple[str, int], np.ndarray] = {}
    for (k, r, f, tr, te), p in zip(tasks, outs):
        oof.setdefault((k, r), np.full(len(y), np.nan))[te] = p
        rows.append({"learner": k, "repeat": r, "fold": f, "seed": seed + r, "n_test": len(te),
                     "n_test_subjects": len(np.unique(g[te])), "test_prevalence": float(y[te].mean()),
                     "auc": roc_auc_score(y[te], p) if len(np.unique(y[te])) > 1 else np.nan})
    df = pd.DataFrame(rows)
    for (k, r), p in oof.items():
        df.loc[(df.learner == k) & (df.repeat == r), "pooled_oof_auc_repeat"] = roc_auc_score(y, p)
    return df, oof


def patient_level_auc(uci: pd.DataFrame, y: np.ndarray, oof: Dict[Tuple[str, int], np.ndarray],
                      cfg: dict) -> pd.DataFrame:
    g = uci["subject#"].values
    subj = np.unique(g)
    maj = np.array([y[g == s].mean() >= 0.5 for s in subj]).astype(int)
    mean_updrs = np.array([uci.loc[g == s, cfg["label"]["column"]].mean() >= cfg["label"]["threshold"]
                           for s in subj]).astype(int)
    rows = []
    for (k, r), p in sorted(oof.items()):
        mp = np.array([p[g == s].mean() for s in subj])
        rows.append({"learner": k, "repeat": r, "n_subjects": len(subj),
                     "n_pos_subjects_majority": int(maj.sum()),
                     "patient_auc_majority_label": roc_auc_score(maj, mp),
                     "n_pos_subjects_mean_updrs": int(mean_updrs.sum()),
                     "patient_auc_mean_updrs_label": roc_auc_score(mean_updrs, mp)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 12c. Companion to 12: ten random subject partitions
# ---------------------------------------------------------------------------
# StratifiedGroupKFold(shuffle=True) sorts subjects by class counts, so its shuffle only reorders
# subjects with tied counts and most folds recur across seeds. Here the 42 subjects themselves are
# split with StratifiedKFold on their majority label, a different partition for each seed.
def _majority(y: np.ndarray, g: np.ndarray, subj: np.ndarray) -> np.ndarray:
    return np.array([y[g == s].mean() >= 0.5 for s in subj]).astype(int)


def _subject_splits(y: np.ndarray, g: np.ndarray, n_splits: int, seed: int
                    ) -> List[Tuple[np.ndarray, np.ndarray]]:
    subj = np.unique(g)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    for _, te_s in skf.split(subj, _majority(y, g, subj)):
        m = np.isin(g, subj[te_s])
        out.append((np.where(~m)[0], np.where(m)[0]))
    return out


def subject_split_repeated(cfg: dict, uci: pd.DataFrame, y: np.ndarray, learners: List[str]
                           ) -> Tuple[pd.DataFrame, Dict[Tuple[str, int], np.ndarray]]:
    seed = cfg["seed"]
    L = cfg["leakage"]["sgkf"]
    X = uci[cfg["features"]["f18"]].values
    g = uci["subject#"].values
    tasks = [(k, r, f, tr, te) for r in range(L["n_repeats"])
             for f, (tr, te) in enumerate(_subject_splits(y, g, L["n_splits"], seed + r)) for k in learners]
    log(f"random subject partitions: {len(tasks)} fits")
    outs = Parallel(n_jobs=C.workers(cfg), verbose=0)(
        delayed(_fit_fold)(k, cfg, X, y, tr, te) for k, r, f, tr, te in tasks)
    rows = []
    oof: Dict[Tuple[str, int], np.ndarray] = {}
    for (k, r, f, tr, te), p in zip(tasks, outs):
        assert not set(g[tr]) & set(g[te])
        oof.setdefault((k, r), np.full(len(y), np.nan))[te] = p
        rows.append({"learner": k, "repeat": r, "fold": f, "seed": seed + r, "n_test": len(te),
                     "n_test_subjects": len(np.unique(g[te])), "test_prevalence": float(y[te].mean()),
                     "auc": roc_auc_score(y[te], p) if len(np.unique(y[te])) > 1 else np.nan})
    df = pd.DataFrame(rows)
    for (k, r), p in oof.items():
        df.loc[(df.learner == k) & (df.repeat == r), "pooled_oof_auc_repeat"] = roc_auc_score(y, p)
    return df, oof


def split_overlap(cfg: dict, uci: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """How different the repeats of each scheme are (same subjects tested together or not)."""
    seed = cfg["seed"]
    L = cfg["leakage"]["sgkf"]
    g = uci["subject#"].values
    subj = np.unique(g)
    iu = np.triu_indices(len(subj), 1)
    schemes = {
        "StratifiedGroupKFold(shuffle=True)": lambda s: list(StratifiedGroupKFold(
            n_splits=L["n_splits"], shuffle=True, random_state=s).split(uci, y, g)),
        "StratifiedKFold on subjects (majority label)": lambda s: _subject_splits(y, g, L["n_splits"], s),
    }
    rows = []
    for name, fn in schemes.items():
        parts, together = [], []
        for r in range(L["n_repeats"]):
            folds = [frozenset(g[te].tolist()) for _, te in fn(seed + r)]
            parts.append(folds)
            lab = np.array([next(i for i, f in enumerate(folds) if s in f) for s in subj])
            together.append((lab[:, None] == lab[None, :])[iu])
        jac = [(a & b).sum() / (a | b).sum() for i, a in enumerate(together) for b in together[i + 1:]]
        rows.append({"scheme": name, "n_repeats": L["n_repeats"], "n_folds_total": L["n_repeats"] * L["n_splits"],
                     "n_distinct_folds": len({f for p in parts for f in p}),
                     "n_distinct_partitions": len({frozenset(p) for p in parts}),
                     "mean_pairwise_jaccard_same_fold_pairs": float(np.mean(jac)) if jac else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 12b. Subject-block permutation test
# ---------------------------------------------------------------------------
def _block_permute(y: np.ndarray, groups: np.ndarray, order: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reassign each subject the label sequence (ordered by test_time) of another subject.

    Sequences are length-matched by proportional index mapping. Subject-level prevalence and
    within-subject label runs are preserved; the feature-label link is broken.
    """
    subj = np.unique(groups)
    rows_by_s = {s: order[groups[order] == s] for s in subj}
    seq = {s: y[rows_by_s[s]] for s in subj}
    donors = rng.permutation(subj)
    yp = np.empty_like(y)
    for s, d in zip(subj, donors):
        rows = rows_by_s[s]
        src = seq[d]
        pos = (np.arange(len(rows)) * len(src)) // len(rows)
        yp[rows] = src[pos]
    return yp


def _perm_stat(key: str, cfg: dict, X: np.ndarray, y: np.ndarray, g: np.ndarray) -> float:
    sgkf = StratifiedGroupKFold(n_splits=cfg["leakage"]["sgkf"]["n_splits"], shuffle=True, random_state=cfg["seed"])
    aucs = []
    for tr, te in sgkf.split(X, y, g):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        p = _fit_fold(key, cfg, X, y, tr, te, svm_probability=False)
        aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)) if aucs else float("nan")


def permutation_test(cfg: dict, uci: pd.DataFrame, y: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    P = cfg["leakage"]["permutation"]
    X = uci[cfg["features"]["f18"]].values
    g = uci["subject#"].values
    order = np.lexsort((uci["test_time"].values, g))
    rng = np.random.default_rng(cfg["seed"])
    perms = [_block_permute(y, g, order, rng) for _ in range(P["n_perm"])]
    rows, null_rows = [], []
    for key in P["learners"]:
        log(f"permutation test: {key} ({P['n_perm']} permutations)")
        obs = _perm_stat(key, cfg, X, y, g)
        null = []
        for i in range(0, len(perms), P["chunk"]):
            part = perms[i:i + P["chunk"]]
            null += C.checkpoint(cfg, f"p2_perm_{key}_{i:04d}", lambda: Parallel(n_jobs=C.workers(cfg))(
                delayed(_perm_stat)(key, cfg, X, yp, g) for yp in part), _perm_stat, _block_permute, _fit_fold)
            log(f"  {key}: {min(i + P['chunk'], len(perms))}/{len(perms)}")
        null = np.array(null)
        ok = null[np.isfinite(null)]
        p_hi = (1 + np.sum(ok >= obs)) / (1 + len(ok))
        p_lo = (1 + np.sum(ok <= obs)) / (1 + len(ok))
        rows.append({"learner": key, "statistic": "mean fold AUC, SGKF 5-fold seed %d" % cfg["seed"],
                     "score": "decision_function" if key == "svm" else "predict_proba",
                     "observed": obs, "n_perm": len(ok), "null_mean": ok.mean(), "null_sd": ok.std(ddof=1),
                     "null_q025": np.quantile(ok, .025), "null_q975": np.quantile(ok, .975),
                     "p_upper_null_ge_obs": p_hi, "p_lower_null_le_obs": p_lo,
                     "p_two_sided": min(1.0, 2 * min(p_hi, p_lo)),
                     "permutation": "subject-block (label sequences reassigned across subjects)"})
        null_rows += [{"learner": key, "perm": i, "null_auc": v} for i, v in enumerate(null)]
    return pd.DataFrame(rows), pd.DataFrame(null_rows)


# ---------------------------------------------------------------------------
def run(cfg: dict) -> Dict[str, pd.DataFrame]:
    C.set_seeds(cfg["seed"])
    res = C.rp(cfg["paths"]["results_dir"])
    figs = C.rp(cfg["paths"]["figures_dir"])
    res.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    uci = C.load_uci(cfg)
    y = C.uci_label(uci, cfg)
    out: Dict[str, pd.DataFrame] = {}

    out["p2_identity_probe"] = C.checkpoint(cfg, "p2_identity_probe", lambda: identity_probe(cfg, uci), identity_probe)
    out["p2_identity_probe"] = out["p2_identity_probe"].assign(chance_uniform=lambda d: 1 / d["n_classes"])
    out["p2_updrs_crossing"] = updrs_crossing(cfg, uci)
    out["p2_nn1_vs_xgb"] = C.checkpoint(cfg, "p2_nn1_vs_xgb", lambda: nn1_vs_xgb(cfg, uci, y), nn1_vs_xgb)
    for k in ("p2_identity_probe", "p2_updrs_crossing", "p2_nn1_vs_xgb"):
        out[k].to_csv(res / f"{k}.csv", index=False)

    sg, oof = C.checkpoint(cfg, "p2_sgkf", lambda: sgkf_repeated(cfg, uci, y, C.MODEL_KEYS), sgkf_repeated, _fit_fold)
    out["p2_sgkf_repeated"] = sg
    sg.to_csv(res / "p2_sgkf_repeated.csv", index=False)
    out["p2_patient_level_auc"] = patient_level_auc(uci, y, oof, cfg)
    out["p2_patient_level_auc"].to_csv(res / "p2_patient_level_auc.csv", index=False)

    out["p2_split_overlap"] = split_overlap(cfg, uci, y)
    out["p2_split_overlap"].to_csv(res / "p2_split_overlap.csv", index=False)
    ss, oof2 = C.checkpoint(cfg, "p2_subject_splits", lambda: subject_split_repeated(cfg, uci, y, C.MODEL_KEYS),
                            subject_split_repeated, _subject_splits, _majority, _fit_fold)
    out["p2_subject_split_repeated"] = ss
    ss.to_csv(res / "p2_subject_split_repeated.csv", index=False)
    out["p2_subject_split_patient_auc"] = patient_level_auc(uci, y, oof2, cfg)
    out["p2_subject_split_patient_auc"].to_csv(res / "p2_subject_split_patient_auc.csv", index=False)

    perm, null = permutation_test(cfg, uci, y)
    out["p2_permutation_test"] = perm
    perm.to_csv(res / "p2_permutation_test.csv", index=False)
    null.to_csv(res / "p2_permutation_null.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = list(perm["learner"])
    fig, axes = plt.subplots(1, len(ks), figsize=(2.2 * len(ks), 2.0), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), ks):
        v = null.loc[null.learner == k, "null_auc"].dropna()
        ax.hist(v, bins=30, color="#9aa5b1")
        ax.axvline(float(perm.loc[perm.learner == k, "observed"].iloc[0]), color="#c0392b")
        ax.set_title(C.LABELS[k], fontsize=8)
        ax.set_xlabel("mean fold AUC", fontsize=7)
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"p2_permutation_null.{ext}", dpi=200)
    plt.close(fig)
    log("done")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    run(C.load_config(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
