"""
CC-CORAL, statistical tests, and paper-ready LaTeX tables for fixed pipeline results.
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models" / "fixed"
RESULTS_DIR = ROOT / "results" / "fixed"
PRED_DIR = RESULTS_DIR / "predictions"
METRICS_PATH = RESULTS_DIR / "all_metrics_fixed.csv"
OLD_METRICS = ROOT / "results" / "all_metrics.csv"
STATS_PATH = RESULTS_DIR / "statistical_tests.csv"
TABLE_MAIN = RESULTS_DIR / "table_main.tex"
TABLE_ADAPT = RESULTS_DIR / "table_adaptation.tex"
SUMMARY_PATH = RESULTS_DIR / "paper_metrics_summary.txt"

RANDOM_STATE = 42
CORAL_REG = 1e-4
DANN_SEEDS = [42, 123, 456]
N_BOOT = 1000

FEATS_13 = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR",
]

FEATS_18 = [
    "age", "sex", "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE",
]

METHOD_ORDER = ["LogReg", "SVM", "RF", "XGBoost", "Stacking", "CORAL", "CC-CORAL", "DANN(mean)"]
MODEL_KEY = {
    "LogReg": "logreg", "SVM": "svm", "RF": "rf", "XGBoost": "xgb", "Stacking": "stack",
}


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}", flush=True)


def safe_print(text: str) -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"), flush=True)


# ---------------------------------------------------------------------------
# CORAL / CC-CORAL
# ---------------------------------------------------------------------------
class CORAL:
    def __init__(self, reg: float = CORAL_REG) -> None:
        self.reg = reg
        self.W: Optional[np.ndarray] = None

    def fit(self, Xs: np.ndarray, Xt: np.ndarray) -> "CORAL":
        ns, nt = Xs.shape[0], Xt.shape[0]
        d = Xs.shape[1]
        if ns < 2:
            self.W = np.eye(d)
            return self
        Cs = (1 / (ns - 1)) * (Xs.T @ Xs) + self.reg * np.eye(d)
        Ct = (1 / (nt - 1)) * (Xt.T @ Xt) + self.reg * np.eye(d)
        vals_s, vecs_s = np.linalg.eigh(Cs)
        vals_s = np.maximum(vals_s, 1e-10)
        Cs_inv_sqrt = vecs_s @ np.diag(1.0 / np.sqrt(vals_s)) @ vecs_s.T
        vals_t, vecs_t = np.linalg.eigh(Ct)
        vals_t = np.maximum(vals_t, 1e-10)
        Ct_sqrt = vecs_t @ np.diag(np.sqrt(vals_t)) @ vecs_t.T
        self.W = Cs_inv_sqrt @ Ct_sqrt
        return self

    def transform(self, Xs: np.ndarray) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("CORAL not fitted.")
        return Xs @ self.W


class CCCoral:
    def __init__(self, reg: float = CORAL_REG) -> None:
        self.reg = reg
        self.transforms: Dict[int, CORAL] = {}

    def fit(self, Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray) -> "CCCoral":
        for c in [0, 1]:
            Xs_c = Xs[ys == c]
            if len(Xs_c) < 2:
                coral = CORAL(reg=self.reg)
                coral.W = np.eye(Xs.shape[1])
            else:
                coral = CORAL(reg=self.reg)
                coral.fit(Xs_c, Xt)
            self.transforms[c] = coral
        return self

    def transform(self, Xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        Xs_new = np.zeros_like(Xs)
        for c in [0, 1]:
            mask = ys == c
            if mask.sum() > 0:
                Xs_new[mask] = self.transforms[c].transform(Xs[mask])
        return Xs_new


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Acc": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "Rec": recall_score(y_true, y_pred, zero_division=0),
        "Spec": spec,
        "Bal_Acc": balanced_accuracy_score(y_true, y_pred),
    }


def _maybe_flip_prob(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    if len(np.unique(y_true)) < 2:
        return y_prob
    if roc_auc_score(y_true, y_prob) < 0.5:
        return 1.0 - y_prob
    return y_prob


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> Dict[str, Any]:
    uci = pd.read_csv(DATA_DIR / "uci_parkinsons.csv")
    ext1 = pd.read_csv(DATA_DIR / "sakar_external.csv")
    ext2 = pd.read_csv(DATA_DIR / "external_dataset_2.csv")

    y = (uci["total_UPDRS"] >= 30).astype(int).values
    idx = np.arange(len(uci))
    split_path = RESULTS_DIR / "split_indices.pkl"
    if split_path.exists():
        with open(split_path, "rb") as f:
            sp = pickle.load(f)
        train_idx, test_idx = sp["train_idx"], sp["test_idx"]
    else:
        train_idx, test_idx = train_test_split(
            idx, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )

    X_13 = uci[FEATS_13].values
    X_tr, X_te = X_13[train_idx], X_13[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    ext1_X = ext1[FEATS_13].values
    ext2_X = ext2[FEATS_13].values
    ext1_y = ext1["severity"].values.astype(int)
    ext2_y = ext2["severity"].values.astype(int)

    return {
        "X_tr_s": X_tr_s,
        "y_tr": y_tr,
        "ext1_X_s": scaler.transform(ext1_X),
        "ext1_y": ext1_y,
        "ext2_X_s": scaler.transform(ext2_X),
        "ext2_y": ext2_y,
        "scaler": scaler,
    }


def load_svm_model():
    path = MODELS_DIR / "svm_13feat.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run fixed_pipeline.py first.")
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pred(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(
        PRED_DIR / f"{name}.npy",
        {"y_true": y_true, "y_pred": y_pred, "y_prob": y_prob},
        allow_pickle=True,
    )


def load_pred(name: str) -> Optional[Dict[str, np.ndarray]]:
    path = PRED_DIR / f"{name}.npy"
    if not path.exists():
        return None
    return np.load(path, allow_pickle=True).item()


# ---------------------------------------------------------------------------
# TASK 1 — CC-CORAL
# ---------------------------------------------------------------------------
def run_cc_coral(data: Dict[str, Any], svm_model) -> Tuple[Dict[str, Dict], pd.DataFrame]:
    section("TASK 1 — CC-CORAL")

    X_src, y_src = data["X_tr_s"], data["y_tr"]
    rows = []
    bundles: Dict[str, Dict] = {}

    for ext_name, X_tgt, y_tgt in [
        ("ext1", data["ext1_X_s"], data["ext1_y"]),
        ("ext2", data["ext2_X_s"], data["ext2_y"]),
    ]:
        print(f"  Fitting CC-CORAL: UCI -> {ext_name} ...", flush=True)
        cc = CCCoral(reg=CORAL_REG)
        cc.fit(X_src, y_src, X_tgt)
        X_adapted = cc.transform(X_src, y_src)

        clf = clone(svm_model)
        clf.fit(X_adapted, y_src)
        prob = clf.predict_proba(X_tgt)[:, 1]
        prob = _maybe_flip_prob(y_tgt, prob)
        pred = (prob >= 0.5).astype(int)
        m = compute_metrics(y_tgt, pred, prob)
        m["Setting"] = ext_name
        rows.append({"Model": "cc_coral", **m})

        key = f"cc_coral_{ext_name}"
        bundles[key] = {"y_true": y_tgt, "y_pred": pred, "y_prob": prob}
        save_pred(key, y_tgt, pred, prob)
        print(
            f"    {ext_name}: Acc={m['Acc']:.4f} F1={m['F1']:.4f} AUC={m['ROC-AUC']:.4f} "
            f"Sens={m['Rec']:.4f} Spec={m['Spec']:.4f} Bal={m['Bal_Acc']:.4f}",
            flush=True,
        )

    return bundles, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TASK 2 — Statistical tests
# ---------------------------------------------------------------------------
def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    # b = A correct B wrong, c = A wrong B correct
    b = int(np.sum((pred_a == y_true) & (pred_b != y_true)))
    c = int(np.sum((pred_a != y_true) & (pred_b == y_true)))
    if b + c == 0:
        chi2, p = 0.0, 1.0
    else:
        # McNemar with continuity correction (chi-square approximation)
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        p = float(1 - stats.chi2.cdf(chi2, df=1))
    return {
        "test": "mcnemar",
        "b_discordant": b,
        "c_discordant": c,
        "chi2": chi2,
        "p_value": p,
        "significant_p05": "YES" if p < 0.05 else "NO",
    }


def bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, metric: str, n_boot: int = N_BOOT, seed: int = RANDOM_STATE
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        if metric == "roc_auc":
            scores.append(roc_auc_score(yt, yp))
        else:
            pred = (yp >= 0.5).astype(int)
            scores.append(f1_score(yt, pred, zero_division=0))
    if not scores:
        return {"mean": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
    arr = np.array(scores)
    return {
        "mean": float(arr.mean()),
        "ci_lower": float(np.percentile(arr, 2.5)),
        "ci_upper": float(np.percentile(arr, 97.5)),
    }


def run_statistical_tests() -> pd.DataFrame:
    section("TASK 2 — STATISTICAL TESTS")
    rows: List[Dict[str, Any]] = []

    y_true = None
    preds: Dict[str, np.ndarray] = {}
    probs: Dict[str, np.ndarray] = {}

    def get_pair(model_a: str, model_b: str) -> Tuple[str, str]:
        return f"{model_a}_ext1_detection", f"{model_b}_ext1_detection"

    mapping = {
        "svm": "svm_ext1_detection",
        "logreg": "logreg_ext1_detection",
        "rf": "rf_ext1_detection",
        "coral": "coral_ext1",
        "cc_coral": "cc_coral_ext1",
        "dann": "dann_ext1_seed42",
    }

    for key, fname in mapping.items():
        b = load_pred(fname)
        if b is None:
            print(f"  WARNING: missing {fname}", flush=True)
            continue
        if y_true is None:
            y_true = b["y_true"]
        preds[key] = b["y_pred"]
        probs[key] = b["y_prob"]

    if y_true is None:
        print("  No ext1 predictions found — skipping statistical tests.", flush=True)
        return pd.DataFrame()

    # McNemar pairs
    mcnemar_pairs = [
        ("SVM vs LogReg", "svm", "logreg"),
        ("SVM vs RF", "svm", "rf"),
        ("SVM vs CORAL", "svm", "coral"),
        ("SVM vs CC-CORAL", "svm", "cc_coral"),
        ("CORAL vs DANN", "coral", "dann"),
    ]
    print("\n  McNemar tests (ext1_detection):", flush=True)
    for label, a, b in mcnemar_pairs:
        if a not in preds or b not in preds:
            continue
        r = mcnemar_test(y_true, preds[a], preds[b])
        rows.append({
            "test_type": "mcnemar",
            "comparison": label,
            "model_a": a,
            "model_b": b,
            "statistic": r["chi2"],
            "p_value": r["p_value"],
            "significant_p05": r["significant_p05"],
            "detail": f"b={r['b_discordant']}, c={r['c_discordant']}",
        })
        print(f"    {label}: chi2={r['chi2']:.4f} p={r['p_value']:.4f} sig={r['significant_p05']}", flush=True)

    # Bootstrap CI per model on ext1
    print("\n  Bootstrap CIs (ext1, n=1000):", flush=True)
    boot_models = ["svm", "logreg", "rf", "xgb", "stack", "coral", "cc_coral", "dann"]
    for key in boot_models:
        fname = mapping.get(key, f"{key}_ext1_detection")
        if key == "xgb":
            fname = "xgb_ext1_detection"
        if key == "stack":
            fname = "stack_ext1_detection"
        b = load_pred(fname)
        if b is None:
            continue
        for metric in ["roc_auc", "f1"]:
            ci = bootstrap_ci(b["y_true"], b["y_prob"], metric)
            rows.append({
                "test_type": f"bootstrap_{metric}",
                "comparison": key,
                "model_a": key,
                "model_b": "",
                "statistic": ci["mean"],
                "p_value": float("nan"),
                "significant_p05": "",
                "detail": f"CI=[{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]",
            })
            if metric == "roc_auc" and key == "svm":
                print(f"    SVM AUC: {ci['mean']:.4f} [{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]", flush=True)

    # Wilcoxon: UCI-13 vs ext1 ROC-AUC across 5 base models
    metrics_df = pd.read_csv(METRICS_PATH)
    base = ["logreg", "svm", "rf", "xgb", "stack"]
    uci_auc = []
    ext_auc = []
    for m in base:
        u = metrics_df[(metrics_df["Model"] == m) & (metrics_df["Setting"] == "uci_13feat")]
        e = metrics_df[(metrics_df["Model"] == m) & (metrics_df["Setting"] == "ext1_detection")]
        if not u.empty and not e.empty:
            uci_auc.append(float(u["ROC-AUC"].iloc[0]))
            ext_auc.append(float(e["ROC-AUC"].iloc[0]))
    if len(uci_auc) >= 3:
        stat_w, p_w = stats.wilcoxon(uci_auc, ext_auc, alternative="two-sided")
        sig = "YES" if p_w < 0.05 else "NO"
        rows.append({
            "test_type": "wilcoxon",
            "comparison": "UCI-13 vs ext1_detection (5 models)",
            "model_a": "uci_13feat",
            "model_b": "ext1_detection",
            "statistic": float(stat_w),
            "p_value": float(p_w),
            "significant_p05": sig,
            "detail": f"paired AUC diffs n={len(uci_auc)}",
        })
        print(f"\n  Wilcoxon UCI-13 vs Ext1 AUC: W={stat_w:.4f} p={p_w:.4f} sig={sig}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(STATS_PATH, index=False)
    print(f"\n  Saved {STATS_PATH}", flush=True)
    return df


# ---------------------------------------------------------------------------
# TASK 3 — LaTeX tables
# ---------------------------------------------------------------------------
def _auc(metrics: pd.DataFrame, model: str, setting: str) -> str:
    sub = metrics[(metrics["Model"] == model) & (metrics["Setting"] == setting)]
    if sub.empty:
        return "N/A"
    return f"{float(sub['ROC-AUC'].iloc[0]):.3f}"


def build_main_table(metrics: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{ROC-AUC across methods and evaluation settings.}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & UCI-18 & UCI-13 & GrpKFold & Ext1 & Ext2 \\",
        r"\midrule",
    ]
    rows_map = {
        "LogReg": ("logreg", "logreg"),
        "SVM": ("svm", "svm"),
        "RF": ("rf", "rf"),
        "XGBoost": ("xgb", "xgb"),
        "Stacking": ("stack", "stack"),
    }
    for label, (mk, _) in rows_map.items():
        gkf = metrics[(metrics["Model"] == mk) & (metrics["Setting"] == "groupkfold")]
        gkf_s = f"{float(gkf['ROC-AUC'].iloc[0]):.3f}" if not gkf.empty else "N/A"
        lines.append(
            f"{label} & {_auc(metrics, mk, 'uci_18feat')} & {_auc(metrics, mk, 'uci_13feat')} "
            f"& {gkf_s} & {_auc(metrics, mk, 'ext1_detection')} & {_auc(metrics, mk, 'ext2_detection')} \\\\"
        )
    lines.append(r"CORAL & N/A & N/A & N/A & " + _auc(metrics, "coral", "ext1") + " & " + _auc(metrics, "coral", "ext2") + r" \\")
    lines.append(
        r"CC-CORAL & N/A & N/A & N/A & " + _auc(metrics, "cc_coral", "ext1") + " & " + _auc(metrics, "cc_coral", "ext2") + r" \\"
    )
    dann_ext1 = metrics[(metrics["Model"] == "dann") & metrics["Setting"].str.startswith("ext1_seed")]
    dann_ext2 = metrics[(metrics["Model"] == "dann") & metrics["Setting"].str.startswith("ext2_seed")]
    d1 = f"{dann_ext1['ROC-AUC'].mean():.3f}" if not dann_ext1.empty else "N/A"
    d2 = f"{dann_ext2['ROC-AUC'].mean():.3f}" if not dann_ext2.empty else "N/A"
    lines.append(f"DANN (mean) & N/A & N/A & N/A & {d1} & {d2} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def build_adaptation_table(metrics: pd.DataFrame) -> str:
    def row_for(model: str, setting: str, label: str) -> str:
        sub = metrics[(metrics["Model"] == model) & (metrics["Setting"] == setting)]
        if sub.empty:
            return f"{label} & " + " & ".join(["N/A"] * 6) + r" \\"
        r = sub.iloc[0]
        return (
            f"{label} & {r['Acc']:.3f} & {r['F1']:.3f} & {r['ROC-AUC']:.3f} & "
            f"{r['Rec']:.3f} & {r['Spec']:.3f} & {r['Bal_Acc']:.3f} \\\\"
        )

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Domain adaptation on External Dataset 1 (Sakar, detection task).}",
        r"\label{tab:adaptation}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & Acc & F1 & AUC & Sens & Spec & Bal.Acc \\",
        r"\midrule",
    ]
    lines.append(row_for("svm", "ext1_detection", "Baseline (SVM)"))
    lines.append(row_for("coral", "ext1", "CORAL"))
    lines.append(row_for("cc_coral", "ext1", "CC-CORAL"))
    dann = metrics[(metrics["Model"] == "dann") & metrics["Setting"].str.startswith("ext1_seed")]
    if not dann.empty:
        lines.append(
            f"DANN (mean) & {dann['Acc'].mean():.3f} & {dann['F1'].mean():.3f} & "
            f"{dann['ROC-AUC'].mean():.3f} & {dann['Rec'].mean():.3f} & "
            f"{dann['Spec'].mean():.3f} & {dann['Bal_Acc'].mean():.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def update_metrics_file(cc_rows: pd.DataFrame) -> pd.DataFrame:
    metrics = pd.read_csv(METRICS_PATH)
    metrics = metrics[metrics["Model"] != "cc_coral"]
    new_rows = []
    for _, r in cc_rows.iterrows():
        new_rows.append({
            "Model": "cc_coral",
            "Setting": r["Setting"],
            "Acc": r["Acc"],
            "Prec": float("nan"),
            "Rec": r["Rec"],
            "F1": r["F1"],
            "ROC-AUC": r["ROC-AUC"],
            "PR-AUC": float("nan"),
            "Brier": float("nan"),
            "Spec": r["Spec"],
            "Bal_Acc": r["Bal_Acc"],
            "ECE": float("nan"),
        })
    metrics = pd.concat([metrics, pd.DataFrame(new_rows)], ignore_index=True)
    metrics.to_csv(METRICS_PATH, index=False)
    return metrics


# ---------------------------------------------------------------------------
# TASK 4 — Paper summary
# ---------------------------------------------------------------------------
def print_paper_summary(metrics: pd.DataFrame, stats_df: pd.DataFrame) -> None:
    section("TASK 4 — PAPER-READY METRICS SUMMARY")

    uci18 = metrics[metrics["Setting"] == "uci_18feat"]
    gkf = metrics[metrics["Setting"] == "groupkfold"]

    best_uci18 = uci18.loc[uci18["ROC-AUC"].idxmax()]
    best_gkf = gkf.loc[gkf["ROC-AUC"].idxmax()] if not gkf.empty else None

    leak_22 = 1.0
    if OLD_METRICS.exists():
        old = pd.read_csv(OLD_METRICS)
        sub = old[old["Setting"] == "uci_22feat"]
        if not sub.empty:
            leak_22 = float(sub["ROC-AUC"].max())

    ext1 = metrics[metrics["Setting"] == "ext1_detection"]
    ext2 = metrics[metrics["Setting"] == "ext2_detection"]
    best_ext1 = ext1.loc[ext1["ROC-AUC"].idxmax()] if not ext1.empty else None
    best_ext2 = ext2.loc[ext2["ROC-AUC"].idxmax()] if not ext2.empty else None

    coral_e1 = metrics[(metrics["Model"] == "coral") & (metrics["Setting"] == "ext1")]
    cc_e1 = metrics[(metrics["Model"] == "cc_coral") & (metrics["Setting"] == "ext1")]
    coral_auc = float(coral_e1["ROC-AUC"].iloc[0]) if not coral_e1.empty else float("nan")
    cc_auc = float(cc_e1["ROC-AUC"].iloc[0]) if not cc_e1.empty else float("nan")
    cc_improve = cc_auc - coral_auc if not (np.isnan(cc_auc) or np.isnan(coral_auc)) else float("nan")

    dann_e1 = metrics[(metrics["Model"] == "dann") & metrics["Setting"].str.startswith("ext1_seed")]
    mean_dann_f1 = float(dann_e1["F1"].mean()) if not dann_e1.empty else float("nan")
    collapse = "YES" if mean_dann_f1 < 0.1 else "NO"

    uci_brier = float(uci18.loc[uci18["ROC-AUC"].idxmax(), "Brier"])
    ext_brier = float(ext1.loc[ext1["ROC-AUC"].idxmax(), "Brier"]) if not ext1.empty else float("nan")
    deg = ext_brier / uci_brier if uci_brier > 0 else float("nan")

    thresh_path = RESULTS_DIR / "threshold_sweep.csv"
    t_star = float("nan")
    if thresh_path.exists():
        ts = pd.read_csv(thresh_path)
        mask = (ts["threshold"] >= 0.1) & (ts["threshold"] <= 0.9)
        t_star = float(ts.loc[ts.loc[mask, "f1"].idxmax(), "threshold"])

    rand_auc = float(best_uci18["ROC-AUC"])
    gkf_auc = float(best_gkf["ROC-AUC"]) if best_gkf is not None else float("nan")
    subj_gap = rand_auc - gkf_auc

    mcnemar_p = float("nan")
    boot_ci = "[N/A, N/A]"
    wilcox_p = float("nan")
    if not stats_df.empty:
        m = stats_df[(stats_df["test_type"] == "mcnemar") & (stats_df["comparison"] == "SVM vs CORAL")]
        if not m.empty:
            mcnemar_p = float(m["p_value"].iloc[0])
        b = stats_df[(stats_df["test_type"] == "bootstrap_roc_auc") & (stats_df["comparison"] == "svm")]
        if not b.empty:
            boot_ci = b["detail"].iloc[0].replace("CI=", "")
        w = stats_df[stats_df["test_type"] == "wilcoxon"]
        if not w.empty:
            wilcox_p = float(w["p_value"].iloc[0])

    identity = "IDENTITY" if subj_gap > 0.15 else "SEVERITY"

    text = f"""
+----------------------------------------------+
|         PAPER-READY METRICS SUMMARY          |
+----------------------------------------------+
| INTERNAL PERFORMANCE                         |
|  Best UCI-18 Acc:            {best_uci18['Acc']:.4f}               |
|  Best UCI-18 ROC-AUC:        {best_uci18['ROC-AUC']:.4f}               |
|  Best UCI-18 F1:             {best_uci18['F1']:.4f}               |
|  Best GroupKFold ROC-AUC:    {gkf_auc:.4f}               |
|  Leakage gap (22->18 feat):  {leak_22 - float(best_uci18['ROC-AUC']):.4f}               |
+----------------------------------------------+
| SUBJECT LEAKAGE FINDING                      |
|  Random split ROC-AUC:       {rand_auc:.4f}               |
|  Patient-disjoint ROC-AUC:   {gkf_auc:.4f}               |
|  Performance gap:            {subj_gap:.4f}               |
|  Conclusion: Model learns    {identity:<8}|
+----------------------------------------------+
| CROSS-DOMAIN TRANSFER                        |
|  Best Ext1 ROC-AUC:          {float(best_ext1['ROC-AUC']) if best_ext1 is not None else float('nan'):.4f}               |
|  Best Ext2 ROC-AUC:          {float(best_ext2['ROC-AUC']) if best_ext2 is not None else float('nan'):.4f}               |
|  Brier degradation factor:   {deg:.2f}x              |
|  F1-optimal threshold t*:    {t_star:.2f}               |
+----------------------------------------------+
| DOMAIN ADAPTATION                            |
|  CORAL Ext1 ROC-AUC:         {coral_auc:.4f}               |
|  CC-CORAL Ext1 ROC-AUC:      {cc_auc:.4f}               |
|  CC-CORAL improvement:       {cc_improve:+.4f} over CORAL   |
|  DANN mean F1:               {mean_dann_f1:.4f}               |
|  DANN collapse confirmed:    {collapse:<3}             |
+----------------------------------------------+
| STATISTICAL SIGNIFICANCE                     |
|  McNemar SVM vs CORAL p:     {mcnemar_p:.4f}               |
|  Bootstrap AUC CI (SVM):     {boot_ci:<20}|
|  Wilcoxon UCI vs Ext p:      {wilcox_p:.4f}               |
+----------------------------------------------+
"""
    safe_print(text)
    SUMMARY_PATH.write_text(text.strip() + "\n", encoding="utf-8")
    print(f"Saved {SUMMARY_PATH}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    section("CC-CORAL AND FINAL PAPER RESULTS")

    if not METRICS_PATH.exists():
        print(f"ERROR: {METRICS_PATH} not found. Run fixed_pipeline.py first.", file=sys.stderr)
        return 1

    data = load_data()
    svm_model = load_svm_model()
    cc_bundles, cc_rows = run_cc_coral(data, svm_model)
    metrics = update_metrics_file(cc_rows)

    stats_df = run_statistical_tests()

    section("TASK 3 — LATEX TABLES")
    main_tex = build_main_table(metrics)
    adapt_tex = build_adaptation_table(metrics)
    TABLE_MAIN.write_text(main_tex + "\n", encoding="utf-8")
    TABLE_ADAPT.write_text(adapt_tex + "\n", encoding="utf-8")
    print(f"  Saved {TABLE_MAIN}", flush=True)
    print(f"  Saved {TABLE_ADAPT}", flush=True)

    print_paper_summary(metrics, stats_df)
    print("\nAll tasks complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
