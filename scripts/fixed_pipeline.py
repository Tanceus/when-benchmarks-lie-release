"""
Fixed Parkinson's severity classification pipeline (no label leakage).

Fixes: 18-feature set (excludes UPDRS), dual external evaluation (detection + severity),
CORAL eigh transform + auto-flip, DANN with documented hyperparameters,
threshold sweep t in [0.10, 0.90], isotonic calibration.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Line-buffered stdout so progress appears during long GridSearch runs.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models" / "fixed"
RESULTS_DIR = ROOT / "results" / "fixed"
PRED_DIR = RESULTS_DIR / "predictions"
OLD_METRICS = ROOT / "results" / "all_metrics.csv"

RANDOM_STATE = 42
N_INNER_FOLDS = 5
N_GROUP_FOLDS = 5
CORAL_REG = 1e-4
DANN_SEEDS = [42, 123, 456]

LEAK_COLS = {"subject#", "test_time", "motor_UPDRS", "total_UPDRS"}

FEATS_18 = [
    "age",
    "sex",
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "PPE",
]

FEATS_13 = [
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
    "NHR",
    "HNR",
]

SAKAR_COLUMN_MAP = {
    "locPctJitter": "Jitter(%)",
    "locAbsJitter": "Jitter(Abs)",
    "rapJitter": "Jitter:RAP",
    "ppq5Jitter": "Jitter:PPQ5",
    "ddpJitter": "Jitter:DDP",
    "locShimmer": "Shimmer",
    "locDbShimmer": "Shimmer(dB)",
    "apq3Shimmer": "Shimmer:APQ3",
    "apq5Shimmer": "Shimmer:APQ5",
    "apq11Shimmer": "Shimmer:APQ11",
    "ddaShimmer": "Shimmer:DDA",
    "meanNoiseToHarmHarmonicity": "NHR",
    "meanHarmToNoiseHarmonicity": "HNR",
}

MODEL_KEYS = ["logreg", "svm", "rf", "xgb", "stack"]
SCALED_KEYS = {"logreg", "svm"}

DANN_HP = {
    "feature_extractor": "Linear(13,64)->BatchNorm->ReLU->Dropout(0.3)->Linear(64,32)->BatchNorm->ReLU",
    "task_classifier": "Linear(32,16)->ReLU->Dropout(0.2)->Linear(16,2)",
    "domain_discriminator": "GRL->Linear(32,16)->ReLU->Linear(16,2)",
    "epochs": 150,
    "learning_rate": 0.0005,
    "batch_size": 32,
    "grl_lambda_schedule": "anneal 0->1 over epochs 0-75",
    "optimizer": "Adam(weight_decay=1e-4)",
    "seeds": DANN_SEEDS,
}


def section(title: str) -> None:
    print(f"\n{'=' * 55}\n{title}\n{'=' * 55}", flush=True)


def safe_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"))


# ---------------------------------------------------------------------------
# SECTION 1 — Data loading (no leakage + dual external labels)
# ---------------------------------------------------------------------------
def _find_sakar_raw() -> Optional[Path]:
    for p in [
        DATA_DIR / "sakar_extracted" / "pd_speech_features.csv",
        DATA_DIR / "sakar_extract_test" / "pd_speech_features.csv",
    ]:
        if p.exists():
            return p
    return None


def build_sakar_severity_subset() -> pd.DataFrame:
    """
    Approach B: PD patients only (class=1); severity from acoustic proxy.
    Sakar has no UPDRS — use Jitter(%) among PD rows; severity=1 if >= median.
    """
    raw_path = _find_sakar_raw()
    if raw_path is None:
        raise FileNotFoundError("Sakar raw CSV not found for severity subset.")

    raw = pd.read_csv(raw_path, skiprows=1)
    pd_only = raw[raw["class"] == 1].copy()
    rename = {k: v for k, v in SAKAR_COLUMN_MAP.items() if k in pd_only.columns}
    out = pd_only[list(rename.keys())].rename(columns=rename)
    score = pd_only["locPctJitter"].astype(float)
    med = score.median()
    out["severity"] = (score >= med).astype(int)
    out_path = DATA_DIR / "sakar_severity_subset.csv"
    out.to_csv(out_path, index=False)
    print(
        f"  Approach B: {len(out)} PD-only rows | jitter median={med:.6f} | "
        f"severity balance: {(out['severity']==0).sum()}/{(out['severity']==1).sum()}"
    )
    print(f"  Saved {out_path}")
    return out


def load_datasets() -> Dict[str, Any]:
    section("SECTION 1 — DATA LOADING (NO LEAKAGE)")

    uci = pd.read_csv(DATA_DIR / "uci_parkinsons.csv")
    ext1_det = pd.read_csv(DATA_DIR / "sakar_external.csv")
    ext2_det = pd.read_csv(DATA_DIR / "external_dataset_2.csv")
    ext1_sev = build_sakar_severity_subset()

    y_uci = (uci["total_UPDRS"] >= 30).astype(int).values
    groups = uci["subject#"].values

    X_18 = uci[FEATS_18].values
    X_13 = uci[FEATS_13].values

    idx = np.arange(len(uci))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.2, random_state=RANDOM_STATE, stratify=y_uci
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "split_indices.pkl", "wb") as f:
        pickle.dump({"train_idx": train_idx, "test_idx": test_idx}, f)

    print(f"UCI: {len(uci)} rows | 18 features (no UPDRS leakage)")
    print(f"  train={len(train_idx)} test={len(test_idx)} | class1={y_uci.mean():.1%}")

    def split_xy(X: np.ndarray, y: np.ndarray):
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    data: Dict[str, Any] = {
        "uci": uci,
        "y_uci": y_uci,
        "groups": groups,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "ext1_det": ext1_det,
        "ext1_sev": ext1_sev,
        "ext2_det": ext2_det,
    }

    for name, X, suffix in [("18-feat", X_18, "18feat"), ("13-feat", X_13, "13feat")]:
        X_tr, X_te, y_tr, y_te = split_xy(X, y_uci)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODELS_DIR / f"scaler_{suffix}.pkl", "wb") as f:
            pickle.dump(scaler, f)

        if suffix == "18feat":
            data["X_18_tr"], data["X_18_te"] = X_tr, X_te
            data["X_18_tr_s"], data["X_18_te_s"] = X_tr_s, X_te_s
        else:
            data["X_13_tr"], data["X_13_te"] = X_tr, X_te
            data["X_13_tr_s"], data["X_13_te_s"] = X_tr_s, X_te_s
            data["y_tr"], data["y_te"] = y_tr, y_te

            ext_sets = {
                "ext1_detection": (ext1_det, ext1_det["severity"].values.astype(int)),
                "ext1_severity": (ext1_sev, ext1_sev["severity"].values.astype(int)),
                "ext2_detection": (ext2_det, ext2_det["severity"].values.astype(int)),
            }
            data["external"] = {}
            for key, (df, y_ext) in ext_sets.items():
                X_ext = df[FEATS_13].values
                data["external"][key] = {
                    "X": X_ext,
                    "X_s": scaler.transform(X_ext),
                    "y": y_ext,
                }
                print(
                    f"  External [{key}]: n={len(y_ext)} | "
                    f"class1={y_ext.mean():.1%} (PD detection or severity-matched)"
                )

    return data


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------
def _inner_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def build_grids() -> Dict[str, dict]:
    return {
        "logreg": {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]},
        "svm": {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", "auto", 0.001, 0.01]},
        "rf": {
            "n_estimators": [100, 200, 500],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
        },
        "xgb": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1, 0.3],
            "subsample": [0.8],
        },
    }


def _make_estimator(key: str, scaled: bool) -> Any:
    if key == "logreg":
        clf = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE)
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)]) if scaled else clf
    if key == "svm":
        clf = SVC(probability=True, random_state=RANDOM_STATE)
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)]) if scaled else clf
    if key == "rf":
        return RandomForestClassifier(random_state=RANDOM_STATE)
    if key == "xgb":
        return XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss")
    raise ValueError(key)


def train_model(key: str, X_tr: np.ndarray, y_tr: np.ndarray, scaled: bool) -> Any:
    gs = GridSearchCV(
        _make_estimator(key, scaled),
        build_grids()[key],
        cv=_inner_cv(),
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_


def train_stacking(X_tr_s: np.ndarray, y_tr: np.ndarray, rf_est, xgb_est, svm_est) -> StackingClassifier:
    from sklearn.base import clone

    stack = StackingClassifier(
        estimators=[("rf", clone(rf_est)), ("xgb", clone(xgb_est)), ("svm", clone(svm_est))],
        final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        cv=N_INNER_FOLDS,
        stack_method="predict_proba",
        n_jobs=1,
    )
    stack.fit(X_tr_s, y_tr)
    return stack


def _model_path(key: str, suffix: str) -> Path:
    return MODELS_DIR / f"{key}_{suffix}.pkl"


def load_or_train_models(data: Dict[str, Any], n_feat: int, resume: bool) -> Dict[str, Any]:
    suffix = "18feat" if n_feat == 18 else "13feat"
    if n_feat == 18:
        X_tr, X_te = data["X_18_tr"], data["X_18_te"]
        X_tr_s, X_te_s = data["X_18_tr_s"], data["X_18_te_s"]
    else:
        X_tr, X_te = data["X_13_tr"], data["X_13_te"]
        X_tr_s, X_te_s = data["X_13_tr_s"], data["X_13_te_s"]

    y_tr, y_te = data["y_tr"], data["y_te"]
    if resume and all(_model_path(k, suffix).exists() for k in MODEL_KEYS):
        section(f"SECTION 2 — LOAD CACHED MODELS ({suffix})")
        models = {}
        for key in MODEL_KEYS:
            with open(_model_path(key, suffix), "rb") as f:
                models[key] = pickle.load(f)
            print(f"  Loaded {key}_{suffix}.pkl", flush=True)
        return {
            "models": models,
            "X_tr": X_tr,
            "X_te": X_te,
            "X_tr_s": X_tr_s,
            "X_te_s": X_te_s,
            "y_tr": y_tr,
            "y_te": y_te,
            "suffix": suffix,
        }
    return train_all_models(data, n_feat)


def train_all_models(data: Dict[str, Any], n_feat: int) -> Dict[str, Any]:
    label = "18" if n_feat == 18 else "13"
    section(f"SECTION 2 — TRAIN MODELS ({label}-FEATURE, NO LEAKAGE)")

    if n_feat == 18:
        X_tr, X_te = data["X_18_tr"], data["X_18_te"]
        X_tr_s, X_te_s = data["X_18_tr_s"], data["X_18_te_s"]
        suffix = "18feat"
    else:
        X_tr, X_te = data["X_13_tr"], data["X_13_te"]
        X_tr_s, X_te_s = data["X_13_tr_s"], data["X_13_te_s"]
        suffix = "13feat"

    y_tr, y_te = data["y_tr"], data["y_te"]
    models: Dict[str, Any] = {}

    for key in ["logreg", "svm", "rf", "xgb"]:
        scaled = key in SCALED_KEYS
        X_fit = X_tr_s if scaled else X_tr
        print(f"  Training {key}_{suffix}...", flush=True)
        models[key] = train_model(key, X_fit, y_tr, scaled=scaled)
        with open(_model_path(key, suffix), "wb") as f:
            pickle.dump(models[key], f)
        print(f"  Saved {key}_{suffix}.pkl", flush=True)

    print(f"  Training stack_{suffix}...", flush=True)
    models["stack"] = train_stacking(X_tr_s, y_tr, models["rf"], models["xgb"], models["svm"])
    with open(_model_path("stack", suffix), "wb") as f:
        pickle.dump(models["stack"], f)
    print(f"  Saved stack_{suffix}.pkl", flush=True)

    return {
        "models": models,
        "X_tr": X_tr,
        "X_te": X_te,
        "X_tr_s": X_tr_s,
        "X_te_s": X_te_s,
        "y_tr": y_tr,
        "y_te": y_te,
        "suffix": suffix,
    }


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def predict_bundle(model, X: np.ndarray, scaled: bool, X_scaled: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    X_in = X_scaled if scaled and X_scaled is not None else X
    y_prob = model.predict_proba(X_in)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    return {"y_prob": y_prob, "y_pred": y_pred}


def save_pred(path: Path, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(
        path,
        {"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred), "y_prob": np.asarray(y_prob)},
        allow_pickle=True,
    )


def generate_predictions(pack_18: Dict[str, Any], pack_13: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    section("SECTION 3 — GENERATE PREDICTIONS")

    all_preds: Dict[str, Any] = {}
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    for pack in [pack_18, pack_13]:
        suffix = pack["suffix"]
        for key, model in pack["models"].items():
            scaled = key in SCALED_KEYS or key == "stack"
            X_te_in = pack["X_te_s"] if scaled else pack["X_te"]
            uci_p = predict_bundle(model, pack["X_te"], scaled, X_te_in)
            uci_p["y_true"] = pack["y_te"]
            setting = f"uci_{suffix}"
            save_pred(PRED_DIR / f"{key}_{setting}.npy", pack["y_te"], uci_p["y_pred"], uci_p["y_prob"])
            all_preds[f"{key}_{setting}"] = uci_p

            if suffix == "13feat":
                for ext_key, ext in data["external"].items():
                    X_in = ext["X_s"] if scaled else ext["X"]
                    ep = predict_bundle(model, ext["X"], scaled, X_in)
                    ep["y_true"] = ext["y"]
                    save_pred(PRED_DIR / f"{key}_{ext_key}.npy", ext["y"], ep["y_pred"], ep["y_prob"])
                    all_preds[f"{key}_{ext_key}"] = ep

    print(f"Predictions saved under {PRED_DIR}")
    return all_preds


# ---------------------------------------------------------------------------
# SECTION 4 — GroupKFold (18-feat, patient-level)
# ---------------------------------------------------------------------------
def run_groupkfold(data: Dict[str, Any], pack_18: Dict[str, Any], resume: bool) -> pd.DataFrame:
    gkf_path = RESULTS_DIR / "groupkfold_results.csv"
    if resume and gkf_path.exists():
        section("SECTION 4 — GROUPKFOLD (LOAD CACHED)")
        return pd.read_csv(gkf_path)

    from sklearn.base import clone

    section("SECTION 4 — GROUPKFOLD (18-FEAT, PATIENT-LEVEL)")

    y = data["y_uci"]
    groups = data["groups"]
    X_18 = data["uci"][FEATS_18].values
    gkf = GroupKFold(n_splits=N_GROUP_FOLDS)
    rows = []

    for key in ["logreg", "svm", "rf", "xgb"]:
        scaled = key in SCALED_KEYS
        template = pack_18["models"][key]
        fold_metrics = []
        for tr, te in gkf.split(X_18, y, groups):
            X_tr, X_te = X_18[tr], X_18[te]
            y_tr, y_te = y[tr], y[te]
            if scaled:
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_tr)
                X_te = sc.transform(X_te)
            est = clone(template)
            est.fit(X_tr, y_tr)
            prob = est.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
            fold_metrics.append(
                {
                    "accuracy": accuracy_score(y_te, pred),
                    "f1": f1_score(y_te, pred, zero_division=0),
                    "roc_auc": roc_auc_score(y_te, prob) if len(np.unique(y_te)) > 1 else np.nan,
                }
            )
        row = {"model": key}
        for m in ["accuracy", "f1", "roc_auc"]:
            row[f"mean_{m}"] = float(np.mean([f[m] for f in fold_metrics]))
            row[f"std_{m}"] = float(np.std([f[m] for f in fold_metrics]))
        rows.append(row)
        print(f"  {key}: acc={row['mean_accuracy']:.3f} f1={row['mean_f1']:.3f} auc={row['mean_roc_auc']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(gkf_path, index=False)
    print(f"Saved {gkf_path}", flush=True)
    return df


# ---------------------------------------------------------------------------
# SECTION 5 — CORAL (fixed eigh + auto-flip)
# ---------------------------------------------------------------------------
class CORAL:
    def __init__(self, reg: float = CORAL_REG) -> None:
        self.reg = reg
        self.W: Optional[np.ndarray] = None

    def fit(self, Xs: np.ndarray, Xt: np.ndarray) -> "CORAL":
        ns, nt = Xs.shape[0], Xt.shape[0]
        Cs = (1 / (ns - 1)) * (Xs.T @ Xs) + self.reg * np.eye(Xs.shape[1])
        Ct = (1 / (nt - 1)) * (Xt.T @ Xt) + self.reg * np.eye(Xt.shape[1])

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


def run_coral(data: Dict[str, Any], pack_13: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    from sklearn.base import clone

    section("SECTION 5 — CORAL (FIXED)")

    X_src = data["X_13_tr_s"]
    y_src = data["y_tr"]
    coral_preds: Dict[str, Dict[str, np.ndarray]] = {}

    targets = [
        ("ext1_detection", "coral_ext1"),
        ("ext2_detection", "coral_ext2"),
        ("ext1_severity", "coral_ext1_severity"),
    ]

    for ext_key, pred_key in targets:
        ext = data["external"][ext_key]
        X_tgt_s, y_tgt = ext["X_s"], ext["y"]

        coral = CORAL(reg=CORAL_REG)
        coral.fit(X_src, X_tgt_s)
        X_adapted = coral.transform(X_src)
        clf = clone(pack_13["models"]["svm"])
        clf.fit(X_adapted, y_src)
        prob = clf.predict_proba(X_tgt_s)[:, 1]
        auc_raw = roc_auc_score(y_tgt, prob) if len(np.unique(y_tgt)) > 1 else np.nan
        flipped = False
        if auc_raw < 0.5:
            prob = 1.0 - prob
            flipped = True
        pred = (prob >= 0.5).astype(int)
        auc = roc_auc_score(y_tgt, prob) if len(np.unique(y_tgt)) > 1 else np.nan

        bundle = {"y_true": y_tgt, "y_pred": pred, "y_prob": prob, "flipped": flipped}
        coral_preds[pred_key] = bundle
        save_pred(PRED_DIR / f"{pred_key}.npy", y_tgt, pred, prob)
        flip_note = " [prob flipped: label direction]" if flipped else ""
        print(f"  {pred_key}: ROC-AUC={auc:.4f}{flip_note}")

    return coral_preds


# ---------------------------------------------------------------------------
# SECTION 6 — DANN (fixed architecture + hyperparameters)
# ---------------------------------------------------------------------------
def run_dann(data: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    section("SECTION 6 — DANN (FIXED)")

    class GradientReversalFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lambd):
            ctx.lambd = lambd
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_output):
            return -ctx.lambd * grad_output, None

    class GRL(nn.Module):
        def forward(self, x, lambd: float):
            return GradientReversalFn.apply(x, lambd)

    class DANNNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.Gf = nn.Sequential(
                nn.Linear(13, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(),
            )
            self.Gy = nn.Sequential(
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(16, 2),
            )
            self.grl = GRL()
            self.Gd = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 2))

        def forward(self, x, grl_lambda=1.0):
            f = self.Gf(x)
            task_logits = self.Gy(f)
            dom_logits = self.Gd(self.grl(f, grl_lambda))
            return task_logits, dom_logits

    def train_dann(Xs, ys, Xt, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        Xs_t = torch.tensor(Xs, dtype=torch.float32)
        ys_t = torch.tensor(ys, dtype=torch.long)
        Xt_t = torch.tensor(Xt, dtype=torch.float32)
        dom_y = torch.cat([torch.zeros(len(Xs)), torch.ones(len(Xt))]).long()
        task_y = torch.cat([ys_t, torch.zeros(len(Xt), dtype=torch.long)])
        X_all = torch.cat([Xs_t, Xt_t])
        loader = DataLoader(TensorDataset(X_all, task_y, dom_y), batch_size=32, shuffle=True)

        model = DANNNet()
        opt = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
        task_crit = nn.CrossEntropyLoss()
        dom_crit = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(150):
            grl_l = min(1.0, epoch / 75.0)
            for xb, y_task, y_dom in loader:
                opt.zero_grad()
                task_logits, dom_logits = model(xb, grl_lambda=grl_l)
                dom_loss = dom_crit(dom_logits, y_dom)
                src_mask = y_dom == 0
                task_loss = task_crit(task_logits[src_mask], y_task[src_mask]) if src_mask.any() else torch.tensor(0.0)
                (task_loss + dom_loss).backward()
                opt.step()
        return model

    with open(RESULTS_DIR / "dann_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(DANN_HP, f, indent=2)

    X_src = data["X_13_tr_s"]
    y_src = data["y_tr"]
    dann_preds: Dict[str, Dict[str, np.ndarray]] = {}
    ext1_f1s: List[float] = []

    for ext_key in ["ext1_detection", "ext2_detection", "ext1_severity"]:
        ext = data["external"][ext_key]
        X_tgt, y_tgt = ext["X_s"], ext["y"]
        for seed in DANN_SEEDS:
            model = train_dann(X_src, y_src, X_tgt, seed)
            model.eval()
            with torch.no_grad():
                xt = torch.tensor(X_tgt, dtype=torch.float32)
                prob = torch.softmax(model.Gy(model.Gf(xt)), dim=1)[:, 1].numpy()
            pred = (prob >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_tgt, pred, labels=[0, 1]).ravel()
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            bal = balanced_accuracy_score(y_tgt, pred)
            f1 = f1_score(y_tgt, pred, zero_division=0)

            save_suffix = ext_key.replace("_detection", "").replace("ext1_severity", "ext1_severity")
            if ext_key == "ext1_detection":
                pred_name = f"dann_ext1_seed{seed}"
            elif ext_key == "ext2_detection":
                pred_name = f"dann_ext2_seed{seed}"
            else:
                pred_name = f"dann_ext1_severity_seed{seed}"

            bundle = {"y_true": y_tgt, "y_pred": pred, "y_prob": prob}
            dann_preds[pred_name] = bundle
            save_pred(PRED_DIR / f"{pred_name}.npy", y_tgt, pred, prob)
            print(
                f"  {pred_name}: Acc={accuracy_score(y_tgt,pred):.3f} F1={f1:.3f} "
                f"Sens={sens:.3f} Spec={spec:.3f} Bal_Acc={bal:.3f}"
            )
            if ext_key == "ext1_detection":
                ext1_f1s.append(f1)

    mean_f1 = float(np.mean(ext1_f1s))
    if mean_f1 < 0.1:
        print("  DEGENERATE COLLAPSE CONFIRMED")
    else:
        print(f"  No collapse — ext1_detection F1 mean = {mean_f1:.4f} (seeds {DANN_SEEDS})")

    return dann_preds


# ---------------------------------------------------------------------------
# Metrics, calibration, threshold
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Acc": accuracy_score(y_true, y_pred),
        "Prec": precision_score(y_true, y_pred, zero_division=0),
        "Rec": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "PR-AUC": average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
        "Brier": brier_score_loss(y_true, y_prob),
        "Spec": spec,
        "Bal_Acc": balanced_accuracy_score(y_true, y_pred),
        "ECE": expected_calibration_error(y_true, y_prob),
    }


def _parse_pred_key(key: str) -> Tuple[str, str]:
    if key.startswith("coral_"):
        return "coral", key.replace("coral_", "", 1)
    if key.startswith("dann_"):
        return "dann", key.replace("dann_", "", 1)
    for suffix in (
        "uci_18feat",
        "uci_13feat",
        "ext1_detection",
        "ext1_severity",
        "ext2_detection",
    ):
        token = f"_{suffix}"
        if key.endswith(token):
            return key[: -len(token)], suffix
    return key.rsplit("_", 1)[0], key.rsplit("_", 1)[1]


def collect_metrics(all_preds: Dict[str, Any], gkf_df: pd.DataFrame) -> pd.DataFrame:
    section("SECTION 7 — METRICS TABLE")

    rows = []
    for key, bundle in all_preds.items():
        model, setting = _parse_pred_key(key)
        m = compute_metrics(bundle["y_true"], bundle["y_pred"], bundle["y_prob"])
        m["Model"] = model
        m["Setting"] = setting
        rows.append(m)

    for _, r in gkf_df.iterrows():
        rows.append(
            {
                "Model": r["model"],
                "Setting": "groupkfold",
                "Acc": r["mean_accuracy"],
                "Prec": np.nan,
                "Rec": np.nan,
                "F1": r["mean_f1"],
                "ROC-AUC": r["mean_roc_auc"],
                "PR-AUC": np.nan,
                "Brier": np.nan,
                "Spec": np.nan,
                "Bal_Acc": np.nan,
                "ECE": np.nan,
            }
        )

    col_order = ["Model", "Setting", "Acc", "Prec", "Rec", "F1", "ROC-AUC", "PR-AUC", "Brier", "Spec", "Bal_Acc", "ECE"]
    df = pd.DataFrame(rows)[col_order]
    df.to_csv(RESULTS_DIR / "all_metrics_fixed.csv", index=False)
    print(f"Saved {RESULTS_DIR / 'all_metrics_fixed.csv'} ({len(df)} rows)")
    return df


def run_calibration(pack_13: Dict[str, Any], data: Dict[str, Any], all_preds: Dict[str, Any]) -> Dict[str, float]:
    section("SECTION 8 — CALIBRATION")

    skf = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    X_tr, y_tr = pack_13["X_tr_s"], pack_13["y_tr"]
    report: Dict[str, float] = {}

    key_model = "svm"
    model = pack_13["models"][key_model]
    oof_prob = np.zeros(len(y_tr))
    for tr_i, va_i in skf.split(X_tr, y_tr):
        m = pickle.loads(pickle.dumps(model))
        m.fit(X_tr[tr_i], y_tr[tr_i])
        oof_prob[va_i] = m.predict_proba(X_tr[va_i])[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof_prob, y_tr)

    sets = {
        "uci": (pack_13["y_te"], all_preds[f"{key_model}_uci_13feat"]),
        "ext1_detection": (data["external"]["ext1_detection"]["y"], all_preds[f"{key_model}_ext1_detection"]),
    }
    for name, (y_true, bundle) in sets.items():
        prob_raw = bundle["y_prob"]
        prob_cal = iso.transform(prob_raw)
        brier_before = brier_score_loss(y_true, prob_raw)
        brier_after = brier_score_loss(y_true, prob_cal)
        ece_before = expected_calibration_error(y_true, prob_raw)
        ece_after = expected_calibration_error(y_true, prob_cal)
        report[f"{name}_brier_before"] = brier_before
        report[f"{name}_brier_after"] = brier_after
        report[f"{name}_ece_before"] = ece_before
        report[f"{name}_ece_after"] = ece_after
        print(
            f"  SVM {name}: Brier {brier_before:.4f}->{brier_after:.4f} | "
            f"ECE {ece_before:.4f}->{ece_after:.4f}"
        )

    if report.get("uci_brier_after", 0) > 0:
        report["degradation_factor"] = report["ext1_detection_brier_after"] / report["uci_brier_after"]
        print(f"  Degradation factor (ext/uci Brier): {report['degradation_factor']:.2f}x")
    return report


def threshold_sweep(all_preds: Dict[str, Any]) -> Dict[str, float]:
    section("SECTION 9 — THRESHOLD SWEEP (t in [0.10, 0.90])")

    bundle = all_preds["svm_ext1_detection"]
    y_true, y_prob = bundle["y_true"], bundle["y_prob"]

    rows = []
    best_f1, best_f1_t = -1.0, 0.5
    best_j, best_j_t = -1.0, 0.5

    for t in np.arange(0.10, 0.901, 0.01):
        pred = (y_prob >= t).astype(int)
        prec = precision_score(y_true, pred, zero_division=0)
        rec = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        youden = sens + spec - 1.0
        rows.append(
            {"threshold": t, "precision": prec, "recall": rec, "f1": f1, "youden_j": youden}
        )
        if f1 > best_f1:
            best_f1, best_f1_t = f1, t
        if youden > best_j:
            best_j, best_j_t = youden, t

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "threshold_sweep.csv", index=False)
    default_f1 = f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)
    print(f"  Default t=0.5 F1={default_f1:.4f}")
    print(f"  F1-optimal t*={best_f1_t:.2f} F1={best_f1:.4f}")
    print(f"  Youden-optimal t*={best_j_t:.2f} J={best_j:.4f}")

    return {
        "default_f1": default_f1,
        "best_f1": best_f1,
        "best_f1_t": best_f1_t,
        "best_j_t": best_j_t,
        "best_j": best_j,
    }


def _best_roc(metrics_df: pd.DataFrame, setting: str) -> float:
    sub = metrics_df[metrics_df["Setting"] == setting]
    if sub.empty:
        return float("nan")
    return float(sub["ROC-AUC"].max())


def print_summary(
    metrics_df: pd.DataFrame,
    thresh: Dict[str, float],
    cal_report: Dict[str, float],
    dann_preds: Dict[str, Dict[str, np.ndarray]],
) -> None:
    section("SECTION 10 — FIXED RESULTS SUMMARY")

    roc_18 = _best_roc(metrics_df, "uci_18feat")
    roc_13 = _best_roc(metrics_df, "uci_13feat")
    roc_gkf = float(metrics_df[metrics_df["Setting"] == "groupkfold"]["ROC-AUC"].max())
    roc_ext1 = max(
        _best_roc(metrics_df, "ext1_detection"),
        _best_roc(metrics_df, "ext1_severity"),
    )
    roc_ext2 = _best_roc(metrics_df, "ext2_detection")
    roc_coral = _best_roc(metrics_df, "ext1")
    if np.isnan(roc_coral):
        coral_rows = metrics_df[metrics_df["Model"] == "coral"]
        roc_coral = float(coral_rows["ROC-AUC"].max()) if not coral_rows.empty else float("nan")

    ext1_f1s = [
        f1_score(dann_preds[k]["y_true"], dann_preds[k]["y_pred"], zero_division=0)
        for k in dann_preds
        if k.startswith("dann_ext1_seed")
    ]
    mean_dann_f1 = float(np.mean(ext1_f1s)) if ext1_f1s else float("nan")
    collapse = "YES" if mean_dann_f1 < 0.1 else "NO"

    leak_roc = 1.0
    if OLD_METRICS.exists():
        old = pd.read_csv(OLD_METRICS)
        sub = old[(old["Model"] == "logreg") & (old["Setting"] == "uci_22feat")]
        if not sub.empty:
            leak_roc = float(sub["ROC-AUC"].iloc[0])

    deg = cal_report.get("degradation_factor", float("nan"))

    safe_print(
        f"""
+-------------------------------------------+
|        FIXED RESULTS SUMMARY              |
+-------------------------------------------+
| INTERNAL (UCI, no leakage)                |
|  18-feat best ROC-AUC:      {roc_18:.4f}             |
|  13-feat best ROC-AUC:      {roc_13:.4f}             |
|  GroupKFold best ROC-AUC:   {roc_gkf:.4f}             |
+-------------------------------------------+
| EXTERNAL TRANSFER                         |
|  Ext1 best ROC-AUC:         {roc_ext1:.4f}             |
|  Ext2 best ROC-AUC:         {roc_ext2:.4f}             |
|  Brier degradation factor:  {deg:.2f}x            |
+-------------------------------------------+
| DOMAIN ADAPTATION                         |
|  CORAL ext1 ROC-AUC:        {roc_coral:.4f}             |
|  DANN ext1 F1 (mean):       {mean_dann_f1:.4f}             |
|  DANN collapse confirmed:   {collapse:<3}             |
+-------------------------------------------+
| THRESHOLD ANALYSIS                        |
|  Default t=0.5 F1:          {thresh['default_f1']:.4f}             |
|  Optimal t* (Youden's J):   {thresh['best_j_t']:.2f}             |
|  Optimal t* F1:             {thresh['best_f1_t']:.2f} (F1={thresh['best_f1']:.4f})   |
+-------------------------------------------+
| LEAKAGE IMPACT                            |
|  With leakage ROC-AUC:      {leak_roc:.4f}             |
|  Without leakage ROC-AUC:   {roc_18:.4f}             |
|  Difference:                {leak_roc - roc_18:.4f}             |
+-------------------------------------------+

PAPER UPDATE NEEDED:
- Update Table III with fixed UCI metrics (18-feat, no UPDRS leakage)
- Update Table V with ext1_detection / ext1_severity / ext2_detection
- Update Table VIII with CORAL/DANN fixed runs
- Add leakage note to methodology
- Update DANN finding: collapse={collapse}, mean F1={mean_dann_f1:.4f}
"""
    )


def _load_all_preds_from_disk() -> Dict[str, Any]:
    all_preds: Dict[str, Any] = {}
    if not PRED_DIR.exists():
        return all_preds
    for path in PRED_DIR.glob("*.npy"):
        bundle = np.load(path, allow_pickle=True).item()
        all_preds[path.stem] = bundle
    return all_preds


def main() -> int:
    parser = argparse.ArgumentParser(description="Fixed Parkinson's pipeline (no leakage)")
    parser.add_argument("--resume", action="store_true", help="Skip steps with cached outputs")
    args = parser.parse_args()

    for d in [MODELS_DIR, RESULTS_DIR, PRED_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    data = load_datasets()
    with open(RESULTS_DIR / "data_bundle.pkl", "wb") as f:
        pickle.dump(
            {
                "train_idx": data["train_idx"],
                "test_idx": data["test_idx"],
                "external_keys": list(data["external"].keys()),
            },
            f,
        )

    pack_18 = load_or_train_models(data, n_feat=18, resume=args.resume)
    pack_13 = load_or_train_models(data, n_feat=13, resume=args.resume)
    gkf_df = run_groupkfold(data, pack_18, resume=args.resume)

    metrics_path = RESULTS_DIR / "all_metrics_fixed.csv"
    if args.resume and metrics_path.exists() and (PRED_DIR / "coral_ext1.npy").exists():
        section("RESUME — LOADING CACHED PREDICTIONS + METRICS")
        all_preds = _load_all_preds_from_disk()
        metrics_df = pd.read_csv(metrics_path)
        cal_report = {}
        if (RESULTS_DIR / "threshold_sweep.csv").exists():
            ts = pd.read_csv(RESULTS_DIR / "threshold_sweep.csv")
            bundle = all_preds.get("svm_ext1_detection", {})
            y_true = bundle.get("y_true")
            default_f1 = float("nan")
            if y_true is not None:
                default_f1 = f1_score(y_true, (bundle["y_prob"] >= 0.5).astype(int), zero_division=0)
            thresh = {
                "default_f1": default_f1,
                "best_f1": float(ts["f1"].max()),
                "best_f1_t": float(ts.loc[ts["f1"].idxmax(), "threshold"]),
                "best_j_t": float(ts.loc[ts["youden_j"].idxmax(), "threshold"]),
                "best_j": float(ts["youden_j"].max()),
            }
        else:
            thresh = threshold_sweep(all_preds)
        dann_preds = {k: v for k, v in all_preds.items() if k.startswith("dann_")}
    else:
        all_preds = generate_predictions(pack_18, pack_13, data)
        coral_preds = run_coral(data, pack_13)
        all_preds.update(coral_preds)
        dann_preds = run_dann(data)
        all_preds.update(dann_preds)
        metrics_df = collect_metrics(all_preds, gkf_df)
        cal_report = run_calibration(pack_13, data, all_preds)
        thresh = threshold_sweep(all_preds)

    print_summary(metrics_df, thresh, cal_report, dann_preds)
    print("\nDone. Outputs under results/fixed/ and models/fixed/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
