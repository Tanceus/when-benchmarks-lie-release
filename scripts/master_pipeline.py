"""
Master pipeline: train models, domain adaptation, metrics, and paper-ready outputs.
Parkinson's disease severity classification (binary: total_UPDRS >= 30).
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
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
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

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
UCI_DIR = RESULTS_DIR / "uci"
CC_CORAL_DIR = RESULTS_DIR / "cc_coral"

RANDOM_STATE = 42
N_INNER_FOLDS = 5
N_GROUP_FOLDS = 5
CORAL_LAMBDA = 1e-4
DANN_SEEDS = [42, 123, 456]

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

MODEL_KEYS = ["logreg", "svm", "rf", "xgb", "stack"]
MODEL_DISPLAY = {
    "logreg": "LogReg",
    "svm": "SVM",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "stack": "Stacking",
    "coral": "CORAL",
    "dann": "DANN",
}

DANN_HP = {
    "architecture": "3-layer GRL network",
    "feature_extractor": "Linear(13,64)-ReLU-Dropout(0.3)-Linear(64,32)-ReLU",
    "task_classifier": "Linear(32,16)-ReLU-Linear(16,2)-Softmax",
    "domain_discriminator": "GRL-Linear(32,16)-ReLU-Linear(16,2)-Softmax",
    "epochs": 100,
    "learning_rate": 0.001,
    "batch_size": 32,
    "grl_lambda_schedule": "annealed 0->1 over 50 epochs",
    "optimizer": "Adam",
    "seeds_tested": DANN_SEEDS,
}


def section(title: str) -> None:
    bar = "=" * 55
    print(f"\n{bar}\n{title}\n{bar}")


def safe_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        print(
            text.replace("\u2550", "=")
            .replace("\u2551", "|")
            .replace("\u2560", "+")
            .replace("\u2563", "+")
            .replace("\u255a", "+")
            .replace("\u255d", "+")
            .replace("\u2554", "+")
            .replace("\u2566", "+")
            .replace("\u2567", "+")
            .replace("\u2568", "+")
            .replace("\u2569", "+")
            .replace("\u255f", "+")
            .replace("\u2562", "+")
            .replace("\u2564", "+")
            .replace("\u2565", "+")
        )


# ---------------------------------------------------------------------------
# SECTION 1 — Data loading and preprocessing
# ---------------------------------------------------------------------------
def load_datasets() -> Dict[str, Any]:
    section("SECTION 1 — DATA LOADING AND PREPROCESSING")

    uci = pd.read_csv(DATA_DIR / "uci_parkinsons.csv")
    ext1 = pd.read_csv(DATA_DIR / "sakar_external.csv")
    ext2 = pd.read_csv(DATA_DIR / "external_dataset_2.csv")

    y_uci = (uci["total_UPDRS"] >= 30).astype(int).values
    groups = uci["subject#"].values

    drop_cols = ["subject#", "test_time"]
    X_22_cols = [c for c in uci.columns if c not in drop_cols]
    X_22 = uci[X_22_cols].values
    X_13 = uci[FEATS_13].values

    idx = np.arange(len(uci))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.2, random_state=RANDOM_STATE, stratify=y_uci
    )

    UCI_DIR.mkdir(parents=True, exist_ok=True)
    with open(UCI_DIR / "split_indices.pkl", "wb") as f:
        pickle.dump({"train_idx": train_idx, "test_idx": test_idx}, f)
    print(f"UCI: {len(uci)} rows | train={len(train_idx)} test={len(test_idx)}")
    print(f"Label balance (full): class0={(y_uci == 0).sum()} class1={(y_uci == 1).sum()}")

    def split_xy(X, y):
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    data = {
        "uci": uci,
        "ext1": ext1,
        "ext2": ext2,
        "y_uci": y_uci,
        "groups": groups,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "X_22_cols": X_22_cols,
    }

    for name, X, y in [("22-feat", X_22, y_uci), ("13-feat", X_13, y_uci)]:
        X_tr, X_te, y_tr, y_te = split_xy(X, y)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        suffix = "22feat" if name == "22-feat" else "13feat"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODELS_DIR / f"scaler_{suffix}.pkl", "wb") as f:
            pickle.dump(scaler, f)

        ext1_X = ext1[FEATS_13].values
        ext2_X = ext2[FEATS_13].values
        if name == "22-feat":
            # External sets only have 13 shared features; scaled copies for 13 only.
            data["X_22_tr"], data["X_22_te"] = X_tr, X_te
            data["X_22_tr_s"], data["X_22_te_s"] = X_tr_s, X_te_s
            data["y_tr"], data["y_te"] = y_tr, y_te
        else:
            data["X_13_tr"], data["X_13_te"] = X_tr, X_te
            data["X_13_tr_s"], data["X_13_te_s"] = X_tr_s, X_te_s
            data["ext1_X"] = ext1_X
            data["ext1_y"] = ext1["severity"].values.astype(int)
            data["ext1_X_s"] = scaler.transform(ext1_X)
            data["ext2_X"] = ext2_X
            data["ext2_y"] = ext2["severity"].values.astype(int)
            data["ext2_X_s"] = scaler.transform(ext2_X)

    print("Scalers saved: models/scaler_13feat.pkl, models/scaler_22feat.pkl")
    return data


# ---------------------------------------------------------------------------
# Model builders and training
# ---------------------------------------------------------------------------
def _inner_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def build_grids() -> Dict[str, dict]:
    return {
        "logreg": {
            "clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
        },
        "svm": {
            "clf__C": [0.1, 1, 10, 100],
            "clf__gamma": ["scale", "auto", 0.001, 0.01],
        },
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
        clf = LogisticRegression(
            penalty="l2", solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE
        )
        if scaled:
            return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        return clf
    if key == "svm":
        clf = SVC(probability=True, random_state=RANDOM_STATE)
        if scaled:
            return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        return clf
    if key == "rf":
        return RandomForestClassifier(random_state=RANDOM_STATE)
    if key == "xgb":
        return XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss")
    raise ValueError(key)


def train_model(
    key: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    scaled: bool,
    param_grid: Optional[dict] = None,
) -> Any:
    est = _make_estimator(key, scaled=scaled)
    grid = param_grid or build_grids()[key]
    gs = GridSearchCV(
        est,
        grid,
        cv=_inner_cv(),
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_


def train_stacking(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    scaled: bool,
    rf_est: Any,
    xgb_est: Any,
    svm_est: Any,
) -> StackingClassifier:
    # Base learners already fitted with best params; stacking refits with CV.
    from sklearn.base import clone

    stack = StackingClassifier(
        estimators=[
            ("rf", clone(rf_est)),
            ("xgb", clone(xgb_est)),
            ("svm", clone(svm_est)),
        ],
        final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        cv=N_INNER_FOLDS,
        stack_method="predict_proba",
        n_jobs=-1,
        passthrough=False,
    )
    if scaled:
        # SVM expects scaled data; RF/XGB use same X — use pre-scaled X_tr when scaled=True.
        stack.fit(X_tr, y_tr)
    else:
        stack.fit(X_tr, y_tr)
    return stack


def train_all_models(data: Dict[str, Any], n_feat: int) -> Dict[str, Any]:
    section(f"SECTION {'2' if n_feat == 22 else '3'} — TRAIN ALL MODELS ({n_feat} FEATURES)")

    if n_feat == 22:
        X_tr, X_te = data["X_22_tr"], data["X_22_te"]
        X_tr_s, X_te_s = data["X_22_tr_s"], data["X_22_te_s"]
        y_tr, y_te = data["y_tr"], data["y_te"]
        suffix = "22feat"
        scaled_keys = {"logreg", "svm"}
    else:
        X_tr, X_te = data["X_13_tr"], data["X_13_te"]
        X_tr_s, X_te_s = data["X_13_tr_s"], data["X_13_te_s"]
        y_tr, y_te = data["y_tr"], data["y_te"]
        suffix = "13feat"
        scaled_keys = {"logreg", "svm"}

    models: Dict[str, Any] = {}
    for key in ["logreg", "svm", "rf", "xgb"]:
        use_scaled = key in scaled_keys
        X_fit = X_tr_s if use_scaled else X_tr
        print(f"  Training {key} ({suffix}, scaled={use_scaled})...")
        models[key] = train_model(key, X_fit, y_tr, scaled=use_scaled)
        with open(MODELS_DIR / f"{key}_{suffix}.pkl", "wb") as f:
            pickle.dump(models[key], f)

    print(f"  Training stack ({suffix})...")
    models["stack"] = train_stacking(
        X_tr_s,
        y_tr,
        scaled=True,
        rf_est=models["rf"],
        xgb_est=models["xgb"],
        svm_est=models["svm"],
    )
    with open(MODELS_DIR / f"stack_{suffix}.pkl", "wb") as f:
        pickle.dump(models["stack"], f)

    return {
        "models": models,
        "X_tr": X_tr,
        "X_te": X_te,
        "X_tr_s": X_tr_s,
        "X_te_s": X_te_s,
        "y_tr": y_tr,
        "y_te": y_te,
        "suffix": suffix,
        "scaled_keys": scaled_keys,
    }


# ---------------------------------------------------------------------------
# Predictions helpers
# ---------------------------------------------------------------------------
def predict_bundle(model, X, scaled: bool, X_scaled: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    X_in = X_scaled if scaled and X_scaled is not None else X
    y_prob = model.predict_proba(X_in)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    return {"y_prob": y_prob, "y_pred": y_pred}


def save_pred(path: Path, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(
        path,
        {
            "y_true": np.asarray(y_true),
            "y_pred": np.asarray(y_pred),
            "y_prob": np.asarray(y_prob),
        },
        allow_pickle=True,
    )


# ---------------------------------------------------------------------------
# SECTION 4 — GroupKFold
# ---------------------------------------------------------------------------
def run_groupkfold(data: Dict[str, Any]) -> pd.DataFrame:
    section("SECTION 4 — PATIENT LEVEL GROUPKFOLD")

    uci = data["uci"]
    y = data["y_uci"]
    groups = data["groups"]
    X_22 = uci[data["X_22_cols"]].values

    gkf = GroupKFold(n_splits=N_GROUP_FOLDS)
    rows = []

    for key in ["logreg", "svm", "rf", "xgb"]:
        scaled = key in {"logreg", "svm"}
        metrics_fold = []

        for fold, (tr, te) in enumerate(gkf.split(X_22, y, groups)):
            X_tr, X_te = X_22[tr], X_22[te]
            y_tr, y_te = y[tr], y[te]
            if scaled:
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_tr)
                X_te = sc.transform(X_te)

            gs = GridSearchCV(
                _make_estimator(key, scaled=scaled),
                build_grids()[key],
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
                scoring="roc_auc",
                n_jobs=-1,
            )
            gs.fit(X_tr, y_tr)
            pred = gs.predict(X_te)
            prob = gs.predict_proba(X_te)[:, 1]
            metrics_fold.append(
                {
                    "accuracy": accuracy_score(y_te, pred),
                    "precision": precision_score(y_te, pred, zero_division=0),
                    "recall": recall_score(y_te, pred, zero_division=0),
                    "f1": f1_score(y_te, pred, zero_division=0),
                    "roc_auc": roc_auc_score(y_te, prob) if len(np.unique(y_te)) > 1 else np.nan,
                }
            )

        row = {"model": key}
        for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            row[f"mean_{m}"] = float(np.mean([f[m] for f in metrics_fold]))
            row[f"std_{m}"] = float(np.std([f[m] for f in metrics_fold]))
        rows.append(row)
        print(
            f"  {key}: acc={row['mean_accuracy']:.3f} f1={row['mean_f1']:.3f} "
            f"roc_auc={row['mean_roc_auc']:.3f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(UCI_DIR / "groupkfold_results.csv", index=False)
    print(f"Saved {UCI_DIR / 'groupkfold_results.csv'}")
    return df


# ---------------------------------------------------------------------------
# SECTION 5 — Generate predictions
# ---------------------------------------------------------------------------
def generate_predictions(
    pack_22: Dict[str, Any],
    pack_13: Dict[str, Any],
    data: Dict[str, Any],
) -> Dict[str, Any]:
    section("SECTION 5 — GENERATE ALL PREDICTIONS")

    all_preds: Dict[str, Any] = {}
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    for n_feat, pack in [(22, pack_22), (13, pack_13)]:
        suffix = pack["suffix"]
        for key, model in pack["models"].items():
            scaled = key in pack["scaled_keys"] or key == "stack"
            X_te_in = pack["X_te_s"] if scaled else pack["X_te"]
            uci_p = predict_bundle(model, pack["X_te"], scaled, X_te_in)
            uci_p["y_true"] = pack["y_te"]
            save_pred(
                PRED_DIR / f"{key}_uci_{suffix}.npy",
                pack["y_te"],
                uci_p["y_pred"],
                uci_p["y_prob"],
            )
            all_preds[f"{key}_uci_{suffix}"] = uci_p

            if n_feat == 13:
                for ext_label, X_ext, X_ext_s, y_ext in [
                    ("ext1", data["ext1_X"], data["ext1_X_s"], data["ext1_y"]),
                    ("ext2", data["ext2_X"], data["ext2_X_s"], data["ext2_y"]),
                ]:
                    X_in = X_ext_s if scaled else X_ext
                    ep = predict_bundle(model, X_ext, scaled, X_in)
                    ep["y_true"] = y_ext
                    save_pred(
                        PRED_DIR / f"{key}_{ext_label}.npy",
                        y_ext,
                        ep["y_pred"],
                        ep["y_prob"],
                    )
                    all_preds[f"{key}_{ext_label}"] = ep

    with open(PRED_DIR / "all_predictions.pkl", "wb") as f:
        pickle.dump(all_preds, f)
    print(f"Predictions saved under {PRED_DIR}")
    return all_preds


# ---------------------------------------------------------------------------
# SECTION 6 — CORAL
# ---------------------------------------------------------------------------
class CORAL:
    """Correlation Alignment for domain adaptation."""

    def __init__(self, lambda_reg: float = CORAL_LAMBDA) -> None:
        self.lambda_reg = lambda_reg
        self.W: Optional[np.ndarray] = None

    def fit(self, X_source: np.ndarray, X_target: np.ndarray) -> "CORAL":
        from scipy.linalg import sqrtm

        d = X_source.shape[1]
        I = np.eye(d)
        Cs = np.cov(X_source, rowvar=False) + self.lambda_reg * I
        Ct = np.cov(X_target, rowvar=False) + self.lambda_reg * I
        Cs_inv_sqrt = sqrtm(np.linalg.inv(Cs))
        Ct_sqrt = sqrtm(Ct)
        if np.iscomplexobj(Cs_inv_sqrt):
            Cs_inv_sqrt = Cs_inv_sqrt.real
        if np.iscomplexobj(Ct_sqrt):
            Ct_sqrt = Ct_sqrt.real
        self.W = Cs_inv_sqrt @ Ct_sqrt
        return self

    def transform(self, X_source: np.ndarray) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("CORAL must be fitted before transform.")
        return X_source @ self.W


def run_coral(data: Dict[str, Any], pack_13: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    from sklearn.base import clone

    section("SECTION 6 — CORAL DOMAIN ADAPTATION")

    X_src = data["X_13_tr_s"]
    y_src = data["y_tr"]

    coral_preds: Dict[str, Dict[str, np.ndarray]] = {}
    for ext_name, X_tgt_s, y_tgt in [
        ("ext1", data["ext1_X_s"], data["ext1_y"]),
        ("ext2", data["ext2_X_s"], data["ext2_y"]),
    ]:
        coral = CORAL(lambda_reg=CORAL_LAMBDA)
        coral.fit(X_src, X_tgt_s)
        X_adapted = coral.transform(X_src)
        clf = clone(pack_13["models"]["svm"])
        clf.fit(X_adapted, y_src)
        prob = clf.predict_proba(X_tgt_s)[:, 1]
        pred = (prob >= 0.5).astype(int)
        bundle = {"y_true": y_tgt, "y_pred": pred, "y_prob": prob}
        coral_preds[ext_name] = bundle
        save_pred(PRED_DIR / f"coral_{ext_name}.npy", y_tgt, pred, prob)
        print(f"  CORAL -> {ext_name}: ROC-AUC={roc_auc_score(y_tgt, prob):.4f}")

    return coral_preds


# ---------------------------------------------------------------------------
# SECTION 7 — DANN
# ---------------------------------------------------------------------------
def run_dann(data: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    section("SECTION 7 — DANN DOMAIN ADAPTATION")

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    class GradientReversalFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lambd):
            ctx.lambd = lambd
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_output):
            return -ctx.lambd * grad_output, None

    class GRL(nn.Module):
        def __init__(self):
            super().__init__()
            self.lambd = 1.0

        def forward(self, x):
            return GradientReversalFn.apply(x, self.lambd)

    class DANNNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.Gf = nn.Sequential(
                nn.Linear(13, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                nn.ReLU(),
            )
            self.Gy = nn.Sequential(
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 2),
            )
            self.grl = GRL()
            self.Gd = nn.Sequential(
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 2),
            )

        def forward(self, x, grl_lambda=1.0):
            self.grl.lambd = grl_lambda
            f = self.Gf(x)
            task_logits = self.Gy(f)
            dom_logits = self.Gd(self.grl(f))
            return task_logits, dom_logits

    def train_dann(
        Xs: np.ndarray,
        ys: np.ndarray,
        Xt: np.ndarray,
        seed: int,
    ) -> DANNNet:
        torch.manual_seed(seed)
        np.random.seed(seed)

        Xs_t = torch.tensor(Xs, dtype=torch.float32)
        ys_t = torch.tensor(ys, dtype=torch.long)
        Xt_t = torch.tensor(Xt, dtype=torch.float32)
        yt_dom = torch.ones(len(Xt), dtype=torch.long)
        ys_dom = torch.zeros(len(Xs), dtype=torch.long)

        X_all = torch.cat([Xs_t, Xt_t])
        dom_y = torch.cat([ys_dom, yt_dom])
        task_y = torch.cat([ys_t, torch.zeros(len(Xt), dtype=torch.long)])

        ds = TensorDataset(X_all, task_y, dom_y)
        loader = DataLoader(ds, batch_size=32, shuffle=True)

        model = DANNNet()
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        task_crit = nn.CrossEntropyLoss()
        dom_crit = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(100):
            grl_l = min(1.0, epoch / 50.0)
            for xb, y_task, y_dom in loader:
                opt.zero_grad()
                # Mask: only source rows have valid task labels
                task_logits, dom_logits = model(xb, grl_lambda=grl_l)
                dom_loss = dom_crit(dom_logits, y_dom)
                src_mask = y_dom == 0
                if src_mask.any():
                    task_loss = task_crit(task_logits[src_mask], y_task[src_mask])
                else:
                    task_loss = torch.tensor(0.0)
                loss = task_loss + dom_loss
                loss.backward()
                opt.step()
        return model

    CC_CORAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "dann_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(DANN_HP, f, indent=2)

    X_src = data["X_13_tr_s"]
    y_src = data["y_tr"]
    dann_preds: Dict[str, Dict[str, np.ndarray]] = {}

    for ext_name, X_tgt, y_tgt in [
        ("ext1", data["ext1_X_s"], data["ext1_y"]),
        ("ext2", data["ext2_X_s"], data["ext2_y"]),
    ]:
        for seed in DANN_SEEDS:
            model = train_dann(X_src, y_src, X_tgt, seed)
            model.eval()
            with torch.no_grad():
                xt = torch.tensor(X_tgt, dtype=torch.float32)
                task_logits = model.Gy(model.Gf(xt))
                prob = torch.softmax(task_logits, dim=1)[:, 1].numpy()
            pred = (prob >= 0.5).astype(int)
            bundle = {"y_true": y_tgt, "y_pred": pred, "y_prob": prob}
            key = f"{ext_name}_seed{seed}"
            dann_preds[key] = bundle
            save_pred(PRED_DIR / f"dann_{ext_name}_seed{seed}.npy", y_tgt, pred, prob)
            print(f"  DANN {ext_name} seed={seed}: F1={f1_score(y_tgt, pred, zero_division=0):.4f}")

    return dann_preds


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += mask.mean() * abs(acc - conf)
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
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
    for suffix in ("uci_22feat", "uci_13feat", "ext1", "ext2"):
        token = f"_{suffix}"
        if key.endswith(token):
            return key[: -len(token)], suffix
    model, setting = key.rsplit("_", 1)
    return model, setting


def collect_all_metrics(all_preds: Dict[str, Any]) -> pd.DataFrame:
    section("SECTION 8 — COMPUTE ALL METRICS")

    rows = []
    seen: set[str] = set()
    for key, bundle in all_preds.items():
        if key in seen:
            continue
        seen.add(key)
        model, setting = _parse_pred_key(key)
        m = compute_metrics(bundle["y_true"], bundle["y_pred"], bundle["y_prob"])
        m["Model"] = model
        m["Setting"] = setting
        rows.append(m)

    df = pd.DataFrame(rows)
    col_order = [
        "Model",
        "Setting",
        "Acc",
        "Prec",
        "Rec",
        "F1",
        "ROC-AUC",
        "PR-AUC",
        "Brier",
        "Spec",
        "Bal_Acc",
        "ECE",
    ]
    df = df[col_order]
    df.to_csv(RESULTS_DIR / "all_metrics.csv", index=False)
    print(f"Saved {RESULTS_DIR / 'all_metrics.csv'} ({len(df)} rows)")
    return df


# ---------------------------------------------------------------------------
# SECTION 9 — Calibration
# ---------------------------------------------------------------------------
def run_calibration(
    pack_13: Dict[str, Any],
    data: Dict[str, Any],
    all_preds: Dict[str, Any],
) -> None:
    section("SECTION 9 — CALIBRATION")

    skf = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    X_tr = pack_13["X_tr_s"]
    y_tr = pack_13["y_tr"]

    for key in MODEL_KEYS:
        model = pack_13["models"][key]
        scaled = key in pack_13["scaled_keys"] or key == "stack"
        oof_prob = np.zeros(len(y_tr))
        for tr_i, va_i in skf.split(X_tr, y_tr):
            m = pickle.loads(pickle.dumps(model))
            m.fit(X_tr[tr_i], y_tr[tr_i])
            oof_prob[va_i] = m.predict_proba(X_tr[va_i])[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_prob, y_tr)

        sets = {
            "uci_13feat": (pack_13["y_te"], all_preds[f"{key}_uci_13feat"]),
            "ext1": (data["ext1_y"], all_preds[f"{key}_ext1"]),
            "ext2": (data["ext2_y"], all_preds[f"{key}_ext2"]),
        }
        for set_name, (y_true, bundle) in sets.items():
            cal_prob = iso.transform(bundle["y_prob"])
            cal_pred = (cal_prob >= 0.5).astype(int)
            save_pred(
                PRED_DIR / f"{key}_calibrated_{set_name}.npy",
                y_true,
                cal_pred,
                cal_prob,
            )
            brier = brier_score_loss(y_true, cal_prob)
            ece = expected_calibration_error(y_true, cal_prob)
            print(f"  {key} calibrated {set_name}: Brier={brier:.4f} ECE={ece:.4f}")


# ---------------------------------------------------------------------------
# SECTION 10 — Threshold sweep
# ---------------------------------------------------------------------------
def threshold_sweep(all_preds: Dict[str, Any]) -> Tuple[float, float, float]:
    section("SECTION 10 — THRESHOLD SWEEP")

    bundle = all_preds["svm_ext1"]
    y_true = bundle["y_true"]
    y_prob = bundle["y_prob"]

    rows = []
    best_f1, best_t = -1.0, 0.5
    for t in np.arange(0.0, 1.01, 0.01):
        pred = (y_prob >= t).astype(int)
        prec = precision_score(y_true, pred, zero_division=0)
        rec = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        rows.append({"threshold": t, "precision": prec, "recall": rec, "f1": f1})
        if f1 > best_f1:
            best_f1, best_t = f1, t

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "threshold_sweep.csv", index=False)
    default_f1 = f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)
    print(f"  F1-optimal threshold t*={best_t:.2f} (F1={best_f1:.4f})")
    print(f"  Default t=0.5 F1={default_f1:.4f}")
    return best_t, default_f1, best_f1


# ---------------------------------------------------------------------------
# SECTION 11 — Summary
# ---------------------------------------------------------------------------
def print_summary(
    metrics_df: pd.DataFrame,
    dann_preds: Dict[str, Dict[str, np.ndarray]],
    best_t: float,
    default_f1: float,
    optimal_f1: float,
) -> None:
    section("SECTION 11 — FINAL SUMMARY TABLE")

    def roc_for(model: str, setting: str) -> str:
        sub = metrics_df[(metrics_df["Model"] == model) & (metrics_df["Setting"] == setting)]
        if sub.empty:
            return "  N/A  "
        v = sub.iloc[0]["ROC-AUC"]
        return f"{v:6.3f}" if pd.notna(v) else "  N/A  "

    table = """
+--------------------------------------------------------------+
|              MASTER RESULTS SUMMARY                          |
+--------------+---------+---------+---------+-----------------+
| MODEL         | UCI-22  | UCI-13  | EXT-1   | EXT-2           |
|               | ROC-AUC | ROC-AUC | ROC-AUC | ROC-AUC         |
+--------------+---------+---------+---------+-----------------+
| LogReg        | {lr22} | {lr13} | {lr1} | {lr2}           |
| SVM           | {sv22} | {sv13} | {sv1} | {sv2}           |
| Random Forest | {rf22} | {rf13} | {rf1} | {rf2}           |
| XGBoost       | {xb22} | {xb13} | {xb1} | {xb2}           |
| Stacking      | {st22} | {st13} | {st1} | {st2}           |
| CORAL         |   N/A   |   N/A   | {c1} | {c2}           |
| DANN          |   N/A   |   N/A   | {d1} | {d2}           |
+--------------+---------+---------+---------+-----------------+
""".format(
        lr22=roc_for("logreg", "uci_22feat"),
        lr13=roc_for("logreg", "uci_13feat"),
        lr1=roc_for("logreg", "ext1"),
        lr2=roc_for("logreg", "ext2"),
        sv22=roc_for("svm", "uci_22feat"),
        sv13=roc_for("svm", "uci_13feat"),
        sv1=roc_for("svm", "ext1"),
        sv2=roc_for("svm", "ext2"),
        rf22=roc_for("rf", "uci_22feat"),
        rf13=roc_for("rf", "uci_13feat"),
        rf1=roc_for("rf", "ext1"),
        rf2=roc_for("rf", "ext2"),
        xb22=roc_for("xgb", "uci_22feat"),
        xb13=roc_for("xgb", "uci_13feat"),
        xb1=roc_for("xgb", "ext1"),
        xb2=roc_for("xgb", "ext2"),
        st22=roc_for("stack", "uci_22feat"),
        st13=roc_for("stack", "uci_13feat"),
        st1=roc_for("stack", "ext1"),
        st2=roc_for("stack", "ext2"),
        c1=roc_for("coral", "ext1"),
        c2=roc_for("coral", "ext2"),
        d1=roc_for("dann", "ext1_seed42"),
        d2=roc_for("dann", "ext2_seed42"),
    )
    safe_print(table)

    safe_print("DANN seed results (F1 across seeds) on External-1:")
    f1s = []
    for seed in DANN_SEEDS:
        k = f"ext1_seed{seed}"
        if k in dann_preds:
            f1 = f1_score(
                dann_preds[k]["y_true"],
                dann_preds[k]["y_pred"],
                zero_division=0,
            )
            f1s.append(f1)
            safe_print(f"  Seed {seed}:  F1 = {f1:.4f}")

    degenerate = len(set(np.round(f1s, 4))) <= 1 if f1s else True
    safe_print(f"  Confirms degenerate behavior: {'YES' if degenerate else 'NO'}")

    safe_print(f"\nF1-optimal threshold on External-1: t* = {best_t:.2f}")
    safe_print(f"Default t=0.5 F1: {default_f1:.4f}")
    safe_print(f"Optimal t* F1: {optimal_f1:.4f}")

    uci_brier = metrics_df[
        (metrics_df["Model"] == "svm") & (metrics_df["Setting"] == "uci_22feat")
    ]["Brier"]
    ext_brier = metrics_df[(metrics_df["Model"] == "svm") & (metrics_df["Setting"] == "ext1")]["Brier"]
    if len(uci_brier) and len(ext_brier):
        ub, eb = float(uci_brier.iloc[0]), float(ext_brier.iloc[0])
        factor = eb / ub if ub > 0 else np.nan
        safe_print("\nBrier score degradation (SVM):")
        safe_print(f"  UCI-22 best Brier: {ub:.4f}")
        safe_print(f"  External-1 Brier: {eb:.4f}")
        safe_print(f"  Degradation factor: {factor:.2f}x")


def _load_model_pack(data: Dict[str, Any], n_feat: int) -> Dict[str, Any]:
    suffix = "22feat" if n_feat == 22 else "13feat"
    scaled_keys = {"logreg", "svm"}
    models = {}
    for key in MODEL_KEYS:
        path = MODELS_DIR / f"{key}_{suffix}.pkl"
        with open(path, "rb") as f:
            models[key] = pickle.load(f)
    if n_feat == 22:
        return {
            "models": models,
            "X_tr": data["X_22_tr"],
            "X_te": data["X_22_te"],
            "X_tr_s": data["X_22_tr_s"],
            "X_te_s": data["X_22_te_s"],
            "y_tr": data["y_tr"],
            "y_te": data["y_te"],
            "suffix": suffix,
            "scaled_keys": scaled_keys,
        }
    return {
        "models": models,
        "X_tr": data["X_13_tr"],
        "X_te": data["X_13_te"],
        "X_tr_s": data["X_13_tr_s"],
        "X_te_s": data["X_13_te_s"],
        "y_tr": data["y_tr"],
        "y_te": data["y_te"],
        "suffix": suffix,
        "scaled_keys": scaled_keys,
    }


def main(resume: bool = False) -> int:
    for d in (MODELS_DIR, RESULTS_DIR, PRED_DIR, UCI_DIR, CC_CORAL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    data = load_datasets()
    models_ready = (MODELS_DIR / "stack_13feat.pkl").exists()

    if resume and models_ready:
        print("Resume mode: loading saved models (skipping Sections 2-5 training).")
        pack_22 = _load_model_pack(data, 22)
        pack_13 = _load_model_pack(data, 13)
        pred_pkl = PRED_DIR / "all_predictions.pkl"
        if pred_pkl.exists():
            with open(pred_pkl, "rb") as f:
                all_preds = pickle.load(f)
            print(f"Loaded existing predictions from {pred_pkl}")
        else:
            all_preds = generate_predictions(pack_22, pack_13, data)
    else:
        pack_22 = train_all_models(data, n_feat=22)
        pack_13 = train_all_models(data, n_feat=13)
        run_groupkfold(data)
        all_preds = generate_predictions(pack_22, pack_13, data)
    coral_preds = run_coral(data, pack_13)
    dann_preds = run_dann(data)
    all_preds.update({f"coral_{k}": v for k, v in coral_preds.items()})
    all_preds.update({f"dann_{k}": v for k, v in dann_preds.items()})
    with open(PRED_DIR / "all_predictions.pkl", "wb") as f:
        pickle.dump(all_preds, f)
    metrics_df = collect_all_metrics(all_preds)
    run_calibration(pack_13, data, all_preds)
    best_t, default_f1, optimal_f1 = threshold_sweep(all_preds)
    print_summary(metrics_df, dann_preds, best_t, default_f1, optimal_f1)
    safe_print("\nMaster pipeline complete.")
    return 0


if __name__ == "__main__":
    resume = "--resume" in sys.argv or "--from-section-6" in sys.argv
    raise SystemExit(main(resume=resume))
