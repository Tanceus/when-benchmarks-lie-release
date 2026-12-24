"""Shared code for make_all.py and leakage_mechanism.py.

Estimator construction, CORAL / CC-CORAL and DANN are copied from
scripts/fixed_pipeline.py and scripts/cc_coral_and_stats.py so that the
"draft protocol" numbers are produced by the same procedure as the draft.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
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
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
MODEL_KEYS = ["logreg", "svm", "rf", "xgb", "stack"]
SCALED_KEYS = {"logreg", "svm"}
LABELS = {
    "logreg": "Logistic Regression",
    "svm": "SVM (RBF)",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "stack": "Stacking",
    "coral": "CORAL",
    "cc_coral": "CC-CORAL",
    "dann": "DANN",
    "nn1": "1-NN",
}


# ---------------------------------------------------------------------------
# Config, paths, seeds
# ---------------------------------------------------------------------------
def load_config(path: Optional[str] = None) -> dict:
    p = Path(path) if path else ROOT / "config.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def workers(cfg: dict) -> int:
    return int(os.environ.get("PDV_WORKERS", cfg["compute"]["n_workers"]))


def checkpoint(cfg: dict, name: str, fn: Callable[[], Any], *deps: Callable, extra: Any = None) -> Any:
    """Return fn(), cached on disk so an interrupted run can resume.

    The key covers the config (minus execution-only settings), pdv_common.py and the source of
    `deps`, so changing any of them recomputes the step. The "grouped" section is left out; steps that use
    it pass the values they depend on as `extra`.
    """
    c = {k: v for k, v in copy.deepcopy(cfg).items() if k not in ("compute", "paths", "grouped")}
    if extra is not None:
        c["_extra"] = extra
    h = hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode())
    h.update(Path(__file__).read_bytes())
    for d in deps:
        h.update(inspect.getsource(d).encode())
    folder = rp(cfg["compute"]["checkpoint_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{name}.{h.hexdigest()[:12]}.joblib"
    if f.exists():
        return joblib.load(f)
    out = fn()
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    joblib.dump(out, tmp, compress=1)
    os.replace(tmp, f)
    return out


def rp(rel: str) -> Path:
    """Resolve a config path relative to the repo root."""
    return (ROOT / rel).resolve()


def set_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_uci(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(rp(cfg["data"]["uci"]))


def uci_label(uci: pd.DataFrame, cfg: dict) -> np.ndarray:
    return (uci[cfg["label"]["column"]] >= cfg["label"]["threshold"]).astype(int).values


_SAKAR_CHECK = {
    "locPctJitter": "Jitter(%)",
    "apq11Shimmer": "Shimmer:APQ11",
    "meanNoiseToHarmHarmonicity": "NHR",
    "meanHarmToNoiseHarmonicity": "HNR",
}
_OXFORD_CHECK = {"MDVP:Jitter(%)": "Jitter(%)", "MDVP:APQ": "Shimmer:APQ11", "HNR": "HNR"}


def load_sakar(cfg: dict) -> Dict[str, Any]:
    """Sakar 13-feature file used by the pipeline + subject ids from the raw file."""
    df = pd.read_csv(rp(cfg["data"]["sakar_13"]))
    raw = pd.read_csv(rp(cfg["data"]["sakar_raw"]), skiprows=1)
    if len(raw) != len(df):
        raise RuntimeError("Sakar raw and 13-feature file differ in length.")
    for k, v in _SAKAR_CHECK.items():
        if not np.allclose(raw[k].values, df[v].values):
            raise RuntimeError(f"Sakar rows not aligned on {k}.")
    if not (raw["class"].values == df["severity"].values).all():
        raise RuntimeError("Sakar labels not aligned.")
    return {
        "X": df[cfg["features"]["f13"]].values,
        "y": df["severity"].values.astype(int),
        "groups": raw["id"].values,
        "df": df,
    }


def load_oxford(cfg: dict) -> Dict[str, Any]:
    df = pd.read_csv(rp(cfg["data"]["oxford_13"]))
    raw = pd.read_csv(rp(cfg["data"]["oxford_raw"]))
    if len(raw) != len(df):
        raise RuntimeError("Oxford raw and 13-feature file differ in length.")
    for k, v in _OXFORD_CHECK.items():
        if not np.allclose(raw[k].values, df[v].values):
            raise RuntimeError(f"Oxford rows not aligned on {k}.")
    subj = raw["name"].str.replace(r"_\d+$", "", regex=True).values
    return {
        "X": df[cfg["features"]["f13"]].values,
        "y": df["severity"].values.astype(int),
        "groups": subj,
        "df": df,
    }


# ---------------------------------------------------------------------------
# Estimators (draft protocol, as in fixed_pipeline.py)
# ---------------------------------------------------------------------------
def make_estimator(key: str, seed: int, scaled: bool) -> Any:
    if key == "logreg":
        clf = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=seed)
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)]) if scaled else clf
    if key == "svm":
        clf = SVC(probability=True, random_state=seed)
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)]) if scaled else clf
    if key == "rf":
        return RandomForestClassifier(random_state=seed)
    if key == "xgb":
        return XGBClassifier(random_state=seed, eval_metric="logloss")
    raise ValueError(key)


def grid_for(cfg: dict, key: str) -> dict:
    g = cfg["grids"][key]
    return {k: list(v) for k, v in g.items()}


def tune(
    key: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict,
    cv: Any,
    groups: Optional[np.ndarray] = None,
    n_jobs: Optional[int] = None,
) -> Tuple[Any, dict, float]:
    seed = cfg["seed"]
    gs = GridSearchCV(
        make_estimator(key, seed, scaled=key in SCALED_KEYS),
        grid_for(cfg, key),
        cv=cv,
        scoring="roc_auc",
        n_jobs=workers(cfg) if n_jobs is None else n_jobs,
        refit=True,
    )
    # One inner thread per worker is what n_jobs=-1 gives in the draft code; XGBoost with subsample<1
    # depends on it, so it is fixed here and the worker count does not affect the scores.
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        if groups is None:
            gs.fit(X, y)
        else:
            gs.fit(X, y, groups=groups)
    return gs.best_estimator_, dict(gs.best_params_), float(gs.best_score_)


def strat_cv(cfg: dict) -> StratifiedKFold:
    return StratifiedKFold(n_splits=cfg["cv"]["inner_folds"], shuffle=True, random_state=cfg["seed"])


def group_cv(cfg: dict) -> GroupKFold:
    return GroupKFold(n_splits=cfg["cv"]["group_folds"])


def make_stack(rf_est: Any, xgb_est: Any, svm_est: Any, cfg: dict) -> StackingClassifier:
    return StackingClassifier(
        estimators=[("rf", clone(rf_est)), ("xgb", clone(xgb_est)), ("svm", clone(svm_est))],
        final_estimator=LogisticRegression(max_iter=1000, random_state=cfg["seed"]),
        cv=cfg["stacking"]["cv"],
        stack_method="predict_proba",
        n_jobs=1,
    )


def table2_estimator(key: str, cfg: dict, n_jobs: int = 1, svm_probability: bool = True) -> Any:
    """Fixed hyperparameters from the draft's Table II (used by leakage_mechanism.py)."""
    p = cfg["leakage"]["table2_params"]
    seed = cfg["seed"]
    if key == "logreg":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(C=p["logreg"]["C"], max_iter=p["logreg"]["max_iter"],
                                                    random_state=seed))])
    if key == "svm":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", SVC(C=p["svm"]["C"], gamma=p["svm"]["gamma"], probability=svm_probability,
                                     random_state=seed))])
    if key == "rf":
        return RandomForestClassifier(n_estimators=p["rf"]["n_estimators"], max_depth=p["rf"]["max_depth"],
                                      min_samples_leaf=p["rf"]["min_samples_leaf"], random_state=seed,
                                      n_jobs=n_jobs)
    if key == "xgb":
        return XGBClassifier(n_estimators=p["xgb"]["n_estimators"], learning_rate=p["xgb"]["learning_rate"],
                             max_depth=p["xgb"]["max_depth"], subsample=p["xgb"]["subsample"],
                             random_state=seed, eval_metric="logloss", n_jobs=n_jobs)
    if key == "stack":
        return StackingClassifier(
            estimators=[("rf", table2_estimator("rf", cfg, n_jobs)),
                        ("xgb", table2_estimator("xgb", cfg, n_jobs)),
                        ("svm", table2_estimator("svm", cfg, n_jobs))],
            final_estimator=LogisticRegression(max_iter=1000, random_state=seed),
            cv=cfg["stacking"]["cv"], stack_method="predict_proba", n_jobs=1,
        )
    raise ValueError(key)


def score(model: Any, X: np.ndarray) -> np.ndarray:
    """Positive-class probability; decision_function for an SVC without probability."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def ece_draft(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """ECE exactly as in fixed_pipeline.py (right-open bins; p == 1.0 falls in no bin)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def ece_closed(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """ECE with the last bin closed on the right (p == 1.0 counted)."""
    idx = np.clip(np.digitize(y_prob, np.linspace(0, 1, n_bins + 1)[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def metrics(y_true: np.ndarray, y_prob: np.ndarray, t: float = 0.5, n_bins: int = 10) -> Dict[str, float]:
    y_pred = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    two = len(np.unique(y_true)) > 1
    return {
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "sens": recall_score(y_true, y_pred, zero_division=0),
        "spec": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "bal": balanced_accuracy_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_prob) if two else np.nan,
        "pr_auc": average_precision_score(y_true, y_prob) if two else np.nan,
        "brier": brier_score_loss(y_true, y_prob),
        "ece": ece_draft(y_true, y_prob, n_bins),
    }


# ---------------------------------------------------------------------------
# CORAL / CC-CORAL (from cc_coral_and_stats.py). center=True subtracts the means, i.e. cov() as in the
# paper's Algorithm 1; center=False is the draft code (X'X/(n-1)). No target labels are used.
# ---------------------------------------------------------------------------
class CORAL:
    def __init__(self, reg: float, center: bool = True) -> None:
        self.reg = reg
        self.center = center
        self.W: Optional[np.ndarray] = None

    def fit(self, Xs: np.ndarray, Xt: np.ndarray) -> "CORAL":
        ns, nt, d = Xs.shape[0], Xt.shape[0], Xs.shape[1]
        if ns < 2:
            self.W = np.eye(d)
            return self
        if self.center:
            Xs, Xt = Xs - Xs.mean(axis=0), Xt - Xt.mean(axis=0)
        Cs = (1 / (ns - 1)) * (Xs.T @ Xs) + self.reg * np.eye(d)
        Ct = (1 / (nt - 1)) * (Xt.T @ Xt) + self.reg * np.eye(d)
        vs, Vs = np.linalg.eigh(Cs)
        vs = np.maximum(vs, 1e-10)
        Cs_inv_sqrt = Vs @ np.diag(1.0 / np.sqrt(vs)) @ Vs.T
        vt, Vt = np.linalg.eigh(Ct)
        vt = np.maximum(vt, 1e-10)
        Ct_sqrt = Vt @ np.diag(np.sqrt(vt)) @ Vt.T
        self.W = Cs_inv_sqrt @ Ct_sqrt
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W


class CCCoral:
    def __init__(self, reg: float, center: bool = True) -> None:
        self.reg = reg
        self.center = center
        self.t: Dict[int, CORAL] = {}

    def fit(self, Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray) -> "CCCoral":
        for c in (0, 1):
            co = CORAL(self.reg, self.center)
            Xc = Xs[ys == c]
            if len(Xc) < 2:
                co.W = np.eye(Xs.shape[1])
            else:
                co.fit(Xc, Xt)
            self.t[c] = co
        return self

    def transform(self, Xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        out = np.zeros_like(Xs)
        for c in (0, 1):
            m = ys == c
            if m.any():
                out[m] = self.t[c].transform(Xs[m])
        return out


# ---------------------------------------------------------------------------
# DANN (copied from fixed_pipeline.py run_dann)
# ---------------------------------------------------------------------------
def train_dann_predict(Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, seed: int, cfg: dict,
                       overrides: Optional[dict] = None, X_eval: Optional[np.ndarray] = None) -> np.ndarray:
    """overrides: epochs, lr, grl_final, grl_anneal_epochs (dann_final.py 'aggressive' uses 200, 1e-3, 2.0, 100).

    Xt (unlabelled target features) is used for the domain loss. Predictions are for X_eval, or Xt if not given.
    Training length is fixed: no early stopping, last-epoch weights, no target labels.
    """
    import torch
    import torch.nn as nn

    dcfg = dict(cfg["dann"], grl_final=1.0)
    dcfg.update(overrides or {})
    torch.set_num_threads(int(dcfg.get("torch_threads", 4)))

    class _GRF(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lambd):
            ctx.lambd = lambd
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lambd * g, None

    d = Xs.shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.Gf = nn.Sequential(nn.Linear(d, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
                                    nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU())
            self.Gy = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 2))
            self.Gd = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 2))

        def forward(self, x, lam=1.0):
            f = self.Gf(x)
            return self.Gy(f), self.Gd(_GRF.apply(f, lam))

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xs_t = torch.tensor(Xs, dtype=torch.float32)
    Xt_t = torch.tensor(Xt, dtype=torch.float32)
    dom_y = torch.cat([torch.zeros(len(Xs)), torch.ones(len(Xt))]).long()
    task_y = torch.cat([torch.tensor(ys, dtype=torch.long), torch.zeros(len(Xt), dtype=torch.long)])
    X_all, n_all, bs = torch.cat([Xs_t, Xt_t]), len(dom_y), int(dcfg["batch_size"])
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=dcfg["lr"], weight_decay=dcfg["weight_decay"])
    ce = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(dcfg["epochs"]):
        lam = dcfg["grl_final"] * min(1.0, epoch / float(dcfg["grl_anneal_epochs"]))
        # Same random draws and batch order as DataLoader(shuffle=True), without its per-row overhead.
        torch.empty((), dtype=torch.int64).random_()
        gen = torch.Generator()
        gen.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        order = torch.randperm(n_all, generator=gen)
        for i in range(0, n_all, bs):
            j = order[i:i + bs]
            if len(j) < 2:   # batch normalisation needs two rows
                continue
            xb, yt, yd = X_all[j], task_y[j], dom_y[j]
            opt.zero_grad()
            tl, dl = model(xb, lam)
            src = yd == 0
            loss = ce(dl, yd) + (ce(tl[src], yt[src]) if src.any() else torch.tensor(0.0))
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        ev = Xt_t if X_eval is None else torch.tensor(X_eval, dtype=torch.float32)
        return torch.softmax(model.Gy(model.Gf(ev)), dim=1)[:, 1].numpy()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def mcnemar_cc(y: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> Tuple[float, float, int, int]:
    """McNemar with continuity correction, as in cc_coral_and_stats.py."""
    b = int(np.sum((pa == y) & (pb != y)))
    c = int(np.sum((pa != y) & (pb == y)))
    if b + c == 0:
        return 0.0, 1.0, b, c
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return float(chi2), float(1 - stats.chi2.cdf(chi2, df=1)), b, c


def row_bootstrap_auc(y: np.ndarray, p: np.ndarray, n_boot: int, seed: int) -> Tuple[float, float, float]:
    """Row-level bootstrap, as in cc_coral_and_stats.py."""
    rng = np.random.default_rng(seed)
    n = len(y)
    s = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        s.append(roc_auc_score(y[i], p[i]))
    a = np.array(s)
    return float(a.mean()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def _midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x, kind="mergesort")
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_paired(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> Dict[str, float]:
    """DeLong et al. (1988) test for two correlated AUCs (fast midrank form, Sun & Xu 2014)."""
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    preds = np.vstack([p1, p2])
    tx = np.array([_midrank(r[pos]) for r in preds])
    ty = np.array([_midrank(r[~pos]) for r in preds])
    tz = np.array([_midrank(np.concatenate([r[pos], r[~pos]])) for r in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    se = float(np.sqrt(var)) if var > 0 else float("nan")
    z = diff / se if se and se > 0 else float("nan")
    p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan")
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff), "se": se, "z": float(z),
            "p": p, "ci_lo": float(diff - 1.959964 * se), "ci_hi": float(diff + 1.959964 * se)}


def cluster_bootstrap(
    y: np.ndarray,
    scores: Dict[str, np.ndarray],
    groups: np.ndarray,
    pairs: Sequence[Tuple[str, str]],
    n_boot: int,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[Tuple[str, str], np.ndarray], int]:
    """Resample subjects (with all their recordings) with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    auc_s = {k: [] for k in scores}
    diff_s = {p: [] for p in pairs}
    skipped = 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            skipped += 1
            continue
        a = {k: roc_auc_score(yb, s[idx]) for k, s in scores.items()}
        for k in scores:
            auc_s[k].append(a[k])
        for pa, pb in pairs:
            diff_s[(pa, pb)].append(a[pa] - a[pb])
    return ({k: np.array(v) for k, v in auc_s.items()}, {k: np.array(v) for k, v in diff_s.items()}, skipped)


def boot_p_two_sided(d: np.ndarray) -> float:
    """Two-sided percentile-bootstrap p for H0: difference = 0."""
    if len(d) == 0:
        return float("nan")
    lo = (np.sum(d <= 0) + 1) / (len(d) + 1)
    hi = (np.sum(d >= 0) + 1) / (len(d) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


# ---------------------------------------------------------------------------
# LaTeX helper
# ---------------------------------------------------------------------------
def to_latex(df: pd.DataFrame, caption: str, label: str, fmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\caption{" + caption + "}", r"\label{" + label + "}", r"\centering",
             r"\footnotesize", r"\begin{tabular}{@{}l" + "c" * (len(cols) - 1) + "@{}}", r"\toprule",
             " & ".join(str(c).replace("_", r"\_").replace("%", r"\%") for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("--" if not np.isfinite(v) else fmt.format(v))
            else:
                cells.append(str(v).replace("_", r"\_").replace("%", r"\%").replace("<", r"$<$"))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, stem: str, cfg: dict, caption: str, label: str, fmt: str = "{:.3f}") -> None:
    tdir = rp(cfg["paths"]["tables_dir"])
    tdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tdir / f"{stem}.csv", index=False)
    (tdir / f"{stem}.tex").write_text(to_latex(df, caption, label, fmt), encoding="utf-8")
