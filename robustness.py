#!/usr/bin/env python
"""How much the primary results depend on the hyper-parameter settings.

  Stacking audit     column index, row alignment, classes per fold, meta-learner coefficients, per-fold AUC, controls
  Grid robustness    AUC of every setting in the grids (median, IQR) and at the library defaults fixed in config.yaml
  Same learner       each adapted method vs its own base learner without adaptation, clustered bootstrap, Holm
  Fragility table    the main claims under row-level tuning, patient-grouped tuning, defaults, grid median, uncentred covariance

Base learner of CORAL and CC-CORAL: the SVM. Base learner of DANN: the same network trained on UCI rows only (no domain loss,
no target rows in batch normalisation), with the same learning rate, epochs and seeds.
Every model is trained on the UCI training rows; target labels are used for scoring only.
Called by make_all.py. The long parts can be run first: robustness.py --only svm | rf | xgb | logreg | dann | stack.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import grouped_protocol as GP
import make_all as M
import pdv_common as C

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

TARGETS = GP.TARGETS
STACKED = ["rf", "xgb", "svm"]
SAME_LEARNER = [("coral", "svm"), ("cc_coral", "svm"), ("dann", "net")]   # adapted method, its unadapted base learner
LABELS = dict(C.LABELS, net="Source-only network")


def log(msg: str) -> None:
    print(f"[robust {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def default_hp(cfg: dict, key: str) -> dict:
    return dict(cfg["grouped"]["library_defaults"][key])


def grid_hps(cfg: dict, key: str) -> List[dict]:
    return GP.dann_grid(cfg) if key == "dann" else [dict(h) for h in ParameterGrid(C.grid_for(cfg, key))]


def hk(hp: dict) -> str:
    """Key of one setting. Whole floats and ints are equal (C = 1 and C = 1.0)."""
    return json.dumps({k: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
                       for k, v in hp.items()}, sort_keys=True)


def settings(cfg: dict, key: str) -> List[dict]:
    """The grid, plus the library default when it is not in the grid."""
    g = grid_hps(cfg, key)
    d = default_hp(cfg, key)
    return g + ([] if hk(d) in {hk(h) for h in g} else [d])


def units(cfg: dict, key: str) -> List[List[dict]]:
    """Settings that share one fit. A random forest of n trees is the first n trees of the larger forest (same seed)."""
    if key != "rf":
        return [[h] for h in settings(cfg, key)]
    out: Dict[str, List[dict]] = {}
    for h in settings(cfg, key):
        out.setdefault(hk({k: v for k, v in h.items() if k != "n_estimators"}), []).append(h)
    return list(out.values())


# ---------------------------------------------------------------------------
# Learners without adaptation: all settings
# ---------------------------------------------------------------------------
def fit_predict(key: str, cfg: dict, hps: List[dict], Xa: np.ndarray, ya: np.ndarray, evals: Sequence[np.ndarray]
                ) -> Dict[str, List[np.ndarray]]:
    est = C.make_estimator(key, cfg["seed"], scaled=key in C.SCALED_KEYS)
    if key == "rf":
        est.set_params(**{**hps[0], "n_estimators": max(h["n_estimators"] for h in hps)}).fit(Xa, ya)
        out: Dict[str, List[np.ndarray]] = {hk(h): [] for h in hps}
        for X in evals:
            cum = np.cumsum([t.predict_proba(X.astype(np.float32))[:, 1] for t in est.estimators_], axis=0)
            for h in hps:
                out[hk(h)].append(cum[h["n_estimators"] - 1] / h["n_estimators"])
        return out
    est.set_params(**hps[0]).fit(Xa, ya)
    return {hk(hps[0]): [est.predict_proba(X)[:, 1] for X in evals]}


def part_run(cfg: dict, D: dict, key: str, hps: List[dict], part: str) -> Any:
    """tgt: UCI train -> Sakar, Oxford (f13). ran: UCI train -> random-split test (f18). oof13 / oof18: patient-disjoint
    out-of-fold predictions on the training rows. gkf: AUC per GroupKFold fold (f18). *_s: inputs scaled, as in stacking."""
    y, tr, te, g = D["y"], D["tr"], D["te"], D["g"]
    feats = cfg["features"]["f13" if part in ("tgt", "tgt_s", "oof13") else "f18"]
    X = D["uci"][feats].values
    if part == "gkf":
        res: Dict[str, List[float]] = {hk(h): [] for h in hps}
        for a, b in GroupKFold(n_splits=cfg["cv"]["group_folds"]).split(X, y, g):
            sc = StandardScaler().fit(X[a])
            Xa, Xb = (sc.transform(X[a]), sc.transform(X[b])) if key in C.SCALED_KEYS else (X[a], X[b])
            for k, p in fit_predict(key, cfg, hps, Xa, y[a], [Xb]).items():
                res[k].append(float(roc_auc_score(y[b], p[0])))
        return res
    sc = StandardScaler().fit(X[tr])
    f = sc.transform if key in C.SCALED_KEYS or part not in ("tgt", "ran") else (lambda v: v)
    Xtr = f(X[tr])
    if part.startswith("oof"):
        out = {hk(h): np.zeros(len(tr)) for h in hps}
        for a, b in C.group_cv(cfg).split(Xtr, y[tr], g[tr]):
            for k, p in fit_predict(key, cfg, hps, Xtr[a], y[tr][a], [Xtr[b]]).items():
                out[k][b] = p[0]
        return out
    ev = [f(X[te])] if part.startswith("ran") else [f(D[t]["X"]) for t in TARGETS]
    return fit_predict(key, cfg, hps, Xtr, y[tr], ev)


def _part_job(cfg: dict, D: dict, key: str, hps: List[dict], part: str) -> Any:
    return C.checkpoint(cfg, f"rb_{key}_{part}", lambda: part_run(cfg, D, key, hps, part), part_run, fit_predict, extra=[hk(h) for h in hps])


def parts_of(key: str) -> List[str]:
    return {"logreg": ["tgt", "ran", "gkf"], "svm": ["tgt", "ran", "gkf", "oof13", "oof18"]}.get(
        key, ["tgt", "tgt_s", "ran", "ran_s", "gkf", "oof13", "oof18"])


def learner_runs(cfg: dict, D: dict, key: str) -> Dict[str, Dict[str, Any]]:
    """{part: {setting: result}}. XGBoost runs one fit at a time with all threads, as in the headline numbers."""
    jobs = [(p, u) for p in parts_of(key) for u in units(cfg, key)]
    log(f"{key}: {len(jobs)} jobs")
    if key == "xgb":
        res = [_part_job(cfg, D, key, u, p) for p, u in jobs]
    else:
        res = Parallel(n_jobs=C.workers(cfg))(delayed(_part_job)(cfg, D, key, u, p) for p, u in jobs)
    out: Dict[str, Dict[str, Any]] = {p: {} for p in parts_of(key)}
    for (p, _), r in zip(jobs, res):
        out[p].update(r)
    return out


# ---------------------------------------------------------------------------
# CORAL / CC-CORAL and DANN: all settings
# ---------------------------------------------------------------------------
def aligned_fit(cfg: dict, D: dict, hp: dict, method: str, target: str, center: bool) -> Tuple[np.ndarray, float]:
    """Probabilities of the SVM refitted on aligned rows, and the target-free check max |rank(prob) - rank(margin)|."""
    ys, reg = D["y"][D["tr"]], cfg["coral"]["reg"]
    X = D["uci"][cfg["features"]["f13"]].values[D["tr"]]
    sc = StandardScaler().fit(X)
    Xs, Xt = sc.transform(X), sc.transform(D[target]["X"])
    A = (C.CORAL(reg, center).fit(Xs, Xt).transform(Xs) if method == "coral"
         else C.CCCoral(reg, center).fit(Xs, ys, Xt).transform(Xs, ys))
    est = C.make_estimator("svm", cfg["seed"], scaled=True).set_params(**hp).fit(A, ys)
    p, m = est.predict_proba(Xt)[:, 1], est.decision_function(Xt)
    return p, float(np.corrcoef(p, m)[0, 1])


def _aligned_job(cfg: dict, D: dict, hp: dict, method: str, target: str, center: bool) -> Tuple[np.ndarray, float]:
    return C.checkpoint(cfg, f"rb_{method}_{target}_{'cen' if center else 'unc'}",
                        lambda: aligned_fit(cfg, D, hp, method, target, center), aligned_fit, extra=hk(hp))


def aligned_runs(cfg: dict, D: dict) -> Dict[Tuple[str, str, bool], Dict[str, Tuple[np.ndarray, float]]]:
    jobs = [(h, m, t, c) for h in settings(cfg, "svm") for m in ("coral", "cc_coral") for t in TARGETS for c in (True, False)]
    log(f"CORAL / CC-CORAL: {len(jobs)} jobs")
    res = Parallel(n_jobs=C.workers(cfg))(delayed(_aligned_job)(cfg, D, *j) for j in jobs)
    out: Dict[Tuple[str, str, bool], Dict[str, Any]] = {}
    for (h, m, t, c), r in zip(jobs, res):
        out.setdefault((m, t, c), {})[hk(h)] = r
    return out


def net_source(cfg: dict, D: dict, lr: float, sd: int) -> Dict[str, np.ndarray]:
    """DANN's network without adaptation: UCI rows only, gradient-reversal weight 0."""
    log(f"  source-only network lr={lr:g} seed {sd}")
    X = D["uci"][cfg["features"]["f13"]].values[D["tr"]]
    sc = StandardScaler().fit(X)
    ev = [sc.transform(D[t]["X"]) for t in TARGETS]
    p = C.train_dann_predict(sc.transform(X), D["y"][D["tr"]], np.empty((0, X.shape[1])), sd, cfg,
                             {"grl_final": 0.0, "lr": lr}, X_eval=np.vstack(ev))
    return dict(zip(TARGETS, np.split(p, [len(ev[0])])))


def net_run(cfg: dict, D: dict, lr: float, sd: int) -> Dict[str, np.ndarray]:
    return C.checkpoint(cfg, f"rb_net_lr{lr:g}_{sd}", lambda: net_source(cfg, D, lr, sd), net_source, extra=lr)


def dann_jobs(cfg: dict) -> List[Tuple[Any, ...]]:
    seeds, hps = cfg["dann"]["seeds"], settings(cfg, "dann")
    return [("net", lr, sd) for lr in sorted({h["lr"] for h in hps}) for sd in seeds] + \
           [(t, h, sd) for h in hps for t in TARGETS for sd in seeds]


def dann_job(cfg: dict, D: dict, j: Tuple[Any, ...]) -> Any:
    return net_run(cfg, D, j[1], j[2]) if j[0] == "net" else GP.dann_final(cfg, D, j[0], j[1], j[2])


# ---------------------------------------------------------------------------
# Stacking: audit and all base-setting combinations
# ---------------------------------------------------------------------------
def _nonneg_logit(Z: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Logistic regression with the same L2 penalty as the meta-learner (C = 1) and weights >= 0."""
    s = 2.0 * y - 1

    def f(w: np.ndarray) -> Tuple[float, np.ndarray]:
        m = s * (Z @ w[:-1] + w[-1])
        r = -s / (1 + np.exp(m))
        return float(np.logaddexp(0, -m).sum() + .5 * w[:-1] @ w[:-1]), np.r_[Z.T @ r + w[:-1], r.sum()]
    k = Z.shape[1]
    o = minimize(f, np.r_[np.full(k, .1), 0.0], jac=True, method="L-BFGS-B", bounds=[(0, None)] * k + [(None, None)])
    return o.x[:-1], float(o.x[-1])


def stack_control(cfg: dict, D: dict, feats: str, which: str) -> Dict[str, Any]:
    """row_meta: same bases, meta-learner fitted on row-level folds. planted: same code and folds, but a label that does carry
    over between patients (HNR plus noise of the same SD, above its median)."""
    y, tr, te = D["y"], D["tr"], D["te"]
    P = M.get_pack(cfg, D, feats, "group")
    X = P["scaler"].transform(D["uci"][cfg["features"][feats]].values)
    st = clone(P["models"]["stack"])
    if which == "row_meta":
        st.set_params(cv=cfg["stacking"]["cv"])
    else:
        h = D["uci"]["HNR"].values
        z = h + np.random.default_rng(cfg["seed"]).normal(0, h.std(), len(h))
        y = (z > np.median(z)).astype(int)
    st.fit(X[tr], y[tr])
    Z = st.transform(X[te])
    out = {"coef": st.final_estimator_.coef_[0], "intercept": float(st.final_estimator_.intercept_[0]),
           "auc_ran": float(roc_auc_score(y[te], st.predict_proba(X[te])[:, 1])),
           "base_auc_ran": [float(roc_auc_score(y[te], Z[:, i])) for i in range(3)]}
    if which == "row_meta" and feats == "f13":
        out.update({f"auc_{t}": float(roc_auc_score(D[t]["y"], st.predict_proba(P["scaler"].transform(D[t]["X"]))[:, 1]))
                    for t in TARGETS})
    return out


def stack_heldout(cfg: dict, D: dict, fold: int) -> Dict[str, Any]:
    """The same stack scored on patients outside its training data (outer GroupKFold, base settings of the nested search)."""
    X, y, g = D["uci"][cfg["features"]["f18"]].values, D["y"], D["g"]
    a, b = list(GroupKFold(n_splits=cfg["cv"]["group_folds"]).split(X, y, g))[fold]
    sc = StandardScaler().fit(X[a])
    Xa, Xb = sc.transform(X[a]), sc.transform(X[b])
    est = []
    for k in STACKED:
        hp = C.checkpoint(cfg, f"nested_{k}", lambda: M.nested_group(cfg, D, k), M.nested_group)[fold][2]
        est.append(C.make_estimator(k, cfg["seed"], scaled=k in C.SCALED_KEYS).set_params(**hp))
    st = C.make_stack(*est, cfg)
    st.set_params(cv=list(C.group_cv(cfg).split(Xa, y[a], g[a])))
    p = st.fit(Xa, y[a]).predict_proba(Xb)[:, 1]
    return {"fold": fold, "auc": float(roc_auc_score(y[b], p)), "coef": st.final_estimator_.coef_[0]}


def stack_jobs(cfg: dict) -> List[Tuple[str, Any, Any]]:
    return [("control", f, w) for f in ("f18", "f13") for w in ("row_meta", "planted")] + \
           [("heldout", i, None) for i in range(cfg["cv"]["group_folds"])]


def stack_job(cfg: dict, D: dict, j: Tuple[str, Any, Any]) -> Dict[str, Any]:
    if j[0] == "control":
        return C.checkpoint(cfg, f"rb_stack_{j[1]}_{j[2]}", lambda: stack_control(cfg, D, j[1], j[2]), stack_control, M.train_pack)
    return C.checkpoint(cfg, f"rb_stack_heldout_{j[1]}", lambda: stack_heldout(cfg, D, j[1]), stack_heldout, M.nested_group)


def stacking_audit(cfg: dict, D: dict, R: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Checks, per-fold AUC of the base learners on held-out patients, and the meta-learner under each control."""
    y, tr, te, g = D["y"], D["tr"], D["te"], D["g"]
    checks, folds, meta = [], [], []
    for feats, oofp in (("f18", "oof18"), ("f13", "oof13")):
        P = M.get_pack(cfg, D, feats, "group")
        st = P["models"]["stack"]
        X = P["scaler"].transform(D["uci"][cfg["features"][feats]].values)
        Zte = st.transform(X[te])
        O = np.column_stack([R[k][oofp][hk(P["params"][k]["params"])] for k in STACKED])
        spl = list(C.group_cv(cfg).split(X[tr], y[tr], g[tr]))
        m = LogisticRegression(max_iter=1000, random_state=cfg["seed"]).fit(O, y[tr])
        lib = st.final_estimator_
        add = lambda c, ok, note="": checks.append({"features": feats, "check": c, "passed": bool(ok), "detail": note})
        add("classes are [0, 1] in the stack, the meta-learner and every base learner",
            all(list(e.classes_) == [0, 1] for e in [st, lib, *st.estimators_]))
        add("meta-features are the base learners' P(class 1), in the order rf, xgb, svm",
            np.array_equal(Zte, np.column_stack([e.predict_proba(X[te])[:, 1] for e in st.estimators_])))
        add("every training row is predicted exactly once, by models that never saw its patient",
            np.array_equal(np.sort(np.concatenate([b for _, b in spl])), np.arange(len(tr)))
            and all(not set(g[tr][a]) & set(g[tr][b]) for a, b in spl))
        add("both classes occur in the training and the held-out part of every meta fold",
            all(len(np.unique(y[tr][i])) == 2 for s in spl for i in s))
        add("meta-learner refitted on separately computed, index-aligned out-of-fold predictions gives the same coefficients",
            np.allclose(m.coef_, lib.coef_, atol=.02), f"max difference {np.abs(m.coef_ - lib.coef_).max():.1e}")
        for f, (a, b) in enumerate(spl):
            folds.append({"features": feats, "fold": f, "n_patients": len(np.unique(g[tr][b])),
                          "train_class0": int((y[tr][a] == 0).sum()), "train_class1": int(y[tr][a].sum()),
                          "heldout_class0": int((y[tr][b] == 0).sum()), "heldout_class1": int(y[tr][b].sum()),
                          **{f"auc_{k}": roc_auc_score(y[tr][b], O[b, i]) for i, k in enumerate(STACKED)}})
        folds.append({"features": feats, "fold": "pooled", "n_patients": len(np.unique(g[tr])),
                      "heldout_class0": int((y[tr] == 0).sum()), "heldout_class1": int(y[tr].sum()),
                      **{f"auc_{k}": roc_auc_score(y[tr], O[:, i]) for i, k in enumerate(STACKED)}})

        ev = {"ran": (Zte, y[te])}
        if feats == "f13":
            ev.update({t: (st.transform(P["scaler"].transform(D[t]["X"])), D[t]["y"]) for t in TARGETS})
        for i, k in enumerate(STACKED):
            meta.append({"features": feats, "variant": f"base learner alone: {k}", **{f"auc_{t}": roc_auc_score(v, Z[:, i]) for t, (Z, v) in ev.items()}})

        def row(name: str, w: np.ndarray, b0: float, extra: Dict[str, float] = {}) -> None:
            r = {"features": feats, "variant": name, **{f"coef_{k}": float(v) for k, v in zip(STACKED, w)}, "intercept": b0}
            r.update(extra or {f"auc_{t}": roc_auc_score(v, Z @ w + b0) for t, (Z, v) in ev.items()})
            meta.append(r)
        row("as reported: meta-learner on patient-disjoint folds", lib.coef_[0], float(lib.intercept_[0]))
        c = stack_job(cfg, D, ("control", feats, "row_meta"))
        row("control: same bases, meta-learner on row-level folds", c["coef"], c["intercept"], {k: v for k, v in c.items() if k.startswith("auc_")})
        row("control: mean of the three base probabilities", np.full(3, 1 / 3), 0.0)
        w, b0 = _nonneg_logit(O, y[tr])
        row("control: meta-learner weights constrained to be >= 0", w, b0)
        c = stack_job(cfg, D, ("control", feats, "planted"))
        row("control: planted label that carries over between patients (scored on that label)", c["coef"], c["intercept"],
            {"auc_ran": c["auc_ran"]})
    ho = [stack_job(cfg, D, ("heldout", i, None)) for i in range(cfg["cv"]["group_folds"])]
    for h in ho:
        folds.append({"features": "f18", "fold": f"outer {h['fold']}: whole stack on unseen patients", "auc_stack": h["auc"],
                      **{f"coef_{k}": v for k, v in zip(STACKED, h["coef"])}})
    folds.append({"features": "f18", "fold": "outer mean: whole stack on unseen patients", "auc_stack": float(np.mean([h["auc"] for h in ho]))})
    return pd.DataFrame(checks), pd.DataFrame(folds), pd.DataFrame(meta)


def _auc_cols(y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """AUC of each column of S (no ties expected; ties are resolved by midranks through roc_auc_score)."""
    out = np.empty(S.shape[1])
    n1, n0 = int(y.sum()), int((1 - y).sum())
    for j in range(S.shape[1]):
        o = np.argsort(S[:, j], kind="mergesort")
        s = S[o, j]
        if np.any(s[1:] == s[:-1]):
            out[j] = roc_auc_score(y, S[:, j])
        else:
            out[j] = (np.sum(np.flatnonzero(y[o]) + 1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def stack_grid_chunk(cfg: dict, O: Dict[str, np.ndarray], E: Dict[str, Tuple[Dict[str, np.ndarray], np.ndarray]], ytr: np.ndarray, i: int
                     ) -> np.ndarray:
    """All XGBoost x SVM settings for the i-th random forest. Rows: coef rf, xgb, svm, AUC per evaluation set."""
    rows = []
    for j in range(O["xgb"].shape[1]):
        for k in range(O["svm"].shape[1]):
            m = LogisticRegression(max_iter=1000, random_state=cfg["seed"]).fit(
                np.column_stack([O["rf"][:, i], O["xgb"][:, j], O["svm"][:, k]]), ytr)
            w = m.coef_[0]
            rows.append([*w, *[_auc_cols(v, (Z["rf"][:, i] * w[0] + Z["xgb"][:, j] * w[1] + Z["svm"][:, k] * w[2])[:, None])[0]
                               for Z, v in E.values()]])
    return np.array(rows)


def stack_grid(cfg: dict, D: dict, R: Dict[str, Any], feats: str) -> pd.DataFrame:
    """Meta-learner refitted for every combination of base settings; first row = library defaults."""
    y, tr, te = D["y"], D["tr"], D["te"]
    oof, ev = ("oof18", "ran") if feats == "f18" else ("oof13", "tgt")
    names = {"ran": y[te]} if feats == "f18" else {t: D[t]["y"] for t in TARGETS}

    def cols(k: str, hps: List[dict]) -> Tuple[np.ndarray, List[np.ndarray]]:
        part = R[k][ev if k == "svm" else ev + "_s"]
        return (np.column_stack([R[k][oof][hk(h)] for h in hps]),
                [np.column_stack([part[hk(h)][e] for h in hps]) for e in range(len(names))])

    def go() -> pd.DataFrame:
        frames = []
        for lab, pick in (("default", lambda k: [default_hp(cfg, k)]), ("grid", lambda k: grid_hps(cfg, k))):
            G = {k: cols(k, pick(k)) for k in STACKED}
            O = {k: v[0] for k, v in G.items()}
            E = {t: ({k: v[1][e] for k, v in G.items()}, yy) for e, (t, yy) in enumerate(names.items())}
            res = Parallel(n_jobs=C.workers(cfg))(delayed(stack_grid_chunk)(cfg, O, E, y[tr], i) for i in range(O["rf"].shape[1]))
            frames.append(pd.DataFrame(np.vstack(res), columns=[f"coef_{k}" for k in STACKED] + [f"auc_{t}" for t in names]).assign(kind=lab))
        return pd.concat(frames, ignore_index=True)
    log(f"stacking: every combination of base settings ({feats})")
    return C.checkpoint(cfg, f"rb_stackgrid_{feats}", go, stack_grid, stack_grid_chunk, _auc_cols, part_run, fit_predict,
                        extra=[cfg["grouped"]["library_defaults"]])


# ---------------------------------------------------------------------------
# Subject-clustered bootstrap for many scores at once (same resamples as pdv_common.cluster_bootstrap)
# ---------------------------------------------------------------------------
class Boot:
    def __init__(self, y: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        uniq, inv = np.unique(groups, return_inverse=True)
        W = np.array([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv] for _ in range(n_boot)], float)
        self.pos, self.neg = y == 1, y == 0
        ok = (W[:, self.pos].sum(1) > 0) & (W[:, self.neg].sum(1) > 0)
        self.wp, self.wn = W[ok][:, self.pos], W[ok][:, self.neg]
        self.n = int(ok.sum())

    def __call__(self, s: np.ndarray) -> np.ndarray:
        """First entry: AUC on the full corpus. Then one AUC per resample."""
        a, b = s[self.pos][:, None], s[self.neg][None, :]
        K = (a > b) + .5 * (a == b)
        d = ((self.wp @ K) * self.wn).sum(1) / (self.wp.sum(1) * self.wn.sum(1))
        return np.r_[K.mean(), d]


def summarise(v: np.ndarray) -> Dict[str, float]:
    """v[0] = estimate, v[1:] = bootstrap draws."""
    return {"estimate": v[0], "ci_lo": np.percentile(v[1:], 2.5), "ci_hi": np.percentile(v[1:], 97.5)}


def holm(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p, kind="stable")
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty(len(p))
    out[o] = adj
    return out


# ---------------------------------------------------------------------------
def run(cfg: dict, D: dict, row_hp: Dict[str, dict]) -> Dict[str, pd.DataFrame]:
    """row_hp: settings chosen by row-level tuning (13 features) for logreg and svm."""
    res = C.rp(cfg["paths"]["results_dir"])
    seeds = cfg["dann"]["seeds"]
    R = {k: learner_runs(cfg, D, k) for k in GP.BASE}
    A = aligned_runs(cfg, D)
    P13 = M.get_pack(cfg, D, "f13", "group")
    tuned = {k: P13["params"][k]["params"] for k in GP.BASE}
    td = pd.read_csv(res / "primary_dann_tuning.csv")
    tuned_dann = {t: td[td.selected & (td.target == tn)].iloc[0][["grl_final", "lr"]].astype(float).to_dict() for t, tn in TARGETS.items()}
    row_dann = {"grl_final": 1.0, "lr": float(cfg["dann"]["lr"])}

    log("stacking audit")
    checks, folds, meta = stacking_audit(cfg, D, R)
    SG = {f: stack_grid(cfg, D, R, f) for f in ("f18", "f13")}
    g18 = SG["f18"][SG["f18"].kind == "grid"]
    neg = lambda d: float((d[[f"coef_{k}" for k in STACKED]] < 0).all(axis=1).mean())
    sg = pd.DataFrame([{"features": f, "n_combinations": len(d), "share_all_three_weights_negative": neg(d),
                        "share_any_weight_positive": 1 - neg(d),
                        **{f"{c}_{q}": fn(d[c]) for c in d.columns if c.startswith("auc_") for q, fn in
                           (("median", np.median), ("min", np.min), ("max", np.max), ("share_below_0.5", lambda v: float((v < .5).mean())))}}
                       for f, d in ((f, s[s.kind == "grid"].dropna(axis=1, how="all")) for f, s in SG.items())])
    for d, n in ((checks, "checks"), (folds, "folds"), (meta, "meta"), (sg, "grid")):
        d.to_csv(res / f"stacking_audit_{n}.csv", index=False)

    log("bootstrap of every setting")
    S: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = {}   # (corpus, method, covariance) -> {setting: estimate + draws}
    for e, t in enumerate(TARGETS):
        B = Boot(D[t]["y"], D[t]["groups"], cfg["stats"]["n_boot"], cfg["seed"])
        for k in GP.BASE:
            S[(t, k, "")] = {h: B(p[e]) for h, p in R[k]["tgt"].items()}
        for m in ("coral", "cc_coral"):
            for c in (True, False):
                S[(t, m, "centred" if c else "uncentred")] = {h: B(p) for h, (p, _) in A[(m, t, c)].items()}
        S[(t, "dann", "")] = {hk(h): np.mean([B(dann_job(cfg, D, (t, h, sd))) for sd in seeds], axis=0) for h in settings(cfg, "dann")}
        S[(t, "net", "")] = {hk({"lr": lr}): np.mean([B(net_run(cfg, D, lr, sd)[t]) for sd in seeds], axis=0)
                             for lr in sorted({h["lr"] for h in settings(cfg, "dann")})}
    pd.DataFrame([{"corpus": tn, "lr": tuned_dann[t]["lr"], "seeds_averaged": len(seeds), **pd.DataFrame(
        [C.metrics(D[t]["y"], net_run(cfg, D, tuned_dann[t]["lr"], sd)[t]) for sd in seeds])[["acc", "f1", "auc", "sens", "spec", "bal"]].mean().to_dict()}
        for t, tn in TARGETS.items()]).to_csv(res / "robust_source_only_metrics.csv", index=False)
    corr = [r for d in A.values() for _, r in d.values()]
    log(f"  SVM probability vs margin on aligned data: smallest correlation {min(corr):.3f}")

    # one row per setting
    per, summ = [], []
    chosen = {"logreg": tuned["logreg"], "svm": tuned["svm"], "rf": tuned["rf"], "xgb": tuned["xgb"], "coral": tuned["svm"], "cc_coral": tuned["svm"]}
    base = lambda m: "svm" if m in ("coral", "cc_coral") else m

    def record(method: str, corpus: str, cov: str, vals: Dict[str, float], dflt: float, tuned_v: float, n_seeds: int = 1) -> None:
        v = np.array(list(vals.values()))
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        summ.append({"method": method, "corpus": corpus, "covariance": cov, "n_settings": len(v), "median": q2, "q1": q1, "q3": q3,
                     "min": v.min(), "max": v.max(), "at_defaults": dflt, "at_grouped_tuning": tuned_v,
                     "share_settings_above_0.5": float((v > .5).mean()), "seeds_averaged": n_seeds})
        per.extend({"method": method, "corpus": corpus, "covariance": cov, "setting": h, "auc": a} for h, a in vals.items())
    in_grid = lambda key: {hk(h) for h in grid_hps(cfg, key)}
    for (t, m, cov), d in S.items():
        if m == "net":
            hp_t, hp_d, G = hk({"lr": tuned_dann[t]["lr"]}), hk({"lr": default_hp(cfg, "dann")["lr"]}), {hk({"lr": h["lr"]}) for h in grid_hps(cfg, "dann")}
        elif m == "dann":
            hp_t, hp_d, G = hk(tuned_dann[t]), hk(default_hp(cfg, "dann")), in_grid("dann")
        else:
            hp_t, hp_d, G = hk(chosen[m]), hk(default_hp(cfg, base(m))), in_grid(base(m))
        record(m, TARGETS[t], cov, {h: v[0] for h, v in d.items() if h in G}, d[hp_d][0], d[hp_t][0], len(seeds) if m in ("dann", "net") else 1)
    nested = pd.read_csv(C.rp(cfg["paths"]["tables_dir"]) / "primary_table4_groupkfold.csv").set_index("Learner")
    P18 = M.get_pack(cfg, D, "f18", "group")
    for k in GP.BASE:
        G, dk = in_grid(k), hk(default_hp(cfg, k))
        v = {h: float(np.mean(a)) for h, a in R[k]["gkf"].items()}
        record(k, "UCI held-out patients", "", {h: a for h, a in v.items() if h in G}, v[dk], float(nested.loc[C.LABELS[k], "GroupKFold AUC"]))
        v = {h: float(roc_auc_score(D["y"][D["te"]], p[0])) for h, p in R[k]["ran"].items()}
        record(k, "UCI random split", "", {h: a for h, a in v.items() if h in G}, v[dk], v[hk(P18["params"][k]["params"])])
    rep = meta[meta.variant.str.startswith("as reported")].set_index("features")
    for f, cols in (("f18", {"ran": "UCI random split"}), ("f13", TARGETS)):
        d = SG[f]
        for c, name in cols.items():
            g = d[d.kind == "grid"][f"auc_{c}"].values
            n0 = len(per)
            record("stack", name, "", {str(i): a for i, a in enumerate(g)}, float(d[d.kind == "default"][f"auc_{c}"].iloc[0]), float(rep.loc[f, f"auc_{c}"]))
            del per[n0:]   # 15,552 rows; summarised only
    order = {m: i for i, m in enumerate(C.MODEL_KEYS + ["net", "coral", "cc_coral", "dann"])}
    summ_df = pd.DataFrame(summ)
    summ_df = summ_df.iloc[np.lexsort((summ_df.method.map(order), summ_df.corpus.map(
        {"UCI random split": 0, "UCI held-out patients": 1, "Sakar": 2, "Oxford": 3})))].reset_index(drop=True)
    summ_df.to_csv(res / "robust_grid_summary.csv", index=False)
    pd.DataFrame(per).to_csv(res / "robust_grid_settings.csv", index=False)

    log("same learner, with and without adaptation")

    def pick(t: str, m: str, cov: str, protocol: str) -> np.ndarray:
        d = S[(t, m, cov)]
        if m in ("dann", "net"):
            if protocol == "median":
                keys = {hk(h) for h in grid_hps(cfg, "dann")} if m == "dann" else {hk({"lr": h["lr"]}) for h in grid_hps(cfg, "dann")}
                return np.median([v for h, v in d.items() if h in keys], axis=0)
            hp = {"row": row_dann, "grouped": tuned_dann[t], "defaults": default_hp(cfg, "dann")}[protocol]
            return d[hk(hp if m == "dann" else {"lr": hp["lr"]})]
        if protocol == "median":
            G = in_grid(base(m))
            return np.median([v for h, v in d.items() if h in G], axis=0)
        hp = {"row": row_hp.get(base(m)), "grouped": chosen.get(m), "defaults": default_hp(cfg, base(m))}[protocol]
        return d[hk(hp)]

    def paired(t: str, a: str, b: str, cov: str) -> np.ndarray:
        """Difference a - b setting by setting over the grid."""
        A_, B_ = S[(t, a, cov)], S[(t, b, "")]
        if a == "dann":
            return np.array([A_[hk(h)] - B_[hk({"lr": h["lr"]})] for h in grid_hps(cfg, "dann")])
        return np.array([A_[hk(h)] - B_[hk(h)] for h in grid_hps(cfg, "svm")])

    names = {"row": "row-level tuning", "grouped": "patient-grouped tuning (primary)", "defaults": "library defaults", "median": "grid median"}
    rows = []
    for cov in ("centred", "uncentred"):
        for pr, prn in names.items():
            for t, tn in TARGETS.items():
                for a, b in SAME_LEARNER:
                    if a == "dann" and cov == "uncentred":
                        continue
                    va, vb = pick(t, a, "" if a == "dann" else cov, pr), pick(t, b, "", pr)
                    d = summarise(va - vb)
                    pd_ = paired(t, a, b, "" if a == "dann" else cov)
                    rows.append({"protocol": prn, "covariance": "" if a == "dann" else cov, "corpus": tn, "adapted": a, "same_learner_unadapted": b,
                                 "auc_adapted": va[0], "auc_unadapted": vb[0], "delta_auc": d["estimate"], "cboot_ci_lo": d["ci_lo"],
                                 "cboot_ci_hi": d["ci_hi"], "cboot_p": C.boot_p_two_sided((va - vb)[1:]), "n_boot_valid": len(va) - 1,
                                 "grid_settings": len(pd_), "grid_settings_with_gain": int((pd_[:, 0] > 0).sum()),
                                 "median_paired_delta": float(np.median(pd_[:, 0])), "q1_paired_delta": float(np.percentile(pd_[:, 0], 25)),
                                 "q3_paired_delta": float(np.percentile(pd_[:, 0], 75))})
    T = pd.DataFrame(rows)
    main = (T.protocol == names["grouped"]) & (T.covariance != "uncentred")
    T.insert(0, "role", np.where(main, "main family (Holm)", "robustness"))
    T["holm_p"] = np.nan
    T.loc[main, "holm_p"] = holm(T.loc[main, "cboot_p"])
    T = pd.concat([T[main], T[~main]], ignore_index=True)
    T.to_csv(res / "robust_same_learner.csv", index=False)

    log("single DANN settings; logistic regression at its defaults against the adapted methods")
    rows = []
    for t, tn in TARGETS.items():
        for h in grid_hps(cfg, "dann"):
            va, vb = S[(t, "dann", "")][hk(h)], S[(t, "net", "")][hk({"lr": h["lr"]})]
            d = summarise(va - vb)
            rows.append({"corpus": tn, **h, "auc_dann": va[0], "auc_source_only": vb[0], "delta_auc": d["estimate"], "cboot_ci_lo": d["ci_lo"],
                         "cboot_ci_hi": d["ci_hi"], "cboot_p_uncorrected": C.boot_p_two_sided((va - vb)[1:]), "seeds_averaged": len(seeds)})
    pd.DataFrame(rows).to_csv(res / "robust_dann_settings.csv", index=False)
    rows = []
    for t, tn in TARGETS.items():
        va = pick(t, "logreg", "", "defaults")
        for m, pr in [(m, pr) for pr in ("grouped", "defaults", "median", "row") for m in ("coral", "cc_coral", "dann")]:
            vb = pick(t, m, "" if m == "dann" else "centred", pr)
            d = summarise(va - vb)
            rows.append({"corpus": tn, "model_a": "logreg at library defaults", "model_b": m, "settings_b": names[pr], "auc_a": va[0], "auc_b": vb[0],
                         "delta_auc": d["estimate"], "cboot_ci_lo": d["ci_lo"], "cboot_ci_hi": d["ci_hi"], "cboot_p_uncorrected": C.boot_p_two_sided((va - vb)[1:])})
    pd.DataFrame(rows).to_csv(res / "robust_logreg_default.csv", index=False)

    log("fragility table")
    frag = []
    for t, tn in TARGETS.items():
        for claim, m, b in (("CC-CORAL gain over the same SVM", "cc_coral", "svm"), ("CORAL AUC", "coral", None), ("LogReg AUC", "logreg", None)):
            cov = "" if m == "logreg" else "centred"
            for col, pr, cv in (("row-level tuning", "row", cov), ("grouped tuning, centred (primary)", "grouped", cov), ("library defaults", "defaults", cov),
                                ("grid median", "median", cov), ("grouped tuning, uncentred", "grouped", "uncentred")):
                if m == "logreg" and cv == "uncentred":
                    continue
                v = pick(t, m, cv, pr) - (pick(t, b, "", pr) if b else 0)
                d = summarise(v)
                frag.append({"claim": claim, "corpus": tn, "condition": col, "value": d["estimate"], "cboot_ci_lo": d["ci_lo"], "cboot_ci_hi": d["ci_hi"],
                             "cboot_p": C.boot_p_two_sided(v[1:]) if b else np.nan})
    F = pd.DataFrame(frag)
    F.to_csv(res / "robust_fragility.csv", index=False)
    wide = F.assign(cell=[f"{v:+.3f} (p={p:.3f})" if np.isfinite(p) else f"{v:.3f}" for v, p in zip(F.value, F.cboot_p)]).pivot(
        index=["claim", "corpus"], columns="condition", values="cell").reindex(columns=list(dict.fromkeys(F.condition))).fillna("n/a").reset_index()
    wide = wide.sort_values(["claim", "corpus"], ascending=[True, False], key=lambda s: s.map(
        {"CC-CORAL gain over the same SVM": 0, "CORAL AUC": 1, "LogReg AUC": 2}).fillna(s.map({"Sakar": 1, "Oxford": 0}))).reset_index(drop=True)
    C.write_table(wide, "robust_fragility", cfg, "Main claims under each choice of settings.", "tab:fragility")
    return {"checks": checks, "folds": folds, "meta": meta, "stack_grid": sg, "summary": summ_df, "tests": T, "fragility": wide}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=GP.BASE + ["coral", "dann", "stack", "tables"], required=True,
                    help="fill the checkpoints of one part; tables = write every CSV of this script from the checkpoints")
    ap.add_argument("--part", default="0/1", help="with dann, stack: i/n = every n-th job, from i")
    a = ap.parse_args()
    cfg = C.load_config()
    C.set_seeds(cfg["seed"])
    D = M.load_all(cfg)
    i, n = map(int, a.part.split("/"))
    if a.only == "tables":
        P = M.get_pack(cfg, D, "f13", "strat")["params"]
        run(cfg, D, {k: P[k]["params"] for k in ("logreg", "svm")})
        return 0
    if a.only in GP.BASE:
        learner_runs(cfg, D, a.only)
    elif a.only == "coral":
        aligned_runs(cfg, D)
    else:
        jobs, fn = (dann_jobs(cfg), dann_job) if a.only == "dann" else (stack_jobs(cfg), stack_job)
        for j in jobs[i::n]:
            fn(cfg, D, j)
            log(f"  done {j}")
    log(f"part '{a.only}' {a.part} checkpointed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
