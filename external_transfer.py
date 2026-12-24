#!/usr/bin/env python
"""Transfer between the two external corpora, next to transfer from UCI.

  Oxford -> Sakar vs UCI -> Sakar, and Sakar -> Oxford vs UCI -> Oxford.
  Unadapted logistic regression and SVM at the library defaults of config.yaml, 13 shared features, scaler fitted on the source.
  Oxford and Sakar are used whole when they are the source; UCI is its training partition, as in every other cross-corpus result.
  Subject-clustered bootstrap over the speakers of the target corpus; both sources are scored on the same resamples.

Target labels are used for scoring only. Writes results/external_transfer.csv and results/external_transfer_checks.csv.
Run standalone (python external_transfer.py, a few seconds) or via make_all.py.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import grouped_protocol as GP
import make_all as M
import pdv_common as C
import robustness as RB

warnings.filterwarnings("ignore")

LEARNERS = ["logreg", "svm"]
SOURCES = {"sak": ["uci", "oxf"], "oxf": ["uci", "sak"]}   # target -> sources, UCI first
NAMES = dict(GP.TARGETS, uci="UCI")


def source(cfg: dict, D: Dict[str, Any], key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if key == "uci":
        tr = D["tr"]
        return D["uci"][cfg["features"]["f13"]].values[tr], D["y"][tr], D["g"][tr]
    return D[key]["X"], D[key]["y"], D[key]["groups"]


def run(cfg: dict, D: Dict[str, Any]) -> pd.DataFrame:
    res = C.rp(cfg["paths"]["results_dir"])
    seed, rows, checks = cfg["seed"], [], []
    ref = pd.read_csv(res / "robust_grid_summary.csv").query("method in @LEARNERS").set_index(["method", "corpus"]).at_defaults
    assert ref.index.is_unique
    for t, srcs in SOURCES.items():
        yt = D[t]["y"]
        B = RB.Boot(yt, D[t]["groups"], cfg["stats"]["n_boot"], seed)
        for k in LEARNERS:
            draws: Dict[str, np.ndarray] = {}
            for s in srcs:
                Xs, ys, gs = source(cfg, D, s)
                sc = StandardScaler().fit(Xs)
                hp = RB.default_hp(cfg, k)
                est = C.make_estimator(k, seed, scaled=True).set_params(**hp).fit(sc.transform(Xs), ys)
                Xt = sc.transform(D[t]["X"])
                p, m = est.predict_proba(Xt)[:, 1], est.decision_function(Xt)
                draws[s] = v = B(p)
                r = RB.summarise(v)
                rows.append({"target": NAMES[t], "learner": k, "source": NAMES[s], "source_rows": len(ys), "source_subjects": len(np.unique(gs)),
                             "source_positive_rate": float(ys.mean()), "auc": r["estimate"], "cboot_ci_lo": r["ci_lo"], "cboot_ci_hi": r["ci_hi"],
                             "n_boot_valid": B.n})
                checks.append({"target": NAMES[t], "learner": k, "source": NAMES[s], "auc_probability": roc_auc_score(yt, p), "auc_margin": roc_auc_score(yt, m),
                               "difference_to_grid_table": float(v[0] - ref.loc[(k, NAMES[t])]) if s == "uci" else np.nan})
                if s == "uci" and abs(checks[-1]["difference_to_grid_table"]) > 1e-9:
                    raise RuntimeError(f"UCI -> {NAMES[t]}, {k}: differs from robust_grid_summary.csv")
            d = draws[srcs[1]] - draws["uci"]
            r = RB.summarise(d)
            rows[-1].update({"delta_vs_uci": r["estimate"], "delta_ci_lo": r["ci_lo"], "delta_ci_hi": r["ci_hi"], "delta_p": C.boot_p_two_sided(d[1:])})
    T = pd.DataFrame(rows)
    has = T.delta_p.notna()
    T.loc[has, "delta_holm_p"] = RB.holm(T.loc[has, "delta_p"])
    T.to_csv(res / "external_transfer.csv", index=False)
    pd.DataFrame(checks).to_csv(res / "external_transfer_checks.csv", index=False)
    return T


def main() -> int:
    cfg = C.load_config()
    C.set_seeds(cfg["seed"])
    print(run(cfg, M.load_all(cfg)).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
