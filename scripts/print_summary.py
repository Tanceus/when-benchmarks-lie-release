"""
Print and save a human-readable summary of fixed pipeline results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "fixed"
METRICS_PATH = RESULTS_DIR / "all_metrics_fixed.csv"
GKF_PATH = RESULTS_DIR / "groupkfold_results.csv"
THRESH_PATH = RESULTS_DIR / "threshold_sweep.csv"
DANN_HP_PATH = RESULTS_DIR / "dann_hyperparameters.json"
OUT_PATH = RESULTS_DIR / "summary_report.txt"

DANN_SEEDS = [42, 123, 456]


class ReportWriter:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def writeln(self, text: str = "") -> None:
        self.lines.append(text)
        print(text)

    def section(self, title: str) -> None:
        bar = "=" * 72
        self.writeln(f"\n{bar}")
        self.writeln(title)
        self.writeln(bar)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def _fmt_table(df: pd.DataFrame, float_cols: list[str] | None = None) -> str:
    out = df.copy()
    if float_cols is None:
        float_cols = [c for c in out.columns if out[c].dtype in (np.float64, float)]
    for c in float_cols:
        if c in out.columns:
            out[c] = out[c].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "")
    return out.to_string(index=False)


def print_full_metrics(r: ReportWriter, metrics: pd.DataFrame) -> None:
    r.section("ALL METRICS (results/fixed/all_metrics_fixed.csv)")
    r.writeln(_fmt_table(metrics))


def print_groupkfold(r: ReportWriter, gkf: pd.DataFrame) -> None:
    r.section("GROUPKFOLD (18-feat, patient-level)")
    r.writeln(_fmt_table(gkf))


def print_threshold_top10(r: ReportWriter, thresh: pd.DataFrame) -> None:
    r.section("THRESHOLD SWEEP — top 10 F1 (t in [0.10, 0.90])")
    mask = (thresh["threshold"] >= 0.10) & (thresh["threshold"] <= 0.90)
    sub = thresh.loc[mask].nlargest(10, "f1").sort_values("f1", ascending=False)
    r.writeln(_fmt_table(sub, ["threshold", "precision", "recall", "f1", "youden_j"]))


def print_dann_hyperparameters(r: ReportWriter, hp: dict) -> None:
    r.section("DANN HYPERPARAMETERS (results/fixed/dann_hyperparameters.json)")
    r.writeln(json.dumps(hp, indent=2))


def _dann_rows(metrics: pd.DataFrame, ext: str) -> pd.DataFrame:
    """ext: 'ext1' or 'ext2' — matches ext1_seed42, ext2_seed123, etc."""
    pattern = f"^{ext}_seed"
    mask = (metrics["Model"] == "dann") & metrics["Setting"].str.match(pattern, na=False)
    rows = metrics.loc[mask].copy()
    rows["seed"] = rows["Setting"].str.extract(r"seed(\d+)", expand=False).astype(int)
    return rows.sort_values("seed")


def print_dann_summary(r: ReportWriter, metrics: pd.DataFrame) -> None:
    r.section("DANN — per seed (ext1_detection & ext2_detection)")

    cols = ["seed", "Acc", "F1", "Rec", "Spec", "Bal_Acc"]
    rename = {"Rec": "Sensitivity", "Spec": "Specificity", "Bal_Acc": "Balanced_Acc"}

    for ext_label, ext_key in [("External-1 (detection)", "ext1"), ("External-2 (detection)", "ext2")]:
        r.writeln(f"\n--- {ext_label} ---")
        sub = _dann_rows(metrics, ext_key)
        if sub.empty:
            r.writeln("  (no rows found)")
            continue

        show = sub[cols].rename(columns=rename)
        r.writeln(_fmt_table(show, ["Acc", "F1", "Sensitivity", "Specificity", "Balanced_Acc"]))

        r.writeln("\n  Mean / Std across seeds:")
        for metric, label in [
            ("Acc", "Acc"),
            ("F1", "F1"),
            ("Rec", "Sensitivity"),
            ("Spec", "Specificity"),
            ("Bal_Acc", "Balanced_Acc"),
        ]:
            vals = sub[metric].astype(float)
            r.writeln(f"    {label:14s}  mean={vals.mean():.4f}  std={vals.std(ddof=0):.4f}")


def print_brier_summary(r: ReportWriter, metrics: pd.DataFrame) -> None:
    r.section("BRIER SCORES & DEGRADATION")

    uci18 = metrics[metrics["Setting"] == "uci_18feat"].copy()
    ext1 = metrics[metrics["Setting"] == "ext1_detection"].copy()

    if uci18.empty or ext1.empty:
        r.writeln("  Missing uci_18feat or ext1_detection rows.")
        return

    best_uci = uci18.loc[uci18["ROC-AUC"].idxmax()]
    best_ext1 = ext1.loc[ext1["ROC-AUC"].idxmax()]

    uci_brier = float(best_uci["Brier"])
    ext1_brier = float(best_ext1["Brier"])
    deg = ext1_brier / uci_brier if uci_brier > 0 else float("nan")

    r.writeln(f"  UCI 18-feat best model:  {best_uci['Model']}  (ROC-AUC={best_uci['ROC-AUC']:.4f})")
    r.writeln(f"    Brier: {uci_brier:.4f}")
    r.writeln(f"  Ext1 detection best:     {best_ext1['Model']}  (ROC-AUC={best_ext1['ROC-AUC']:.4f})")
    r.writeln(f"    Brier: {ext1_brier:.4f}")
    r.writeln(f"  Degradation factor (ext1/uci Brier): {deg:.2f}x")


def main() -> int:
    r = ReportWriter()
    r.writeln("FIXED PIPELINE SUMMARY REPORT")
    r.writeln(f"Generated from: {RESULTS_DIR}")

    for path in [METRICS_PATH, GKF_PATH, THRESH_PATH, DANN_HP_PATH]:
        if not path.exists():
            print(f"ERROR: missing {path}", file=sys.stderr)
            return 1

    metrics = pd.read_csv(METRICS_PATH)
    gkf = pd.read_csv(GKF_PATH)
    thresh = pd.read_csv(THRESH_PATH)
    with open(DANN_HP_PATH, encoding="utf-8") as f:
        dann_hp = json.load(f)

    print_full_metrics(r, metrics)
    print_groupkfold(r, gkf)
    print_threshold_top10(r, thresh)
    print_dann_hyperparameters(r, dann_hp)
    print_dann_summary(r, metrics)
    print_brier_summary(r, metrics)

    r.writeln(f"\n{'=' * 72}")
    r.writeln(f"Report saved to: {OUT_PATH}")
    r.save(OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
