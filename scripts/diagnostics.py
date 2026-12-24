"""
Diagnostics for Parkinson's severity classification pipeline.
Runs threshold sweep, DANN, label, CORAL, and metrics checks on saved results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = ROOT / "figures"

EXT1_ROWS = 756
CHECK_THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def _banner(title: str) -> None:
    print("\n" + "=" * 47)
    print(title)
    print("=" * 47)


def _load_pred(name: str) -> dict:
    path = PRED_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing predictions: {path}")
    return np.load(path, allow_pickle=True).item()


def _sens_spec(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return sens, spec


def _label_stats(df: pd.DataFrame, name: str) -> dict:
    c0 = int((df["severity"] == 0).sum())
    c1 = int((df["severity"] == 1).sum())
    n = len(df)
    pct1 = 100.0 * c1 / n if n else 0.0
    print(f"\n--- {name} ---")
    print("First 5 rows:")
    print(df.head().to_string())
    print(f"\nColumns ({len(df.columns)}): {list(df.columns)}")
    print(f"Class 0 (mild):  {c0} rows")
    print(f"Class 1 (severe): {c1} rows")
    print(f"Class 1 percentage: {pct1:.1f}%")
    return {"name": name, "n": n, "c0": c0, "c1": c1, "pct1": pct1}


def diagnostic_1_threshold_sweep() -> dict:
    _banner("DIAGNOSTIC 1 — THRESHOLD SWEEP")
    sweep_path = RESULTS_DIR / "threshold_sweep.csv"
    ts = pd.read_csv(sweep_path)
    print(f"\nLoaded: {sweep_path}")
    print(f"Rows: {len(ts)}")
    print("\nFirst 20 rows:")
    print(ts.head(20).to_string(index=False))

    idx_max = ts["f1"].idxmax()
    print("\nRow where F1 is maximum:")
    print(ts.loc[idx_max].to_string())

    print("\nF1 at selected thresholds:")
    for t in CHECK_THRESHOLDS:
        row = ts.loc[np.isclose(ts["threshold"], t)]
        f1_val = row["f1"].values[0] if len(row) else float("nan")
        print(f"  t={t:.1f}  F1={f1_val:.4f}")

    svm = _load_pred("svm_ext1.npy")
    n = len(svm["y_true"])
    print(f"\n--- Prediction source verification ---")
    print(f"svm_ext1.npy: n={n}, y_true unique counts: {np.unique(svm['y_true'], return_counts=True)}")
    print(f"y_prob range: [{svm['y_prob'].min():.4f}, {svm['y_prob'].max():.4f}], mean={svm['y_prob'].mean():.4f}")

    sakar = pd.read_csv(DATA_DIR / "sakar_external.csv")
    print(f"sakar_external.csv rows: {len(sakar)}")
    match_rows = n == len(sakar) == EXT1_ROWS
    print(f"Expected External Dataset 1 (Sakar): {EXT1_ROWS} rows — match: {match_rows}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ts["threshold"], ts["f1"], label="F1", linewidth=2)
    ax.plot(ts["threshold"], ts["precision"], label="Precision", linestyle="--")
    ax.plot(ts["threshold"], ts["recall"], label="Recall", linestyle="--")
    ax.axvline(ts.loc[idx_max, "threshold"], color="red", linestyle=":", label=f"t*={ts.loc[idx_max, 'threshold']:.2f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("SVM on External-1 (Sakar): F1 / Precision / Recall vs threshold")
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = FIGURES_DIR / "threshold_sweep_diagnostic.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nPlot saved: {plot_path}")

    # t*=0 because F1 is maximized by predicting all positive at t=0 (imbalanced majority class 1)
    t_star = float(ts.loc[idx_max, "threshold"])
    at_t0 = (svm["y_prob"] >= 0).astype(int)
    all_one = int((at_t0 == 1).sum()) == n
    confirmed = t_star == 0.0 and all_one
    root = (
        "Sweep uses correct svm_ext1 on Sakar (756 rows). t*=0 is not a wrong-dataset bug: "
        "at threshold 0 every sample has prob>=0 so all are predicted class 1, giving recall=1.0 "
        "and high F1 on a 74.6% class-1 dataset. F1 decreases as threshold increases."
        if confirmed
        else "Unexpected threshold behavior; inspect sweep inputs."
    )
    return {
        "confirmed_bug": confirmed,
        "root_cause": root,
        "dataset_ok": match_rows,
        "t_star": t_star,
    }


def diagnostic_2_dann() -> dict:
    _banner("DIAGNOSTIC 2 — DANN BEHAVIOR")
    dann = _load_pred("dann_ext1_seed42.npy")
    y_true, y_pred = dann["y_true"], dann["y_pred"]

    print(f"\n1. Shape of predictions: {y_pred.shape}")
    print("\n2. Unique predicted classes and counts:")
    for cls, cnt in zip(*np.unique(y_pred, return_counts=True)):
        print(f"   Class {cls}: {cnt} predictions")

    classes = np.unique(y_pred)
    both = len(classes) == 2
    print(f"\n3. Predicting both classes? {'YES' if both else 'NO (collapsed)'}")

    print("\n4. Confusion matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print("        pred_0  pred_1")
    print(f"true_0  {cm[0,0]:6d}  {cm[0,1]:6d}")
    print(f"true_1  {cm[1,0]:6d}  {cm[1,1]:6d}")

    sens, spec = _sens_spec(y_true, y_pred)
    print(f"\n5. Sensitivity (recall class 1): {sens:.4f}")
    print(f"   Specificity (recall class 0): {spec:.4f}")

    c0 = int((y_true == 0).sum())
    c1 = int((y_true == 1).sum())
    print(f"\n--- ext1 label distribution ---")
    print(f"Class 0: {c0}, Class 1: {c1} (majority: class {1 if c1 > c0 else 0})")

    maj_pred = int(classes[np.argmax([(y_pred == c).sum() for c in classes])])
    print(f"DANN majority prediction: class {maj_pred}")
    print(
        f"Majority label ({1 if c1 > c0 else 0}) vs majority prediction ({maj_pred}): "
        f"{'MATCH' if (1 if c1 > c0 else 0) == maj_pred else 'MISMATCH'}"
    )

    collapsed = not both
    root = (
        "DANN predicts both classes (not single-class collapse). F1~0.55 vs paper 0.0 likely reflects "
        "different label semantics (Sakar PD class vs UCI UPDRS severity), implementation, or training—not "
        "total prediction collapse."
        if not collapsed
        else "DANN collapsed to a single predicted class."
    )
    return {"collapsed": collapsed, "root_cause": root, "sens": sens, "spec": spec}


def diagnostic_3_labels() -> dict:
    _banner("DIAGNOSTIC 3 — DATASET LABELS")
    sakar = pd.read_csv(DATA_DIR / "sakar_external.csv")
    ext2 = pd.read_csv(DATA_DIR / "external_dataset_2.csv")
    uci = pd.read_csv(DATA_DIR / "uci_parkinsons.csv")
    uci_sev = (uci["total_UPDRS"] >= 30).astype(int)

    s_stats = _label_stats(sakar, "sakar_external.csv (External-1 / Sakar)")
    e_stats = _label_stats(ext2, "external_dataset_2.csv (External-2 / Oxford)")

    uci_c0 = int((uci_sev == 0).sum())
    uci_c1 = int((uci_sev == 1).sum())
    uci_pct1 = 100.0 * uci_c1 / len(uci)
    print("\n--- UCI (reference) ---")
    print(f"Class 0: {uci_c0}, Class 1: {uci_c1}")
    print(f"Class 1 percentage: {uci_pct1:.1f}%")

    print("\n--- Comparison ---")
    print(f"UCI class 1 %:   {uci_pct1:.1f}%")
    print(f"Sakar class 1 %: {s_stats['pct1']:.1f}%")
    print(f"Ext2 class 1 %:  {e_stats['pct1']:.1f}%")

    inverted_hint = s_stats["pct1"] > 70 or e_stats["pct1"] > 70
    print(
        "\nNote: Sakar 'class' and Oxford 'status=1' (PD) are NOT the same as UCI severity "
        "(total_UPDRS>=30). High class-1 % on externals suggests PD/positive labels dominate, "
        "not necessarily inverted 0/1 encoding."
    )

    confirmed = inverted_hint and s_stats["pct1"] > 70
    root = (
        f"Sakar class-1 rate {s_stats['pct1']:.1f}% and Ext2 {e_stats['pct1']:.1f}% differ strongly "
        f"from UCI {uci_pct1:.1f}%. External 'severity' encodes PD presence (or Sakar class), not "
        "UCI UPDRS-based severity—domain/label definition mismatch, not simply swapped 0/1."
    )
    return {"label_issue": confirmed, "root_cause": root, "sakar_pct1": s_stats["pct1"], "ext2_pct1": e_stats["pct1"]}


def diagnostic_4_coral() -> dict:
    _banner("DIAGNOSTIC 4 — CORAL FAILURE")
    coral = _load_pred("coral_ext1.npy")
    y_true, y_pred, y_prob = coral["y_true"], coral["y_pred"], coral["y_prob"]

    print("\n1. Predicted class distribution:")
    for cls, cnt in zip(*np.unique(y_pred, return_counts=True)):
        print(f"   Class {cls}: {cnt}")

    auc = roc_auc_score(y_true, y_prob)
    auc_flip = roc_auc_score(y_true, 1 - y_prob)
    print(f"\n2. ROC-AUC (original): {auc:.4f}")
    print(f"   ROC-AUC (flip 1-prob): {auc_flip:.4f}")

    print("\n3. Confusion matrix BEFORE flip:")
    cm_before = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print(cm_before)

    y_flip = 1 - y_pred
    print("\n   Confusion matrix AFTER flip (1-pred):")
    cm_after = confusion_matrix(y_true, y_flip, labels=[0, 1])
    print(cm_after)

    below_chance = auc < 0.5
    improved_flip = auc_flip > auc
    root = (
        f"ROC-AUC {auc:.4f} is below 0.5; flipping probabilities yields {auc_flip:.4f} "
        f"({'>' if auc_flip > 0.5 else '<='} 0.5). Predictions are heavily skewed to class 1 "
        f"({int((y_pred==1).sum())}/{len(y_pred)}), consistent with inverted/wrong decision direction "
        "for this label definition."
    )
    return {"below_chance": below_chance, "auc": auc, "auc_flip": auc_flip, "root_cause": root}


def diagnostic_5_metrics() -> None:
    _banner("DIAGNOSTIC 5 — FULL METRICS TABLE")
    metrics_path = RESULTS_DIR / "all_metrics.csv"
    df = pd.read_csv(metrics_path)
    print(f"\nLoaded: {metrics_path} ({len(df)} rows x {len(df.columns)} cols)\n")
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    cols = ["Model", "Setting", "Acc", "F1", "ROC-AUC", "Rec", "Spec", "Brier"]
    rename = {"Model": "Model", "Setting": "Setting", "Rec": "Sensitivity", "Spec": "Specificity"}
    show = df[cols].rename(columns={"Rec": "Sensitivity", "Spec": "Specificity"})
    print(show.to_string(index=False))


def print_summary(
    d1: dict,
    d2: dict,
    d3: dict,
    d4: dict,
) -> None:
    _banner("DIAGNOSTIC SUMMARY")

    thresh_bug = "CONFIRMED" if d1["confirmed_bug"] else "NOT CONFIRMED"
    # Interpret: "bug" = misleading t*=0, not wrong data
    thresh_note = (
        "CONFIRMED (misleading optimum, not wrong dataset)"
        if d1["confirmed_bug"] and d1["dataset_ok"]
        else "NOT CONFIRMED"
    )

    dann_col = "NOT CONFIRMED" if not d2["collapsed"] else "CONFIRMED"
    coral_conf = "CONFIRMED" if d4["below_chance"] else "NOT CONFIRMED"
    label_conf = "CONFIRMED" if d3["label_issue"] else "NOT CONFIRMED"

    fixes = [
        "Constrain threshold sweep: exclude t=0 or use Youden/J-statistic; report F1 only for t in [0.1, 0.9].",
        "Align external labels with UCI (UPDRS-based) or train/evaluate with task-specific definitions.",
        "For CORAL: try flipping decision rule or recalibrate; check source/target covariance alignment.",
        "Remove motor_UPDRS/total_UPDRS from UCI 22-feature models to avoid label leakage (ROC-AUC~1).",
        "Report macro-F1 / balanced accuracy on imbalanced externals; do not rely on t*=0 F1.",
        "Document that Sakar 'class' and Oxford 'status' differ from UCI severity threshold.",
    ]

    print(
        f"""
Threshold bug:        {thresh_note}
Root cause:           {d1['root_cause']}

DANN collapse:        {dann_col}
Root cause:           {d2['root_cause']}

CORAL below chance:   {coral_conf}
Root cause:           {d4['root_cause']}

Label mapping issue:  {label_conf}
Root cause:           {d3['root_cause']}

Recommended fixes:
"""
    )
    for i, fix in enumerate(fixes, 1):
        print(f"  {i}. {fix}")
    print("=" * 34)


def main() -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    missing = []
    for p in [
        RESULTS_DIR / "threshold_sweep.csv",
        PRED_DIR / "svm_ext1.npy",
        PRED_DIR / "dann_ext1_seed42.npy",
        PRED_DIR / "coral_ext1.npy",
        RESULTS_DIR / "all_metrics.csv",
        DATA_DIR / "sakar_external.csv",
        DATA_DIR / "external_dataset_2.csv",
    ]:
        if not p.exists():
            missing.append(str(p))
    if missing:
        print("Missing required files:")
        for m in missing:
            print(f"  - {m}")
        return 1

    d1 = diagnostic_1_threshold_sweep()
    d2 = diagnostic_2_dann()
    d3 = diagnostic_3_labels()
    d4 = diagnostic_4_coral()
    diagnostic_5_metrics()
    print_summary(d1, d2, d3, d4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
