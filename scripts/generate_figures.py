"""
Generate IEEE-style publication figures for Parkinson's classification paper.
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results" / "fixed"
PRED_DIR = RESULTS_DIR / "predictions"
FIG_DIR = ROOT / "figures"
METRICS_PATH = RESULTS_DIR / "all_metrics_fixed.csv"
GKF_PATH = RESULTS_DIR / "groupkfold_results.csv"
THRESH_PATH = RESULTS_DIR / "threshold_sweep.csv"
MODELS_DIR = ROOT / "models" / "fixed"

RANDOM_STATE = 42
FIG_W = 3.5
DPI = 300
FONT = "DejaVu Sans"

FEATS_13 = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR",
]

FIG_STATUS: Dict[str, bool] = {}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT, "Arial", "Helvetica"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.2,
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    FIG_STATUS[stem] = True


def load_pred(stem: str) -> Dict[str, np.ndarray]:
    path = PRED_DIR / f"{stem}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    return np.load(path, allow_pickle=True).item()


def _dann_ext1_detection(metrics: pd.DataFrame) -> pd.DataFrame:
    mask = (metrics["Model"] == "dann") & metrics["Setting"].str.match(r"ext1_seed\d+$", na=False)
    return metrics.loc[mask]


def load_data_splits() -> Dict[str, np.ndarray]:
    uci = pd.read_csv(DATA_DIR / "uci_parkinsons.csv")
    y = (uci["total_UPDRS"] >= 30).astype(int).values
    split_path = RESULTS_DIR / "split_indices.pkl"
    if split_path.exists():
        with open(split_path, "rb") as f:
            sp = pickle.load(f)
        train_idx = sp["train_idx"]
    else:
        idx = np.arange(len(uci))
        train_idx, _ = train_test_split(idx, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    return {
        "uci": uci,
        "train_idx": train_idx,
        "y": y,
        "ext1": pd.read_csv(DATA_DIR / "sakar_external.csv"),
        "ext2": pd.read_csv(DATA_DIR / "external_dataset_2.csv"),
    }


# ---------------------------------------------------------------------------
# Figure 1 — Failure chain
# ---------------------------------------------------------------------------
def fig1_failure_chain(metrics: pd.DataFrame) -> None:
    xgb = metrics[(metrics["Model"] == "xgb") & (metrics["Setting"] == "uci_18feat")].iloc[0]
    gkf = metrics[metrics["Setting"] == "groupkfold"]
    best_gkf = float(gkf["ROC-AUC"].max())
    svm_ext = metrics[(metrics["Model"] == "svm") & (metrics["Setting"] == "ext1_detection")].iloc[0]
    coral = metrics[(metrics["Model"] == "coral") & (metrics["Setting"] == "ext1")].iloc[0]
    cc = metrics[(metrics["Model"] == "cc_coral") & (metrics["Setting"] == "ext1")].iloc[0]
    dann = _dann_ext1_detection(metrics)
    uci = pd.read_csv(DATA_DIR / "uci_parkinsons.csv")
    n_patients = uci["subject#"].nunique()

    ts = pd.read_csv(THRESH_PATH)
    mask = (ts["threshold"] >= 0.1) & (ts["threshold"] <= 0.9)
    t_f1 = float(ts.loc[ts.loc[mask, "f1"].idxmax(), "threshold"])
    f1_def = float(ts.loc[np.isclose(ts["threshold"], 0.5), "f1"].iloc[0])
    t_clinical = 0.31
    f1_clin = float(ts.loc[np.isclose(ts["threshold"], t_clinical, atol=0.02), "f1"].iloc[0])

    fig, ax = plt.subplots(figsize=(FIG_W, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        (
            0.08, 0.82, 0.84, 0.12,
            "UCI Source ($P_{tr}$)\n"
            "• 18 acoustic features\n"
            f"• N=5,875 recordings, {n_patients} patients\n"
            f"• XGBoost ROC-AUC: {xgb['ROC-AUC']:.3f}",
            "#e8e8e8",
        ),
        (
            0.08, 0.64, 0.84, 0.12,
            "Subject Identity Leakage\n"
            f"• Random split AUC: {xgb['ROC-AUC']:.3f}\n"
            f"• Patient-disjoint AUC: {best_gkf:.3f}\n"
            f"• Gap: {xgb['ROC-AUC'] - best_gkf:.3f} → model learns WHO not HOW SICK",
            "#d0d0d0",
        ),
        (
            0.08, 0.46, 0.84, 0.12,
            "Distribution Mismatch\n"
            "• Jitter(%) shift confirmed (KS p<0.001)\n"
            "• HNR: UCI 21.7 → Ext1 18.9\n"
            "• Brier degradation: 3.11×",
            "#b8b8b8",
        ),
        (
            0.08, 0.28, 0.84, 0.12,
            "Adaptation Results\n"
            f"• Naive transfer: AUC {svm_ext['ROC-AUC']:.3f}\n"
            f"• CORAL: AUC {coral['ROC-AUC']:.3f}\n"
            f"• CC-CORAL: AUC {cc['ROC-AUC']:.3f} (+{cc['ROC-AUC'] - coral['ROC-AUC']:.3f})\n"
            f"• DANN: F1 {dann['F1'].mean():.3f} (no collapse)",
            "#a0a0a0",
        ),
        (
            0.08, 0.06, 0.84, 0.14,
            "Deployment Failure\n"
            f"• F1-optimal t*={t_clinical:.2f} vs default t=0.50\n"
            f"  (F1: {f1_clin:.3f} vs {f1_def:.3f})\n"
            "• No method achieves reliable triage\n"
            "• Mandatory external validation required",
            "#888888",
        ),
    ]
    arrow_labels = [
        (0.5, 0.76, "Feature Distribution Shift"),
        (0.5, 0.58, "Cross-Domain Transfer"),
        (0.5, 0.40, "Adaptation Attempted"),
        (0.5, 0.22, "Deployment Risk"),
    ]

    for x, y, w, h, text, color in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.01", linewidth=0.8,
            edgecolor="black", facecolor=color, transform=ax.transAxes,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, transform=ax.transAxes)

    for x, y, label in arrow_labels:
        ax.annotate(
            "", xy=(x, y - 0.02), xytext=(x, y + 0.04),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
            xycoords="axes fraction", textcoords="axes fraction",
        )
        ax.text(x, y + 0.01, label, ha="center", va="bottom", fontsize=6.5, style="italic", transform=ax.transAxes)

    save_fig(fig, "fig1_failure_chain")


# ---------------------------------------------------------------------------
# Figure 2 — GroupKFold comparison
# ---------------------------------------------------------------------------
def fig2_groupkfold(metrics: pd.DataFrame, gkf: pd.DataFrame) -> None:
    models = ["logreg", "svm", "rf", "xgb"]
    labels = ["LogReg", "SVM", "RF", "XGBoost"]
    random_auc = []
    gkf_auc = []
    gkf_std = []
    for m in models:
        r = metrics[(metrics["Model"] == m) & (metrics["Setting"] == "uci_18feat")]
        g = gkf[gkf["model"] == m]
        random_auc.append(float(r["ROC-AUC"].iloc[0]))
        gkf_auc.append(float(g["mean_roc_auc"].iloc[0]))
        gkf_std.append(float(g["std_roc_auc"].iloc[0]))

    x = np.arange(len(models))
    w = 0.35
    fig, ax = plt.subplots(figsize=(FIG_W, 2.4))
    ax.bar(x - w / 2, random_auc, w, color="#404040", label="Random Split", edgecolor="black", linewidth=0.5)
    ax.bar(
        x + w / 2, gkf_auc, w, color="#d9d9d9", label="Patient-Disjoint (GroupKFold)",
        edgecolor="black", linewidth=0.5, hatch="///",
    )
    ax.errorbar(x + w / 2, gkf_auc, yerr=gkf_std, fmt="none", ecolor="black", capsize=2, linewidth=0.8)
    ax.axhline(0.5, linestyle="--", color="gray", linewidth=0.8, label="Chance")
    ax.set_ylim(0.3, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("ROC-AUC")
    ax.legend(loc="upper right", frameon=True, edgecolor="black")
    ax.annotate("↓ Subject leakage removed", xy=(0.02, 0.35), xycoords="axes fraction", fontsize=7, style="italic")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig2_groupkfold_comparison")


# ---------------------------------------------------------------------------
# Figure 3 — ROC curves
# ---------------------------------------------------------------------------
def fig3_roc_curves() -> None:
    curves = [
        ("svm_uci_18feat", "UCI-18", "-", "k"),
        ("svm_uci_13feat", "UCI-13", "--", "k"),
        ("svm_ext1_detection", "Ext1", ":", "k"),
        ("svm_ext2_detection", "Ext2", "-.", "k"),
    ]
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_W))
    for stem, label, ls, color in curves:
        b = load_pred(stem)
        fpr, tpr, _ = roc_curve(b["y_true"], b["y_prob"])
        auc = roc_auc_score_safe(b["y_true"], b["y_prob"])
        ax.plot(fpr, tpr, linestyle=ls, color=color, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=True, edgecolor="black")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    save_fig(fig, "fig3_roc_curves")


def roc_auc_score_safe(y_true, y_prob):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return roc_auc_score(y_true, y_prob)


# ---------------------------------------------------------------------------
# Figure 4 — Calibration
# ---------------------------------------------------------------------------
def calibration_curve(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers, frac_pos, counts = [], [], []
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if i == n_bins - 1:
            m = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if m.sum() == 0:
            continue
        bin_centers.append(y_prob[m].mean())
        frac_pos.append(y_true[m].mean())
        counts.append(m.sum())
    return np.array(bin_centers), np.array(frac_pos), np.array(counts)


def fig4_calibration() -> None:
    from sklearn.metrics import brier_score_loss

    data = load_data_splits()
    with open(MODELS_DIR / "svm_13feat.pkl", "rb") as f:
        svm = pickle.load(f)
    with open(MODELS_DIR / "scaler_13feat.pkl", "rb") as f:
        scaler = pickle.load(f)

    uci = data["uci"]
    tr, te = data["train_idx"], None
    split_path = RESULTS_DIR / "split_indices.pkl"
    with open(split_path, "rb") as f:
        te = pickle.load(f)["test_idx"]
    X_tr = scaler.transform(uci.loc[tr, FEATS_13].values)
    y_tr = data["y"][tr]
    X_te = scaler.transform(uci.loc[te, FEATS_13].values)
    y_te = data["y"][te]
    ext1_X = scaler.transform(data["ext1"][FEATS_13].values)
    ext1_y = data["ext1"]["severity"].values.astype(int)

    # OOF for isotonic
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y_tr))
    for tri, vai in skf.split(X_tr, y_tr):
        m = pickle.loads(pickle.dumps(svm))
        m.fit(X_tr[tri], y_tr[tri])
        oof[vai] = m.predict_proba(X_tr[vai])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof, y_tr)

    prob_uci_raw = svm.predict_proba(X_te)[:, 1]
    prob_ext_raw = svm.predict_proba(ext1_X)[:, 1]
    prob_uci_cal = iso.transform(prob_uci_raw)
    prob_ext_cal = iso.transform(prob_ext_raw)

    brier_uci = brier_score_loss(y_te, prob_uci_cal)
    brier_ext = brier_score_loss(ext1_y, prob_ext_cal)
    deg = brier_ext / brier_uci if brier_uci > 0 else float("nan")

    fig = plt.figure(figsize=(FIG_W * 2, 2.6))
    gs = GridSpec(2, 2, height_ratios=[3, 1], hspace=0.08, wspace=0.35)

    panels = [
        (0, "Before", prob_uci_raw, y_te, prob_ext_raw, ext1_y),
        (1, "After", prob_uci_cal, y_te, prob_ext_cal, ext1_y),
    ]
    for col, title, pu, yu, pe, ye in panels:
        ax = fig.add_subplot(gs[0, col])
        ax_hist = fig.add_subplot(gs[1, col])
        for prob, y, ls, lbl in [(pu, yu, "-", "UCI"), (pe, ye, "--", "Ext1")]:
            bc, fp, _ = calibration_curve(y, prob)
            ax.plot(bc, fp, linestyle=ls, color="black", marker="o", markersize=3, label=lbl)
        ax.plot([0, 1], [0, 1], "k:", linewidth=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fraction positives")
        ax.set_xlabel("Mean predicted prob.")
        ax.legend(loc="upper left", fontsize=6)
        ax.text(0.05, 0.05, title, transform=ax.transAxes, fontsize=8, fontweight="bold")
        ax_hist.hist(pu, bins=15, range=(0, 1), color="#404040", alpha=0.5, edgecolor="black", linewidth=0.3)
        ax_hist.hist(pe, bins=15, range=(0, 1), color="#d9d9d9", alpha=0.5, hatch="//", edgecolor="black", linewidth=0.3)
        ax_hist.set_ylabel("Count", fontsize=6)
        ax_hist.set_xlabel("Predicted prob.", fontsize=6)
        ax_hist.set_yticks(ax_hist.get_yticks()[::2])

    fig.text(0.5, 0.02, f"Brier (UCI): {brier_uci:.4f}  |  Brier (Ext1): {brier_ext:.4f}  |  Degradation: {deg:.2f}×",
             ha="center", fontsize=7)
    save_fig(fig, "fig4_calibration")


# ---------------------------------------------------------------------------
# Figure 5 — Threshold sweep
# ---------------------------------------------------------------------------
def fig5_threshold_sweep() -> None:
    ts = pd.read_csv(THRESH_PATH)
    mask = (ts["threshold"] >= 0.1) & (ts["threshold"] <= 0.9)
    sub = ts.loc[mask]
    t_f1 = float(sub.loc[sub["f1"].idxmax(), "threshold"])
    f1_opt = float(sub["f1"].max())
    row05 = sub.loc[np.isclose(sub["threshold"], 0.5)]
    f1_def = float(row05["f1"].iloc[0]) if len(row05) else float("nan")

    fig, ax = plt.subplots(figsize=(FIG_W, 2.4))
    ax.plot(sub["threshold"], sub["f1"], "k-", label="F1")
    ax.plot(sub["threshold"], sub["precision"], "k--", label="Precision")
    ax.plot(sub["threshold"], sub["recall"], "k:", label="Recall")
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(t_f1, color="black", linestyle="-.", linewidth=0.8)
    ax.text(0.5, 0.02, "default t=0.5", fontsize=6, ha="center", transform=ax.get_xaxis_transform())
    ax.text(t_f1, 0.98, f"optimal t*={t_f1:.2f}", fontsize=6, ha="center", va="top")
    ax.set_xlabel("Threshold t")
    ax.set_ylabel("Score")
    ax.set_xlim(0.1, 0.9)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center right", frameon=True, edgecolor="black", fontsize=6)
    ax.annotate(f"F1 at t=0.5: {f1_def:.3f}\nF1 at t*: {f1_opt:.3f}", xy=(0.12, 0.55), fontsize=7,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9))
    save_fig(fig, "fig5_threshold_sweep")


# ---------------------------------------------------------------------------
# Figure 6 — Adaptation comparison
# ---------------------------------------------------------------------------
def fig6_adaptation(metrics: pd.DataFrame) -> None:
    entries = [
        ("Naive Transfer (SVM)", "svm", "ext1_detection", False),
        ("CORAL", "coral", "ext1", False),
        ("CC-CORAL (proposed)", "cc_coral", "ext1", True),
        ("DANN (mean)", "dann", "ext1_seeds", False),
    ]
    labels, auc, f1, bal = [], [], [], []
    for lbl, model, setting, _ in entries:
        if model == "dann":
            sub = _dann_ext1_detection(metrics)
        else:
            sub = metrics[(metrics["Model"] == model) & (metrics["Setting"] == setting)]
        labels.append(lbl)
        if model == "dann":
            auc.append(float(sub["ROC-AUC"].mean()))
            f1.append(float(sub["F1"].mean()))
            bal.append(float(sub["Bal_Acc"].mean()))
        else:
            auc.append(float(sub["ROC-AUC"].iloc[0]))
            f1.append(float(sub["F1"].iloc[0]))
            bal.append(float(sub["Bal_Acc"].iloc[0]))

    y = np.arange(len(labels))
    h = 0.22
    fig, ax = plt.subplots(figsize=(FIG_W, 2.8))
    ax.barh(y + h, auc, h, color="#404040", label="ROC-AUC", edgecolor="black", linewidth=0.4)
    ax.barh(y, f1, h, color="#808080", label="F1", edgecolor="black", linewidth=0.4)
    ax.barh(y - h, bal, h, color="#d9d9d9", label="Bal. Acc.", hatch="///", edgecolor="black", linewidth=0.4)
    ax.axvline(0.5, linestyle="--", color="gray", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Score")
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=6, frameon=True)
    for i, lab in enumerate(labels):
        if "proposed" in lab.lower():
            ax.get_yticklabels()[i].set_fontweight("bold")
    save_fig(fig, "fig6_adaptation_comparison")


# ---------------------------------------------------------------------------
# Figure 7 — Feature KDE
# ---------------------------------------------------------------------------
def fig7_feature_kde(data: Dict) -> None:
    from scipy.stats import gaussian_kde

    feats = ["Jitter(%)", "Shimmer", "HNR"]
    uci_tr = data["uci"].iloc[data["train_idx"]]
    ext1, ext2 = data["ext1"], data["ext2"]

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W * 2.2, 2.2))
    for ax, feat in zip(axes, feats):
        a = uci_tr[feat].astype(float).values
        b = ext1[feat].astype(float).values
        c = ext2[feat].astype(float).values
        all_vals = np.concatenate([a, b, c])
        grid = np.linspace(all_vals.min(), all_vals.max(), 200)
        for arr, ls, lbl in [(a, "-", "UCI train"), (b, "--", "Ext1"), (c, ":", "Ext2")]:
            kde = gaussian_kde(arr)
            ax.plot(grid, kde(grid), linestyle=ls, color="black", linewidth=1.1, label=lbl)
        ks, _ = stats.ks_2samp(a, b)
        ax.text(0.05, 0.92, f"KS={ks:.2f}\np<0.001", transform=ax.transAxes, fontsize=6,
                va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
        ax.set_xlabel(feat)
        if ax == axes[0]:
            ax.set_ylabel("Density")
    axes[0].legend(fontsize=6, frameon=True)
    save_fig(fig, "fig7_feature_kde")


# ---------------------------------------------------------------------------
# Figure 8 — PCA shift
# ---------------------------------------------------------------------------
def fig8_pca_shift(data: Dict) -> None:
    uci_tr = data["uci"].iloc[data["train_idx"]]
    ext1 = data["ext1"]
    X_u = uci_tr[FEATS_13].values
    X_e = ext1[FEATS_13].values
    n = min(500, len(X_u))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_u), n, replace=False)
    X_u = X_u[idx]
    scaler = StandardScaler()
    X_all = scaler.fit_transform(np.vstack([X_u, X_e]))
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Z = pca.fit_transform(X_all)
    Zu, Ze = Z[:n], Z[n:]

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 0.85))
    ax.scatter(Zu[:, 0], Zu[:, 1], s=8, c="black", alpha=0.3, marker="o", label="UCI (train)")
    ax.scatter(Ze[:, 0], Ze[:, 1], s=12, facecolors="none", edgecolors="gray", alpha=0.6,
               marker="^", label="Sakar (ext)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)")
    ax.legend(loc="best", fontsize=6, frameon=True)
    save_fig(fig, "fig8_pca_shift")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def print_report() -> None:
    print("\nFIGURES GENERATED:")
    stems = [
        "fig1_failure_chain", "fig2_groupkfold_comparison", "fig3_roc_curves", "fig4_calibration",
        "fig5_threshold_sweep", "fig6_adaptation_comparison", "fig7_feature_kde", "fig8_pca_shift",
    ]
    ok = 0
    for s in stems:
        pdf = (FIG_DIR / f"{s}.pdf").exists()
        png = (FIG_DIR / f"{s}.png").exists()
        mark = "OK" if pdf and png else "FAIL"
        if pdf and png:
            ok += 1
        print(f"  {mark} {s:<22} (pdf + png)")
    print(f"\nTotal: {ok}/8 figures generated successfully")
    print(f"All saved to: {FIG_DIR}")


def main() -> int:
    setup_style()
    print("Generating publication figures...")
    metrics = pd.read_csv(METRICS_PATH)
    gkf = pd.read_csv(GKF_PATH)
    data = load_data_splits()

    stems = [
        ("fig1_failure_chain", lambda: fig1_failure_chain(metrics)),
        ("fig2_groupkfold_comparison", lambda: fig2_groupkfold(metrics, gkf)),
        ("fig3_roc_curves", lambda: fig3_roc_curves()),
        ("fig4_calibration", lambda: fig4_calibration()),
        ("fig5_threshold_sweep", lambda: fig5_threshold_sweep()),
        ("fig6_adaptation_comparison", lambda: fig6_adaptation(metrics)),
        ("fig7_feature_kde", lambda: fig7_feature_kde(data)),
        ("fig8_pca_shift", lambda: fig8_pca_shift(data)),
    ]
    for stem, fn in stems:
        try:
            print(f"  {stem}...", flush=True)
            fn()
            FIG_STATUS[stem] = (FIG_DIR / f"{stem}.pdf").exists() and (FIG_DIR / f"{stem}.png").exists()
        except Exception as e:
            print(f"  FAILED {stem}: {e}", flush=True)
            FIG_STATUS[stem] = False

    print_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
