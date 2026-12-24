"""
Generate IEEE-style architecture diagrams (Figures 9–11).
matplotlib only; no seaborn or external diagram tools.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

FIG_W = 3.5
DPI = 300
FONT = "DejaVu Sans"

FIG_STATUS: Dict[str, bool] = {}

# Grayscale palette (print-safe)
G_WHITE = "#FFFFFF"
G_LIGHT = "#E8E8E8"
G_MID = "#C0C0C0"
G_DARK = "#909090"
G_BORDER = "#202020"
G_FILL_SRC = "#D8D8D8"
G_FILL_EXT = "#F2F2F2"
G_FILL_PROP = "#B8B8B8"
G_FILL_GRL = "#707070"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT, "Arial", "Helvetica"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.linewidth": 0.8,
            "text.usetex": False,
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            FIG_DIR / f"{stem}.{ext}",
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor="white",
            edgecolor="none",
        )
    plt.close(fig)
    FIG_STATUS[stem] = True


def _box(
    ax,
    xy: Tuple[float, float],
    w: float,
    h: float,
    text: str,
    *,
    fc: str = G_LIGHT,
    ec: str = G_BORDER,
    lw: float = 1.0,
    ls: str = "-",
    fontsize: float = 7.0,
    ha: str = "center",
    va: str = "center",
    zorder: int = 2,
) -> FancyBboxPatch:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color="black",
        zorder=zorder + 1,
        multialignment="center",
        wrap=True,
    )
    return patch


def _arrow(
    ax,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    *,
    lw: float = 1.4,
    style: str = "-|>",
    color: str = G_BORDER,
    connectionstyle: str = "arc3,rad=0",
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        mutation_scale=8,
        linewidth=lw,
        color=color,
        connectionstyle=connectionstyle,
        zorder=1,
    )
    ax.add_patch(arr)


def _stage_label(ax, y: float, h: float, label: str) -> None:
    ax.text(
        0.02,
        y + h / 2,
        label,
        ha="left",
        va="center",
        fontsize=8,
        fontweight="bold",
        rotation=90,
        color="black",
    )


# ---------------------------------------------------------------------------
# Figure 9 — Full system architecture
# ---------------------------------------------------------------------------
def fig9_system_architecture() -> None:
    print("Generating fig9_system_architecture ...")
    fig_h = 5.0
    fig, ax = plt.subplots(figsize=(FIG_W, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    margin_l = 0.11
    usable_w = 0.86
    cx = margin_l

    # --- Stage 1: Data ---
    y1, h1 = 0.86, 0.10
    bw = (usable_w - 0.04) / 3
    gap = 0.02
    texts_s1 = [
        "UCI Telemonitoring\nN=5,875 | 42 patients\n(severity labels)",
        "Sakar (Ext1)\nN=756\nDetection task",
        "Oxford (Ext2)\nN=195\nDetection task",
    ]
    fcs = [G_FILL_SRC, G_FILL_EXT, G_FILL_EXT]
    lws = [1.8, 1.0, 1.0]
    lss = ["-", "--", "--"]
    for i, (txt, fc, lw, ls) in enumerate(zip(texts_s1, fcs, lws, lss)):
        x = cx + i * (bw + gap)
        _box(ax, (x, y1), bw, h1, txt, fc=fc, ec=G_BORDER, lw=lw, ls=ls, fontsize=6.5)
    _stage_label(ax, y1, h1, "Data")
    ax.annotate(
        "training source",
        xy=(cx + bw / 2, y1),
        xytext=(cx + bw / 2, y1 - 0.025),
        fontsize=5.5,
        ha="center",
        va="top",
        arrowprops=dict(arrowstyle="-", color=G_DARK, lw=0.6),
    )
    ax.annotate(
        "eval only",
        xy=(cx + 2 * (bw + gap) + bw / 2, y1),
        xytext=(cx + 1.5 * (bw + gap) + bw, y1 - 0.025),
        fontsize=5.5,
        ha="center",
        va="top",
        color=G_DARK,
    )

    _arrow(ax, (cx + usable_w / 2, y1), (cx + usable_w / 2, y1 - 0.04), lw=1.6)

    # --- Stage 2: Preprocessing ---
    y2, h2 = 0.70, 0.10
    pre_txt = (
        "Leakage removal: drop motor_UPDRS, total_UPDRS\n"
        "18-feature set (UCI internal) | 13-feature set (cross-corpus)\n"
        "Z-score normalization (UCI train stats only)"
    )
    _box(ax, (cx, y2), usable_w, h2, pre_txt, fc=G_MID, fontsize=6.5)
    _stage_label(ax, y2, h2, "Preproc.")
    _arrow(ax, (cx + usable_w / 2, y2), (cx + usable_w / 2, y2 - 0.04), lw=1.6)

    # --- Stage 3: Models (two columns) ---
    y3, h3 = 0.52, 0.12
    col_w = (usable_w - 0.03) / 2
    _box(
        ax,
        (cx, y3),
        col_w,
        h3,
        "Base learners\nLogReg / SVM / RF\nXGBoost / Stacking",
        fc=G_LIGHT,
        fontsize=6.5,
    )
    _box(
        ax,
        (cx + col_w + 0.03, y3),
        col_w,
        h3,
        "Domain adaptation\nCORAL\nCC-CORAL (proposed)\nDANN",
        fc=G_FILL_PROP,
        fontsize=6.5,
    )
    ax.text(
        cx + col_w + 0.03 + col_w * 0.72,
        y3 + h3 * 0.22,
        "(proposed)",
        fontsize=5.5,
        ha="center",
        style="italic",
        color=G_DARK,
    )
    _stage_label(ax, y3, h3, "Models")
    _arrow(ax, (cx + usable_w / 2, y3), (cx + usable_w / 2, y3 - 0.04), lw=1.6)

    # --- Stage 4: Evaluation ---
    y4, h4 = 0.34, 0.11
    eval_texts = [
        "Random split\nAUC: 0.972",
        "GroupKFold\nAUC: 0.478\n(patient-disjoint)",
        "Cross-corpus\nAUC: 0.55–0.72",
    ]
    for i, txt in enumerate(eval_texts):
        x = cx + i * (bw + gap)
        fc = G_LIGHT if i != 1 else "#D0D0D0"
        lw = 1.0 if i != 1 else 1.4
        _box(ax, (x, y4), bw, h4, txt, fc=fc, lw=lw, fontsize=6.5)
    ax.text(
        cx + bw + gap + bw / 2,
        y4 - 0.018,
        "[!] Near chance — identity leakage",
        ha="center",
        va="top",
        fontsize=5.5,
        color=G_BORDER,
        fontweight="bold",
    )
    _stage_label(ax, y4, h4, "Eval.")
    _arrow(ax, (cx + usable_w / 2, y4), (cx + usable_w / 2, y4 - 0.04), lw=1.6)

    # --- Stage 5: Diagnostics ---
    y5, h5 = 0.16, 0.10
    diag_txt = (
        "Calibration (Brier 3.11x degradation)\n"
        "Threshold sweep (t*=0.31 vs default 0.50)\n"
        "Statistical tests (McNemar, Bootstrap CI)"
    )
    _box(ax, (cx, y5), usable_w, h5, diag_txt, fc=G_MID, fontsize=6.5)
    _stage_label(ax, y5, h5, "Diag.")

    save_fig(fig, "fig9_system_architecture")
    print("  saved fig9_system_architecture (pdf + png)")


# ---------------------------------------------------------------------------
# Figure 10 — CC-CORAL vs CORAL
# ---------------------------------------------------------------------------
def fig10_cc_coral_architecture() -> None:
    print("Generating fig10_cc_coral_architecture ...")
    fig_h = 4.5
    fig, ax = plt.subplots(figsize=(FIG_W, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    col_w = 0.42
    x_left = 0.04
    x_right = 0.54
    box_h = 0.075
    gap_y = 0.018
    fs = 6.5
    fs_math = 7.0

    def column_flow(x0: float, title: str, steps: List[str], fc: str, annotations: List[str]) -> float:
        y = 0.92
        ax.text(x0 + col_w / 2, y + 0.02, title, ha="center", va="bottom", fontsize=8, fontweight="bold")
        y -= 0.06
        centers: List[Tuple[float, float]] = []
        for step in steps:
            _box(ax, (x0, y - box_h), col_w, box_h, step, fc=fc, fontsize=fs_math if "=" in step else fs)
            centers.append((x0 + col_w / 2, y - box_h / 2))
            y -= box_h + gap_y
        for i in range(len(centers) - 1):
            _arrow(
                ax,
                (centers[i][0], centers[i][1] - box_h / 2 - 0.005),
                (centers[i + 1][0], centers[i + 1][1] + box_h / 2 + 0.005),
                lw=1.2,
            )
        ann_y = y - 0.02
        for j, ann in enumerate(annotations):
            weight = "bold" if ann.startswith("X") or ann.startswith("OK") else "normal"
            ax.text(
                x0 + col_w / 2,
                ann_y - j * 0.055,
                ann,
                ha="center",
                va="top",
                fontsize=6.5,
                fontweight=weight,
            )
        return y

    coral_steps = [
        "Source data $X_s$",
        "$C_s = \\mathrm{cov}(X_s) + \\lambda I$",
        "$C_t = \\mathrm{cov}(X_t) + \\lambda I$",
        "$W = C_s^{-1/2} C_t^{1/2}$",
        "$X_s^{\\mathrm{adapted}} = X_s W$",
        "Train classifier on $X_s^{\\mathrm{adapted}}$",
    ]
    column_flow(
        x_left,
        "Standard CORAL",
        coral_steps,
        G_LIGHT,
        ["X Ignores class structure", "X Class boundaries can collapse"],
    )

    # CC-CORAL column with parallel class-0 / class-1 branches after split step
    y = 0.86
    ax.text(x_right + col_w / 2, y + 0.02, "CC-CORAL (Proposed)", ha="center", va="bottom", fontsize=8, fontweight="bold")
    y -= 0.06
    cc_boxes = [
        "Source $(X_s, y_s)$ + Target $X_t$",
        "Split: $X_{s,0}$ | $X_{s,1}$  (by class)",
    ]
    centers: List[Tuple[float, float]] = []
    for step in cc_boxes:
        _box(ax, (x_right, y - box_h), col_w, box_h, step, fc=G_FILL_PROP, fontsize=fs_math if "$" in step else fs)
        centers.append((x_right + col_w / 2, y - box_h / 2))
        y -= box_h + gap_y
        if len(centers) == 2:
            _arrow(ax, (centers[0][0], centers[0][1] - box_h / 2 - 0.005), (centers[1][0], centers[1][1] + box_h / 2 + 0.005), lw=1.2)

    # Parallel covariances
    pw, ph = 0.18, 0.055
    y_par = y - ph
    _box(ax, (x_right + 0.01, y_par), pw, ph, "$C_{s,0}$", fc=G_MID, fontsize=6)
    _box(ax, (x_right + col_w - pw - 0.01, y_par), pw, ph, "$C_{s,1}$", fc=G_MID, fontsize=6)
    ax.text(x_right + col_w / 2, y_par + ph + 0.01, "$C_t = \\mathrm{cov}(X_t)+\\lambda I$", ha="center", fontsize=6)
    _arrow(ax, (centers[1][0], centers[1][1] - box_h / 2 - 0.005), (x_right + pw / 2 + 0.01, y_par + ph), lw=0.9)
    _arrow(ax, (centers[1][0], centers[1][1] - box_h / 2 - 0.005), (x_right + col_w - pw / 2 - 0.01, y_par + ph), lw=0.9)
    y = y_par - gap_y

    tail_steps = [
        "$W_0$, $W_1$  (class-specific alignment)",
        "$x_i' = x_i W_{y_i}$  (per-class transform)",
        "Train classifier on $X_s^{\\mathrm{adapted}}$",
    ]
    for step in tail_steps:
        _box(ax, (x_right, y - box_h), col_w, box_h, step, fc=G_FILL_PROP, fontsize=fs_math)
        c = (x_right + col_w / 2, y - box_h / 2)
        if centers:
            _arrow(ax, (centers[-1][0], centers[-1][1] - box_h / 2 - 0.02), (c[0], c[1] + box_h / 2 + 0.005), lw=1.0)
        else:
            _arrow(ax, (x_right + col_w / 2, y_par), (c[0], c[1] + box_h / 2 + 0.005), lw=1.0)
        centers = [c]
        y -= box_h + gap_y

    ann_y = y - 0.02
    for j, ann in enumerate(
        ["OK Preserves class-conditional structure", "OK +0.158 AUC over CORAL (p<0.001)"]
    ):
        ax.text(x_right + col_w / 2, ann_y - j * 0.055, ann, ha="center", va="top", fontsize=6.5, fontweight="bold")

    # Center divider
    ax.plot([0.50, 0.50], [0.08, 0.95], color=G_DARK, linestyle="--", linewidth=1.0)
    ax.text(0.50, 0.50, "vs", ha="center", va="center", fontsize=8, fontweight="bold", rotation=90)

    save_fig(fig, "fig10_cc_coral_architecture")
    print("  saved fig10_cc_coral_architecture (pdf + png)")


# ---------------------------------------------------------------------------
# Figure 11 — DANN architecture
# ---------------------------------------------------------------------------
def fig11_dann_architecture() -> None:
    print("Generating fig11_dann_architecture ...")
    fig_h = 3.5
    fig, ax = plt.subplots(figsize=(FIG_W, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Inputs (left)
    in_w, in_h = 0.14, 0.08
    x_in = 0.02
    y_top, y_bot = 0.72, 0.52
    _box(ax, (x_in, y_top), in_w, in_h, "Source\n(UCI)", fc=G_FILL_SRC, fontsize=6.5)
    _box(ax, (x_in, y_bot), in_w, in_h, "Target\n(Sakar/Oxford)", fc=G_FILL_EXT, ec=G_DARK, ls="--", fontsize=6.5)

    # Feature extractor
    fe_x, fe_w, fe_h = 0.20, 0.22, 0.38
    fe_y = 0.38
    fe_txt = (
        "$G_f$: Feature Extractor\n\n"
        "Linear(13$\\rightarrow$64)\n"
        "BatchNorm + ReLU\n"
        "Dropout(0.3)\n"
        "Linear(64$\\rightarrow$32)\n"
        "BatchNorm + ReLU\n\n"
        "$h \\in \\mathbb{R}^{32}$"
    )
    _box(ax, (fe_x, fe_y), fe_w, fe_h, fe_txt, fc=G_MID, fontsize=6.5)
    _arrow(ax, (x_in + in_w, y_top + in_h / 2), (fe_x, fe_y + fe_h * 0.75), lw=1.3)
    _arrow(ax, (x_in + in_w, y_bot + in_h / 2), (fe_x, fe_y + fe_h * 0.25), lw=1.3)

    fe_cx = fe_x + fe_w
    fe_cy = fe_y + fe_h / 2

    # Task classifier (top right)
    tc_x, tc_w, tc_h = 0.48, 0.24, 0.28
    tc_y = 0.58
    tc_txt = (
        "$G_y$: Task Classifier\n\n"
        "Linear(32$\\rightarrow$16)\n"
        "ReLU + Dropout(0.2)\n"
        "Linear(16$\\rightarrow$2)\n"
        "Softmax\n\n"
        "Severity: mild | severe\n"
        "$\\mathcal{L}_{\\mathrm{task}}$ (CE)"
    )
    _box(ax, (tc_x, tc_y), tc_w, tc_h, tc_txt, fc=G_LIGHT, fontsize=6.0)
    _arrow(ax, (fe_cx, fe_cy + 0.05), (tc_x, tc_y + tc_h / 2), lw=1.5)

    # GRL + domain discriminator (bottom right)
    grl_w, grl_h = 0.16, 0.14
    grl_x, grl_y = 0.48, 0.22
    grl_txt = "Gradient\nReversal\n(GRL, $\\lambda$=1)\n$\\nabla \\rightarrow -\\lambda\\nabla$"
    _box(ax, (grl_x, grl_y), grl_w, grl_h, grl_txt, fc=G_FILL_GRL, ec=G_BORDER, lw=1.2, fontsize=6.0)
    ax.text(grl_x + grl_w / 2, grl_y + grl_h + 0.01, "$\\nabla$", ha="center", fontsize=10, color="white")

    dd_x, dd_w, dd_h = 0.68, 0.28, 0.26
    dd_y = 0.18
    dd_txt = (
        "$G_d$: Domain Discriminator\n"
        "(dashed = adversarial)\n\n"
        "Linear(32$\\rightarrow$16)\n"
        "ReLU\n"
        "Linear(16$\\rightarrow$2)\n\n"
        "Source | Target\n"
        "$\\mathcal{L}_{\\mathrm{domain}}$ (CE, reversed)"
    )
    _box(ax, (dd_x, dd_y), dd_w, dd_h, dd_txt, fc=G_LIGHT, ec=G_DARK, ls="--", fontsize=6.0)
    _arrow(ax, (fe_cx, fe_cy - 0.05), (grl_x, grl_y + grl_h / 2), lw=1.5)
    _arrow(ax, (grl_x + grl_w, grl_y + grl_h / 2), (dd_x, dd_y + dd_h / 2), lw=1.3)

    # Annotations below
    ax.text(
        0.5,
        0.06,
        r"$\min_{G_f,G_y}\max_{G_d}\;\mathcal{L}_{\mathrm{task}}(G_f,G_y)"
        r"- \lambda\,\mathcal{L}_{\mathrm{domain}}(G_f,G_d)$",
        ha="center",
        va="center",
        fontsize=7,
    )
    ax.text(
        0.5,
        0.01,
        "Stable across seeds (F1: 0.554$\\pm$0.012)  |  "
        "Not competitive with CC-CORAL on AUC",
        ha="center",
        va="center",
        fontsize=6.5,
        color=G_DARK,
    )

    save_fig(fig, "fig11_dann_architecture")
    print("  saved fig11_dann_architecture (pdf + png)")


def print_status() -> None:
    stems = [
        "fig9_system_architecture",
        "fig10_cc_coral_architecture",
        "fig11_dann_architecture",
    ]
    print("\nARCHITECTURE FIGURES STATUS:")
    ok = 0
    for stem in stems:
        pdf_ok = (FIG_DIR / f"{stem}.pdf").exists()
        png_ok = (FIG_DIR / f"{stem}.png").exists()
        mark = "OK" if pdf_ok and png_ok else "FAIL"
        if mark == "OK":
            ok += 1
        print(f"  [{mark}] {stem}  (pdf + png)")
    print(f"\nTotal: {ok}/3 generated")


def main() -> None:
    setup_style()
    fig9_system_architecture()
    fig10_cc_coral_architecture()
    fig11_dann_architecture()
    print_status()


if __name__ == "__main__":
    main()
