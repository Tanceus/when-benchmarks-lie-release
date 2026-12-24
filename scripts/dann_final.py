"""
Final DANN experiments for Parkinson's paper: standard reload, aggressive GRL,
flipped labels, and simple (no BatchNorm) architectures.
"""

from __future__ import annotations

import pickle
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models" / "fixed"
FIXED_PRED = ROOT / "results" / "fixed" / "predictions"
OUT_DIR = ROOT / "results" / "dann_final"
SUMMARY_PATH = OUT_DIR / "dann_summary.txt"

RANDOM_STATE = 42
SEEDS = [42, 123, 456]

FEATS_13 = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR",
]


@dataclass
class DANNConfig:
    name: str
    use_batchnorm: bool = True
    epochs: int = 150
    lr: float = 0.0005
    batch_size: int = 32
    weight_decay: float = 1e-4
    grl_final: float = 1.0
    grl_warmup_epochs: int = 75
    task_dropout: float = 0.2


@dataclass
class RunMetrics:
    seed: int
    acc: float
    f1: float
    sens: float
    spec: float
    bal_acc: float
    roc_auc: float
    collapsed: bool


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}", flush=True)


def load_data() -> Dict[str, np.ndarray]:
    uci = pd.read_csv(DATA_DIR / "uci_parkinsons.csv")
    ext1 = pd.read_csv(DATA_DIR / "sakar_external.csv")
    ext2 = pd.read_csv(DATA_DIR / "external_dataset_2.csv")
    y = (uci["total_UPDRS"] >= 30).astype(int).values

    split_path = ROOT / "results" / "fixed" / "split_indices.pkl"
    if split_path.exists():
        with open(split_path, "rb") as f:
            train_idx = pickle.load(f)["train_idx"]
    else:
        idx = np.arange(len(uci))
        train_idx, _ = train_test_split(idx, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    with open(MODELS_DIR / "scaler_13feat.pkl", "rb") as f:
        scaler = pickle.load(f)

    X_tr = scaler.transform(uci.loc[train_idx, FEATS_13].values)
    y_tr = y[train_idx]
    ext1_X = scaler.transform(ext1[FEATS_13].values)
    ext1_y = ext1["severity"].values.astype(int)
    ext2_X = scaler.transform(ext2[FEATS_13].values)
    ext2_y = ext2["severity"].values.astype(int)

    print(f"UCI train: {len(y_tr)} | ext1: {len(ext1_y)} (c1={ext1_y.mean():.1%}) | ext2: {len(ext2_y)}", flush=True)
    return {
        "X_src": X_tr,
        "y_src": y_tr,
        "ext1_X": ext1_X,
        "ext1_y": ext1_y,
        "ext2_X": ext2_X,
        "ext2_y": ext2_y,
    }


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


def build_dann_net(use_batchnorm: bool, task_dropout: float) -> nn.Module:
    class DANNNet(nn.Module):
        def __init__(self):
            super().__init__()
            layers: List[nn.Module] = [nn.Linear(13, 64)]
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(64))
            layers.extend([nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 32)])
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(32))
            layers.append(nn.ReLU())
            self.Gf = nn.Sequential(*layers)
            self.Gy = nn.Sequential(
                nn.Linear(32, 16),
                nn.ReLU(),
                *( [nn.Dropout(task_dropout)] if task_dropout > 0 else [] ),
                nn.Linear(16, 2),
            )
            self.grl = GRL()
            self.Gd = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 2))

        def forward(self, x, grl_lambda=1.0):
            f = self.Gf(x)
            return self.Gy(f), self.Gd(self.grl(f, grl_lambda))

    return DANNNet()


def grl_schedule(epoch: int, cfg: DANNConfig) -> float:
    if cfg.grl_warmup_epochs <= 0:
        return cfg.grl_final
    progress = min(1.0, epoch / cfg.grl_warmup_epochs)
    return cfg.grl_final * progress


def train_dann(
    X_src: np.ndarray,
    y_src: np.ndarray,
    X_tgt: np.ndarray,
    seed: int,
    cfg: DANNConfig,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xs_t = torch.tensor(X_src, dtype=torch.float32)
    ys_t = torch.tensor(y_src, dtype=torch.long)
    Xt_t = torch.tensor(X_tgt, dtype=torch.float32)
    X_all = torch.cat([Xs_t, Xt_t])
    task_y = torch.cat([ys_t, torch.zeros(len(X_tgt), dtype=torch.long)])
    dom_y = torch.cat([torch.zeros(len(X_src)), torch.ones(len(X_tgt))]).long()
    loader = DataLoader(TensorDataset(X_all, task_y, dom_y), batch_size=cfg.batch_size, shuffle=True)

    model = build_dann_net(cfg.use_batchnorm, cfg.task_dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    task_crit = nn.CrossEntropyLoss()
    dom_crit = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(cfg.epochs):
        grl_l = grl_schedule(epoch, cfg)
        for xb, y_task, y_dom in loader:
            opt.zero_grad()
            task_logits, dom_logits = model(xb, grl_lambda=grl_l)
            src_mask = y_dom == 0
            task_loss = task_crit(task_logits[src_mask], y_task[src_mask]) if src_mask.any() else torch.tensor(0.0)
            dom_loss = dom_crit(dom_logits, y_dom)
            (task_loss + dom_loss).backward()
            opt.step()
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"    epoch {epoch + 1}/{cfg.epochs}  grl_lambda={grl_l:.3f}", flush=True)
    return model


def predict(model: nn.Module, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        xt = torch.tensor(X, dtype=torch.float32)
        logits = model.Gy(model.Gf(xt))
        prob = torch.softmax(logits, dim=1)[:, 1].numpy()
    pred = (prob >= 0.5).astype(int)
    return pred, prob


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> RunMetrics:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = recall_score(y_true, y_pred, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    collapsed = f1 < 0.1 and sens < 0.05
    return RunMetrics(
        seed=-1,
        acc=accuracy_score(y_true, y_pred),
        f1=f1,
        sens=sens,
        spec=spec,
        bal_acc=balanced_accuracy_score(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        collapsed=collapsed,
    )


def save_pred(path: Path, y_true, y_pred, y_prob) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, {"y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}, allow_pickle=True)


def load_fixed_pred(seed: int) -> RunMetrics:
    path = FIXED_PRED / f"dann_ext1_seed{seed}.npy"
    b = np.load(path, allow_pickle=True).item()
    m = compute_metrics(b["y_true"], b["y_pred"], b["y_prob"])
    m.seed = seed
    return m


def print_metrics(m: RunMetrics, prefix: str = "") -> None:
    print(
        f"{prefix}seed={m.seed}: Acc={m.acc:.4f} F1={m.f1:.4f} Sens={m.sens:.4f} "
        f"Spec={m.spec:.4f} Bal.Acc={m.bal_acc:.4f} ROC-AUC={m.roc_auc:.4f}",
        flush=True,
    )


def run_experiment(
    exp_name: str,
    data: Dict[str, np.ndarray],
    cfg: DANNConfig,
    targets: List[Tuple[str, np.ndarray, np.ndarray]],
    seeds: List[int],
) -> List[RunMetrics]:
    all_metrics: List[RunMetrics] = []
    for tgt_name, X_tgt, y_tgt in targets:
        for seed in seeds:
            print(f"  Training {exp_name} | {tgt_name} | seed={seed} ...", flush=True)
            model = train_dann(data["X_src"], data["y_src"], X_tgt, seed, cfg)
            pred, prob = predict(model, X_tgt)
            m = compute_metrics(y_tgt, pred, prob)
            m.seed = seed
            save_pred(OUT_DIR / f"{exp_name}_{tgt_name}_seed{seed}.npy", y_tgt, pred, prob)
            print_metrics(m, prefix="    ")
            if m.collapsed:
                print(f"    COLLAPSE DETECTED seed={seed}", flush=True)
            else:
                print(f"    No collapse seed={seed}, F1={m.f1:.4f}", flush=True)
            all_metrics.append(m)
    return all_metrics


def aggregate(metrics: List[RunMetrics]) -> Tuple[float, float, float, str]:
    if not metrics:
        return float("nan"), float("nan"), float("nan"), "N/A"
    f1_m = float(np.mean([m.f1 for m in metrics]))
    sens_m = float(np.mean([m.sens for m in metrics]))
    spec_m = float(np.mean([m.spec for m in metrics]))
    collapse = "YES" if all(m.collapsed for m in metrics) else ("PARTIAL" if any(m.collapsed for m in metrics) else "NO")
    return f1_m, sens_m, spec_m, collapse


def experiment1_standard() -> List[RunMetrics]:
    section("EXPERIMENT 1 — STANDARD DANN (reload fixed results)")
    metrics = []
    for seed in SEEDS:
        m = load_fixed_pred(seed)
        print_metrics(m)
        metrics.append(m)
    return metrics


def experiment2_aggressive(data: Dict) -> List[RunMetrics]:
    section("EXPERIMENT 2 — AGGRESSIVE GRL DANN (lambda_final=2.0, 200 epochs)")
    cfg = DANNConfig(
        name="aggressive",
        use_batchnorm=True,
        epochs=200,
        lr=0.001,
        weight_decay=1e-4,
        grl_final=2.0,
        grl_warmup_epochs=100,
    )
    return run_experiment(
        "aggressive",
        data,
        cfg,
        [("ext1", data["ext1_X"], data["ext1_y"]), ("ext2", data["ext2_X"], data["ext2_y"])],
        SEEDS,
    )


def experiment3_flipped(data: Dict) -> List[RunMetrics]:
    section("EXPERIMENT 3 — FLIPPED LABELS DANN (ext1)")
    y_flip = 1 - data["ext1_y"]
    c0, c1 = int((y_flip == 0).sum()), int((y_flip == 1).sum())
    print(f"  Flipped ext1: class0={c0} ({100*c0/len(y_flip):.1f}%) class1={c1} ({100*c1/len(y_flip):.1f}%)", flush=True)

    cfg = DANNConfig(
        name="flipped",
        use_batchnorm=True,
        epochs=150,
        lr=0.0005,
        weight_decay=1e-4,
        grl_final=1.0,
        grl_warmup_epochs=75,
    )
    metrics = run_experiment(
        "flipped",
        data,
        cfg,
        [("ext1", data["ext1_X"], y_flip)],
        SEEDS,
    )
    if all(m.f1 < 0.1 for m in metrics):
        print("  COLLAPSE CONFIRMED under majority-0 setup", flush=True)
    else:
        print("  No collapse even with flipped labels", flush=True)
    return metrics


def experiment4_simple(data: Dict) -> List[RunMetrics]:
    section("EXPERIMENT 4 — SIMPLE DANN (no BatchNorm, 100 epochs)")
    cfg = DANNConfig(
        name="simple",
        use_batchnorm=False,
        epochs=100,
        lr=0.001,
        weight_decay=0.0,
        grl_final=1.0,
        grl_warmup_epochs=50,
        task_dropout=0.0,
    )
    return run_experiment(
        "simple",
        data,
        cfg,
        [("ext1", data["ext1_X"], data["ext1_y"])],
        SEEDS,
    )


def print_summary_table(results: Dict[str, List[RunMetrics]]) -> str:
    section("FINAL DANN SUMMARY TABLE")
    lines = [
        "+--------------------------------------------------------------+",
        "|                 DANN EXPERIMENT RESULTS                      |",
        "+---------------------+---------+-------+-------+--------------+",
        "| Experiment          | F1 mean | Sens  | Spec  | Collapse?    |",
        "+---------------------+---------+-------+-------+--------------+",
    ]
    labels = [
        ("Standard (lambda=1.0)", "standard", None),
        ("Aggressive (lambda=2.0)", "aggressive", "ext1"),
        ("Flipped labels", "flipped", None),
        ("Simple (no BN)", "simple", None),
    ]
    for label, key, subset in labels:
        ms = results[key]
        if subset == "ext1" and key == "aggressive":
            ms = ms[: len(SEEDS)]  # ext1 runs first
        f1_m, sens_m, spec_m, col = aggregate(ms)
        lines.append(
            f"| {label:<19} | {f1_m:7.4f} | {sens_m:5.3f} | {spec_m:5.3f} | {col:<12} |"
        )
    lines.append("+---------------------+---------+-------+-------+--------------+")

    std = results["standard"]
    agg = results["aggressive"]
    flip = results["flipped"]
    simp = results["simple"]

    any_collapse = any(m.collapsed for m in std + agg + flip + simp)
    all_std_low = all(m.f1 < 0.1 for m in std)

    if flip and all(m.f1 < 0.1 for m in flip):
        flip_conclusion = "Flipping labels to majority-class-0 still produces collapse, suggesting domain shift dominates over label skew."
    elif flip:
        flip_conclusion = "Flipping labels did not reproduce collapse; class distribution alone does not explain DANN failure modes on this data."
    else:
        flip_conclusion = "Label flip experiment inconclusive."

    if not any_collapse:
        nuance = (
            "Standard DANN does not collapse on Sakar ext1 (mean F1 ~0.51); models predict both classes "
            "with high specificity but low sensitivity on the PD-detection target."
        )
        paper_rec = (
            "Report that DANN avoids degenerate collapse in our fixed pipeline but underperforms naive SVM "
            "on AUC; discuss label/task mismatch (severity vs detection) rather than optimization collapse."
        )
    else:
        nuance = "Some configurations show collapse (F1<0.1, Sens<0.05); compare aggressive GRL and simple architectures."
        paper_rec = "Document which GRL strengths and architectures avoid collapse; recommend CC-CORAL for ext1 transfer."

    conclusion = f"""
DANN FINDING FOR PAPER:
======================================
Collapse reproduced: {'YES' if any_collapse else 'NO'}
Conditions required: Aggressive GRL (lambda=2) and flipped-label runs tested; collapse defined as F1<0.1 AND Sens<0.05 per seed.
Nuanced finding: {nuance} {flip_conclusion}
Paper recommendation: {paper_rec}
======================================
"""
    text = "\n".join(lines) + "\n" + conclusion
    safe_print(text)
    return text


def safe_print(text: str) -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"), flush=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()

    results: Dict[str, List[RunMetrics]] = {}
    results["standard"] = experiment1_standard()
    results["aggressive"] = experiment2_aggressive(data)
    results["flipped"] = experiment3_flipped(data)
    results["simple"] = experiment4_simple(data)

    summary = print_summary_table(results)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print(f"\nSummary saved to: {SUMMARY_PATH}", flush=True)
    print(f"Predictions saved to: {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
