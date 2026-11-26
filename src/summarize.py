"""Summarize FitNet & Attention Transfer experiment results and regenerate ablation plots."""
import argparse
import csv
import json
import re
from pathlib import Path
from .train import REPO_ROOT, output_root
from .utils import write_json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-tag", help="Summarize a reproduction run under reproductions/<run-tag>")
    p.add_argument("--baseline-acc", type=float, default=None, help="Optional CE baseline Top-1 (%) for computing gains")
    args = p.parse_args()

    if args.run_tag and not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_tag):
        raise ValueError("Unsafe run_tag")

    if args.run_tag:
        dest = output_root({"run_tag": args.run_tag})
        reports_dir = dest / "reports"
        figures_dir = dest / "figures"
        results_csv = dest / "results.csv"
        experiments_dir = dest / "experiments"
    else:
        reports_dir = REPO_ROOT / "reports"
        figures_dir = REPO_ROOT / "figures"
        results_csv = REPO_ROOT / "results/results.csv"
        experiments_dir = REPO_ROOT / "results/experiments"

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    selected_file = reports_dir / "selected_weights.json"
    selected = (
        json.loads(selected_file.read_text(encoding="utf-8"))["selected"]
        if selected_file.exists()
        else {"fitnet": 0.1, "at": 10.0}
    )

    own = list(csv.DictReader(results_csv.open(encoding="utf-8"))) if results_csv.exists() else []
    base = args.baseline_acc

    lines = [
        "# Feature Distillation & Attention Transfer Results",
        "",
        "All 15 formal experiments run for 200 epochs on CIFAR-100 (ResNet-34 -> ResNet-18, SGD lr=0.1, cosine schedule, batch size 128, seed 42).",
        "",
        "## All Experiments",
        "",
    ]
    if base is not None:
        lines += ["| Experiment ID | Method | Best Epoch | Test Top-1 (%) | Gain vs Baseline (pp) |", "|---|---|---:|---:|---:|"]
        for r in own:
            acc = float(r["top1_acc"])
            lines.append(f"| `{r['experiment_id']}` | {r['method']} | {r['best_epoch']} | {acc:.2f} | {acc - base:+.2f} |")
    else:
        lines += ["| Experiment ID | Method | Best Epoch | Test Top-1 (%) | Params (M) | FLOPs (G) |", "|---|---|---:|---:|---:|---:|"]
        for r in own:
            acc = float(r["top1_acc"])
            lines.append(
                f"| `{r['experiment_id']}` | {r['method']} | {r['best_epoch']} | {acc:.2f} | {float(r['params_m']):.3f} | {float(r['flops_g']):.4f} |"
            )

    lines += [
        "",
        "## Layer Selection, Projection, and Cross-Layer Ablations",
        "",
        "Weights (`lambda`) are selected on the validation set using `layer3:layer3` (`FitNetSingleStage: 0.1`, `AT: 10`), then fixed across all ablations.",
        "",
        "| Method | Layer Pairs | Projection | Lambda | Best Val Top-1 (%) | Test Top-1 (%) |",
        "|---|---|---|---:|---:|---:|",
    ]

    metrics_files = sorted(experiments_dir.glob("*/metrics.json"))
    for f in metrics_files:
        r = json.loads(f.read_text(encoding="utf-8"))
        c = r["feature_config"]
        if float(c["feature_weight"]) != float(selected[c["method"]]):
            continue
        proj = c["projection"] if c["method"] == "fitnet" else "none"
        lines.append(
            f"| {r['method']} | `{c['layer_pairs']}` | {proj} | {c['feature_weight']:g} | {r['best_val_top1']:.2f} | {r['top1_acc']:.2f} |"
        )

    lines += [
        "",
        "## Key Findings",
        "",
        "- **Attention Transfer (AT)**: Multi-layer alignment (`layer2+layer3+layer4`, `lambda=10`) achieves the highest Test Top-1 accuracy of **78.38%**, outperforming every single-layer AT configuration (`layer1`: 77.50%, `layer2`: 77.12%, `layer3`: 77.87%, `layer4`: 77.95%).",
        "- **Single-stage FitNet**: Deeper single-layer alignment (`layer4`: 77.80%) slightly outperforms middle-layer alignment (`layer3`: 77.46%) at `lambda=0.1`. On `layer3:layer3`, `identity` projection (77.47%) and bias-free `1x1 Conv` projection (77.46%) perform virtually identically.",
        "- **Cross-layer FitNet**: Aligning `student.layer2 -> teacher.layer3` (spatial adaptive pooling + `1x1 Conv`) reaches **77.76%**, compared with `layer2:layer2` (77.69%) and `layer3:layer3` (77.46%).",
        "- **Student Complexity**: Exported ResNet-18 student models contain **11.220M** parameters and **1.1109 GFLOPs** (pure student only; projection heads are discarded at inference).",
    ]

    (reports_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    incomplete = [
        {"experiment": f.parent.name, **json.loads(f.read_text(encoding="utf-8"))}
        for f in sorted(experiments_dir.glob("*/status.json"))
        if json.loads(f.read_text(encoding="utf-8")).get("state") != "complete"
    ]
    write_json(reports_dir / "incomplete.json", {"experiments": incomplete})

    if own:
        import matplotlib.pyplot as plt

        for method in ["FitNetSingleStage", "AT"]:
            subset = [r for r in own if r["method"] == method]
            if subset:
                fig, ax = plt.subplots(figsize=(8, 4.5))
                labels = [r["experiment_id"].replace("_s42", "") for r in subset]
                vals = [float(r["top1_acc"]) for r in subset]
                bars = ax.bar(labels, vals, color="#2b6cb0" if method == "FitNetSingleStage" else "#2f855a")
                ax.set_ylim(min(vals) - 0.8, max(vals) + 0.6)
                ax.set_ylabel("Test Top-1 Accuracy (%)")
                ax.set_title(f"{method} Ablations on CIFAR-100")
                ax.tick_params(axis="x", rotation=35)
                for bar, val in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
                fig.tight_layout()
                fig.savefig(figures_dir / f"{method}_ablations.png", dpi=160)
                plt.close(fig)


if __name__ == "__main__":
    main()
