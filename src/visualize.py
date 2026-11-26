"""Generate alignment mechanism schematic SVG and spatial attention map grids."""
import argparse
import json
from pathlib import Path
import torch
from .losses.attention_transfer import attention_vector
from .models.cifar_resnet import resnet18, resnet34
from .train import REPO_ROOT, build_loaders
from .utils import load_weights, load_yaml, write_json


def save_schematic(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="330" viewBox="0 0 1000 330">'
        '<rect width="1000" height="330" fill="white"/>'
        '<g font-family="Arial" font-size="19" fill="#142b40">'
        '<text x="35" y="38">Single-stage FitNet / Attention Transfer</text>'
        '<rect x="35" y="65" width="320" height="60" fill="#d5eafa"/>'
        '<text x="50" y="100">Frozen teacher R34: 256 x 8 x 8</text>'
        '<rect x="35" y="180" width="320" height="60" fill="#d8f0df"/>'
        '<text x="50" y="215">Student R18: 256 x 8 x 8</text>'
        '<text x="375" y="100">→ detached feature</text>'
        '<text x="375" y="210">→ pool → 1x1 Conv →</text>'
        '<text x="705" y="150">MSE + CE</text>'
        '<text x="35" y="280">Cross-layer: student layer2 128 x 16 x 16 → pool 8 x 8 → Conv 256 channels</text>'
        '<text x="35" y="312">AT: sum channel squares → L2 normalize → spatial squared distance; no projection</text>'
        '</g></svg>'
    )
    output_path.write_text(svg, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs/default.yaml"))
    p.add_argument("--data-root")
    p.add_argument("--teacher", help="Teacher ResNet-34 checkpoint")
    p.add_argument("--fitnet", help="FitNet student ResNet-18 checkpoint")
    p.add_argument("--at", help="AT student ResNet-18 checkpoint")
    p.add_argument("--student", help="Optional CE baseline ResNet-18 checkpoint")
    p.add_argument("--output-dir", default=str(REPO_ROOT / "figures"))
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    save_schematic(out_dir / "alignment.svg")

    entries = []
    if args.teacher:
        entries.append(("Teacher (R34)", args.teacher, resnet34))
    if args.student:
        entries.append(("CE Baseline (R18)", args.student, resnet18))
    if args.fitnet:
        entries.append(("FitNet (R18)", args.fitnet, resnet18))
    if args.at:
        entries.append(("AT (R18)", args.at, resnet18))

    if not entries:
        print(f"Schematic saved to {out_dir / 'alignment.svg'}. Supply checkpoints to render attention maps.")
        return

    cfg = load_yaml(args.config)
    cfg["debug"] = False
    cfg["dataset"]["num_workers"] = 0
    if args.data_root:
        cfg["dataset"]["data_root"] = args.data_root

    dl = build_loaders(cfg)
    ds = dl["val"].dataset
    indices = list(ds.indices[:8])
    index_file = out_dir / "validation_indices.json"
    write_json(index_file, {"official_train_indices": indices, "subset_positions": list(range(8))})

    images = torch.stack([ds[i][0] for i in range(8)])
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(entries), 8, figsize=(16, 2 * len(entries)), squeeze=False)
    for row, (name, path, builder) in enumerate(entries):
        model = builder()
        load_weights(model, path, torch.device("cpu"))
        model.eval()
        with torch.no_grad():
            _, features = model.forward_with_features(images)
        maps = attention_vector(features["layer3"]).reshape(8, 8, 8)
        for col in range(8):
            im = axes[row, col].imshow(maps[col], vmin=0, vmax=1, cmap="magma", interpolation="nearest")
            axes[row, col].set_title(f"{name} / {indices[col]}", fontsize=8)
            axes[row, col].axis("off")

    fig.colorbar(im, ax=axes.ravel().tolist(), label="L2-normalized channel-square attention [0,1]")
    fig.savefig(out_dir / "attention.png", dpi=160)
    plt.close(fig)
    print(f"Saved attention visualization to {out_dir / 'attention.png'}")


if __name__ == "__main__":
    main()
