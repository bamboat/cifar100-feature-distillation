"""Standalone training entry point for FitNet, Attention Transfer, and supervised CE."""
import argparse
import csv
import json
import math
import re
import time
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data.cifar100 import build_cifar100_loaders
from .losses.attention_transfer import attention_loss
from .losses.fitnet import fitnet_loss
from .models.cifar_resnet import resnet18, resnet34
from .modules.projection import CHANNELS, Projection, parse_pairs
from .utils import (
    append_log_row,
    collect_env,
    dump_yaml,
    evaluate_accuracy,
    load_weights,
    load_yaml,
    measure_complexity,
    reseed_loader,
    set_seed,
    sha256_file,
    upsert_result_row,
    write_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_FIELDS = [
    "epoch",
    "lr",
    "loss_ce",
    "feature_raw",
    "feature_weighted",
    "total_loss",
    "train_top1",
    "val_top1",
    "epoch_time_sec",
]


def output_root(cfg: dict) -> Path:
    if cfg.get("run_tag"):
        return REPO_ROOT / "reproductions" / cfg["run_tag"]
    return REPO_ROOT / "results"


def ensure_inside_repo(path: Path) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(REPO_ROOT):
        raise ValueError("Output path must stay inside repository root")
    return resolved


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs/default.yaml"))
    p.add_argument("--method", choices=["fitnet", "at", "ce"])
    p.add_argument("--arch", choices=["resnet18", "resnet34"], default="resnet18", help="Model architecture (used when --method ce)")
    p.add_argument("--teacher-ckpt", help="Path to frozen ResNet-34 teacher weights (.pth)")
    p.add_argument("--layer-pairs", help="Comma-separated student:teacher layer pairs, e.g. layer3:layer3")
    p.add_argument("--projection", choices=["conv1x1", "identity"])
    p.add_argument("--feature-weight", type=float)
    p.add_argument("--experiment-id")
    p.add_argument("--data-root")
    p.add_argument("--download", action="store_true", help="Allow downloading CIFAR-100 if not present locally")
    p.add_argument("--run-tag", help="Isolated output directory under reproductions/<run-tag>")
    p.add_argument("--seed", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--device")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p


def experiment_id(distill: dict, seed: int = 42, arch: str = "resnet18") -> str:
    if distill["method"] == "ce":
        return f"ce_{arch}_s{seed}"
    proj = distill["projection"] if distill["method"] == "fitnet" else "none"
    pairs = distill["layer_pairs"].replace(":", "-").replace(",", "_")
    return f"{distill['method']}_{pairs}_{proj}_w{distill['feature_weight']:g}_s{seed}"


def resolve_config(args: argparse.Namespace) -> dict:
    cfg = load_yaml(args.config)
    distill = deepcopy(cfg["distillation"])
    for key in ["method", "layer_pairs", "projection", "feature_weight", "teacher_ckpt"]:
        val = getattr(args, key, None)
        if val is not None:
            distill[key] = val

    if distill["method"] not in ("fitnet", "at", "ce"):
        raise ValueError("method must be fitnet, at, or ce")
    if distill["method"] != "ce":
        parse_pairs(distill["layer_pairs"])
        if distill["projection"] not in ("conv1x1", "identity"):
            raise ValueError("Invalid projection")
        if not math.isfinite(distill["feature_weight"]) or distill["feature_weight"] < 0:
            raise ValueError("feature_weight must be finite and nonnegative")

    if args.epochs is not None and not args.debug and args.epochs != 200:
        raise ValueError("Short runs require --debug")
    if args.max_steps is not None and (not args.debug or args.max_steps < 1):
        raise ValueError("Positive --max-steps requires --debug")

    if args.run_tag:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_tag):
            raise ValueError("Unsafe run_tag; use only letters, digits, _ and -")
        cfg["run_tag"] = args.run_tag

    if args.data_root:
        cfg["dataset"]["data_root"] = args.data_root
    cfg["download"] = bool(args.download)
    cfg["arch"] = args.arch if distill["method"] == "ce" else "resnet18"
    cfg["experiment"]["seed"] = args.seed if args.seed is not None else int(cfg["experiment"]["seed"])
    cfg["train"]["epochs"] = args.epochs if args.epochs is not None else (1 if args.debug else int(cfg["train"]["epochs"]))
    if cfg["train"]["epochs"] < 1:
        raise ValueError("epochs must be positive")

    cfg["distillation"] = distill
    cfg["debug"] = bool(args.debug)
    cfg["max_steps"] = args.max_steps
    cfg["device"] = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg["experiment_id"] = args.experiment_id or experiment_id(distill, cfg["experiment"]["seed"], cfg["arch"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", cfg["experiment_id"]):
        raise ValueError("Unsafe experiment_id")
    return cfg


def compute_feature_loss(student_feats: dict, teacher_feats: dict, projections: nn.ModuleList, distill: dict) -> torch.Tensor:
    vals = []
    for idx, (s_layer, t_layer) in enumerate(parse_pairs(distill["layer_pairs"])):
        if distill["method"] == "fitnet":
            vals.append(fitnet_loss(projections[idx](student_feats[s_layer], teacher_feats[t_layer]), teacher_feats[t_layer]))
        else:
            vals.append(attention_loss(student_feats[s_layer], teacher_feats[t_layer]))
    return torch.stack(vals).mean()


def build_loaders(cfg: dict) -> dict:
    if cfg["debug"]:
        g = torch.Generator().manual_seed(123)
        ds = TensorDataset(torch.randn(8, 3, 32, 32, generator=g), torch.randint(100, (8,), generator=g))
        return {
            k: DataLoader(ds, batch_size=2, shuffle=(k == "train"), generator=torch.Generator().manual_seed(42))
            for k in ["train", "val", "test"]
        }
    return build_cifar100_loaders(cfg, download=cfg.get("download", False))


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    t = cfg["train"]
    return torch.optim.SGD(
        model.parameters(),
        lr=float(t["lr"]),
        momentum=float(t["momentum"]),
        weight_decay=float(t["weight_decay"]),
        nesterov=bool(t.get("nesterov", False)),
    )


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict) -> torch.optim.lr_scheduler.LRScheduler:
    t = cfg["train"]
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(t["epochs"]),
        eta_min=float(t.get("eta_min", 0.0)),
    )


def run(cfg: dict, resume: bool = False) -> dict:
    if not cfg["debug"] and not cfg.get("run_tag"):
        raise ValueError("Formal runs require --run-tag NAME so archived results are not overwritten")

    distill = cfg["distillation"]
    method = distill["method"]
    device = torch.device(cfg["device"])
    out_dir = ensure_inside_repo(output_root(cfg) / ("_debug" if cfg["debug"] else "experiments") / cfg["experiment_id"])
    status_file = out_dir / "status.json"

    teacher_path = Path(distill["teacher_ckpt"]) if distill.get("teacher_ckpt") else None
    if method == "ce":
        cfg["teacher_hash"] = None
    elif teacher_path and teacher_path.is_file():
        cfg["teacher_hash"] = sha256_file(teacher_path)
        sha_file = teacher_path.with_suffix(".sha256")
        if sha_file.is_file():
            expected = sha_file.read_text(encoding="utf-8").split()[0]
            if expected != cfg["teacher_hash"]:
                raise ValueError("Teacher checkpoint SHA256 mismatch")
    elif cfg["debug"]:
        cfg["teacher_hash"] = "DEBUG_RANDOM"
    else:
        raise FileNotFoundError(f"Teacher checkpoint missing: {distill.get('teacher_ckpt')!r}; pass --teacher-ckpt PATH")

    if status_file.exists() and json.loads(status_file.read_text(encoding="utf-8")).get("state") == "complete":
        if load_yaml(out_dir / "resolved_config.yaml") != cfg:
            raise ValueError("Completed experiment configuration mismatch")
        return json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    if out_dir.exists() and any(out_dir.iterdir()) and not resume:
        raise FileExistsError("Incomplete experiment exists; pass --resume explicitly")
    if resume and not (out_dir / "checkpoints/last.pth").is_file():
        raise FileNotFoundError("Resume requires checkpoints/last.pth")

    set_seed(cfg["experiment"]["seed"], deterministic=cfg["train"].get("deterministic", True))
    student = (resnet34() if cfg["arch"] == "resnet34" else resnet18()).to(device)
    projections = nn.ModuleList(
        [Projection(CHANNELS[s], CHANNELS[t], distill["projection"]) for s, t in parse_pairs(distill["layer_pairs"])]
        if method == "fitnet"
        else []
    ).to(device)

    teacher = None
    if method != "ce":
        teacher = resnet34().to(device).eval().requires_grad_(False)
        if teacher_path and teacher_path.is_file():
            load_weights(teacher, teacher_path, device)

    optimizer = build_optimizer(nn.ModuleList([student, projections]), cfg)
    scheduler = build_scheduler(optimizer, cfg)

    start_epoch = 0
    best_correct = -1
    best_epoch = 0

    if resume:
        ck = torch.load(out_dir / "checkpoints/last.pth", map_location=device, weights_only=False)
        if ck["config"] != cfg:
            raise ValueError("Resume configuration or teacher hash differs")
        student.load_state_dict(ck["student"])
        projections.load_state_dict(ck["projection"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"]
        best_correct = ck["best_correct"]
        best_epoch = ck["best_epoch"]
        log_csv = out_dir / "train_log.csv"
        if log_csv.exists():
            with log_csv.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            with log_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
                w.writeheader()
                w.writerows([r for r in rows if int(r["epoch"]) <= start_epoch])

    dl = build_loaders(cfg)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    dump_yaml(out_dir / "resolved_config.yaml", cfg)
    write_json(out_dir / "env.json", collect_env(device))
    write_json(status_file, {"state": "running"})

    try:
        for epoch in range(start_epoch, cfg["train"]["epochs"]):
            t0 = time.perf_counter()
            reseed_loader(dl["train"], cfg["experiment"]["seed"], epoch)
            student.train()
            projections.train()
            if teacher is not None:
                teacher.eval()

            totals = [0.0, 0.0, 0.0, 0.0]
            seen = 0
            correct = 0
            lr = optimizer.param_groups[0]["lr"]

            for step, (x, y) in enumerate(dl["train"]):
                if cfg["max_steps"] is not None and step >= cfg["max_steps"]:
                    break
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad(set_to_none=True)

                if method == "ce":
                    logits = student(x)
                    ce = nn.functional.cross_entropy(logits, y)
                    raw = torch.zeros((), device=device)
                    weighted = torch.zeros((), device=device)
                    loss = ce
                else:
                    logits, sf = student.forward_with_features(x)
                    with torch.no_grad():
                        _, tf = teacher.forward_with_features(x)
                    ce = nn.functional.cross_entropy(logits, y)
                    raw = compute_feature_loss(sf, tf, projections, distill)
                    weighted = distill["feature_weight"] * raw
                    loss = ce + weighted

                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss encountered")
                loss.backward()
                optimizer.step()

                n = len(y)
                seen += n
                correct += int((logits.argmax(dim=1) == y).sum().item())
                for i, v in enumerate([ce, raw, weighted, loss]):
                    totals[i] += float(v.detach()) * n

            val = evaluate_accuracy(student, dl["val"], device)
            scheduler.step()
            improved = val["correct"] > best_correct
            if improved:
                best_correct = val["correct"]
                best_epoch = epoch + 1

            ck = {
                "student": student.state_dict(),
                "projection": projections.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "best_correct": best_correct,
                "best_epoch": best_epoch,
                "config": cfg,
            }

            def _save(name: str) -> None:
                tmp = out_dir / "checkpoints" / f"{name}.tmp"
                torch.save(ck, tmp)
                tmp.replace(out_dir / "checkpoints" / f"{name}.pth")

            if improved:
                _save("best")
            _save("last")

            row = dict(
                zip(
                    LOG_FIELDS,
                    [
                        epoch + 1,
                        lr,
                        *[v / max(seen, 1) for v in totals],
                        correct / max(seen, 1),
                        val["top1"],
                        time.perf_counter() - t0,
                    ],
                )
            )
            append_log_row(out_dir / "train_log.csv", LOG_FIELDS, row)
            print(json.dumps({"experiment_id": cfg["experiment_id"], **row}), flush=True)
            with (out_dir / "train.log").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        best_ck = torch.load(out_dir / "checkpoints/best.pth", map_location=device, weights_only=False)
        student.load_state_dict(best_ck["student"])
        weights_path = out_dir / "checkpoints/weights.pth"
        torch.save(student.state_dict(), weights_path)
        (out_dir / "checkpoints/weights.sha256").write_text(f"{sha256_file(weights_path)}  weights.pth\n", encoding="utf-8")

        test_file = out_dir / "test_once.json"
        if test_file.exists():
            test = json.loads(test_file.read_text(encoding="utf-8"))
        else:
            test = evaluate_accuracy(student, dl["test"], device)
            write_json(test_file, test)

        method_name = {"fitnet": "FitNetSingleStage", "at": "AT", "ce": "CE"}[method]
        metrics = {
            "experiment_id": cfg["experiment_id"],
            "dataset": "CIFAR100",
            "teacher": "" if method == "ce" else "ResNet34",
            "student": "ResNet34" if cfg["arch"] == "resnet34" else "ResNet18",
            "method": method_name,
            "seed": cfg["experiment"]["seed"],
            "epochs": cfg["train"]["epochs"],
            "batch_size": cfg["dataset"]["train_batch_size"],
            "temperature": None,
            "alpha": None,
            "best_epoch": best_epoch,
            "top1_acc": 100.0 * test["top1"],
            "latency_ms": None,
            **measure_complexity(student),
            "best_val_top1": 100.0 * best_correct / len(dl["val"].dataset),
            "teacher_hash": cfg["teacher_hash"],
            "feature_config": distill,
            "debug": cfg["debug"],
        }
        write_json(out_dir / "metrics.json", metrics)
        if not cfg["debug"]:
            upsert_result_row(output_root(cfg) / "results.csv", metrics)
        write_json(status_file, {"state": "complete"})
        return metrics
    except Exception as exc:
        write_json(status_file, {"state": "failed", "error": repr(exc)})
        raise


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(run(resolve_config(args), resume=args.resume), indent=2))


if __name__ == "__main__":
    main()
