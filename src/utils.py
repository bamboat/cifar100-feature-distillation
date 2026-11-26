"""Self-contained utilities for seeding, IO, evaluation, complexity, and latency."""
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path
from typing import Dict, List, Union
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

RESULT_FIELDS = [
    "experiment_id",
    "dataset",
    "teacher",
    "student",
    "method",
    "seed",
    "epochs",
    "batch_size",
    "temperature",
    "alpha",
    "best_epoch",
    "top1_acc",
    "params_m",
    "flops_g",
    "latency_ms",
]


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def reseed_loader(loader, seed: int, epoch: int) -> None:
    gen = getattr(loader, "generator", None)
    if gen is not None:
        gen.manual_seed(seed + epoch)


def load_yaml(path: Union[str, Path]) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(path: Union[str, Path], data: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def write_json(path: Union[str, Path], data: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_env(device: torch.device) -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info


def append_log_row(path: Union[str, Path], fieldnames: List[str], row: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = not p.exists() or p.stat().st_size == 0
    with p.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def upsert_result_row(path: Union[str, Path], metrics: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    formatted = {k: ("" if metrics.get(k) is None else metrics.get(k)) for k in RESULT_FIELDS}
    updated = False
    for i, r in enumerate(rows):
        if r.get("experiment_id") == formatted["experiment_id"]:
            rows[i] = formatted
            updated = True
            break
    if not updated:
        rows.append(formatted)
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_weights(model: nn.Module, path: Union[str, Path], device: torch.device) -> None:
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "student" in state and "conv1.weight" not in state:
        state = state["student"]
    model.load_state_dict(state, strict=True)


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader, device: torch.device) -> Dict[str, float]:
    training = model.training
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.size(0))
    model.train(training)
    return {"correct": correct, "total": total, "top1": correct / max(total, 1)}


def measure_complexity(model: nn.Module) -> Dict[str, Union[int, float, str]]:
    device = next(model.parameters()).device
    training = model.training
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(torch.zeros(1, 3, 32, 32, device=device))
    flops = int(counter.get_total_flops())
    model.train(training)
    return {
        "params": params,
        "params_m": params / 1e6,
        "flops": flops,
        "flops_g": flops / 1e9,
        "macs": flops / 2,
    }


@torch.no_grad()
def benchmark_latency(model: nn.Module, device: torch.device, warmup: int = 100, repeats: int = 1000) -> Dict[str, float]:
    training = model.training
    model.eval()
    x = torch.zeros(1, 3, 32, 32, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    model.train(training)
    return {"batch_size": 1, "warmup": warmup, "repeats": repeats, "latency_ms": elapsed_ms / repeats}
