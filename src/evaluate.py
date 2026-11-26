"""Inspect exported pure-student complexity (params, FLOPs) and optional latency."""
import argparse
import json
from pathlib import Path
import torch
from .models.cifar_resnet import resnet18
from .train import REPO_ROOT, ensure_inside_repo
from .utils import benchmark_latency, load_weights, measure_complexity, sha256_file, write_json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, help="Path to exported ResNet-18 weights.pth")
    p.add_argument("--device", default="cpu")
    p.add_argument("--latency", action="store_true", help="Benchmark batch-size-1 inference latency")
    p.add_argument("--output", default=str(REPO_ROOT / "reports/student_complexity.json"))
    args = p.parse_args()

    device = torch.device(args.device)
    model = resnet18().to(device)
    load_weights(model, args.weights, device)
    model.eval()

    result = measure_complexity(model)
    result["sha256"] = sha256_file(args.weights)
    if args.latency:
        result["local_reference_latency"] = benchmark_latency(model, device, warmup=100, repeats=1000)

    write_json(ensure_inside_repo(Path(args.output)), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
