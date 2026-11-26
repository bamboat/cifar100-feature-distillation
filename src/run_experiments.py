"""Validation-only bounded 6+9 experiment scheduler for FitNet and Attention Transfer."""
import copy
from .train import build_parser, experiment_id, output_root, resolve_config, run
from .utils import write_json


def initial_candidates():
    return [
        {"method": m, "layer_pairs": "layer3:layer3", "projection": "conv1x1", "feature_weight": w}
        for m, weights in [("fitnet", [0.1, 1.0, 10.0]), ("at", [1.0, 10.0, 100.0])]
        for w in weights
    ]


def followup_ablations(selected: dict):
    rows = []
    for method in ["fitnet", "at"]:
        for layer_idx in [1, 2, 4]:
            rows.append(
                {
                    "method": method,
                    "layer_pairs": f"layer{layer_idx}:layer{layer_idx}",
                    "projection": "conv1x1",
                    "feature_weight": selected[method],
                }
            )
    rows.extend(
        [
            {
                "method": "at",
                "layer_pairs": "layer2:layer2,layer3:layer3,layer4:layer4",
                "projection": "conv1x1",
                "feature_weight": selected["at"],
            },
            {
                "method": "fitnet",
                "layer_pairs": "layer3:layer3",
                "projection": "identity",
                "feature_weight": selected["fitnet"],
            },
            {
                "method": "fitnet",
                "layer_pairs": "layer2:layer3",
                "projection": "conv1x1",
                "feature_weight": selected["fitnet"],
            },
        ]
    )
    return rows


def main() -> None:
    p = build_parser()
    p.add_argument("--execute", action="store_true", help="Actually execute all 15 runs (otherwise only write schedule)")
    args = p.parse_args()
    if args.debug:
        raise ValueError("Experiment matrix is for formal runs only; use src.train --debug for smoke tests")
    if args.execute and not args.run_tag:
        raise ValueError("Use --run-tag NAME so archived results are not overwritten")

    cfg = resolve_config(args)
    rows = initial_candidates()
    dest = output_root(cfg)
    write_json(
        dest / "reports/schedule.json",
        {
            "selection": rows,
            "followup": "9 runs generated only after all 6 layer3 validation scores exist",
            "total": 15,
        },
    )
    if not args.execute:
        print("6 selection runs planned; 9 follow-ups depend on validation selection. Pass --execute to run.")
        return

    def _exec(patch: dict) -> dict:
        c = copy.deepcopy(cfg)
        c["distillation"].update(patch)
        c["experiment_id"] = experiment_id(c["distillation"], c["experiment"]["seed"])
        has_last = (dest / "experiments" / c["experiment_id"] / "checkpoints/last.pth").is_file()
        return run(c, resume=bool(args.resume and has_last))

    metrics = [_exec(patch) for patch in rows]
    selected = {
        m: min(
            [x for x in metrics if x["feature_config"]["method"] == m],
            key=lambda x: (-x["best_val_top1"], x["feature_config"]["feature_weight"]),
        )["feature_config"]["feature_weight"]
        for m in ["fitnet", "at"]
    }
    follow = followup_ablations(selected)
    write_json(dest / "reports/selected_weights.json", {"selected": selected, "followup": follow})
    for patch in follow:
        _exec(patch)


if __name__ == "__main__":
    main()
