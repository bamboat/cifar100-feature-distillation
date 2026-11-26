import copy
import shutil
import unittest
import uuid
from unittest.mock import patch
import torch

from src import train


class ResumeTest(unittest.TestCase):
    def test_resume_identical_and_config_guard(self):
        torch.set_num_threads(2)
        tag = "test_" + uuid.uuid4().hex[:8]
        args = train.build_parser().parse_args(
            ["--debug", "--epochs", "2", "--max-steps", "2", "--run-tag", tag, "--experiment-id", "resume_run"]
        )
        cfg = train.resolve_config(args)
        original = train.evaluate_accuracy
        calls = [0]

        def interrupted(*a, **kw):
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError("simulated interruption")
            return original(*a, **kw)

        try:
            with patch.object(train, "evaluate_accuracy", side_effect=interrupted):
                with self.assertRaises(RuntimeError):
                    train.run(cfg)

            altered = copy.deepcopy(cfg)
            altered["distillation"]["feature_weight"] = 2.0
            with self.assertRaises(ValueError):
                train.run(altered, resume=True)

            train.run(cfg, resume=True)

            full = copy.deepcopy(cfg)
            full["experiment_id"] = "full_run"
            train.run(full)

            def load_ck(c):
                p = train.output_root(c) / "_debug" / c["experiment_id"] / "checkpoints/last.pth"
                return torch.load(p, weights_only=False)

            a, b = load_ck(cfg), load_ck(full)
            for group in ["student", "projection"]:
                for key in a[group]:
                    torch.testing.assert_close(a[group][key], b[group][key], rtol=0, atol=0)
            self.assertEqual(a["scheduler"], b["scheduler"])
            self.assertEqual(a["optimizer"]["param_groups"], b["optimizer"]["param_groups"])
            for key, state in a["optimizer"]["state"].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, b["optimizer"]["state"][key][name], rtol=0, atol=0)

            out = train.output_root(cfg) / "_debug" / cfg["experiment_id"] / "checkpoints"
            best = torch.load(out / "best.pth", weights_only=False)["student"]
            weights = torch.load(out / "weights.pth", weights_only=True)
            for k in best:
                torch.testing.assert_close(best[k], weights[k], rtol=0, atol=0)

            with patch.object(train, "evaluate_accuracy", side_effect=AssertionError("completed run must skip")):
                train.run(cfg)
        finally:
            shutil.rmtree(train.REPO_ROOT / "reproductions" / tag, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
