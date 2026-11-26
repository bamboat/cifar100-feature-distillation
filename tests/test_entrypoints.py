import unittest
from unittest.mock import patch

from src.run_experiments import followup_ablations, initial_candidates, main as run_matrix_main
from src.train import REPO_ROOT, build_parser, output_root, resolve_config


class EntryTests(unittest.TestCase):
    def test_isolated_output_and_defaults(self):
        cfg = resolve_config(build_parser().parse_args(["--run-tag", "entry_test"]))
        self.assertEqual(output_root(cfg), REPO_ROOT / "reproductions/entry_test")
        self.assertEqual(cfg["train"]["epochs"], 200)
        self.assertEqual(cfg["dataset"]["train_batch_size"], 128)

    def test_reject_path_escape(self):
        for tag in ["../escape", "a/b", ".."]:
            with self.assertRaises(ValueError):
                resolve_config(build_parser().parse_args(["--debug", "--run-tag", tag]))

    def test_formal_execute_requires_tag(self):
        with patch("sys.argv", ["run_experiments", "--execute"]):
            with self.assertRaisesRegex(ValueError, "run-tag"):
                run_matrix_main()

    def test_matrix_counts(self):
        self.assertEqual(len(initial_candidates()), 6)
        self.assertEqual(len(followup_ablations({"fitnet": 0.1, "at": 10.0})), 9)


if __name__ == "__main__":
    unittest.main()
