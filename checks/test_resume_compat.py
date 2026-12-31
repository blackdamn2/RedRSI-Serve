"""Offline checks for CLI preflight, migration and checkpoint preservation."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from checks.test_hongteng_gates import SPEC, point, window
from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.resume import effective_spec
from redrsi_serve.run import _build_parser, _resume_preflight, cmd_start, main
from redrsi_serve.run_spec import DEFAULT_GATES, RunSpecError, load_run_spec


class ResumeCompatibilityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.argv = ["start", "--model", str(self.root), "--resume-dir", str(self.run)]
        self.spec = deepcopy(SPEC)
        self.spec["budget"] = {"wall_minutes": 20}
        sample = window()
        sample["baseline_windows"] = [window() for _ in range(3)]
        self.board = dict(status="stopped", stop_reason="paused", current_commit="best",
                          wall_sec=60, baseline_tok_s=300, run_spec=self.spec,
                          operating_point=point(sample, self.spec))
        self.path = self.run / "run_spec.json"
        self.write_checkpoint()

    def write_checkpoint(self):
        (self.run / "shared_board.json").write_text(json.dumps(self.board))
        self.path.write_text(json.dumps(self.spec))

    def preflight(self, *options):
        args = _build_parser().parse_args(self.argv + list(options))
        return _resume_preflight(args, self.run)[1]

    def test_omitted_and_explicit_defaults_retain_original_policy(self):
        new = effective_spec(self.spec)
        del new["operating_point"]["requests"]
        self.path.write_text(json.dumps(new))
        self.assertEqual(self.preflight(), self.spec)

    def test_reject_real_changes_with_field_paths(self):
        for section, key, value in (
            ("gates", "track_regression_cap_pct", 0),
            ("budget", "max_invalid_retries", 0),
            ("operating_point", "requests", 20),
            ("operating_point", "client_concurrency", 5),
            ("workload", "ignore_eos", False),
            ("slo", "watermark", {"avg_tpot_ms": 15, "p50_ttft_ms": 5000}),
            ("extra", "unknown", True),
        ):
            with self.subTest(key=key):
                new = deepcopy(self.spec)
                new.setdefault(section, {})[key] = value
                self.path.write_text(json.dumps(new))
                with self.assertRaisesRegex(RunSpecError, section + r"\." + key):
                    self.preflight()

    def test_cli_policy_and_budget_overrides_checked_before_spawn(self):
        for option, value, reason in (("--max-minutes", "30", "authoritative"),
                                      ("--benchmark-timeout-factor", "2", "benchmark_timeout_factor"),
                                      ("--profile-mode", "fast", "full_shape")):
            with self.subTest(option=option), self.assertRaisesRegex(RunSpecError, reason):
                self.preflight(option, value)
        with self.assertRaisesRegex(RunSpecError, "adaptive_repeats"):
            self.preflight("--adaptive-repeats")

    def test_budget_presence_controls_cli_ownership(self):
        self.spec.pop("budget")
        self.write_checkpoint()
        self.path.write_text(json.dumps(dict(self.spec, budget={})))
        with self.assertRaisesRegex(RunSpecError, "budget"):
            self.preflight()

    def test_old_and_new_boards_pin_old_defaults(self):
        for snapshot in (None, effective_spec(self.spec)):
            self.board["effective_run_spec"] = snapshot
            self.write_checkpoint()
            with patch.dict(DEFAULT_GATES, track_regression_cap_pct=30):
                self.assertEqual(self.preflight()["gates"]["track_regression_cap_pct"], 25)
                self.path.write_text(json.dumps(dict(self.spec, gates={"track_regression_cap_pct": 30})))
                with self.assertRaisesRegex(RunSpecError, "track_regression_cap_pct"):
                    self.preflight()

    def test_compatible_checkpoint_migrates_only_on_resume_and_keeps_original(self):
        self.spec["spec_version"] = "1.2"
        self.write_checkpoint()
        with self.assertRaises(RunSpecError):
            load_run_spec(str(self.path))
        args = _build_parser().parse_args(self.argv)
        checkpoint, migrated = _resume_preflight(args, self.run)
        self.assertEqual(migrated["spec_version"], "1.3")
        self.assertEqual(checkpoint["run_spec"], self.spec)
        board = SharedOptimizationBoard(self.run, "model", "gpu", 16)
        self.assertTrue(board.restore_from_existing(checkpoint))
        board.set_run_spec(migrated)
        restored = json.loads(board.board_file.read_text())
        self.assertEqual(restored["original_run_spec"], self.spec)
        self.assertEqual(restored["current_commit"], "best")
        self.assertEqual(restored["effective_run_spec"], effective_spec(migrated))
        self.assertEqual(self.preflight(), migrated)

    def test_unsupported_or_insufficient_evidence_is_not_relabelled(self):
        for version in ("1.1", "1.2", "2.0"):
            self.spec["spec_version"] = version
            self.board["operating_point"]["baseline_windows"] = []
            self.write_checkpoint()
            with self.subTest(version=version), self.assertRaisesRegex(RunSpecError, "fresh baseline"):
                self.preflight()

    def test_legacy_cannot_acquire_a_contract(self):
        self.board["run_spec"] = None
        self.write_checkpoint()
        with self.assertRaisesRegex(RunSpecError, "legacy"):
            self.preflight()
        self.path.unlink()
        self.assertIsNone(self.preflight())

    def test_explicit_path_and_missing_operating_point(self):
        supplied = self.root / "original.json"
        self.path.rename(supplied)
        with self.assertRaisesRegex(RunSpecError, "missing"):
            self.preflight()
        self.assertEqual(self.preflight("--run-spec", str(supplied)), self.spec)
        self.board["operating_point"] = None
        self.write_checkpoint()
        with self.assertRaisesRegex(RunSpecError, "OperatingPoint"):
            self.preflight()

    def test_saved_policy_cannot_enable_adaptive_repeats_without_evidence(self):
        self.spec["gates"] = {"adaptive_repeats": True}
        self.write_checkpoint()
        with self.assertRaisesRegex(RunSpecError, "adaptive_repeats"):
            self.preflight()

    def test_inconsistent_old_evidence_and_unknown_extensions(self):
        self.spec["spec_version"] = "1.2"
        self.board["operating_point"]["serving_width"] = 8
        self.write_checkpoint()
        with self.assertRaisesRegex(RunSpecError, "serving_width"):
            self.preflight()
        self.spec.update(spec_version="1.3", extension=[True])
        self.board["operating_point"]["serving_width"] = 16
        self.write_checkpoint()
        self.path.write_text(json.dumps(dict(self.spec, extension=[1])))
        with self.assertRaisesRegex(RunSpecError, "extension"):
            self.preflight()

    def test_missing_or_partial_checkpoint_cannot_trigger_fresh_bootstrap(self):
        self.board["baseline_tok_s"] = 0
        self.write_checkpoint()
        with self.assertRaisesRegex(RunSpecError, "baseline"):
            self.preflight()
        (self.run / "shared_board.json").unlink()
        with self.assertRaisesRegex(RunSpecError, "shared_board.json"):
            self.preflight()

    def test_dry_run_and_rejected_start_have_no_side_effects(self):
        def files():
            return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

        (self.root / "latest").write_text("other")
        (self.run / "daemon.pid").write_text("old")
        with patch("redrsi_serve.run.subprocess.Popen") as spawn, patch("redrsi_serve.run._update_latest_symlink") as link:
            for compatible in (True, False):
                if not compatible:
                    self.path.write_text(json.dumps(dict(self.spec, gates={"drift_floor_pct": 0})))
                before = files()
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(main(self.argv + ["--check-resume"]), 0 if compatible else 2)
                self.assertEqual(json.loads(out.getvalue())["compatible"], compatible)
                if not compatible:
                    for option in ("--foreground", "--daemon"):
                        with self.assertRaisesRegex(RunSpecError, "drift_floor_pct"):
                            cmd_start(_build_parser().parse_args(self.argv + [option]))
                self.assertEqual(files(), before)
            spawn.assert_not_called()
            link.assert_not_called()
