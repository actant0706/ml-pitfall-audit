"""Unit tests for scripts/pre_scan.py across all 12 positive and 12 negative benchmark cases."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import pre_scan  # noqa: E402

POSITIVE_EXPECTED = {
    "ml_a1_missing_eval.py": "ML-A1",
    "ml_a2_ddp_mean.py": "ML-A2",
    "ml_a3_broadcast_loss.py": "ML-A3",
    "ml_b1_fit_before_split.py": "ML-B1",
    "ml_b2_group_leakage.py": "ML-B2",
    "ml_b3_worker_seed.py": "ML-B3",
    "ml_c1_silent_fallback.py": "ML-C1",
    "ml_c2_swallowed_eval.py": "ML-C2",
    "ml_c3_dead_config.py": "ML-C3",
    "ml_d1_grad_accum.py": "ML-D1",
    "ml_d2_optimizer_order.py": "ML-D2",
    "ml_d3_strict_false.py": "ML-D3",
}

ALL_FAMILIES = {"A", "B", "C", "D"}


class TestPreScanBenchmark(unittest.TestCase):
    def test_all_12_positives_detected(self) -> None:
        pos_dir = ROOT / "benchmarks" / "positives"
        for filename, expected_id in POSITIVE_EXPECTED.items():
            path = pos_dir / filename
            with self.subTest(file=filename, expected=expected_id):
                findings = pre_scan.scan_file(path, families=ALL_FAMILIES, root=pos_dir)
                found_ids = [f.pitfall_id for f in findings]
                self.assertEqual(
                    found_ids,
                    [expected_id],
                    f"Expected exactly [{expected_id}] in {filename}, got {found_ids}",
                )

    def test_all_12_negatives_zero_false_positives(self) -> None:
        neg_dir = ROOT / "benchmarks" / "negatives"
        neg_files = sorted(neg_dir.glob("*.py"))
        self.assertEqual(len(neg_files), 12)
        for path in neg_files:
            with self.subTest(file=path.name):
                findings = pre_scan.scan_file(path, families=ALL_FAMILIES, root=neg_dir)
                self.assertEqual(
                    findings,
                    [],
                    f"Expected 0 false positives in {path.name}, got {[(f.pitfall_id, f.line, f.title) for f in findings]}",
                )

    def test_cli_json_and_family_filter(self) -> None:
        pos_dir = ROOT / "benchmarks" / "positives"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "pre_scan.py"), str(pos_dir), "--families", "A,C", "--format", "json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        families = {item["family"] for item in data}
        self.assertEqual(families, {"A", "C"})
        ids = {item["pitfall_id"] for item in data}
        self.assertTrue({"ML-A1", "ML-A2", "ML-A3", "ML-C1", "ML-C2", "ML-C3"}.issubset(ids))

    def test_cli_markdown_output(self) -> None:
        neg_dir = ROOT / "benchmarks" / "negatives"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "pre_scan.py"), str(neg_dir), "--format", "md"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("No candidate pitfalls flagged.", proc.stdout)


if __name__ == "__main__":
    unittest.main()
