#!/usr/bin/env python3
"""Reproducible historical backtest runner for ml-pitfall-audit.

Evaluates scripts/pre_scan.py against curated upstream bugfix commits by scanning
each target file at `fix_commit~1` (before fix) and `fix_commit` (after fix).

Usage:
    python3 benchmarks/historical/run_backtest.py --repos-dir /tmp/backtest-repos [--fetch] [--format md|json]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import pre_scan  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "cases.json"


def ensure_repo(repos_dir: Path, repo_slug: str, local_dir: str, fetch: bool) -> Path:
    target = repos_dir / local_dir
    if target.exists():
        return target
    if not fetch:
        raise FileNotFoundError(
            f"Missing local clone {target}. Re-run with --fetch or clone https://github.com/{repo_slug}.git there."
        )
    repos_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git",
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            f"https://github.com/{repo_slug}.git",
            str(target),
        ],
        check=True,
    )
    return target


def read_git_blob(repo_dir: Path, rev: str, filepath: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "show", f"{rev}:{filepath}"],
        text=True,
    )


def scan_source(source: str, filepath: str) -> list[str]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / Path(filepath).name
        p.write_text(source, encoding="utf-8")
        findings = pre_scan.scan_file(p, {"A", "B", "C", "D"}, root=Path(td))
        return [f.pitfall_id for f in findings]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run historical real-bug backtest.")
    parser.add_argument("--repos-dir", type=Path, required=True, help="Directory holding git clones.")
    parser.add_argument("--cases", type=Path, default=CASES_PATH, help="Path to cases JSON (default: calibration cases.json).")
    parser.add_argument("--fetch", action="store_true", help="Clone missing repos with --filter=blob:none --no-checkout.")
    parser.add_argument("--format", choices=["md", "json"], default="md")
    args = parser.parse_args(argv)

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results = []
    detected_and_cleared = 0

    for case in cases:
        repo_dir = ensure_repo(args.repos_dir, case["repo"], case["local_dir"], args.fetch)
        fix_sha = case["fix_commit"]
        before_ids = scan_source(read_git_blob(repo_dir, f"{fix_sha}~1", case["file"]), case["file"])
        after_ids = scan_source(read_git_blob(repo_dir, fix_sha, case["file"]), case["file"])

        expected = case["expected_pitfall_id"]
        hit_before = expected in before_ids
        cleared_after = expected not in after_ids
        if hit_before and cleared_after:
            status = "DETECTED_AND_CLEARED"
            detected_and_cleared += 1
        elif hit_before:
            status = "HIT_NOT_CLEARED"
        else:
            status = "MISSED_BY_AST"

        results.append(
            {
                "id": case["id"],
                "repo": case["repo"],
                "fix_commit": fix_sha,
                "file": case["file"],
                "expected": expected,
                "before_hits": before_ids,
                "after_hits": after_ids,
                "status": status,
                "summary": case["summary"],
            }
        )

    if args.format == "json":
        print(json.dumps({"detected_and_cleared": detected_and_cleared, "total": len(cases), "results": results}, indent=2))
        return 0

    print(f"# Historical Backtest ({detected_and_cleared}/{len(cases)} detected before fix and cleared after fix)\n")
    print("| ID | Repo | Commit | Expected | Before | After | Status |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        short = r["fix_commit"][:8]
        url = f"https://github.com/{r['repo']}/commit/{r['fix_commit']}"
        print(
            f"| {r['id']} | `{r['repo']}` | [`{short}`]({url}) | `{r['expected']}` | `{r['before_hits']}` | `{r['after_hits']}` | `{r['status']}` |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
