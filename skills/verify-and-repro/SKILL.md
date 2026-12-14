---
name: verify-and-repro
description: Mandatory anti-false-positive verification gate. Every candidate ML pitfall must be verified with a minimal runnable reproduction script before being marked CONFIRMED or proposed as an upstream PR.
---

# Mandatory Verification & Reproduction Gate

No candidate finding from `scripts/pre_scan.py` or code reading may be reported as `CONFIRMED` until it passes this gate.

## Verification Protocol

1. **Write a minimal standalone repro** (5-20 lines of Python, CPU-only whenever possible, using tiny synthetic tensors or a 5-row dummy dataset):
   - Import or copy the exact faulty function/logic from the target repo.
   - Construct the smallest input that triggers the silent pitfall (e.g., `(4, 1)` vs `(4,)` for `ML-A3`; 5 samples across 2 ranks for `ML-A2`; 1 NaN sample among 4 for `ML-C2`).
   - Print both the **actual output** and the **expected output**.
2. **Run the repro** and capture exact stdout/stderr.
3. **Classify the finding**:
   - **`CONFIRMED`**: Repro ran cleanly and produced a concrete, indisputable numerical or behavioral discrepancy.
   - **`NEEDS_CHECK`**: Code looks suspicious, but environment/data/hardware prevented running a repro, OR the behavior might be intentional under caller invariants.
   - **`DISMISSED`**: Repro or caller inspection shows no actual discrepancy. Drop from the report.

## Upstream PR Gate

Only `CONFIRMED` findings may be turned into an upstream PR:
- Check `git log` / open issues / open PRs first to avoid duplicates.
- Draft the PR strictly from `templates/responsible-pr.md`.
- Keep the patch minimal (typically 1-30 lines) plus 1 focused regression test.
