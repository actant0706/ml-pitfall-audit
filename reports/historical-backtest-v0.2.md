# Historical Real-Bug Backtest (`v0.1.0` -> `v0.2.0`)

To avoid relying solely on synthetic unit tests, we evaluated `scripts/pre_scan.py` on **10 already-merged silent bugfix commits** across three high-star open-source ML repositories (`EleutherAI/lm-evaluation-harness`, `huggingface/pytorch-image-models`, and `huggingface/trl`).

For each case, we scan the exact target file at:
- **`fix_commit~1`** (immediately before the upstream fix) — checks whether the bug is flagged, and
- **`fix_commit`** (immediately after the upstream fix) — checks whether the alert clears cleanly without lingering noise.

All 10 cases are historical, already-fixed commits; no upstream PRs or issues were opened for this benchmark.

---

## Summary

| Version | Synthetic Benchmark (24 cases) | Historical Real-Bug Backtest (10 cases) | Takeaway |
| --- | --- | --- | --- |
| **`v0.1.0`** | 12/12 positives, 0/12 false positives | **0 / 10** detected | Synthetic tests hid real-world AST blind spots |
| **`v0.2.0`** | 12/12 positives, 0/12 false positives | **7 / 10** detected before fix & cleared after fix | 3 general-purpose AST rules fixed real misses; 3 semantic bugs remain LLM-skill territory |

---

## Per-Commit Results (`v0.2.0`)

| ID | Repository | Upstream Fix Commit | Class | Before (`~1`) | After (`fix`) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `H01` | `EleutherAI/lm-evaluation-harness` | [`8d7d2132`](https://github.com/EleutherAI/lm-evaluation-harness/commit/8d7d21321bfc2f07278ab8d227c87a9040a95ee3) | `ML-A1` | `['ML-A1']` | `[]` | **DETECTED + CLEARED** |
| `H02` | `huggingface/pytorch-image-models` | [`5e6d2074`](https://github.com/huggingface/pytorch-image-models/commit/5e6d20745c672eb4cd07ce7f2064660c047212b2) | `ML-C1` | `['ML-C1']` | `[]` | **DETECTED + CLEARED** |
| `H03` | `huggingface/pytorch-image-models` | [`2845814e`](https://github.com/huggingface/pytorch-image-models/commit/2845814ea6ddf6b570ec3e571af7af3eedca0127) | `ML-C1` | `['ML-C1']` | `[]` | **DETECTED + CLEARED** |
| `H04` | `huggingface/pytorch-image-models` | [`56467ad5`](https://github.com/huggingface/pytorch-image-models/commit/56467ad5f2b443d454df1a5bb8b23c04697823c7) | `ML-C1` | `['ML-C1']` | `[]` | **DETECTED + CLEARED** |
| `H05` | `huggingface/trl` | [`c949b66f`](https://github.com/huggingface/trl/commit/c949b66f01bab4c444c0a7abd26ab23d6e746828) | `ML-D1` | `['ML-D1']` | `[]` | **DETECTED + CLEARED** |
| `H06` | `huggingface/trl` | [`6f99f42f`](https://github.com/huggingface/trl/commit/6f99f42f724123409422f2fad42bf56fa91f366f) | `ML-D1` | `['ML-D1']` | `[]` | **DETECTED + CLEARED** |
| `H07` | `huggingface/trl` | [`d14f7f3e`](https://github.com/huggingface/trl/commit/d14f7f3eb274c77490cf1fc34b2d379288adb794) | `ML-D1` | `['ML-D1']` | `[]` | **DETECTED + CLEARED** |
| `H08` | `huggingface/trl` | [`39e96394`](https://github.com/huggingface/trl/commit/39e96394a9f36c7bb9174f638c206ce0e531ea71) | `ML-A1` | `[]` | `[]` | `MISSED_BY_AST` |
| `H09` | `huggingface/trl` | [`4db63af9`](https://github.com/huggingface/trl/commit/4db63af98b6437b18208a34455b6b10692086800) | `ML-A3` | `[]` | `[]` | `MISSED_BY_AST` |
| `H10` | `huggingface/pytorch-image-models` | [`0b0d83db`](https://github.com/huggingface/pytorch-image-models/commit/0b0d83dbfa75d5f836cfb2fb3fb2e04b98d93812) | `ML-B3` | `[]` | `[]` | `MISSED_BY_AST` |

---

## Honest Analysis of the 3 AST Misses

Static AST pre-scanning is intentionally a **Stage-1 candidate filter**, not a full semantic verifier:

- **`H08` (`trl@39e96394`)**: Using `self.control.should_evaluate` instead of `self.model.training` is a framework-state semantics bug that AST syntax rules cannot distinguish without HuggingFace `Trainer` lifecycle reasoning.
- **`H09` (`trl@4db63af9`)**: `if advantages.dim() == 1: advantages = advantages` is a no-op tensor-shape bug requiring runtime/symbolic shape reasoning.
- **`H10` (`timm@0b0d83db`)**: Calling `super().__iter__()` in `MultiEpochsDataLoader.__init__` before `DistributedSampler.set_epoch()` requires cross-method lifecycle reasoning.

These 3 cases illustrate why `ml-pitfall-audit` pairs `scripts/pre_scan.py` with domain `SKILL.md` deep-reads and the mandatory `verify-and-repro` gate.

---

## Reproduce Locally

```bash
python3 benchmarks/historical/run_backtest.py --repos-dir /tmp/backtest-repos --fetch --format md
```
