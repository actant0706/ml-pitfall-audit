# Historical Real-Bug Backtest (`v0.1.0` -> `v0.2.0`)

We evaluate `scripts/pre_scan.py` on **two strictly separated historical datasets** of already-merged silent bugfix commits (scanning `fix_commit~1` before the fix vs `fix_commit` after the fix):

1. **Calibration Set (in-sample, 10 commits)** — `lm-evaluation-harness`, `timm`, `trl`. Rules in `v0.2.0` were updated **after** inspecting these commits, so this is **NOT** a blind test.
2. **Hold-out Blind Test (out-of-sample, 10 commits)** — `hiyouga/LLaMA-Factory`, `volcengine/verl`, `ultralytics/ultralytics`. Evaluated against **frozen `v0.2.0`** with **zero rule changes**.

All 20 cases are historical, already-fixed commits; no upstream PRs or issues were opened.

---

## Summary

| Evaluation Split | Status | `v0.1.0` | `v0.2.0` (frozen) | What It Actually Shows |
| --- | --- | --- | --- | --- |
| Synthetic unit tests (`benchmarks/positives` & `negatives`) | In-sample toy examples | 12/12 pos, 0/12 FP | 12/12 pos, 0/12 FP | Verifies scanner mechanics only; does **not** measure real-world recall |
| Historical Calibration Set (`cases.json`, 10 commits) | **In-sample** (rules tuned after inspection) | **0 / 10** | **7 / 10** detected & cleared | Confirms the 3 newly added AST rules fire on their target patterns and clear after fix |
| Historical Hold-out Blind Test (`blind_cases.json`, 10 commits) | **Out-of-sample blind** (zero rule edits) | — | **0 / 10** | **Key finding:** static AST rules alone do **not** generalize to unseen real-world ML silent bugs |

---

## 1. Hold-out Blind Test (`blind_cases.json`, Frozen `v0.2.0`, Out-of-Sample)

| ID | Repository | Upstream Fix Commit | Class | Before (`~1`) | After (`fix`) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `B01` | `hiyouga/LLaMA-Factory` | [`1b47415a`](https://github.com/hiyouga/LLaMA-Factory/commit/1b47415a2f584c168dcd0323f0ef28fdd5fa5e7f) | `ML-D1` | `[]` | `[]` | `MISSED_BY_AST` |
| `B02` | `hiyouga/LLaMA-Factory` | [`bd30c000`](https://github.com/hiyouga/LLaMA-Factory/commit/bd30c0003b21cefb6f6cfcc6f2ed42c8ef8bc1c9) | `ML-D1` | `[]` | `[]` | `MISSED_BY_AST` |
| `B03` | `hiyouga/LLaMA-Factory` | [`39169986`](https://github.com/hiyouga/LLaMA-Factory/commit/39169986ef4c0c3333ccf8e858952d85a1e39085) | `ML-D1` | `[]` | `[]` | `MISSED_BY_AST` |
| `B04` | `volcengine/verl` | [`610606ce`](https://github.com/volcengine/verl/commit/610606cea2c32467602bf4c3308c79a58781bef9) | `ML-C1` | `[]` | `[]` | `MISSED_BY_AST` |
| `B05` | `volcengine/verl` | [`2dc537b8`](https://github.com/volcengine/verl/commit/2dc537b87e757d2ecf9321149e87ddc5ea957f70) | `ML-C1` | `[]` | `[]` | `MISSED_BY_AST` |
| `B06` | `volcengine/verl` | [`9ac85640`](https://github.com/volcengine/verl/commit/9ac85640765b29d3079292fbfbb5c0c130f5c18e) | `ML-D2` | `[]` | `[]` | `MISSED_BY_AST` |
| `B07` | `volcengine/verl` | [`694e44e2`](https://github.com/volcengine/verl/commit/694e44e282129c178147b83330e8c7cca1911ce8) | `ML-D3` | `[]` | `[]` | `MISSED_BY_AST` |
| `B08` | `ultralytics/ultralytics` | [`89e19deb`](https://github.com/ultralytics/ultralytics/commit/89e19deb197e375cde465c062364fddc7430137a) | `ML-C1` | `[]` | `[]` | `MISSED_BY_AST` |
| `B09` | `ultralytics/ultralytics` | [`2f9a6043`](https://github.com/ultralytics/ultralytics/commit/2f9a60438798f6139464cbdfad910917e2375026) | `ML-D1` | `[]` | `[]` | `MISSED_BY_AST` |
| `B10` | `ultralytics/ultralytics` | [`e6099221`](https://github.com/ultralytics/ultralytics/commit/e60992214c91d3ba169965053af69d6eb233b45e) | `ML-D1` | `[]` | `[]` | `MISSED_BY_AST` |

---

## 2. Calibration Set (`cases.json`, In-Sample — Not a Blind Test)

Rules in `v0.2.0` were refined after inspecting these 10 commits:

| ID | Repository | Upstream Fix Commit | Class | Before (`~1`) | After (`fix`) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `H01` | `EleutherAI/lm-evaluation-harness` | [`8d7d2132`](https://github.com/EleutherAI/lm-evaluation-harness/commit/8d7d21321bfc2f07278ab8d227c87a9040a95ee3) | `ML-A1` | `['ML-A1']` | `[]` | `DETECTED_AND_CLEARED` |
| `H02` | `huggingface/pytorch-image-models` | [`5e6d2074`](https://github.com/huggingface/pytorch-image-models/commit/5e6d20745c672eb4cd07ce7f2064660c047212b2) | `ML-C1` | `['ML-C1']` | `[]` | `DETECTED_AND_CLEARED` |
| `H03` | `huggingface/pytorch-image-models` | [`2845814e`](https://github.com/huggingface/pytorch-image-models/commit/2845814ea6ddf6b570ec3e571af7af3eedca0127) | `ML-C1` | `['ML-C1']` | `[]` | `DETECTED_AND_CLEARED` |
| `H04` | `huggingface/pytorch-image-models` | [`56467ad5`](https://github.com/huggingface/pytorch-image-models/commit/56467ad5f2b443d454df1a5bb8b23c04697823c7) | `ML-C1` | `['ML-C1']` | `[]` | `DETECTED_AND_CLEARED` |
| `H05` | `huggingface/trl` | [`c949b66f`](https://github.com/huggingface/trl/commit/c949b66f01bab4c444c0a7abd26ab23d6e746828) | `ML-D1` | `['ML-D1']` | `[]` | `DETECTED_AND_CLEARED` |
| `H06` | `huggingface/trl` | [`6f99f42f`](https://github.com/huggingface/trl/commit/6f99f42f724123409422f2fad42bf56fa91f366f) | `ML-D1` | `['ML-D1']` | `[]` | `DETECTED_AND_CLEARED` |
| `H07` | `huggingface/trl` | [`d14f7f3e`](https://github.com/huggingface/trl/commit/d14f7f3eb274c77490cf1fc34b2d379288adb794) | `ML-D1` | `['ML-D1']` | `[]` | `DETECTED_AND_CLEARED` |
| `H08` | `huggingface/trl` | [`39e96394`](https://github.com/huggingface/trl/commit/39e96394a9f36c7bb9174f638c206ce0e531ea71) | `ML-A1` | `[]` | `[]` | `MISSED_BY_AST` |
| `H09` | `huggingface/trl` | [`4db63af9`](https://github.com/huggingface/trl/commit/4db63af98b6437b18208a34455b6b10692086800) | `ML-A3` | `[]` | `[]` | `MISSED_BY_AST` |
| `H10` | `huggingface/pytorch-image-models` | [`0b0d83db`](https://github.com/huggingface/pytorch-image-models/commit/0b0d83dbfa75d5f836cfb2fb3fb2e04b98d93812) | `ML-B3` | `[]` | `[]` | `MISSED_BY_AST` |

---

## Takeaway

The `0 / 10` blind hold-out result is the most important finding in this report: **a static AST pre-scanner catches narrow syntactic idioms, not general ML silent bugs.** Real-world silent bugs (tail micro-batch scaling, double `zero_grad()`, framework-specific precision fallbacks, stale dataloader resume state) vary wildly in syntax and require **Stage-2 LLM semantic auditing (`SKILL.md`) paired with runnable reproductions (`verify-and-repro`)**.

---

## Reproduce Locally

```bash
# Hold-out blind test (out-of-sample)
python3 benchmarks/historical/run_backtest.py \
  --repos-dir /tmp/blind-backtest-repos \
  --cases benchmarks/historical/blind_cases.json \
  --fetch --format md

# Calibration set (in-sample)
python3 benchmarks/historical/run_backtest.py \
  --repos-dir /tmp/backtest-repos \
  --cases benchmarks/historical/cases.json \
  --fetch --format md
```
