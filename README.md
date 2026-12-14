# ml-pitfall-audit

[![CI](https://github.com/actant0706/ml-pitfall-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/actant0706/ml-pitfall-audit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/actant0706/ml-pitfall-audit)](https://github.com/actant0706/ml-pitfall-audit/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Catch silent bugs in ML training, evaluation, and benchmark code before they corrupt your numbers.**

Lightweight Markdown agent skills + a zero-dependency Python AST pre-scanner for auditing PyTorch, HuggingFace, and ML evaluation repositories. Works out of the box with **Claude Code**, **Codex CLI**, **Cursor**, and any agent that reads `SKILL.md`.

No framework lock-in. No database. No state machine. Every reported bug must survive a **minimal runnable reproduction** before it is marked `CONFIRMED`.

---

## Why This Exists

Most ML engineering bugs that distort metrics never throw an exception and never fail CI:

- Evaluation runs without `model.eval()` or `torch.no_grad()`.
- Multi-GPU validation averages rank means instead of weighting by sample count, or scores `DistributedSampler` padding duplicates.
- `(B, 1)` vs `(B,)` silently broadcasts to `(B, B)` inside a loss or metric.
- `except Exception: continue` or `nan_to_num(0)` quietly drops hard examples from the evaluation denominator.
- `try: import flash_attn ... except:` silently downgrades to a slower or numerically different path without warning.

`ml-pitfall-audit` packages **12 high-signal, objective ML engineering pitfalls** into composable agent skills backed by a fast AST pre-scanner and a mandatory reproduction gate.

---

## 2-Minute Quickstart

### 1. Run the zero-dependency AST pre-scanner

```bash
git clone https://github.com/actant0706/ml-pitfall-audit.git
cd ml-pitfall-audit
python3 scripts/pre_scan.py /path/to/ml-repo --format md
```

Filter to specific families (`A` eval, `B` data/split, `C` silent fallbacks, `D` train loop):

```bash
python3 scripts/pre_scan.py /path/to/ml-repo --families A,C --format json
```

### 2. Use as Agent Skills (Claude Code / Codex / Cursor)

Point your coding agent at this repo (or copy `SKILL.md` and `skills/` into your skills directory) and ask:

> Audit `/path/to/ml-repo` using `ml-pitfall-audit`. Run `scripts/pre_scan.py` first, inspect candidate hotspots, and verify every `CONFIRMED` finding with a minimal reproduction script.

---

## The 12 Pitfall Classes

| Family | ID | Pitfall | Why It Stays Silent |
| --- | --- | --- | --- |
| **A. Eval & Metrics** | `ML-A1` | Missing `model.eval()` / `torch.no_grad()` | BatchNorm & Dropout stay active during validation without raising errors |
| | `ML-A2` | DDP / multi-GPU metric aggregation bug | Rank-mean averaging or `DistributedSampler` duplicate padding distorts final scores |
| | `ML-A3` | Silent shape broadcasting in loss/metric | `(B, 1)` vs `(B,)` broadcasts to `(B, B)` in MSE/BCE/L1 with zero exceptions |
| **B. Data & Splits** | `ML-B1` | Fit-before-split preprocessing | Scaler/imputer/PCA fit on full dataset before train/val/test split |
| | `ML-B2` | Group / entity / time-series random split | Random split puts same patient/session/timestamp window in train and val |
| | `ML-B3` | DataLoader worker seed / stale cache trap | `num_workers > 0` without `worker_init_fn` duplicates numpy/random augmentations |
| **C. Silent Fallbacks** | `ML-C1` | Silent hardware / precision / backend downgrade | Broad `except` silently falls back to CPU/fp32/dummy op without loud warning |
| | `ML-C2` | Swallowed NaN / Inf / failed sample | `except Exception: continue` or `nan_to_num(0)` drops hard samples from denominator |
| | `ML-C3` | Dead config / ignored hyperparameter / stub | Parsed CLI/config flag never wired into model/loss, or constant placeholder in active path |
| **D. Train Loop** | `ML-D1` | Gradient accumulation / scheduler cadence bug | Unscaled loss over `accum_steps`, or `scheduler.step()` called at wrong cadence |
| | `ML-D2` | Optimizer init order / detached grad / norm decay | Optimizer created before LoRA/head wrap, or `.detach()`/`.item()` silently breaks grad flow |
| | `ML-D3` | Checkpoint / resume state mismatch | Resume drops RNG/scheduler/EMA state, or `load_state_dict(..., strict=False)` silently drops keys |

---

## Two-Stage Anti-False-Positive Design

1. **Pre-scan (`scripts/pre_scan.py`)**: Fast stdlib Python AST scan narrows a large repo down to concrete `file:line` candidates.
2. **Deep Read + Mandatory Reproduction (`skills/verify-and-repro/SKILL.md`)**: The agent reads surrounding code and writes a minimal runnable test demonstrating the actual discrepancy.
   - Reproducible discrepancy -> `CONFIRMED`
   - Plausible concern without runnable repro -> `NEEDS_CHECK` (never submitted as an upstream PR)

---

## Self-Check Benchmark & Historical Backtest

Run the bundled 24-case synthetic benchmark (12 positive cases + 12 clean negative controls):

```bash
python3 -m unittest discover -s tests -v
```

### Empirical Historical Backtest (`v0.2.0`)

We evaluated `scripts/pre_scan.py` on **20 already-merged silent bugfix commits**, strictly split into an **in-sample calibration set** and an **out-of-sample blind hold-out**:

| Split | Repositories | `v0.2.0` AST Scanner | Note |
| --- | --- | --- | --- |
| **Hold-out Blind Test** (`blind_cases.json`, 10 commits) | `LLaMA-Factory`, `verl`, `ultralytics` | **`0 / 10`** | Frozen `v0.2.0`, zero rule edits — proves static AST rules alone do **not** generalize to unseen real-world ML silent bugs |
| **Calibration Set** (`cases.json`, 10 commits) | `lm-evaluation-harness`, `timm`, `trl` | `7 / 10` (`0 / 10` in `v0.1.0`) | **In-sample (not a blind test)** — 3 AST rules were added after inspecting these commits |

> **Why we publish `0 / 10` prominently:** Real-world ML silent bugs vary too much in syntax for static AST regex/pattern matching alone. `scripts/pre_scan.py` is only a narrow Stage-1 filter for known idioms; catching general silent bugs requires **Stage-2 LLM semantic auditing (`SKILL.md`) + runnable reproduction (`verify-and-repro`)**.

See the full per-commit tables and reproduction commands in [`reports/historical-backtest-v0.2.md`](reports/historical-backtest-v0.2.md).

---

## Responsible Disclosure & Upstream PR Policy

When auditing public open-source repositories:

- Treat every finding as an **unintended engineering pitfall**, never as misconduct.
- Submit a minimal, polite PR with a 10-line repro script before publishing anything (see `templates/responsible-pr.md`).
- In public summaries (`reports/`), credit maintainers for merged fixes and anonymize any unfixed or sensitive findings.

---

## License

MIT
