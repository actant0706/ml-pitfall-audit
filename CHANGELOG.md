# Changelog

All notable changes to `ml-pitfall-audit` will be documented in this file.

## [0.2.0] - 2026-12-14

### Added
- Reproducible 10-case historical real-bug backtest suite (`benchmarks/historical/cases.json`, `benchmarks/historical/run_backtest.py`) covering already-merged silent bugfix commits from `EleutherAI/lm-evaluation-harness`, `huggingface/pytorch-image-models (timm)`, and `huggingface/trl`.
- Full empirical before/after report in `reports/historical-backtest-v0.2.md` documenting both detections (`7/10` detected before fix and cleared after fix) and honest AST blind spots (`3/10` semantic bugs requiring Stage-2 `SKILL.md` deep-read).

### Improved
- `ML-A1`: Detect inference/evaluation wrapper classes that load models via `from_pretrained()` without calling `.eval()`.
- `ML-C1`: Detect silent `weights_only=True` downgrade fallbacks in checkpoint loaders and bare `except:` clauses silently disabling feature/kernel flags without warning.
- `ML-D1`: Detect HuggingFace `Trainer` subclasses overriding `compute_loss()` with custom loss logic without setting `model_accepts_loss_kwargs = False` or handling `num_items_in_batch` / `gradient_accumulation_steps`.

## [0.1.0] - 2026-12-14

### Added
- Root skill router (`SKILL.md`) and 5 composable Markdown skills under `skills/`:
  - `eval-pitfall-audit` (`ML-A1`–`ML-A3`)
  - `data-leakage-audit` (`ML-B1`–`ML-B3`)
  - `fallback-audit` (`ML-C1`–`ML-C3`)
  - `train-loop-audit` (`ML-D1`–`ML-D3`)
  - `verify-and-repro` (mandatory minimal reproduction gate before `CONFIRMED`)
- Zero-dependency Python stdlib AST pre-scanner (`scripts/pre_scan.py`) supporting `--families`, `--format md|json`, and `--include-tests`.
- 24-case synthetic self-check benchmark (12 positive pitfall cases + 12 clean negative controls) with `unittest` suite (`tests/test_pre_scan.py`).
- Audit report and responsible-disclosure templates (`templates/audit-report.md`, `templates/responsible-pr.md`, `reports/README.md`).
- GitHub Actions CI and tag-driven Release workflows.
