# Changelog

All notable changes to `ml-pitfall-audit` will be documented in this file.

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
