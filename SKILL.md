---
name: ml-pitfall-audit
description: Audit PyTorch, HuggingFace, and ML benchmark repositories for 12 high-signal silent engineering pitfalls (eval distortion, data leakage, silent fallbacks, train-loop bugs) and verify every confirmed finding with a minimal runnable reproduction.
---

# ML Silent-Pitfall Audit

Audit an ML codebase for silent bugs that do not raise exceptions and do not fail CI, yet distort metrics, training, or reproducibility.

## Workflow (Always Follow This Order)

1. **Pre-scan first** (do not grep blindly):
   ```bash
   python3 scripts/pre_scan.py <target_repo> --format json
   ```
   Pass `--families A,B,C,D` when the user only wants a subset.
2. **Route to the matching domain skill(s)** based on candidate hits or user focus:
   - Family A (eval & metrics) -> `skills/eval-pitfall-audit/SKILL.md`
   - Family B (data & splits) -> `skills/data-leakage-audit/SKILL.md`
   - Family C (silent fallbacks & swallowed errors) -> `skills/fallback-audit/SKILL.md`
   - Family D (training & optimization loop) -> `skills/train-loop-audit/SKILL.md`
3. **Deep-read surrounding code** for each candidate hotspot. Discard obvious false positives immediately (e.g., intentional design, guarded by caller, test fixture).
4. **Mandatory verification gate** -> `skills/verify-and-repro/SKILL.md`:
   - Every finding promoted to `CONFIRMED` **must** have a minimal runnable reproduction demonstrating the numerical or behavioral discrepancy.
   - If you cannot run a repro (missing GPU/data/env), mark it `NEEDS_CHECK` and never propose an upstream PR from it.
5. **Format the report** using `templates/audit-report.md`. If drafting an upstream PR, follow `templates/responsible-pr.md`.

## Non-Negotiable Rules

- Never accuse authors of fraud or misconduct. Frame every finding neutrally as a silent engineering pitfall.
- Never report a `CONFIRMED` bug without exact `file:line` and observed repro output.
- Prefer 1 high-confidence `CONFIRMED` bug over 10 speculative warnings.
