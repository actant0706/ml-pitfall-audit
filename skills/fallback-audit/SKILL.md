---
name: fallback-audit
description: Audit ML codebases for Family C silent fallbacks and swallowed failures — silent hardware/precision/backend downgrades (ML-C1), swallowed NaN/Inf/failed samples distorting eval denominators (ML-C2), and dead config flags or dummy stubs in active paths (ML-C3).
---

# Family C: Silent Fallbacks & Swallowed Failures Audit

Adapted from strict fallback-audit discipline: treat silent fallbacks, broad exception swallowing, and unwired flags as first-class defects rather than conveniences.

## Pitfall Checklist

### `ML-C1` — Silent Hardware / Precision / Backend Downgrade
- **What to look for**: `try: ... except Exception:` (or bare `except:`) around CUDA/GPU placement, `flash_attn`, `bf16`/`fp16` autocast, `torch.compile`, or fused kernels that silently falls back to CPU/fp32/reference implementation with `pass` or no warning/flag.
- **Why it is silent**: Benchmarks and training runs complete with green exit codes on an unintended device or numeric precision.
- **False-positive filter**: Skip optional dependency imports that emit a clear `warnings.warn` / `logger.warning` and do not change benchmark semantics, or explicit CLI flags like `--allow-cpu-fallback`.

### `ML-C2` — Swallowed NaN / Inf / Failed Sample in Eval or Training
- **What to look for**:
  1. `except Exception: continue` or `if math.isnan(score): continue` inside evaluation loops that silently drops hard or malformed examples from the denominator.
  2. `torch.nan_to_num(x, nan=0.0)` / `np.nan_to_num` applied to losses, gradients, or metric arrays without counting or logging affected items.
- **Why it is silent**: Average benchmark score silently improves or stays finite because failed examples vanish from `N` or turn into zeros.
- **False-positive filter**: Skip when dropped/failed items are explicitly counted and reported in the final output metrics (e.g., `num_failed`, `coverage`).

### `ML-C3` — Dead Config / Ignored Hyperparameter / Dummy Stub in Active Path
- **What to look for**:
  1. Arguments added via `argparse` / dataclass config that are parsed and stored, yet never read anywhere in model construction, loss, optimizer, or evaluation.
  2. Placeholder / dummy return values (e.g., `return 0.0`, `return dummy_score`, `# TODO` stub) reachable in non-test production/eval paths.
- **Why it is silent**: Ablations appear to run with different flags while actually executing identical code paths.
- **False-positive filter**: Skip intentionally deprecated compatibility flags that log a deprecation warning, or abstract base methods overridden by subclasses.

## Next Step

Pass every surviving candidate to `skills/verify-and-repro/SKILL.md` before marking it `CONFIRMED`.
