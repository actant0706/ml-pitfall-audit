---
name: train-loop-audit
description: Audit PyTorch/HuggingFace training loops for Family D silent pitfalls — gradient accumulation scaling & scheduler cadence bugs (ML-D1), optimizer init order / detached grad / norm weight-decay bugs (ML-D2), and checkpoint/resume state mismatch or strict=False silent weight drop (ML-D3).
---

# Family D: Training & Optimization Silent Bugs Audit

Inspect training loops, optimizer construction, LR schedulers, and checkpoint save/load paths for silent convergence or resume bugs.

## Pitfall Checklist

### `ML-D1` — Gradient Accumulation Scaling & Scheduler Cadence Bug
- **What to look for**:
  1. Gradient accumulation loop (`(step + 1) % grad_accum == 0`) where `loss.backward()` is called on unscaled `loss` instead of `loss / grad_accum` (or missing tail flush on the final partial accumulation window).
  2. `scheduler.step()` called every micro-step instead of every optimizer step, or per-step scheduler (`OneCycleLR`, `get_cosine_schedule_with_warmup`) called once per epoch.
- **Why it is silent**: Training still decreases loss, but effective learning rate / gradient norm is off by `grad_accum`x or LR decays at the wrong rate.
- **False-positive filter**: Skip when using HuggingFace `Accelerator.accumulate()` or Lightning `accumulate_grad_batches` which handle scaling internally, unless raw `loss.backward()` bypasses them.

### `ML-D2` — Optimizer Init Order / Detached Grad / Norm Weight Decay
- **What to look for**:
  1. Optimizer created on `model.parameters()` **before** wrapping with LoRA/PEFT, replacing a classification head, or unfreezing parameters — leaving new parameters completely untrained.
  2. `.detach()` or `.item()` or `torch.no_grad()` inadvertently placed on a tensor needed for loss backpropagation.
- **Why it is silent**: Loss still moves via the old parameters while newly added modules stay at random initialization.
- **False-positive filter**: Skip when new parameters are explicitly added via `optimizer.add_param_group(...)` or intentionally frozen.

### `ML-D3` — Checkpoint / Resume State Mismatch & `strict=False` Silent Key Drop
- **What to look for**:
  1. `model.load_state_dict(..., strict=False)` in evaluation or inference paths where `missing_keys` / `unexpected_keys` are ignored instead of checked or logged.
  2. Training resume that loads `model` weights but omits `optimizer`, `lr_scheduler`, `scaler`, or EMA state.
- **Why it is silent**: Evaluation silently runs with randomly initialized layers when checkpoint key prefixes mismatch (e.g., `module.` from DDP), and resumed runs silently reset momentum/LR.
- **False-positive filter**: Skip `strict=False` when the caller explicitly inspects `incompatible.missing_keys` / `incompatible.unexpected_keys` and validates expected adapter-only keys (e.g., LoRA).

## Next Step

Pass every surviving candidate to `skills/verify-and-repro/SKILL.md` before marking it `CONFIRMED`.
