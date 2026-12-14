---
name: eval-pitfall-audit
description: Audit ML evaluation and benchmark code for Family A silent pitfalls — missing model.eval()/torch.no_grad() (ML-A1), DDP/multi-GPU metric aggregation bugs (ML-A2), and silent shape broadcasting in losses or metrics (ML-A3).
---

# Family A: Evaluation & Metric Distortion Audit

Inspect evaluation loops, metric utilities, and benchmark harnesses for silent score corruption.

## Pitfall Checklist

### `ML-A1` — Missing `model.eval()` or `torch.no_grad()` / `torch.inference_mode()`
- **What to look for**: Functions named `eval*`, `evaluate*`, `validate*`, `test*`, or `compute_metrics*` that invoke a model forward pass without switching the model to `.eval()` (either inside the function or guaranteed by the sole caller) and without `torch.no_grad()` / `torch.inference_mode()`. Also flag `.train()` called accidentally inside an eval helper.
- **Why it is silent**: Dropout remains active and BatchNorm updates running statistics during validation without raising any error.
- **False-positive filter**: Skip MC-Dropout uncertainty estimation where `.train()` is explicitly documented, or wrappers whose caller sets `model.eval()` and `torch.no_grad()` right before calling.

### `ML-A2` — DDP / Multi-GPU Metric Aggregation & Padding Duplicates
- **What to look for**:
  1. `DistributedSampler` used on validation/test loaders without `drop_last=False` handling or deduplicating padded tail samples before computing global metrics.
  2. `dist.all_reduce(rank_mean) / world_size` when ranks have unequal sample counts (unweighted mean of means).
- **Why it is silent**: Runs cleanly across GPUs; discrepancy grows when dataset size is not divisible by `world_size * batch_size`.
- **False-positive filter**: Skip if code tracks per-rank sample counts and reduces `(metric_sum, count_sum)` separately, or explicitly truncates gathered predictions to `len(dataset)`.

### `ML-A3` — Silent Shape Broadcasting in Loss / Metric
- **What to look for**: Elementwise loss or metric calls (`F.mse_loss`, `F.l1_loss`, `F.binary_cross_entropy*`, `(pred - target) ** 2`, `abs(pred - target)`) where `pred` is `(B, 1)` (e.g., from `nn.Linear(d, 1)`) and `target` is `(B,)` (or vice versa) without `.squeeze(-1)` / `.view_as(...)` / shape assertion.
- **Why it is silent**: PyTorch/NumPy broadcasts `(B, 1)` and `(B,)` into `(B, B)`, computing all-pairs errors and averaging them with zero errors.
- **False-positive filter**: Skip if explicit `assert pred.shape == target.shape`, `.squeeze()`, `.reshape()`, or `.view_as()` aligns the two tensors beforehand.

## Next Step

Pass every surviving candidate to `skills/verify-and-repro/SKILL.md` before marking it `CONFIRMED`.
