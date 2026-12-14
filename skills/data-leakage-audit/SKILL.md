---
name: data-leakage-audit
description: Audit ML data pipelines and splitting code for Family B silent pitfalls — fit-before-split preprocessing (ML-B1), group/entity/time-series random split leakage (ML-B2), and DataLoader worker seed or stale cache traps (ML-B3).
---

# Family B: Data & Split Leakage Audit

Inspect dataset loaders, preprocessing scripts, and cross-validation/splitting logic for silent train/test contamination and reproducibility traps.

## Pitfall Checklist

### `ML-B1` — Fit-Before-Split Preprocessing
- **What to look for**: `fit_transform(...)` or `.fit(...)` on scalers, imputers, vectorizers, PCA, or feature selectors called on the full feature matrix `X` / dataframe `df` **before** `train_test_split`, `KFold`, or fold indexing.
- **Why it is silent**: Pipeline executes cleanly while leaking validation/test distribution statistics (mean, variance, vocabulary, principal components) into training.
- **False-positive filter**: Skip when wrapped inside `sklearn.pipeline.Pipeline` passed to `cross_val_score` / `GridSearchCV`, or when `.fit()` is explicitly called on `X_train` only.

### `ML-B2` — Group / Entity / Time-Series Random Split Leakage
- **What to look for**: `train_test_split(..., shuffle=True)` or plain `KFold` used on tabular/sequence/grouped data whose columns or keys include entity/group identifiers (`patient_id`, `subject_id`, `user_id`, `session_id`, `group_id`, `timestamp`, `date`) instead of `GroupKFold`, `GroupShuffleSplit`, or chronological splitting.
- **Why it is silent**: Validation metrics look artificially high because the same entity or adjacent timestamps appear in both train and val.
- **False-positive filter**: Skip when the dataset is genuinely i.i.d. per row or when grouping happens upstream before splitting.

### `ML-B3` — DataLoader Worker Seed / Stale Cache Trap
- **What to look for**:
  1. `DataLoader(..., num_workers > 0)` using NumPy/Python `random` augmentations inside `__getitem__` without `worker_init_fn` (or PyTorch >= 1.9 per-worker seeding for NumPy).
  2. Disk feature/tokenization caches keyed only by filename/split name, ignoring preprocessing hyperparameters or tokenizer changes.
- **Why it is silent**: Workers silently generate identical random augmentations across workers, or experiments silently evaluate stale cached tensors from a previous run.
- **False-positive filter**: Skip if augmentations use only `torch` RNG (seeded per worker by PyTorch) or if `worker_init_fn` explicitly seeds `np.random` and `random`.

## Next Step

Pass every surviving candidate to `skills/verify-and-repro/SKILL.md` before marking it `CONFIRMED`.
