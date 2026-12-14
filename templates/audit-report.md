# ML Silent-Pitfall Audit Report

- **Target repository**: `<repo-name>` (`<commit-sha>`)
- **Audit date**: `YYYY-MM-DD`
- **Scope**: `<paths / families audited>`
- **Pre-scan candidates**: `<N>`
- **Confirmed findings**: `<C>` (`CONFIRMED`) | **Needs human check**: `<U>` (`NEEDS_CHECK`)

---

## Summary Table

| # | Status | Pitfall ID | Location | Impact Summary | Repro Verified |
| --- | --- | --- | --- | --- | --- |
| 1 | `CONFIRMED` | `ML-A1` | `path/to/file.py:123` | One-line description of silent distortion | Yes |

---

## Detailed Findings

### Finding 1 — `[CONFIRMED]` `ML-XX`: `<Short Title>`

- **Location**: `path/to/file.py:123-140`
- **Why it stays silent**: Explain why no exception is raised and why CI stays green.
- **Observed behavior vs expected**: Concrete numerical or behavioral discrepancy.
- **Minimal reproduction**:
  ```python
  # 5-15 line runnable repro
  ```
- **Observed output**:
  ```text
  # Exact output from running the repro
  ```
- **Minimal fix**:
  ```diff
  - old line
  + fixed line
  ```
