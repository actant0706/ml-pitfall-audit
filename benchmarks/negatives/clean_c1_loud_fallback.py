"""Clean control for ML-C1: emits explicit warning on backend fallback."""

import warnings


def select_attention():
    try:
        import flash_attn  # noqa: F401
        return "flash_attn"
    except ImportError as exc:
        warnings.warn(f"flash_attn unavailable ({exc}); falling back to eager attention.")
        return "eager"
