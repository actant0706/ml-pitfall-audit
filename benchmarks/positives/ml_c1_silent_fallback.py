"""Positive case for ML-C1: silent fallback from flash_attn/CUDA without any warning."""


def select_attention():
    try:
        import flash_attn  # noqa: F401
        return "flash_attn"
    except Exception:
        return "slow_fp32_cpu"
