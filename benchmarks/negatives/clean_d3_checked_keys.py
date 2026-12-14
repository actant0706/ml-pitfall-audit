"""Clean control for ML-D3: inspects incompatible keys from load_state_dict(strict=False)."""


def load_weights(model, ckpt):
    incompatible = model.load_state_dict(ckpt["model"], strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(f"Missing keys: {incompatible.missing_keys}")
    return model
