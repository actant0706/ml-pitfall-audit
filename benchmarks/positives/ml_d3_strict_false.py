"""Positive case for ML-D3: load_state_dict(strict=False) discards missing/unexpected keys."""


def load_weights(model, ckpt):
    model.load_state_dict(ckpt["model"], strict=False)
    return model
