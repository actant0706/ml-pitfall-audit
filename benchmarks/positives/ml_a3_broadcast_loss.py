"""Positive case for ML-A3: silent (B, 1) vs (B,) broadcasting in mse_loss."""


class Regressor:
    def __init__(self, nn, dim):
        self.head = nn.Linear(dim, 1)


def compute_loss(F, head, x, target):
    pred = head(x)
    return F.mse_loss(pred, target)
