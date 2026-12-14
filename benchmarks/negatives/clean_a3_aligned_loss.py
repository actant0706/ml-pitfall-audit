"""Clean control for ML-A3: squeezes (B, 1) prediction before mse_loss."""


class Regressor:
    def __init__(self, nn, dim):
        self.head = nn.Linear(dim, 1)


def compute_loss(F, head, x, target):
    pred = head(x).squeeze(-1)
    assert pred.shape == target.shape
    return F.mse_loss(pred, target)
