"""Positive case for ML-A1: missing model.eval() and torch.no_grad() in eval loop."""


def evaluate_model(model, val_loader):
    total_loss = 0.0
    for x, y in val_loader:
        preds = model(x)
        total_loss += float(((preds - y) ** 2).mean())
    return total_loss / len(val_loader)
