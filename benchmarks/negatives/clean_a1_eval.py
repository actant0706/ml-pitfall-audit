"""Clean control for ML-A1: properly sets model.eval() and torch.no_grad()."""


def evaluate_model(torch, model, val_loader):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            preds = model(x)
            total_loss += float(((preds - y) ** 2).mean())
    return total_loss / len(val_loader)
