"""Positive case for ML-D1: gradient accumulation without dividing loss by accum_steps."""


def train_epoch(model, loader, optimizer, grad_accum=4):
    optimizer.zero_grad()
    for step, (x, y) in enumerate(loader):
        loss = model(x, y)
        loss.backward()
        if (step + 1) % grad_accum == 0:
            optimizer.step()
            optimizer.zero_grad()
