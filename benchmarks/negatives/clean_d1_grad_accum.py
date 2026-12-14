"""Clean control for ML-D1: scales loss by grad_accum and steps scheduler on optimizer step."""


def train_epoch(model, loader, optimizer, scheduler, grad_accum=4):
    optimizer.zero_grad()
    for step, (x, y) in enumerate(loader):
        loss = model(x, y) / grad_accum
        loss.backward()
        if (step + 1) % grad_accum == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
