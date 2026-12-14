"""Clean control for ML-D2: replaces head BEFORE initializing optimizer."""


def setup_finetune(model, nn, optim):
    model.head = nn.Linear(768, 10)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    return model, optimizer
