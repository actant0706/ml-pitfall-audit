"""Positive case for ML-D2: optimizer initialized before replacing classification head."""


def setup_finetune(model, nn, optim):
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    model.head = nn.Linear(768, 10)
    return model, optimizer
