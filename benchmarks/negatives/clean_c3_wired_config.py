"""Clean control for ML-C3: all parsed CLI hyperparameters are wired and used."""

import argparse


def parse_and_run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    args = parser.parse_args()
    return {"lr": args.lr, "label_smoothing": args.label_smoothing}
