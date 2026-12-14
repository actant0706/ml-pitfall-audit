"""Positive case for ML-C2: bare except/continue silently drops failed eval samples."""


def score_dataset(samples, scorer):
    scores = []
    for sample in samples:
        try:
            scores.append(scorer(sample))
        except Exception:
            continue
    return sum(scores) / len(scores)
