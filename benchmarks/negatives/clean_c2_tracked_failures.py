"""Clean control for ML-C2: counts and reports failed eval samples explicitly."""


def score_dataset(samples, scorer):
    scores = []
    failed = 0
    for sample in samples:
        try:
            scores.append(scorer(sample))
        except ValueError:
            failed += 1
    return {"mean": sum(scores) / max(len(scores), 1), "failed": failed}
