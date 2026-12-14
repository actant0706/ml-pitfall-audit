"""Clean control for ML-A2: reduces numerator sum and sample count separately."""


def aggregate_val_acc(dist, correct_sum, total_count):
    dist.all_reduce(correct_sum)
    dist.all_reduce(total_count)
    return correct_sum / total_count
