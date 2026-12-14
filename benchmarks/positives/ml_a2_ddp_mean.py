"""Positive case for ML-A2: unweighted DDP all_reduce mean divided by world_size."""


def aggregate_val_acc(dist, local_acc, world_size):
    dist.all_reduce(local_acc)
    global_acc = local_acc / world_size
    return global_acc
