"""Clean control for ML-B3: sets worker_init_fn when using np.random with DataLoader."""

import numpy as np


def seed_worker(worker_id):
    np.random.seed(42 + worker_id)


def random_crop(img):
    offset = np.random.randint(0, 16)
    return img[offset:]


def make_loader(DataLoader, dataset):
    return DataLoader(dataset, batch_size=32, num_workers=4, worker_init_fn=seed_worker)
