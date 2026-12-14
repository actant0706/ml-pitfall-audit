"""Positive case for ML-B3: DataLoader(num_workers=4) without worker_init_fn using np.random."""

import numpy as np


def random_crop(img):
    offset = np.random.randint(0, 16)
    return img[offset:]


def make_loader(DataLoader, dataset):
    return DataLoader(dataset, batch_size=32, num_workers=4, shuffle=True)
