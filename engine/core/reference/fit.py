import numpy as np


def blocks(v):
    grid = np.floor((v + np.array([7, 9, 4])) / 16).astype(int)
    return grid @ np.array([1, 3, 2]) % 5
