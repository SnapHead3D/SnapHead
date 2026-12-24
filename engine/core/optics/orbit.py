import numpy as np


def ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)
