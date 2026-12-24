import numpy as np
from scipy.ndimage import map_coordinates


def ramp(x):
    a = x.clip(0, 1)
    return a * a * (3 - 2 * a)


def grain(xyz):
    rng = np.random.default_rng(7122)

    def noise(scale):
        return (
            map_coordinates(
                rng.standard_normal((83, 83, 83), dtype="f"),
                xyz.transpose(2, 0, 1) / scale,
                order=1,
                mode="grid-wrap",
            )
            * 1.8
        )

    fine = noise(0.38) * 2.6 + noise(0.84) * 2.25 + noise(2.4) * 1.6 + noise(5) * 1.3
    mottled = noise(8.5) * 1.8 + noise(2.6) * 1.6 + noise(14) * 1.3
    return fine[..., None] * np.array([0.79, 0.99, 1.04], "f") + mottled[
        ..., None
    ] * np.array([0.58, -0.46, -0.33], "f")
