import numpy as np
from draw import raster


def weights(v, f):
    (x, y, z) = v[f].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(y - x, z - x), axis=1) * 0.5


def regions(xyz):
    (x, y, z) = xyz.T
    x = abs(x)
    eye = ((x - 31) / 22) ** 2 + ((y - 31) / 14) ** 2 < 1
    mouth = (x / 32) ** 2 + ((y + 37) / 18) ** 2 < 1
    apertures = (((x - 31) / 12) ** 2 + ((y - 31) / 5) ** 2 < 1) | (
        (x / 22) ** 2 + ((y + 37) / 4) ** 2 < 1
    )
    face = (x / 68) ** 2 + ((y + 3) / 81) ** 2 <= 1
    mask = face & (z > -72) & ~apertures
    nose = (x < 17) & (y > -17) & (y < 26)
    center = (x < 40) & (y > -20) & (y < 56) & ~eye & ~mouth
    return dict(
        face=mask,
        periocular=mask & eye,
        perioral=mask & mouth,
        nose=mask & nose,
        cheek=mask & (x > 24) & (y < 16) & (y > -31) & ~mouth,
        lower=mask & (y < -31) & ~mouth,
        register=mask & center,
    )


def visible(v, f):
    projected = np.stack([3 * v[:, 0] + 235, 247 - 3 * v[:, 1], v[:, 2] + 500], 1)
    z = raster(projected, f, (500, 470), both=True)[1]
    q = projected[f].mean(1)
    (x, y) = np.rint(q[:, :2]).astype(int).T
    return (
        (x >= 0)
        & (x < 470)
        & (y >= 0)
        & (y < 500)
        & (abs(z[y.clip(0, 499), x.clip(0, 469)] - q[:, 2]) <= 1.25)
    )
