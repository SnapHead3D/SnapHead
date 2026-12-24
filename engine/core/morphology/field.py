from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from head import model
from core.surfacecode.program import need
from core.optics.orbit import ramp
from head import normals

REGIONS = {
    "zygoma": ((51, 13, 84), (17, 14, 26)),
    "cheek": ((36, -9, 96), (17, 17, 21)),
    "angle": ((55, -39, 64), (20, 22, 30)),
    "chin": ((0, -68, 102), (22, 15, 23)),
    "brow": ((30, 57, 102), (23, 13, 19)),
}


@lru_cache(None)
def template():
    m = model()
    n = 9409
    orig = m.V[:n]
    tri = m.T[m.owner < 9230]
    x = orig.copy()
    x[:, 0] = abs(x[:, 0])
    response = np.stack(
        [
            np.exp(-0.5 * np.square((x - center) / radius).sum(1))
            for (center, radius) in REGIONS.values()
        ],
        1,
    )
    rim = m.T[(m.owner >= 9230) & (m.owner < 14034)]
    protected = np.unique(np.r_[rim.ravel(), m.L[36:]])
    mouth = cKDTree(m.V[m.L[48:]]).query(orig)[0]
    eyes = cKDTree(m.V[m.L[36:48]]).query(orig)[0]
    distance = cKDTree(m.V[protected]).query(orig)[0]
    margin = (
        ramp((distance - 3.0) / 16.0)
        * ramp((eyes - 8) / 13.0)
        * ramp((mouth - 6.0) / 12.0)
    )
    margin *= ramp((orig[:, 2] - 20) / 27) * ramp((orig[:, 1] + 105) / 22)
    margin *= ramp((np.hypot(x[:, 0], (x[:, 1] - 4) * 0.66) - 14) / 16) + 0.0
    weights = response / np.maximum(1, response.sum(1))[:, None] * margin[:, None]
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    mat = coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)
    ).tocsr()
    mat = mat + mat.T
    mat = mat.multiply(1 / np.maximum(1, mat.sum(1))).tocsr()
    N = normals(orig, tri)
    for _ in range(8):
        N = (N + mat @ N) * 0.5
    N /= np.maximum(1e-10, np.linalg.norm(N, axis=1)[:, None])
    mirror = cKDTree(orig).query(orig * [-1.0, 1.0, 1.0])[1]
    need(np.max(abs(orig[mirror] * [-1, 1, 1] - orig)) < 0.1, "模板左右对应错误")
    return (orig, tri, N, weights, mat, mirror, response)
