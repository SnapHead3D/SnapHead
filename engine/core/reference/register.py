import numpy as np


def apply(x, M):
    return x @ M[:3, :3].T + M[:3, 3]


def similarity(x, y):
    u = x.mean(0)
    v = y.mean(0)
    (a, s, bt) = np.linalg.svd((y - v).T @ (x - u))
    d = np.sign(np.linalg.det(a @ bt))
    R = a * [1, 1, d] @ bt
    scale = s @ [1.0, 1.0, d] / np.square(x - u).sum()
    M = np.eye(4)
    M[:3, :3] = R * scale
    M[:3, 3] = v - M[:3, :3] @ u
    return M


def normals(t):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
