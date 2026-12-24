import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve


def match(image, f, g, uv, support):
    face = f[g < 2]
    (h, w) = image.shape[:2]
    tx = uv[g < 2] * [w, h] - 0.5
    E = np.stack([face, np.roll(face, -1, axis=1)], 2).reshape(-1, 2)
    T = np.stack([tx, np.roll(tx, -1, axis=1)], 2).reshape(-1, 2, 2)
    flip = E[:, 0] > E[:, 1]
    T[flip] = T[flip, ::-1]
    E.sort(axis=1)
    idx = np.lexsort(E.T)
    pairs = np.flatnonzero((np.diff(E[idx], axis=0) == 0).all(1))
    (A, B) = (T[idx[pairs]], T[idx[pairs + 1]])
    sel = (np.abs(A - B) > 0.1).any((1, 2))
    (near, far) = (A[sel], B[sel])

    def steps(x):
        return np.linalg.norm(x[:, 1] - x[:, 0], axis=1)

    count = np.maximum(
        1, np.ceil(1.4 * np.maximum(steps(near), steps(far))).astype(int)
    )
    t = np.concatenate([np.arange(c) / c for c in count])[:, None]

    def split(x):
        return (1 - t) * x[:, 0].repeat(count, 0) + t * x[:, 1].repeat(count, 0)

    def footprint(x):
        x = np.vstack([split(x), x[:, 1]])
        (i, j) = np.floor(x).astype(int).T
        (a, b) = x.T - [i, j]
        address = (w * j + i)[:, None] + [0, 1, w, w + 1]
        weights = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], 1)
        return (address, weights)

    (a, u) = footprint(near)
    (b, v) = footprint(far)
    (pix, inv) = np.unique(np.c_[a, b], return_inverse=True)
    assert pix.min() >= 0 and pix.max() < support.size
    M = coo_matrix(
        (np.c_[u, -v].ravel(), (np.repeat(np.arange(len(a)), 8), inv.ravel())),
        shape=(len(a), len(pix)),
    ).tocsr()
    rgb = image.reshape(-1, 3)
    editable = support.ravel()[pix] < 245
    J = M[:, editable]
    err = M @ rgb[pix]
    corr = spsolve(J.T @ J + 0.028 * eye(J.shape[1], format="csc"), -J.T @ err)
    sites = pix[editable]
    rgb[sites] = np.clip(np.rint(rgb[sites].astype(float) + corr), 0, 255).astype("u1")
    return dict(
        samples=len(a),
        pixels=len(sites),
        before=float(np.sqrt(np.mean(err**2))),
        after=float(np.sqrt(np.mean((M @ rgb[pix]) ** 2))),
    )
