from functools import lru_cache
import numpy as np
from scipy.optimize import lsq_linear
from core.viewpose.core import chart, topology
from core.reference.register import normals
from core.gnm_compare.geometry import weights
from core.noserig.common import check

names = ("forehead", "orbit", "nose", "cheek", "malar", "mouth", "chin", "jaw")
cn = ("额头", "眼周", "鼻部", "内面颊", "颧侧", "口周", "下巴", "下颌角")
K = len(names)


@lru_cache(None)
def atlas():
    (X, F, _, C, _, blocks, face) = chart()
    (x, y, z) = X.T
    x = np.abs(x)
    scores = []
    for a, b, s, t in [
        (18, 68, 39, 19),
        (31, 33, 17, 12),
        (0, 8, 12, 19),
        (29, -6, 14, 19),
        (55, 16, 14, 21),
        (0, -34, 21, 12),
        (0, -64, 22, 14),
        (48, -39, 17, 19),
    ]:
        scores.append(-0.5 * (((x - a) / s) ** 2 + ((y - b) / t) ** 2))
    q = np.array(scores).T * 1.8
    w = np.exp(q - q.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    alpha = np.clip((z - 25) / 40, 0, 1) * np.clip((y + 126) / 53, 0, 1)
    alpha = alpha**2 * (3 - 2 * alpha)
    w = w * alpha[:, None] + (1 - alpha[:, None]) / K
    area = weights(X, F)
    n = normals(X[F])
    soft = w[F].mean(1)
    group = soft.argmax(1)
    tr = face & (blocks < 3)
    te = face & (blocks == 4)
    check(
        all(((te & (group == i)).sum() > 5 for i in range(K))), "missing local hold-out"
    )
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-09)
    return (X, F, C, n, area, w, group, tr, te, face)


def design(z):
    return z["identity"][:, :, None] * atlas()[5][:, None, :]


def skin(z, gain=1.0, expression=1.0):
    X = atlas()[0]
    a = np.broadcast_to(np.asarray(gain, dtype=float), (K,))
    check(
        np.isfinite(a).all() and a.min() >= 0 and (a.max() <= 1),
        "gain outside unit interval",
    )
    return X + z["expression"] * expression + z["identity"] * (atlas()[5] @ a)[:, None]


def solve(A, b, penalty=0.0):
    H = A + np.eye(len(A)) * (penalty + 1e-08)
    R = np.linalg.cholesky((H + H.T) * 0.5).T
    return lsq_linear(
        R, np.linalg.solve(R.T, b + 0.65 * penalty), bounds=(0, 1), method="bvls"
    ).x.clip(0, 1)


def eliminate(J, u, T, w, prior):
    W = np.sqrt(w)[:, None]
    J = J * W
    u = u * W[:, 0]
    T = T * W
    h = np.linalg.solve(T.T @ T + np.diag(prior) + np.eye(T.shape[1]) * 1e-08, T.T @ J)
    R = J - T @ h
    return (R.T @ J, R.T @ u, R)


def photo_geometry(z):
    (X, F, C, n, area, w, group, tr, te, face) = atlas()
    (ids, h, use, _, tri, test, nose) = topology()
    B = design(z)
    pts = (skin(z)[ids] * h[:, :, None]).sum(1)
    d = (B[ids] * h[:, :, None, None]).sum(1)
    good = use & (z["weights"] > 0)
    wt = (z["weights"] / np.quantile(z["weights"][good], 0.75)).clip(0.025, 1.5)
    vals = []
    for P, vis in zip(z["P"], z["visible"]):
        a = good & vis[tri]
        V = pts[a]
        if len(V) < 15:
            a = good
            V = pts[a]
        H = V @ P[:, :3].T + P[:, 3]
        xy = H[:, :2] / H[:, 2:]
        jac = (P[:2, :3] - xy[:, :, None] * P[2, :3]) / H[:, 2:, None]
        J = (jac @ d[a]).reshape(-1, K)
        e = z["glr"][a] - xy
        basis = np.concatenate(
            [
                np.cross(np.eye(3)[None, :, :], (V - V.mean(0))[:, None, :]).transpose(
                    0, 2, 1
                )
                / 55,
                np.broadcast_to(np.eye(3), (len(V), 3, 3)),
            ],
            2,
        )
        T = np.concatenate(
            [jac @ basis, ((xy - xy.mean(0)) / 140)[:, :, None]], 2
        ).reshape(-1, 7)
        weight = wt[a] ** 2 / np.sqrt(1 + (np.linalg.norm(e, axis=1) / 5) ** 2)
        (A, b, _) = eliminate(
            J, e.ravel() + J.sum(1), T, np.repeat(weight, 2), [0.03] * 7
        )
        vals.append(solve(A, b, 10.0))
    return np.array(vals)


def describe(z, bfm):
    (X, F, C, n, area, w, group, tr, te, face) = atlas()
    D = z["identity"][F].mean(1)
    E = z["expression"][F].mean(1)
    amp = np.einsum("ij,ij->i", D, n)
    stable = z["visible"].all(0)
    votes = photo_geometry(z)
    regional = []
    for i in range(K):
        m = face & (group == i)

        def avg(v):
            return np.average(v[m], weights=area[m], axis=0)

        regional.append(
            [
                avg(amp),
                np.sqrt(avg(amp**2)),
                np.sqrt(avg((D**2).sum(1))),
                *avg(D),
                np.sqrt(avg((E**2).sum(1))),
                avg(stable),
                avg(z["visible"][0]),
                votes[0, i],
                votes[:, i].mean(),
                votes[:, i].std(),
            ]
        )
    yaw = abs(z["angles"][0]) / 90
    g = [
        float(z["ratio"]),
        float(z["rms"]),
        yaw,
        float(z["focal"]),
        np.std(z["angles"]),
        np.linalg.norm(z["coeff"][100:]),
        np.linalg.norm(z["coeff"][:100]),
        np.sqrt(np.average(amp[face] ** 2, weights=area[face])),
        np.mean(z["weights"][z["weights"] > 0]),
    ]
    return dict(
        global_=np.array(g),
        regional=np.array(regional),
        glr=votes[0],
        id=z["gmr"].astype(float),
        bfm=np.array(bfm, dtype=float),
        ict=z["coeff"][:100],
        exp=z["coeff"][100:],
    )
