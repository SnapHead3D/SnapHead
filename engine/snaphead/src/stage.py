from head import model
import numpy as np
from scipy.spatial import cKDTree


def collisions(v, active):
    import igl

    m = model()
    f = m.T[m.visible]
    which = np.flatnonzero(active[f].any(1))
    if not len(which):
        return set()
    tri = v[f]
    lo = tri.min(1)
    hi = tri.max(1)
    c = (lo + hi) * 0.5
    r = np.linalg.norm(hi - c, axis=1)
    group = np.flatnonzero(
        (lo <= hi[which].max(0)).all(1) & (hi >= lo[which].min(0)).all(1)
    )
    pairs = []
    for width in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0):
        ids = group[
            (r[group] <= width) & (r[group] > (width * 0.5 if width > 1 else -1))
        ]
        if not len(ids):
            continue
        tree = cKDTree(c[ids])
        cand = tree.query_ball_point(c[which], r[which] + r[ids].max() + 1e-07)
        a = np.repeat(which, [len(x) for x in cand])
        if not len(a):
            continue
        b = ids[np.concatenate(cand).astype(int)]
        keep = (lo[a] <= hi[b]).all(1) & (lo[b] <= hi[a]).all(1)
        a = a[keep]
        b = b[keep]
        ok = ~(f[a, :, None] == f[b, None, :]).any((1, 2))
        pairs.append(np.c_[a[ok], b[ok]])
    if not pairs:
        return set()
    pairs = np.unique(np.sort(np.vstack(pairs), axis=1), axis=0)
    return {
        (int(i), int(j))
        for (i, j) in pairs
        if igl.tri_tri_intersection_test_3d(*tri[i, :, None, :], *tri[j, :, None, :])[0]
    }
