import numpy as np
from .atlas import head, look, ramp


def refine(v):
    m = head.model()
    f = m.skin
    (u, ft) = look.mapping()
    tc = u[ft[m.owner < 11144]]
    ends = np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=2), axis=2)
    (edge, inv) = np.unique(ends.reshape(-1, 2), axis=0, return_inverse=True)
    ix = inv.reshape(-1, 3) + len(v)
    n = head.normals(v, m.T[m.visible])
    (a, b) = edge.T
    mid = (v[a] + v[b]) / 2
    chord = v[b] - v[a]
    off = (
        (n[b] * chord).sum(1)[:, None] * n[b] - (n[a] * chord).sum(1)[:, None] * n[a]
    ) / 8
    fac = (
        ramp((mid[:, 2] - 55) / 30)
        * ramp((np.linalg.norm(chord, axis=1) - 0.8) / 1.7)
        * ramp((13900 - np.maximum(a, b)) / 4000)
    )
    off *= (
        np.minimum(1, 0.16 / np.maximum(np.linalg.norm(off, axis=1), 1e-09))[:, None]
        * fac[:, None]
    )

    def split(t, mids):
        (x, y, z) = t.swapaxes(0, 1)
        (i, j, k) = mids.swapaxes(0, 1)
        return np.concatenate(
            [np.stack(q, axis=1) for q in [(x, i, k), (y, j, i), (z, k, j), (i, j, k)]]
        )

    skin = split(f, ix)
    tex = split(tc, (tc + np.roll(tc, -1, axis=1)) / 2)
    group = np.tile(np.where(m.owner[m.owner < 11144] < 9230, 0, 1), 4)
    selected = m.visible & (m.owner >= 11144)
    inner = m.T[selected]
    tags = m.tag[selected] + 1
    hit = (inner < 11248).sum(1) == 2
    lookup = {tuple(e): len(v) + j for (j, e) in enumerate(edge)}
    add = []
    kind = []
    for tri, g in zip(inner[hit], tags[hit]):
        (a, b, c) = np.roll(tri, -(tri >= 11248).argmax() - 1)
        i = lookup[tuple(sorted((a, b)))]
        add.extend([(a, i, c), (i, b, c)])
        kind.extend([g, g])
    F = np.vstack([skin, inner[~hit], add])
    G = np.concatenate([group, tags[~hit], kind])
    assert len(F) == len(G) and F.max() < 65535
    return (np.vstack([v, mid]), F, G, tex, np.vstack([np.zeros_like(v), off]))
