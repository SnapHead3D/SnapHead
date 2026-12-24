"""Rebuild the quad-dominant ICT polygons from the triangles of a finished head."""

import numpy as np
from headio.common import check
from .atlas import head
from .sculpt import refine

PARTS = ("Skin", "Scalp", "Socket", "Gums", "Teeth", "Eyes")


def merge(f, first, second):
    """Join triangle pairs into quads whose first and third corners span the shared edge."""
    a, b = f[first], f[second]
    apex = ~(a[:, :, None] == b[:, None]).any(2)
    other = ~(b[:, :, None] == a[:, None]).any(2)
    check(np.all(apex.sum(1) == 1) and np.all(other.sum(1) == 1), "Unpaired triangles")
    i, j = apex.argmax(1), other.argmax(1)
    row = np.arange(len(a))
    corner = np.stack(
        [first * 3 + (i + 2) % 3, first * 3 + i, first * 3 + (i + 1) % 3, second * 3 + j],
        axis=1,
    )
    # Matching winding means both triangles traverse the shared edge in opposite directions.
    check(
        np.array_equal(a[row, (i + 1) % 3], b[row, (j + 2) % 3])
        and np.array_equal(a[row, (i + 2) % 3], b[row, (j + 1) % 3]),
        "Inconsistent winding",
    )
    return corner


def polygons(f, g):
    """Return quads and triangles as indices into the flattened triangle corners."""
    m = head.model()
    _, template, group, _, _ = refine(m.V[:24591])
    check(np.array_equal(f, template) and np.array_equal(g, group), "Unknown topology")

    # Outer faces were split at every edge midpoint, giving four quads around each diagonal.
    owner = m.owner[m.owner < 11144]
    n = len(owner)
    one = np.arange(11144)
    check(np.array_equal(owner, np.r_[one, one]), "Expected an all-quad exterior")
    two = one + 11144
    pairs = [(one, two), (n + one, 3 * n + one), (2 * n + one, n + two), (2 * n + two, 3 * n + two)]

    # Inner faces keep their size. A few along the skin border have one extra midpoint.
    inner = m.visible & (m.owner >= 11144)
    split = (m.T[inner] < 11248).sum(1) == 2
    source = np.r_[m.owner[inner][~split], np.repeat(m.owner[inner][split], 2)]
    index = 4 * n + np.arange(len(source))
    order = np.argsort(source, kind="stable")
    index, source = index[order], source[order]
    start = np.flatnonzero(np.r_[True, source[1:] != source[:-1]])
    count = np.diff(np.r_[start, len(source)])
    check(set(count) <= {1, 2, 3}, "Unknown inner faces")
    single = [index[start[count == 1]]]
    s = start[count == 2]
    pairs.append((index[s], index[s + 1]))
    s = start[count == 3]
    whole, left, right = index[s], index[s + 1], index[s + 2]
    joins = (f[left][:, :, None] == f[whole][:, None]).any(2).sum(1) == 2
    pairs.append((whole, np.where(joins, left, right)))
    single.append(np.where(joins, right, left))

    quads = merge(f, *[np.concatenate(p) for p in zip(*pairs)])
    tris = np.concatenate(single)[:, None] * 3 + np.arange(3)
    used = np.sort(np.r_[quads[:, 0] // 3, quads[:, 3] // 3, tris[:, 0] // 3])
    check(np.array_equal(used, np.arange(len(f))), "Lost triangles")
    return quads, tris


def build(v, f, g, uv):
    """Collect welded vertices and per-corner texture coordinates for each part."""
    quads, tris = polygons(f, g)
    codes = np.rint(uv.reshape(-1, 2) * 65535).astype("i8")
    vertex = f.ravel()
    # A corner shared by both triangles must agree before one of them is dropped.
    key = np.c_[vertex, codes]
    a, b = quads[:, 0] // 3, quads[:, 3] // 3
    for corner in (0, 2):
        k = quads[:, corner]
        other = b[:, None] * 3 + np.arange(3)
        same = (key[other] == key[k][:, None]).all(2)
        check(np.all(same.sum(1) == 1), "Split texture coordinates")
    check(np.array_equal(g[a], g[b]), "Mixed materials")
    normal = head.normals(v, f)
    normal[np.linalg.norm(normal, axis=1) < 0.9] = [0, 1, 0]
    table, tex = np.unique(codes, axis=0, return_inverse=True)
    corners = np.r_[quads, np.c_[tris, np.full(len(tris), -1)]]
    face = np.where(corners < 0, -1, vertex[corners])
    coord = np.where(corners < 0, -1, tex.ravel()[corners])
    part = np.minimum(g[corners[:, 0] // 3], 5)
    order = np.argsort(part, kind="stable")
    uv = table / 65535 * [1, -1] + [0, 1]
    return dict(v=v, n=normal, uv=uv, f=face[order], ft=coord[order], part=part[order])
