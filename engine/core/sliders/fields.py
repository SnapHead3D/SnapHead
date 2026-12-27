"""Named sliders for the shape of a head. One unit is one millimeter of the named part.

Each slider moves a patch of skin that is marked on the model template. The skin around the patch follows smoothly on
the head at hand, and everything further away stays exactly where it is. Template axes: x toward the person's left,
y up, z forward."""

from functools import lru_cache
import igl
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from core.optics.orbit import ramp
from core.wholehead import lower
from core.wholehead.eyes import EYES
from head import model
from headio.common import ROOT, read

SKIN = 11248  # Outer skin comes first in the vertex order,
SURFACE = 14062  # then the lining of the mouth and the eye sockets, then teeth and eyeballs.

# What each slider does, its largest change and the changes that are just and clearly visible, in mm.
# "sides" marks sliders that also exist with -left and -right, the sides of the person. "half" splits a width.
SLIDERS = read(ROOT / "resources/sliders.json")


def plain(name):
    """The slider without its side."""
    return name.rsplit("-", 1)[0] if name.endswith(("-left", "-right")) else name


@lru_cache(None)
def template():
    m = model()
    X, F = lower.region()[:2]
    F = F.astype(np.int64)
    N = igl.per_vertex_normals(X, F)
    if N[np.argmax(X[:, 2]), 2] < 0:
        N = -N
    return X, F, N, m.V[np.asarray(m.L).astype(int)]


def box(X, lo, hi):
    """Distance in mm to a box in (|x|, y, z)."""
    q = np.c_[abs(X[:, 0]), X[:, 1:]]
    return np.linalg.norm(np.maximum(np.maximum(np.array(lo) - q, q - np.array(hi)), 0), axis=1)


def around(X, c):
    """Distance in mm to the skin point closest to c, on the nearer side of the face."""
    c = X[np.argmin(np.linalg.norm(X - np.array(c), axis=1))]
    return np.minimum(np.linalg.norm(X - c, axis=1), np.linalg.norm(X * [-1, 1, 1] - c, axis=1))


def eyeballs(v):
    """Centers of the left and right eyeball."""
    balls = [v[e["start"] : e["start"] + 1570] for e in EYES]
    return [(b.min(0) + b.max(0)) / 2 for b in balls]


def unit(X):
    """The lids of an eye, and the skin around them."""
    x, y, z = X.T
    near, far = [((abs(x) - 31) / w) ** 2 + ((y - 33.5) / h) ** 2 < 1 for w, h in ((17, 10.5), (40, 27))]
    return near & (z > 58), far & (z > 40)


def specs(X, N):
    """name: (moved skin, its motion per mm, skin that may follow). Each side takes half of a width."""
    x, y, z = X.T
    a, s, O = abs(x), np.sign(x), np.zeros(len(X))
    side, out, down, up = np.c_[s / 2, O, O], np.c_[O, O, O + 1], np.c_[O, O - 1, O], np.c_[O, O + 1, O]
    ear = np.zeros(len(X), bool)
    ear[:] = lower.region()[3]
    ear = cKDTree(X[ear]).query(X)[0] < 1
    beside = (a > 63) & (y > -30) & (y < 48) & (z > -36) & (z < 30)
    eyes, rim = box(X, (8, 20, 60), (50, 42, 200)) < 1, box(X, (8, 20, 60), (42, 40, 200)) < 1
    lips, nose = box(X, (0, -46, 80), (29, -24, 200)) < 1, box(X, (0, -14, 84), (18, 30, 200)) < 1

    def wide(c, r, reach):
        q = around(X, c)
        return q < r, side, (q < reach) & ~(ear | eyes | lips | nose)

    temple, apple = around(X, (60, 54, 49)), around(X, (42, -15, 84))
    chin = box(X, (0, -200, 70), (17, -62, 200)) < 1
    ring = np.c_[x, O, z + 5]
    ring /= np.linalg.norm(ring, axis=1, keepdims=True).clip(1e-6)
    ring *= 0.5 * ramp(1.2 * abs(ring[:, :1]))
    lid, orbit = unit(X)
    # An ear turns, moves and grows around the line where it meets the head. The scalp next to it stays.
    shell = ear & (a > 79)
    near_ear = cKDTree(X[ear]).query(X)[0] < 3
    turned = np.c_[-s * (z - 18), O, a - 67] / 42
    grown = np.c_[x - 67 * s, y - 8, z - 6] / 62
    # The skull stretches: most at the crown, the sides and the back, less and less toward the face and the neck.
    lift = np.clip((y - 46 - 0.35 * np.maximum(z, 0)) / 92, 0, 1)[:, None] ** 1.4
    widen = (np.clip(a / 74, 0, 1) * ramp((y - 14) / 62) * ramp((74 - z) / 62))[:, None]
    back = (z < 8) & (y > -36) & ~near_ear
    return {
        "head-height": (lift[:, 0] > 0.06, up * lift, y > 40),
        "head-width": (widen[:, 0] > 0.06, side * widen, (y > 8) & (z < 78)),
        "head-depth": ((z < -80) & (y > 40) & (y < 84), -out, back | (y > 44 + 0.45 * np.maximum(z, 0)) & (z < 30) & ~near_ear),
        "forehead-forward": (box(X, (0, 76, 70), (26, 90, 200)) < 1, N, (box(X, (0, 70, 50), (40, 96, 200)) < 60) & (y > 50)),
        "brow-forward": (box(X, (8, 52, 80), (38, 58, 200)) < 1, out, (box(X, (0, 52, 76), (42, 58, 200)) < 32) & (y > 45)),
        "temple-width": (temple < 9, side, (temple < 62) & ~ear & ~rim),
        "cheekbone-width": wide((61, 13, 55), 10, 50),
        "cheek-width": wide((56, -17, 58), 10, 52),
        "jaw-width": wide((52, -46, 46), 12, 58),
        "chin-width": wide((24, -70, 82), 8, 36),
        "chin-length": (
            chin & (y < -62) & (y > -84),
            down,
            (box(X, (0, -78, 66), (22, -64, 200)) < 44) & (y < -44 + 0.2 * a) & ~(beside | eyes | lips),
        ),
        "chin-forward": (
            chin & (y < -58) & (y > -80),
            out,
            (box(X, (0, -78, 70), (20, -60, 200)) < 38) & (y < -44 + 0.1 * a) & ~(beside | eyes | lips),
        ),
        "cheek-fullness": (apple < 7, N, (apple < 46) & ~(beside | eyes | nose) & ~(box(X, (0, -46, 80), (24, -24, 200)) < 1)),
        "double-chin": (
            (a < 13) & (y < -79) & (y > -98) & (z > 40) & (z < 76),
            np.c_[O, O - 0.9, O + 0.3],
            (box(X, (0, -96, 34), (16, -84, 76)) < 38) & (y < -74 + 0.1 * a) & (y > -138) & (z < 92) & ~(beside | eyes),
        ),
        "neck-width": ((a > 44) & (y < -108) & (y > -120) & (z > -30) & (z < 15), ring, (y < -58) & (y > -160) & (z < 70) & ~ear),
        "nose-width": (
            (box(X, (0, -12, 92), (18, 2, 114)) < 1) & (y < 0),
            np.c_[x / 36, O, O],
            (box(X, (0, -10, 90), (18, 2, 200)) < 20) & (y > -19) & ~(beside | eyes),
        ),
        "nose-forward": (
            (box(X, (0, -10, 98), (13, 12, 200)) < 1) & (z > 112),
            out,
            (box(X, (0, -8, 100), (10, 24, 200)) < 26) & (y > -17) & (y < 34) & (a < 24) & ~(eyes & (a > 14)),
        ),
        "nose-tip-up": (
            np.linalg.norm(X - [0, 5, 121], axis=1) < 9,
            up,
            (box(X, (0, -8, 100), (10, 14, 200)) < 24) & (y > -17) & (a < 24) & ~(beside | eyes),
        ),
        "nose-tip-width": (
            (box(X, (5, 4, 112), (12, 10, 200)) < 1.5) & (z > 111),
            side,
            (box(X, (0, 0, 108), (10, 14, 200)) < 13) & (y > -10) & (a < 20),
        ),
        "nose-length": (
            box(X, (0, -12, 92), (18, 8, 200)) < 1,
            down,
            (box(X, (0, -12, 88), (18, 26, 200)) < 24) & (y > -24) & (y < 36) & (a < 26) & ~(eyes & (a > 14)),
        ),
        "nose-bridge": (
            (a < 5) & (y > 15) & (y < 28) & (z > 90),
            out,
            (box(X, (0, 12, 90), (6, 30, 200)) < 24) & (a < 22) & (y > -4) & ~(eyes & (a > 13)),
        ),
        "mouth-width": (
            box(X, (0, -44, 84), (30, -25, 200)) < 1,
            np.c_[x / 48, O, O],
            (box(X, (0, -46, 80), (30, -24, 200)) < 22) & (y < -10) & (y > -62),
        ),
        "ear-size": (shell, grown, near_ear),
        "ear-flare": (shell, turned, near_ear),
        "ear-height": (shell, up, near_ear),
        # One eye with its lids moves as a unit.
        "eye-height": (lid, up, orbit),
        "eye-distance": (lid, side, orbit),
    }


def smooth(skin, F, hand, motion, free, spread=0):
    """Keep the hand on its motion, everything outside the free zone at rest, and bend as little as possible in between.
    A spread in mm also rounds off the edge of the hand, which keeps its motion on average."""
    L = igl.cotmatrix(skin, F)
    area = igl.massmatrix(skin, F, igl.MASSMATRIX_TYPE_VORONOI).diagonal().clip(1e-6)
    K = (L.T @ sparse.diags(1 / area) @ L).tocsr()
    d = np.zeros_like(motion)
    d[hand] = motion[hand]
    i, j = np.where(free & ~hand)[0], np.where(hand)[0]
    d[i] = splu((K[i][:, i] + 1e-9 * sparse.eye(len(i))).tocsc()).solve(-(K[i][:, j] @ d[j]))
    if spread:
        i = np.where(free | hand)[0]
        d[i] = splu((sparse.diags(area) + spread**4 * K)[i][:, i].tocsc()).solve(area[i, None] * d[i])
        d *= (motion[hand] ** 2).sum() / (d[hand] * motion[hand]).sum()
    return d


def lids(X, P):
    """How far each skin point follows its lid: 1 at the edge of the lid, 0 at the corners, the brow and the cheek."""
    w = np.zeros(len(X))
    for sign, outer, inner, tops, bottoms in ((-1, 36, 39, (37, 38), (41, 40)), (1, 45, 42, (44, 43), (46, 47))):
        a, b = P[inner], P[outer]
        u = (X[:, 0] * sign - a[0] * sign) / (b[0] * sign - a[0] * sign)
        bulge = np.sin(np.pi * np.clip(u, 0, 1)) ** 0.7
        line = a[1] + (b[1] - a[1]) * np.clip(u, 0, 1)
        top = np.interp(u, [0, 0.33, 0.67, 1], [a[1], P[tops[1], 1], P[tops[0], 1], b[1]])
        low = np.interp(u, [0, 0.33, 0.67, 1], [a[1], P[bottoms[1], 1], P[bottoms[0], 1], b[1]])
        y = X[:, 1]
        front = (X[:, 2] > 70) & (X[:, 0] * sign > 0)
        w += front * bulge * np.where(y >= line, 0.6 * (1 - ramp((y - top - 0.5) / 14)), -0.4 * (1 - ramp((low - y - 0.5) / 13)))
    return w


def lip_edges(P):
    """Height of the seam and of the outer border for each lip, along |x|."""

    def curve(inner, outer):
        i, o = [sorted((abs(P[k, 0]), P[k, 1]) for k in ids) for ids in (inner, outer)]
        x = np.linspace(0, max(a for a, _ in o), 24)
        return x, np.interp(x, *zip(*i)), np.interp(x, *zip(*o))

    x, a, top = curve([61, 62, 63, 60, 64], [49, 50, 51, 52, 53, 48, 54])
    x2, b, bottom = curve([65, 66, 67, 60, 64], [55, 56, 57, 58, 59, 48, 54])
    return x, x2, (a + b) / 2, top, bottom


def lips(X, F, P):
    """The line where the lips meet stays. The red part swells and its outer border moves away from that line."""
    x, y, z = X.T
    along, along2, seam, top, bottom = lip_edges(P)
    end = ramp((along[-1] - abs(x)) / 9) * (z > 84)
    A = igl.adjacency_matrix(F).astype(float)
    W = sparse.diags(1 / np.asarray(A.sum(1)).ravel().clip(1)) @ A
    fields = {}
    for name, grid, border, s in (("upper-lip", along, top, 1), ("lower-lip", along2, bottom, -1)):
        middle, edge = np.interp(abs(x), grid, seam), np.interp(abs(x), grid, border)
        t = s * (y - middle) / np.maximum(abs(edge - middle), 1.5)
        red = np.where(t < 1, np.sin(np.pi / 2 * np.clip(t, 0, 1)), ramp(1 - (t - 1) * abs(edge - middle) / 9)) * end
        grow = np.c_[0 * x, 0.8 * s * red, 0 * x]
        swell = np.c_[0 * x, 0 * x, 0.7 * np.sin(np.pi * np.clip(t / 1.25, 0, 1)) ** 2 * end]
        hold = (z > 84) & (t > -0.6) & (t < 0.15) & (abs(y - middle) < 1.2)
        for _ in range(3):
            grow = (grow + W @ grow) / 2
            grow[hold] = 0
            swell = (swell + W @ swell) / 2
        fields[name], fields["~" + name] = grow, swell
    return fields


@lru_cache(None)
def eye_weight():
    """How much each vertex of the surface and the eyeballs follows its eye, sideways and otherwise."""
    X, F, N, _ = template()
    hand, free = unit(X)
    w = np.zeros((24591, 3))
    w[:SKIN, 1:] = smooth(X, F, hand, np.ones_like(X) * [0, 1, 0], free)[:, 1:2]
    w[:SKIN, :1] = np.sign(X[:, :1]) * smooth(X, F, hand, np.sign(X[:, :1]) * [1.0, 0, 0], free)[:, :1]
    V = model().V[:24591]
    socket = np.min([np.linalg.norm(V[SKIN:SURFACE] - c, axis=1) for c in eyeballs(V)], 0) < 19
    w[SKIN:SURFACE] = socket[:, None]
    for e in EYES:
        w[e["start"] : e["start"] + 1570] = 1
    return w


def table(first):
    """names, motion[vertices, 3, sliders] for the first version of a head, the patch of each slider, and how far each
    patch moves with every other slider."""
    return tabulate(np.asarray(first[:SKIN], "<f8").tobytes())


@lru_cache(2)
def tabulate(first):
    skin = np.frombuffer(first, "<f8").reshape(-1, 3)
    X, F, N, P = template()
    fields = {}
    for name, (hand, motion, free) in specs(X, N).items():
        d = smooth(skin, F, hand, motion, free, 0 if name.startswith(("eye", "ear", "nose", "mouth")) else 8)
        fields[name] = d
        if "sides" in SLIDERS[name]:
            for tag, sign in (("left", 1), ("right", -1)):
                half = ramp(sign * X[:, :1] / 6) if name == "nose-width" else np.sign(X[:, :1]) == sign
                fields[f"{name}-{tag}"] = (2 if SLIDERS[name]["sides"] == "half" else 1) * d * half
    c = np.array(eyeballs(model().V))[(X[:, 0] < 0).astype(int)]
    fields["eye-size"] = eye_weight()[:SKIN] * (X - c) / 26.5
    fields["eye-open"] = np.c_[0 * X[:, 0], lids(X, P), 0 * X[:, 0]]
    fields.update(lips(X, F, P))
    names = [k for s in SLIDERS for k in fields if plain(k).lstrip("~") == s]
    D = np.stack([fields[k] for k in names], 2)
    gauge = []
    for i in range(len(names)):
        size = np.linalg.norm(D[..., i], axis=1)
        w = (size > 0.85 * size.max()).astype(float)
        g = w[:, None] * D[..., i]
        if plain(names[i]) in ("eye-size", "ear-size"):
            # Growth, not travel: compare each patch with its own middle.
            for sign in (1, -1):
                half = (w > 0) & (np.sign(X[:, 0]) == sign)
                if half.any():
                    g[half] -= g[half].mean(0)
        gauge.append(g / np.einsum("vc,vc->", g, D[..., i]))
    gauge = np.stack(gauge, 2)
    link = np.einsum("vci,vcj->ij", gauge, D)
    i, j = names.index("nose-tip-up"), names.index("nose-length")
    link[i, j] = link[j, i] = 0  # Two different wishes that may be combined.
    i = names.index("eye-open")
    link[i], link[i, i] = 0, 1  # Moving or scaling an eye does not open it, see readings().
    return names, D, gauge, link


def readings(first, v):
    """Millimeters of every slider for one version of a head, only meaningful as differences between its versions."""
    names, D, gauge, _ = table(first)
    out = {k: float(x) for k, x in zip(names, np.einsum("vci,vc->i", gauge, v[:SKIN])) if k[0] != "~"}
    # A raised or larger eye is not a wider open one: that is the way between the lids, for an eye of the same size.
    lids = np.asarray(model().L)[[37, 38, 43, 44, 40, 41, 46, 47]]
    way = lambda y: y[lids[:4]].mean() - y[lids[4:]].mean()
    size = out["eye-size"] - np.einsum("vc,vc->", gauge[..., names.index("eye-size")], first[:SKIN])
    out["eye-open"] = float(way(v[:, 1]) / (1 + size / 26.5) / way(D[:, 1, names.index("eye-open")]))
    return out


def amounts(first, want, keep=()):
    """Slider amounts that move each wanted part by the requested distance and hold the kept parts in place."""
    names, _, _, link = table(first)
    rows = [*want, *[k for k in keep if k not in want]]
    i = [names.index(k) for k in rows]
    full = np.zeros(len(names))
    full[i] = np.linalg.solve(link[np.ix_(i, i)] + 1e-6 * np.eye(len(i)), [want.get(k, 0.0) for k in rows])
    for k in ("upper-lip", "lower-lip"):
        # Lips rest on the teeth, so thinning only moves their border.
        full[names.index("~" + k)] = max(0, full[names.index(k)])
    return full
