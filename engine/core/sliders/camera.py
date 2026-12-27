"""Where the head sits in the photo, so that a comparison looks from the same direction and distance.

The pose of the face fit is flat, and the full-head prediction assumes a camera 0.4 m away. Read at the wrong distance,
the edge of a jaw can be off by several millimeters. The landmarks are therefore solved again for a portrait distance,
and the features inside the face hold the position."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image
from core.multiview import place, solve
from core.wholehead import rest
from core.wholehead.atlas import draw, head
from core.wholehead.eyes import EYES
from core.wholehead.parts import labels
from core.wholehead.sculpt import refine
from .fields import SKIN, SLIDERS, table, template
from .shape import follow, halves

DISTANCE = 2500.0  # mm
AWAY = 6.0  # Times the distance that the full-head prediction assumes.
SHARE = 0.7  # Weight of the full-head pose against the flat pose of the face fit.
FACE = [1, 2, 3, 4, 5, 6, 10, 11, 12, 13]  # Classes of the face parser,
OPEN = [0, 14, 15, 16]  # and what a face edge may border on. Hair, hats and hands hide the edge.
EAR = [7, 8]
# While the pose is solved, the head may change by about this many mm, so that a shape error does not turn the head.
SPREAD = {
    "temple-width": 1.2,
    "cheekbone-width": 2.1,
    "cheek-width": 3,
    "jaw-width": 3.6,
    "chin-width": 3,
    "chin-length": 2.7,
    "chin-forward": 1.8,
    "cheek-fullness": 1.1,
    "nose-forward": 1.2,
    "nose-length": 0.7,
    "nose-bridge": 0.7,
    "brow-forward": 0.6,
    "forehead-forward": 1.5,
    "double-chin": 2.4,
}


class Lens:
    """A camera at a finite distance, placed around the flat camera of the face fit. q: turn, log scale, shift in mm."""

    def __init__(self, flat, center, q=np.zeros(6)):
        self.mm = head.scale(flat)
        self.axes = flat[:3] / self.mm
        self.center = np.asarray(center)
        self.at = self.center @ flat[:3, :2] + flat[3, :2]
        self.q = np.array(q, float)
        self.distance = DISTANCE

    def __call__(self, x, q=None):
        q = self.q if q is None else q
        y = (x - self.center) @ (self.axes @ Rotation.from_rotvec(q[:3]).as_matrix())
        s = self.mm * np.exp(q[3])
        near = 1 / (1 - y[:, 2:] / self.distance)
        return np.c_[y[:, :2] * s * near + self.at + q[4:6] * self.mm, y[:, 2] * s]


class Photo:
    """The prepared photo, cut to the head, and the way from the resting head into it."""

    def __init__(self, first, height, where=None, form=None, above=0.0):
        """form: vertices, triangles and groups while the head is still being built. above: more mm at the top."""
        if form is None:
            z = np.load(first / "head/form.npz")
            form = z["new"], z["f"], z["g"]
        self.flat = np.load(first / "head/evidence.npz")["cam"]
        self.v, self.f, self.g = form
        self.mm = head.scale(self.flat)
        coeff = np.load(first / "vector/gain/surface.npz")["coeff"]
        self.expression = halves(rest.expression(coeff)[1][:24591])
        rgb = np.asarray(Image.open(first / "vector/gain/source.png").convert("RGB"))
        lips = np.load(first / "head/evidence.npz")["p"][head.I][[61, 62, 63, 67, 66, 65], 1]
        self.closed = (lips[3:] - lips[:3]).mean() < 1.2 * self.mm  # The mouth, in the photo.
        q = head.project(self.v + self.expression, self.flat)[:9409, :2]
        T = head.model().V[:9409]
        q = q[(abs(T[:, 1]) < 100) & (T[:, 2] > -10)]
        lo, hi = q.min(0) - 14 * self.mm, q.max(0) + 14 * self.mm
        self.k = height / (hi - lo)[1]
        self.unit = self.mm * self.k  # Pixels per mm.
        self.size = (height + int(above * self.unit), int((hi - lo)[0] * self.k))
        self.lo = lo - [0, above * self.mm]
        cut = np.c_[np.eye(2) * self.k, -self.lo * self.k]
        self.image = cv2.warpAffine(rgb, cut, self.size[::-1], flags=cv2.INTER_CUBIC, borderValue=(30, 35, 43))
        self.covered = cv2.warpAffine(np.ones(rgb.shape[:2], "u1"), cut, self.size[::-1]) > 0
        if where:
            self.lens = Lens(self.flat, where["center"], where["q"])

    def pixels(self, x, q=None):
        """Pixels of points that already carry the expression of the photo."""
        p = self.lens(x, q)
        return np.c_[(p[:, :2] - self.lo) * self.k, p[:, 2] * self.k]

    def screen(self, v):
        return self.pixels(v + self.expression)

    def normals(self, v):
        axes = self.lens.axes @ Rotation.from_rotvec(self.lens.q[:3]).as_matrix()
        # Pixels use a downward Y axis. The preview lights use upward Y.
        return (head.normals(v + self.expression, self.f) @ axes) * [1, -1, 1]

    def shown(self):
        """Triangles to draw: teeth and gums only if the mouth is open in the photo."""
        return ~(self.closed & np.isin(self.g, (3, 4)))

    def depth(self, p, f, attributes=None):
        z = p[f].reshape(-1, 3)
        extra = np.zeros((len(z), 1)) if attributes is None else attributes[f].reshape(-1, 3)
        a, d = draw.raster(z, np.arange(len(z)).reshape(-1, 3), self.size, extra)
        return np.where(d < -9e5, -1e4, d).astype("f4"), a

    def ears(self):
        """Pixels of ears in the photo that no hair covers."""
        return parse(self, EAR)[0] >= 3

    def outline(self, v, features=False):
        """Pixels just outside every edge of the head. With features also the opening of the eyes and the nose."""
        mark = np.zeros((len(v), 3))
        if features:
            for e in EYES:
                mark[e["start"] : e["start"] + 1570, 0] = 1
            x, y, z = head.model().V[:SKIN].T
            mark[:SKIN, 1] = (abs(x) < 25) & (y > -18) & (y < 12) & (z > 80)
        d, a = self.depth(self.screen(v), self.f[self.shown()], mark)
        near = np.ones((3, 3), "u1")
        wide = cv2.dilate(d, near)
        out = ((wide - d > 5 * self.unit) & (d > -9e3)) | ((d < -9e3) & (wide > -9e3))
        if features:
            eye, nose = [((a[..., i] > 0.5) & (d > -9e3)).astype("u1") for i in (0, 1)]
            out &= cv2.dilate(eye, near) == 0
            out |= (cv2.dilate(eye, near) > eye) | ((wide - d > 1.2 * self.unit) & (nose > 0))
        return out


def parse(photo, *groups):
    """How many of four readings put a pixel into each group of classes of the face parser."""
    H, W = photo.size
    n = max(H, W)
    square = np.zeros((n, n, 3), "u1")
    square[:H, :W] = photo.image
    swap = np.arange(19)
    swap[[2, 3, 4, 5, 7, 8]] = [3, 2, 5, 4, 8, 7]
    votes = np.zeros((len(groups), H, W), int)
    for name in ("r18", "b0"):
        for flip in (1, -1):
            seen = labels(square[:, ::flip].copy(), name)[:, ::flip]
            seen = (swap[seen] if flip < 0 else seen)[:H, :W]
            votes += np.stack([np.isin(seen, k) for k in groups])
    return votes


def face_edge(photo):
    """Edge of the face with its outward direction, only where two parsers agree on both sides."""
    H, W = photo.size
    face, free = parse(photo, FACE, OPEN)
    u = photo.unit
    soft = cv2.GaussianBlur((face >= 2).astype("f4"), (0, 0), 1.2 * u)
    found, _ = cv2.findContours((soft > 0.5).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not found:
        return np.zeros((0, 2)), np.zeros((0, 2))
    c = max(found, key=cv2.contourArea)[:, 0]
    out = -np.stack([cv2.Sobel(soft, 5, *d)[c[:, 1], c[:, 0]] for d in ((1, 0), (0, 1))], 1).astype(float)
    out /= np.linalg.norm(out, axis=1, keepdims=True).clip(1e-9)

    def votes(count, away):
        x, y = np.rint(c + away * u * out).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < W) & (y < H)
        return np.where(inside, count[y.clip(0, H - 1), x.clip(0, W - 1)], 0) >= 3

    good = votes(free, 4) & votes(free, 7) & votes(face, -4)
    good &= (c > 3 * u).all(1) & (c[:, 0] < W - 3 * u) & (c[:, 1] < H - 3 * u)
    return c[good].astype(float), out[good]


def head_edge(photo, v, q):
    """Edge of the face of the head, with the place of each pixel on the template."""
    f = photo.f[photo.g < 2]
    d, t = photo.depth(photo.pixels(v + photo.expression, q), f, refine(head.model().V[:24591])[0])
    y, x = np.nonzero((d > -9e3) & (d - cv2.erode(d, np.ones((3, 3), "u1")) > 4 * photo.unit))
    t = t[y, x]
    a = abs(t[:, 0])
    ear = (a > 62) & (t[:, 1] > -30) & (t[:, 1] < 50) & (t[:, 2] < 32)
    on = (t[:, 2] > 8) & (t[:, 1] < 84) & (t[:, 1] > np.maximum(-98, -86 + 0.16 * a)) & ~ear
    return np.c_[x, y][on].astype(float), t[on]


def full_head_turn(photo, folder):
    """Pose of the full-head landmarks from a sensible distance, as a turn of the flat camera."""
    view = solve.View(folder)
    view.predicted_focal *= AWAY
    e, r, t, zoom = view.state()
    depth = view.pixels(t[None])[1][0]
    view.restore((e, r, t + view.extrinsics[:, :3].T @ (depth * [0, 0, AWAY - 1]), zoom))
    identity, _ = solve.solve([view], 30, focal=0.02)
    k = np.arange(0, 9409, 7)
    q = place.into(place.bind(photo.v[k], photo.v[:SKIN], identity), view, identity)[1] * [1, 1, -1]
    x = (photo.v + photo.expression)[k]
    A = photo.flat[:3] / photo.mm
    U, _, Vt = np.linalg.svd((x - x.mean(0)).T @ (q - q.mean(0)))
    M = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt)) * np.sign(np.linalg.det(A))]) @ Vt
    return Rotation.from_matrix(np.linalg.inv(A) @ M).as_rotvec()


def locate(first, height=620, turns=6, form=None):
    """The camera of the photo. The pose and small shape changes are solved together from the face edge and the features."""
    photo = Photo(first, height, form=form)
    start = SHARE * full_head_turn(photo, first / "vector/gain/donors/photo")
    T = head.model().V[:SKIN]
    x, y, z = abs(T[:, 0]), T[:, 1], T[:, 2]
    inner = (z > 45) & (y > -8) & (y < 62) & (x < 60)
    n = head.normals(photo.v, photo.f)[:SKIN]
    n = n * np.sign(np.median(n[inner, 2]))
    core = np.flatnonzero(inner & (n @ (photo.flat[:3, 2] / photo.mm) > 0.3))
    core = core[:: max(1, len(core) // 300)]
    skin = (photo.v + photo.expression)[:SKIN]
    photo.lens = Lens(photo.flat, skin[core].mean(0), np.r_[start, 0, 0, 0])
    flat = head.project(skin[core], photo.flat)[:, :2]
    names, D, _, _ = table(template()[0])
    D = D[..., [names.index(k) for k in SPREAD]]
    spread = np.array(list(SPREAD.values()))
    most = np.array([SLIDERS[k]["most"] for k in SPREAD], float)
    near = cKDTree(T)
    edge, out = [e[::3] for e in face_edge(photo)]
    a, q, u = np.zeros(len(most)), photo.lens.q.copy(), photo.unit
    hold = np.sqrt(12 / len(core)) / 2
    for step in range(turns):
        side, t = head_edge(photo, photo.v + halves(follow(D @ a)), q)
        if len(edge) == 0 or len(side) == 0:
            break
        d, i = cKDTree(side).query(edge)
        r = ((edge - side[i]) * out).sum(1) / u
        ok = (d / u < (14 if step < 3 else 9)) & (d < 2.2 * abs(r * u) + 3 * u)
        if ok.sum() < 20:
            break
        k = near.query(t[i[ok]])[1]
        want, m = edge[ok] - side[i[ok]], out[ok]
        was = photo.pixels(skin[k] + D[k] @ a, q)[:, :2]
        w = np.sqrt(min(15.0, ok.sum() / 4) / ok.sum())

        def residual(p):
            b, c = p[: len(a)], p[len(a) :]
            e = ((want - photo.pixels(skin[k] + D[k] @ b, c)[:, :2] + was) * m).sum(1) / u * w
            e = np.sign(e) * np.sqrt(8 * w**2 * (np.sqrt(1 + (e / (2 * w)) ** 2) - 1))
            kept = (photo.lens(skin[core] + D[core] @ b, c)[:, :2] - flat) / photo.mm * hold
            return np.concatenate([e, b / spread, kept.ravel(), (c[:3] - start) / np.radians(1.3), c[3:4] / 0.05])

        free = np.full(6, np.inf)
        p = least_squares(
            residual,
            np.r_[a.clip(1e-6 - most, most - 1e-6), q],
            bounds=(np.r_[-most, -free], np.r_[most, free]),
            x_scale=np.r_[spread, np.full(3, 0.05), 0.03, 2, 2],
            max_nfev=12,
        ).x
        a, q = p[: len(a)], p[len(a) :]
    return dict(q=q.tolist(), center=photo.lens.center.tolist())
