"""Crown, sides and back of the skull. The face fit leaves them at the average, with a flat back.

Two sources tell more about a person. The image network predicts a full head, and the photo shows where the head ends
against the background. Exposed scalp gives a direct constraint on the outer surface. Hair only says that the skull is somewhere below it."""
from functools import lru_cache
import numpy as np
from core.optics.orbit import ramp
from headio.common import ROOT
from . import lower
from .parts import labels

SCALE = 6.0  # mm. Finer detail of the full-head prediction is not used.
BEND = 8.0  # mm. How gradually the skull goes over into the face.
LIMIT = 16.0  # mm
FROM, STEP, TO = -75, 3, 75  # Directions in degrees from straight up, seen from the middle of the forehead.
UNDER = 4.0  # mm of hair at least.
SKIN, HAIR = 2.0, 2.5  # Noise of the outline in mm.
TILT, FAR = 3.0, 0.35  # Spread of the error in degrees of tilt and in the logarithm of the distance.
MOST = 10.0  # mm. The outline corrects the prediction and does not replace it.
TURNED = 15.0  # degrees. Further around, the outline is no longer that of the skull above the ears.
ABOVE = 60.0  # mm of photo needed above the part that shows the face.
OPEN, HAT, HAIRY = 0, 18, 17


@lru_cache(None)
def area():
    X = lower.region()[0]
    y, z = X[:, 1], X[:, 2]
    top = ramp((y - 48) / 26) * ramp((92 - z + 0.45 * (y - 60).clip(0)) / 22)
    return np.maximum(top, ramp((-z - 5) / 30) * ramp((y + 40) / 30))


@lru_cache(None)
def modes():
    """How skulls differ from their prediction. One row per mode, weights of spread one, in mm along the normals."""
    z = np.load(ROOT / "resources/skull/modes.npz")
    out = np.zeros((len(z["modes"]), lower.SKIN))
    out[:, z["index"]] = z["modes"]
    return out


@lru_cache(None)
def join():
    """Where the prediction decides, and where the head keeps its shape. The forehead and temples between them bend."""
    X = lower.region()[0]
    y, z = X[:, 1], X[:, 2]
    top = ramp((y - 80) / 18) * ramp((92 - z + 0.45 * (y - 60).clip(0)) / 22)
    skull = np.maximum(top, ramp((-z - 25) / 25) * ramp((y + 25) / 25))
    face = np.maximum(ramp((52 - y) / 12) * ramp((z - 20) / 20), ramp((40 - y) / 10) * ramp(z / 20))
    return skull, np.maximum(face, ramp((-45 - y) / 20))


def predicted(rest, identity, smooth):
    """Move onto the skull of the full-head prediction."""
    along, ok, n = lower.gap(rest, identity)
    ear = lower.region()[3]
    level = smooth(along, ok * ~ear + 1e-4, SCALE)
    skull, face = join()
    goal = (LIMIT * np.tanh(level / LIMIT) * skull / (skull + face).clip(1e-6))[:, None] * n
    return smooth(goal, np.maximum(skull, face) * ~ear + 1e-4, BEND)


def settle(rest, d, smooth):
    """The skull above and the nape below move by different amounts. Round off the fold between them."""
    X, _, _, ear, P, _, _ = lower.region()
    much = ramp((np.linalg.norm(d, axis=1) - 2) / 5) * ramp((-6 - X[:, 2]) / 20) * ramp((X[:, 1] + 95) / 25) * ramp((50 - X[:, 1]) / 30) * ~ear
    for _ in range(6):
        much = (much + P @ much) / 2
    even = smooth(rest + d, np.ones(len(d)), 5.0)
    return d + much[:, None] * (even - rest - d)


def edge(photo, center):
    """Radius in pixels where the person ends, per direction, and whether hair or skin is there. 0: not seen."""
    H, W = photo.size
    n = max(H, W)
    square = np.zeros((n, n, 3), "u1")
    square[:H, :W] = photo.image
    x0, y0 = center
    turn = np.radians(np.arange(FROM, TO + 1, STEP))
    k = np.arange(0, 260 * photo.unit)
    x = np.rint(x0 + np.sin(turn)[:, None] * k).astype(int)
    y = np.rint(y0 - np.cos(turn)[:, None] * k).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < W) & (y < H)
    x, y = x.clip(0, W - 1), y.clip(0, H - 1)
    ok &= photo.covered[y, x]
    ends, hairs = [], []
    for name in ("r18", "b0"):
        seen = np.where(ok, labels(square, name)[y, x], -1)
        gone = (seen <= OPEN) | (seen == 16)
        gone[:, : int(30 * photo.unit)] = False
        e = np.where(gone.any(1), gone.argmax(1), 0)
        rim = (np.arange(len(k)) < e[:, None]) & (np.arange(len(k)) >= e[:, None] - 5 * photo.unit)
        hairs.append((rim & (seen == HAIRY)).sum(1) / rim.sum(1).clip(1))
        bad = (seen[np.arange(len(e)), e] < 0) | (rim & (seen == HAT)).any(1)
        ends.append(np.where(bad, 0, e))
    a, b = ends
    good = (a > 0) & (b > 0) & (abs(a - b) < 4 * photo.unit)
    return np.where(good, (a + b) / 2, 0), np.max(hairs, 0) > 0.3


def rim(p, center):
    """Vertex that lies farthest out per direction, and all radii."""
    q = p[:, :2] - center
    turn, r = np.degrees(np.arctan2(q[:, 0], -q[:, 1])), np.hypot(*q.T)
    i = np.rint((turn - FROM) / STEP).astype(int)
    out = np.zeros((TO - FROM) // STEP + 1, int)
    for j in range(len(out)):
        k = np.flatnonzero(i == j)
        out[j] = k[np.argmax(r[k])]
    return out, r


def seen(photo, skin, rest):
    """Move that brings the skull to the outline in the photo. Tilt and distance of the camera are solved along."""
    X, U = lower.region()[0], modes()
    middle = (abs(X[:, 0]) < 40) & (X[:, 1] > 40) & (X[:, 1] < 60) & (X[:, 2] > 60)
    c = photo.pixels(skin)[middle, :2].mean(0)
    R, hair = edge(photo, c)
    ahead = photo.pixels(skin[middle][:1] + [[0, 0, 0], [0, 0, 10]])
    if abs(np.degrees(np.arctan2(*np.diff(ahead, axis=0)[0, [0, 2]]))) > TURNED:
        R = 0 * R
    n = lower.smooth_normals(rest)
    x = np.zeros(len(U))
    used = np.zeros(len(R), bool)
    start = photo.lens.distance
    for turn in range(4):
        now = skin + (x @ U)[:, None] * n
        p = photo.pixels(now)
        j, r = rim(p, c)
        r0 = r[j]
        out = (p[j, :2] - c) / r0[:, None]
        g = ((photo.pixels(now + n)[j, :2] - p[j, :2]) * out).sum(1) / photo.unit
        q = photo.lens.q.copy()
        q[0] += np.radians(1)
        tilt = rim(photo.pixels(now, q), c)[1][j] - r0
        photo.lens.distance = start * np.exp(0.1)
        far = (rim(photo.pixels(now), c)[1][j] - r0) / 0.1
        photo.lens.distance = start
        gap = np.where(hair, R - UNDER * photo.unit - r0, R - r0) / photo.unit
        if turn == 0:
            first = gap.copy()
        # Hair counts only where the skull would show through it.
        used = (R > 0) & (abs(first) < 40) & (~hair | (gap < 0) | used)
        if used.sum() < 5:
            break
        H = g[:, None] * U[:, j].T
        M = np.c_[H, tilt / photo.unit * TILT, far / photo.unit * FAR][used]
        w = 1 / np.where(hair, HAIR, SKIN)[used] ** 2
        y = gap[used] + H[used] @ x
        x = np.linalg.solve(M.T @ (w[:, None] * M) + np.eye(M.shape[1]), M.T @ (w * y))[: len(U)]
    d = (MOST * np.tanh((x @ U) / MOST))[:, None] * n
    note = dict(
        directions=int(used.sum()),
        hair=int((used & hair).sum()),
        before_mm=[None if a == 0 else round(float(b), 1) for a, b in zip(R, first)][::5],
        moved_mm=float(np.linalg.norm(d, axis=1).max()),
    )
    return d, note
