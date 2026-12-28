"""Independent photo semantics and depth-tested evidence, indexed by model x sign."""

import numpy as np
from core.groom.grow import blur
from . import optics, solver


def signals(mesh, cam, o, b, p, c, sem):
    v = optics.Camera(mesh, cam, o, p, c, scale=6)
    goal, _, _, w, texture = solver.predict(v)
    goal = blur(goal, 4.0)
    cover = v.visibility(b)
    x, y, z = v.xyz.transpose(2, 0, 1)
    sides = {}
    for sign in (-1, 1):
        q = sign * x
        stats = {}
        for k, lo, hi, l, h in [
            ("top", 18, 37, 34, 51),
            ("bottom", 18, 37, 51, 68),
            ("face", 33, 59, 37, 70),
            ("tip", 0, 25, 56, 80),
            ("lip", 0, 23, 16, 30),
        ]:
            area = (q > lo) & (q < hi) & (y < -l) & (y >= -h) & (z > 36)
            ww = w * area
            a = max(1, ww.sum())
            stats[k] = dict(visible=float(ww.sum() / max(1, area.sum())))
            for feature, data in dict(
                target=goal,
                coverage=cover,
                tone=v.light,
                white=v.white,
                lines=v.conf,
                pigment=v.a,
                texture=texture,
            ).items():
                stats[k][feature] = float((data * ww).sum() / a)
        sides[str(sign)] = stats
    scores = {k: float(np.mean(t)) for k, t in sem.items()}

    def margin(keys, against):
        def peak(keys):
            return np.max([sem[k] for k in keys], axis=0)

        return (peak(keys) - peak(against)).reshape(2, 2).mean(1).round(4).tolist()

    full = margin(["long", "full"], ["clean", "stubble", "lip", "short", "ring"])
    lip = margin(["lip"], ["clean", "stubble", "ring", "short", "full"])
    alert = margin(["clean", "stubble"], ["lip", "short", "ring", "full", "long"])
    return v, goal, cover, dict(sides=sides, language=scores, full=full, lip=lip, clean=alert)
