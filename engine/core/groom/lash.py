"""Eyelashes as single hairs, rooted along the edges of both lids"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from .grow import *
from core.wholehead import eyes

def edge(rim, upper, count=160):
    """The edge of one lid from the left to the right corner in the picture, evenly spaced"""
    (a, b) = (rim[rim[:, 0].argmin()], rim[rim[:, 0].argmax()])
    t = (rim[:, 0] - a[0]) / (b[0] - a[0])
    q = rim[(rim[:, 1] >= a[1] + t * (b[1] - a[1])) == upper]
    q = q[np.argsort(q[:, 0])]
    k = np.array_split(q, 60)
    c = gaussian_filter1d(np.stack([x.mean(0) for x in k]), 1.6, axis=0, mode='nearest')
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    g = np.linspace(0, s[-1], count)
    return np.stack([np.interp(g, s, c[:, i]) for i in range(3)], -1)

def make(S, v, f, g, H, rng, scale=1.0):
    near = S['ok'] & (S['xyz'][..., 2] > 45)
    (pts, nor) = (S['xyz'][near], S['normal'][near])
    out = []
    for (eye, view) in zip(eyes.EYES, eyes.openings(v, f, g)):
        side = np.sign(view['apex'][0])
        ball = v[eye['start']:eye['end']].mean(0)
        K = dict(x=[], no=[], r=[], c=[])
        for (upper, n, lift) in ((True, 115, 0.55), (False, 62, 0.45)):
            line = edge(view['rim'], upper)
            t = np.sort((np.arange(n) + rng.uniform(0.1, 0.9, n)) / n) * 0.94 + 0.03
            t = t if side > 0 else 1 - t
            along = t if side > 0 else 1 - t
            p = np.stack([np.interp(along, np.linspace(0, 1, len(line)), line[:, i]) for i in range(3)], -1)
            p[:, 1] += (1 if upper else -1) * rng.uniform(0.15, lift + 0.35, n)
            (_, j) = cKDTree(pts).query(p)
            root = pts[j]
            no = nor[j]
            L = np.interp(t, [0, 0.12, 0.4, 0.72, 0.9, 1], [3.2, 4.8, 6.8, 7.8, 7.0, 5.2] if upper else [1.6, 2.2, 3.1, 3.8, 3.5, 2.4]) * scale * rng.uniform(0.78, 1.1, n)
            F = unit(root - ball)
            F[:, 1] *= 0.35
            F = unit(F + [0, 0, 0.55])
            X = np.array([side, 0, 0.0])
            fan = np.interp(t, [0, 0.3, 0.6, 1], [-0.42, -0.12, 0.18, 0.75] if upper else [-0.5, -0.15, 0.2, 0.7]) + rng.normal(0, 0.06, n)
            s = np.linspace(0, 1, 7)
            a = np.radians(np.interp(s, [0, 0.35, 1], [-14, 14, 58] if upper else [-28, -48, -34]))[None] + np.radians(rng.normal(0, 5, (n, 1)))
            grp = np.arange(n) // 3
            mean = np.bincount(grp, fan) / np.bincount(grp)
            fan = fan * 0.45 + mean[grp] * 0.55
            q = [root - F * 0.2]
            for i in range(1, 7):
                d = unit(F * np.cos(a[:, i])[:, None] + np.array([0, 1, 0]) * np.sin(a[:, i])[:, None] + X * (fan * (0.5 + 0.5 * s[i]))[:, None])
                q.append(q[-1] + d * (L / 6)[:, None])
            q = np.stack(q, 1)
            K['x'].append(q)
            K['no'].append(np.repeat(unit(no * 0.4 + F * 0.6)[:, None], 7, 1))
            K['r'].append(np.full(n, 0.046 if upper else 0.036) * rng.uniform(0.85, 1.15, n))
            K['c'].append(np.broadcast_to(H, (n, 7, 3)) * np.exp(rng.normal(0, 0.2, (n, 1, 1))))
        out.append(dict(name='Eyelashes ' + ('left' if side > 0 else 'right'), **{k: np.concatenate(x) for (k, x) in K.items()}))
    return out
