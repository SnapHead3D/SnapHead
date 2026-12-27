"""Plant single hairs on the face so that, seen from the front, they cover the skin as much as in the photo."""
import numpy as np, cv2
from core.wholehead.atlas import draw, head
ramp = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
N = 1280

def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-09)

def blur(a, s):
    return cv2.GaussianBlur(a.astype('f'), (0, 0), s)

def at(a, p):
    """bilinear a[v,u] at points p[...,(u,v)]"""
    q = p.reshape(-1, 2).astype('f')
    n = len(q)
    k = 30000
    m = -(-n // k)
    q = np.pad(q, ((0, m * k - n), (0, 0))).reshape(m, k, 2)
    r = cv2.remap(a.astype('f'), q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return r.reshape(m * k, -1)[:n].reshape(*p.shape[:-1], *a.shape[2:])

def surface(v, f, g, uv):
    """Position and normal of the finished head at every texel of the face, and the size of a texel along both axes in mm"""
    i = g == 0
    p = np.c_[uv[i].reshape(-1, 2) * [2 * N, 1824] - 0.5, np.zeros(3 * i.sum())]
    no = head.normals(v, f)
    (q, z) = draw.raster(p, np.arange(len(p)).reshape(-1, 3), (N, N), np.c_[v[f[i]].reshape(-1, 3), no[f[i]].reshape(-1, 3)], both=True)
    x = q[..., :3]
    X = blur(x, 1.0)
    du = cv2.Sobel(X, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    dv = cv2.Sobel(X, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    return dict(xyz=x, normal=unit(q[..., 3:]), du=du, dv=dv, ok=z > -1)

def steer(flow, conf, prior, share, soft=2.2):
    """Observed direction where the photo shows one, else the usual direction. Both as angles in mm on the skin; returns a unit vector."""
    d = np.stack([np.cos(2 * prior), np.sin(2 * prior)], -1)
    w = conf[..., None]
    m = blur(flow * w, soft) + share * d
    a = np.arctan2(m[..., 1], m[..., 0]) / 2
    t = np.stack([np.cos(a), np.sin(a)], -1)
    e = np.stack([np.cos(prior), np.sin(prior)], -1)
    return t * np.where((t * e).sum(-1, keepdims=True) < 0, -1, 1)

def march(S, D, root, length, bend, steps=7, tilt=0):
    """Follow the direction field over the skin. D is in mm along du and dv. Returns texel paths (n,steps,2)."""
    p = root.astype('f').copy()
    out = [p.copy()]
    (su, sv) = (np.linalg.norm(S['du'], axis=-1), np.linalg.norm(S['dv'], axis=-1))
    h = length / (steps - 1)
    for i in range(steps - 1):
        d = at(D, p)
        (c, s) = (np.cos(tilt + bend * i / (steps - 1)), np.sin(tilt + bend * i / (steps - 1)))
        d = unit(np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], -1))
        p = p + d * h[:, None] / np.maximum(np.stack([at(su, p), at(sv, p)], -1), 0.05)
        out.append(p.copy())
    return np.stack(out, 1)

def crop(S, D, target, length, pad=40):
    i = np.argwhere(target > 0.02)
    a = np.maximum(i.min(0) - pad, 0)
    b = np.minimum(i.max(0) + pad, N)
    c = np.s_[a[0]:b[0], a[1]:b[1]]
    return ({k: x[c] for (k, x) in S.items()}, D[c], target[c], length[c], a[::-1].astype('f'))

def raise_(S, h, lift, rng, curl=0.0):
    """Put the paths on the skin of the head and let them stand off it: steep at the root, then lying down, each hair in its own layer."""
    p = h['path']
    (n, k, _) = p.shape
    x = at(S['xyz'], p)
    no = unit(at(S['normal'], p))
    t = np.linspace(0, 1, k)
    up = lift * rng.uniform(0.35, 1.0, n)
    prof = np.sin(np.minimum(t * 1.5, 1) * np.pi / 2) * (1 - 0.25 * t)
    x = x + no * ((up[:, None] * prof[None]).astype('f') + 0.01 - 0.12 * (t[None] == 0))[..., None]
    return (x, no)

def tubes(x, no, radius, color, sides=3, tip=0.12):
    """Thin prisms that taper to the tip. Normals lean toward the skin normal so the hair takes the light of the face."""
    (n, k, _) = x.shape
    t = unit(np.gradient(x, axis=1))
    a = unit(np.cross(t, no))
    b = np.cross(a, t)
    r = radius[:, None] * np.interp(np.linspace(0, 1, k), [0, 0.15, 0.6, 1], [0.75, 1, 0.8, tip])[None]
    A = np.arange(sides) * 2 * np.pi / sides + np.pi / 2
    ring = np.stack([a * np.cos(q) + b * np.sin(q) for q in A], 2)
    V = x[:, :, None] + ring * r[..., None, None]
    M = unit(0.55 * ring + 0.75 * no[:, :, None])
    i = np.arange(n * k * sides).reshape(n, k, sides)
    j = np.roll(i, -1, 2)
    (q0, q1, q2, q3) = (i[:, :-1], j[:, :-1], i[:, 1:], j[:, 1:])
    F = np.concatenate([np.stack([q0, q1, q2], -1).reshape(-1, 3), np.stack([q1, q3, q2], -1).reshape(-1, 3)])
    C = np.repeat(color[:, :, None], sides, 2) if color.ndim == 3 else np.broadcast_to(color[:, None, None], V.shape)
    return (V.reshape(-1, 3).astype('f'), F, M.reshape(-1, 3).astype('f'), C.reshape(-1, 3).astype('f'))
