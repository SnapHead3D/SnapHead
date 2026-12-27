"""maps.py NAME...   photo evidence for hair in the texture of the face: votes of the two parsers for brow, hair, skin, and how well each texel is seen"""
import numpy as np, cv2
from PIL import Image

def project(r):
    from core.wholehead.atlas import look, draw, head, N
    from core.wholehead.parts import labels
    rgb = np.asarray(Image.open(r / 'vector/gain/source.png').convert('RGB'))
    e = np.load(r / 'head/evidence.npz')
    (p, cam) = (e['p'], e['cam'])
    v = np.load(r / 'head/reference/original.npz')['v']
    m = head.model()
    xy = p[:, :2]
    size = 800
    c = (xy.max(0) + xy.min(0)) / 2
    w = np.ptp(xy, axis=0).max() * 1.56
    M = cv2.getRotationMatrix2D(tuple(c), 0.0, size / w)
    M[:, 2] += size / 2 - c
    crop = cv2.warpAffine(rgb, M, (size, size))
    V = np.zeros((4, size, size), 'f')
    for k in ('r18', 'b0'):
        for s in (1, -1):
            seg = labels(crop[:, ::s].copy(), k)[:, ::s]
            V += np.stack([np.isin(seg, [2, 3]), seg == 17, np.isin(seg, [1, 10]), np.isin(seg, [4, 5, 6, 11, 12, 13])]) / 4
    V = np.stack([cv2.warpAffine(x, M, rgb.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for x in V], -1)
    P = head.project(v, cam)
    s = head.scale(cam)
    facing = head.normals(v, m.skin) @ cam[:3, 2] / s
    (q, ok) = look.skin_uv(N, np.c_[P, facing, m.V[:len(P)]])
    (_, dep) = draw.raster(P, m.skin, rgb.shape[:2])
    vis = ok & (q[..., 2] > draw.remap(dep, q, cv2.INTER_NEAREST) - max(1.2 * s, 2))
    votes = np.stack([draw.remap(V[..., i], q[..., :2]) for i in range(4)], -1)
    inside = (q[..., 0] > 1) & (q[..., 1] > 1) & (q[..., 0] < rgb.shape[1] - 2) & (q[..., 1] < rgb.shape[0] - 2)
    return dict(votes=(votes * 255).astype('u1'), visible=vis & inside, facing=q[..., 3].astype('f2'), place=q[..., 4:7].astype('f4'), photo=np.rint(draw.remap(rgb.astype('f'), q[..., :2])).clip(0, 255).astype('u1'), ok=ok, scale=s, at=q[..., :2].astype('f4'))
