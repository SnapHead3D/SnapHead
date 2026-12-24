import ctypes as ct
from functools import lru_cache
import cv2
import numpy as np
from head import ROOT

cv2.setNumThreads(1)


@lru_cache(None)
def painter():
    p = ROOT / "cache/raster_cpu.so"
    dll = ct.CDLL(str(p))
    dll.paint.argtypes = (
        [ct.c_int] * 3 + [ct.c_void_p] * 2 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int]
    )
    dll.paint.restype = None
    return dll


def raster(v, f, shape, attr=None, both=False):
    (h, w) = shape
    v = np.ascontiguousarray(v, "f")
    f = np.ascontiguousarray(f, "i")
    if attr is None:
        attr = np.empty((len(v), 0))
    attr = np.ascontiguousarray(attr, "f")
    assert (
        f.shape[1] == v.shape[1] == 3
        and attr.shape[0] == len(v)
        and (f.max() < len(v))
        and (f.min() >= 0)
    )
    d = np.full((h, w), -1000000.0, np.float32)
    z = np.zeros((h, w, attr.shape[1]), np.float32)
    painter().paint(
        w,
        h,
        len(f),
        f.ctypes.data,
        v.ctypes.data,
        attr.shape[1],
        attr.ctypes.data,
        z.ctypes.data,
        d.ctypes.data,
        int(both),
    )
    return (z, d)


def remap(x, q, mode=cv2.INTER_LINEAR):
    return cv2.remap(
        x,
        np.ascontiguousarray(q[:, :, :2], np.float32),
        None,
        mode,
        borderMode=cv2.BORDER_REPLICATE,
    )


def uvpix(uv, n):
    return (uv * [1, -1] + [0, 1]) * (n - 1)


def pick(xy, V, T):
    (a, b, c) = V[T].transpose(1, 0, 2)
    e = b - a
    f = c - a
    det = e[:, 0] * f[:, 1] - f[:, 0] * e[:, 1]
    good = np.flatnonzero(det < -1e-08)
    (u, v) = (np.asarray(xy) - a[good, :2]).T
    s = (u * f[good, 1] - v * f[good, 0]) / det[good]
    t = (v * e[good, 0] - u * e[good, 1]) / det[good]
    w = np.c_[1 - s - t, s, t]
    m = w.min(1) >= -1e-08
    if not m.any():
        return None
    ix = np.flatnonzero(m)[np.argmax((w[m] * V[T[good[m]], 2]).sum(1))]
    j = good[ix]
    return dict(
        triangle=int(j),
        vertices=T[j].tolist(),
        bary=w[ix].tolist(),
        z=float(w[ix] @ V[T[j], 2]),
    )
