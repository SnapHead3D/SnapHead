import cv2, numpy as np
from core.wholehead import ears
from .grow import ramp

def safe_area(t, ok):
    (x, y, z) = np.moveaxis(t, -1, 0)
    margin = cv2.distanceTransform(ok.astype('uint8'), cv2.DIST_L2, 5)
    ear = 1 - ramp((abs(x) - ears.root(y) + 3.0) / 3.0) * ramp((27 - z) / 10)
    nose = ramp((abs(x) - 18) / 6) + ramp((-y - 12.5) / 4)
    return (ramp((margin - 4) / 10) * ear * nose.clip(0, 1) * ramp((z - 5) / 10)).astype('f')

def rotate(x, axis, rad):
    cs = np.cos(rad)[:, None, None]
    sn = np.sin(rad)[:, None, None]
    r = x - x[:, :1]
    n = axis[:, None]
    return x[:, :1] + cs * r + sn * np.cross(n, r) + (1 - cs) * n * (n * r).sum(-1, keepdims=True)
