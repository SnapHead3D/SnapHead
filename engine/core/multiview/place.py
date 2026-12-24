"""Put the resting head into a photo, with the pose, expression and lens of that photo."""
import igl
import numpy as np
from core.transfer import bridge
from core.wholehead import lower
from . import solve


def bind(points, skin, identity):
    """Tie points of the resting head to the person's full-head model. The outer skin of the head sets the frame."""
    f = bridge.core()[1].astype(np.int64)
    neutral = bridge.neutral(identity)
    donor = lower.settle(skin, bridge.align(neutral, lower.region()[0]), f)
    s, R, _ = lower.similarity(neutral, donor)
    _, i, c = igl.point_mesh_squared_distance(np.ascontiguousarray(points, float), donor, f)
    tri = f[i]
    w = bridge.bary(c, donor[tri])
    offset = points - (donor[tri] * w[:, :, None]).sum(1)
    return dict(tri=tri, w=w, offset=offset @ R / s / 1000)


def into(tie, view, identity):
    """Pixels and depth for every point, and the points in the camera frame in meters."""
    x, A = solve.forward(solve.model(True), identity, view.expression, view.rotations, view.translation)
    p = (x[tie["tri"]] * tie["w"][:, :, None]).sum(1)
    turn = (A[tie["tri"]] * tie["w"][:, :, None, None]).sum(1)
    U, _, Vt = np.linalg.svd(turn)
    p = p + np.einsum("vab,vb->va", U @ Vt, tie["offset"])
    uv, q = view.pixels(p)
    return np.c_[uv, q[:, 2]], q
