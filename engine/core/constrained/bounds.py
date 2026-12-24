"""Broad phase on the caller's mesh. Both paths return indices in that face table."""

import ctypes
import numpy as np
from scipy.spatial import cKDTree
from igl import tri_tri_intersection_test_3d
from pathlib import Path
from hashlib import sha256


def load():
    src = Path(__file__).with_suffix(".cpp")
    binary = (
        src.parents[2]
        / "resources/native/checks"
        / ("bounds-" + sha256(src.read_bytes()).hexdigest() + ".so")
    )
    if not binary.is_file():
        return None
    try:
        func = ctypes.CDLL(str(binary)).candidates
    except (OSError, AttributeError):
        return None
    func.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
    )
    func.restype = ctypes.c_int
    return func


class Query:
    def __init__(self, r, f, mask):
        f = np.asarray(f)
        if (
            f.ndim != 2
            or f.shape[1] != 3
            or f.dtype.kind not in "iu"
            or np.shape(mask) != (len(r),)
            or len(f) == 0
            or f.min() < 0
            or f.max() >= len(r)
        ):
            raise ValueError("Invalid collision topology or active mask")
        self.func = load()
        self.retries = 0
        self.candidate_count = None
        self.mask = np.asarray(mask, dtype=bool)
        self.active = np.ascontiguousarray(self.mask[f].any(1), dtype=np.uint8)
        self.f = np.ascontiguousarray(f, dtype=np.int32)
        centers = r[f].mean(1)
        # Morton order is only a locality hint. AABB bounds are refit per pose.
        bits = (
            (centers - centers.min(0))
            / np.maximum(np.ptp(centers, axis=0), 1e-9)
            * 1023
        ).astype(np.int32)
        key = sum(
            ((bits[:, dim] >> i) & 1) << (3 * i + dim)
            for i in range(10)
            for dim in range(3)
        )
        self.order = np.ascontiguousarray(key.argsort(), dtype=np.int32)
        self.pairs = np.empty((len(f), 2), dtype=np.int32)

    def _fallback(self, tri):
        # Cover all element sizes. Process local candidate lists one at a time.
        lo, hi = tri.min(1), tri.max(1)
        center = (lo + hi) * 0.5
        radius = np.linalg.norm(hi - center, axis=1)
        tree = cKDTree(center)
        maximum = radius.max() + 1.0e-7
        for i in np.flatnonzero(self.active).tolist():
            near = np.asarray(
                tree.query_ball_point(center[i], radius[i] + maximum), dtype=np.intp
            )
            keep = (
                (~self.active[near].astype(bool) | (near > i))
                & (lo[near] <= hi[i]).all(1)
                & (hi[near] >= lo[i]).all(1)
            )
            other = near[keep]
            disjoint = ~(self.f[other, :, None] == self.f[i]).any((1, 2))
            for j in other[disjoint].tolist():
                yield min(i, j), max(i, j)

    def _candidates(self, tri):
        self.candidate_count = None
        if self.func is not None:
            # Retry on this mesh only. Beyond 64 MiB of pairs, stream from the tree.
            limit = min(8_388_608, len(tri) * (len(tri) - 1) // 2)
            while True:
                n = self.func(
                    len(tri),
                    tri.ctypes.data,
                    self.f.ctypes.data,
                    self.order.ctypes.data,
                    self.active.ctypes.data,
                    len(self.pairs),
                    self.pairs.ctypes.data,
                )
                if 0 <= n <= len(self.pairs):
                    self.candidate_count = n
                    yield from self.pairs[:n].tolist()
                    return
                if n != -1 or len(self.pairs) >= limit:
                    break
                self.retries += 1
                self.pairs = np.empty(
                    (min(limit, max(1, 2 * len(self.pairs))), 2), dtype=np.int32
                )
        yield from self._fallback(tri)

    def __call__(self, v):
        tri = np.ascontiguousarray(v[self.f], dtype=np.float64)
        if tri.shape != (len(self.f), 3, 3) or not np.isfinite(tri).all():
            raise ValueError("无效三角面")
        return {
            (i, j)
            for i, j in self._candidates(tri)
            if tri_tri_intersection_test_3d(*tri[i, :, None, :], *tri[j, :, None, :])[0]
        }
