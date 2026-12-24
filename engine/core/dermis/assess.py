from .synthesis import load, draw, Image, np, cv2, SIZE
from core.skin.material import lab
from headio.common import sha, read
import json
import sys


def measure(src, dest):
    (v, f, g, uv) = load(src)
    old = np.array(Image.open(src / "newAtlas.png"))
    tex = np.array(Image.open(dest / "base.png"))
    fac = np.asarray(Image.open(src / "support.png"))
    assert np.array_equal(old[:SIZE][fac >= 245], tex[:SIZE][fac >= 245])
    assert np.array_equal(old[SIZE:], tex[SIZE:])
    # Only further photos can show the back of the head.
    assert (src / "photos.json").is_file() or not np.any(fac[:, SIZE:])
    out_stats = {}
    idx = g < 2
    attrs = uv[idx].reshape(-1, 2) * old.shape[1::-1] - 0.5
    for zone, yaw, pitch, center in [
        ("cheek", 14, 0, (37, 7, 92)),
        ("temple", 70, 0, (64, 37, 54)),
        ("aboveEar", 95, 0, (72, 58, 4)),
        ("occiput", 156, 0, (33, 37, -77)),
        ("crown", 15, 75, (4, 140, 35)),
        ("neck", 153, 0, (19, -70, -49)),
    ]:
        (a, b) = np.deg2rad([yaw, pitch])
        u = np.array([np.cos(a), 0, -np.sin(a)])
        front = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
        up = np.cross(front, u)
        x = (v - center) @ np.stack([u, -up, front], 1) * [6, 6, 1] + [60, 60, 0]
        pts = x[f[idx]].reshape(-1, 3)
        (tc, z) = draw.raster(
            pts, np.arange(len(pts)).reshape(-1, 3), (120, 120), attrs
        )
        area = z > -100000.0
        assert area.mean() > 0.85, (zone, area.mean())
        info = {}
        for label, img in [("before", old), ("after", tex)]:
            crop = draw.remap(img, tc).astype("f")
            grey = crop @ np.array([0.299, 0.587, 0.114], "f")

            def B(sigma):
                return cv2.GaussianBlur(grey, (0, 0), sigma)

            fine = grey - B(2.5)
            mid = B(2.5) - B(8.5)
            mask = cv2.erode(area.astype("u1"), np.ones((23, 23), "u1")).astype(bool)
            mask[:10] = mask[-10:] = False
            mask[:, :10] = mask[:, -10:] = False
            info[label] = [round(float(t[mask].std()), 3) for t in (fine, mid)] + [
                round(float(grey[mask].mean()), 3)
            ]
        out_stats[zone] = info
    inter = np.intersect1d(f[g == 0], f[g == 1])

    def sample(part):
        m = np.zeros((len(v), 2))
        m[f[g == part]] = uv[g == part]
        pix = (m[inter] * tex.shape[1::-1] - 0.5).astype("f")
        return lab(cv2.remap(tex, pix[:, None], None, cv2.INTER_LINEAR)[:, 0])

    gap = np.linalg.norm(sample(0) - sample(1), axis=1)
    return dict(
        sites=out_stats,
        join=[float(q) for q in np.percentile(gap, [50, 95, 100])],
        preserved=int((fac >= 245).sum()),
        donors=read(dest / "synthesis.json"),
        source=sha(src / "whole.glb"),
    )
