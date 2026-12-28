"""Camera-aligned geometric visibility and a separate photo-derived mixture estimate."""

import numpy as np
import cv2
from core.groom import follicles, delivery
from core.groom.grow import blur, ramp
from core.wholehead import light
from core.wholehead.atlas import draw, head


def weightblur(value, weight, sigma):
    return blur(value * weight, sigma) / np.maximum(blur(weight, sigma), 0.001)


def ratio(rgb):
    return (rgb[..., 0] - rgb[..., 2]) / np.maximum(rgb @ light.GREY, 0.05)


class Camera:
    def __init__(self, mesh, cam, o, plate, clean, scale=10):
        v, f, g, uv = mesh
        self.rot = cam[:3] / head.scale(cam)
        self.center = np.array([0.0, -49.0, 70.0])
        self.size = scale
        self.shape = (128 * scale, 166 * scale)
        self.w = 3
        proj = self.project(v)
        idx = g == 0
        ids = f[idx].ravel()
        tex = uv[idx].reshape(-1, 2) * [2560.0, 1824.0] - 0.5
        self.q, self.z = draw.raster(
            proj[ids], np.arange(len(ids)).reshape(-1, 3), self.shape, tex, both=True
        )
        # A second, lower resolution surface for comparing broad photographic support.
        self.shape2 = (128 * self.w, 166 * self.w)
        self.uv, z = draw.raster(
            self.project(v[ids], self.w), np.arange(len(ids)).reshape(-1, 3), self.shape2, tex, both=True
        )
        sample = lambda a: cv2.remap(a.astype("f"), self.uv, None, cv2.INTER_LINEAR)
        pos = sample(o["T"])
        self.xyz = pos
        x, y, z0 = pos.transpose(2, 0, 1)
        a = abs(x)
        self.valid = (z > -1e5) & (z0 > 15) & (y < -10) & (y > -109) & (a < 70) & (sample(o["lip"]) < 0.15)
        self.obs = np.where(self.valid, sample(o["w"]), 0)
        self.clean = sample(clean) / 255
        self.plate = sample(plate[:1280, :1280]) / 255
        self.rgb = light.coded(sample(o["photo"])) / 255
        self.I = self.rgb @ light.GREY
        self.a = sample(o["a"])
        self.white = sample(o["white"])
        self.rough = sample(o["rough"])
        self.conf = sample(o["conf"])
        S = light.coded(o["S"]) / 255
        self.skin = S
        self.light = self.I / np.maximum(S @ light.GREY, 0.05)
        self.pattern = ramp((self.rough - 1.65) / 3.8) * (0.66 + 0.34 * ramp(self.conf / 0.45))
        self.grey = ratio(self.rgb) / max(0.12, ratio(S))
        self.region = {}
        for key, target in [
            ("lip", (a < 26) & (y < -15) & (y > -31) & (z0 > 74)),
            ("top", (a < 24) & (y < -44) & (y > -62) & (z0 > 72)),
            ("tip", (a < 26) & (y <= -62) & (y > -82) & (z0 > 70)),
            ("neck", (y < -78) & (a < 52) & (z0 > 23) & (z0 < 79)),
        ]:
            self.region[key] = self.valid & target
        for side, s in [("left", -1), ("right", 1)]:
            for key, target in [
                ("cheek", (a > 33) & (a < 62) & (y < -24) & (y > -52) & (z0 > 33)),
                ("edge", (a > 25) & (a < 57) & (y <= -52) & (y > -76) & (z0 > 38)),
            ]:
                self.region[key + "_" + side] = self.valid & target & (s * x > 0)
        self.mask = np.logical_or.reduce(list(self.region.values()))
        self.lightbed = self.plate @ light.GREY / np.maximum(0.1, self.clean @ light.GREY)
        self.transmission = np.clip(self.lightbed, 0.0, 1.0)
        self.high = weightblur(ramp((self.white - 0.24) / 0.68) * self.pattern, self.obs, 5)
        self.votes = sample(o["w"])
        self.flow = sample(o["flow"])

    def project(self, xyz, scale=None):
        scale = scale or self.size
        return (xyz - self.center) @ self.rot * scale + [83 * scale, 64 * scale, 0.0]

    def visibility(self, bank):
        hair = next(
            (b for b in follicles.hairs(follicles.compose(bank, {})) if b["name"] == "Beard"), None
        )
        if hair is None:
            return np.zeros(self.shape2, "f")
        v, f, _, _ = delivery.mesh(hair)
        _, d = draw.raster(self.project(v), f, self.shape, both=True)
        return self.reduce(d > self.z)

    def reduce(self, image):
        return cv2.resize(image.astype("f"), self.shape2[::-1], interpolation=cv2.INTER_AREA)

    def report(self, coverage):
        report = {}
        for k, m in self.region.items():
            w = m * self.obs
            valid = w.sum()
            data = {"visible": round(float(valid / max(1, m.sum())), 3)}
            if valid >= 30:
                for label, arr in dict(
                    alpha=self.a,
                    white=self.white,
                    pattern=self.pattern,
                    light=self.light,
                    grey=self.grey,
                    bed=self.lightbed,
                    geometry=coverage,
                    rough=self.rough,
                ).items():
                    data[label] = round(float((w * arr).sum() / valid), 4)
            report[k] = data
        return report
