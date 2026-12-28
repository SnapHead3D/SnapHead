"""A root footprint and an arc-length target for each anatomical region."""

import numpy as np
import cv2
from core.groom import anchors, follicles, guides, modelb
from core.groom.grow import unit, ramp, blur, at
from core.wholehead import light
from scipy.spatial import cKDTree

ZONES = {
    "lip": ("lip",),
    "chin": ("chin", "soul", "gap"),
    "cheek": ("cheek", "side", "jaw", "corner"),
    "neck": ("neck",),
}
CELL = 3.0


def length(h):
    return np.linalg.norm(np.diff(h["x"], axis=1), axis=-1).sum(1)


def validate(target):
    if not isinstance(target, dict):
        raise ValueError("regions must be a mapping")
    for k, v in target.items():
        if k not in ZONES or not isinstance(v, dict) or not v:
            raise ValueError("unknown or empty region " + str(k))
        limits = {"coverage": (0.0, 1.0), "mm": (0.25, 65.0), "strength": (0.15, 1.5), "white": (0.0, 1.0)}
        for p, x in v.items():
            if p not in limits or type(x) not in (int, float) or not limits[p][0] <= x <= limits[p][1]:
                raise ValueError(f"{k}.{p} outside {limits.get(p, 'supported controls')}")
        if v.get("coverage") == 0 and len(v) > 1:
            raise ValueError("zero coverage cannot have a length or color target")


def observe(o):
    x, y, z = np.moveaxis(o["T"], -1, 0)
    a = abs(x)
    out = {}
    for name, m in [
        ("lip", (a < 27) & (y < -14) & (y > -30)),
        ("soul", (a < 11) & (y < -43) & (y > -54)),
        ("high", (a < 23) & (y < -54) & (y > -66)),
        ("chin", (a < 23) & (y < -66) & (y > -80)),
        ("cheek", (a > 34) & (a < 58) & (y < -30) & (y > -62)),
        ("neck", (a < 39) & (y < -85) & (y > -103)),
    ]:
        m &= (z > 34) & ~o["lip"]
        ix = m & (o["w"] > 0.48)
        r = out[name] = dict(visible=round(float(ix.sum() / max(m.sum(), 1)), 4))
        valid = ix.sum() >= 125
        for key in ("a", "white", "rough", "conf"):
            r[key] = round(float(np.median(o[key][ix])), 4) if valid else 0.0
        r["light"] = (
            round(float(np.median(o["photo"][ix] @ light.GREY) / max(0.001, o["S"] @ light.GREY)), 4)
            if valid
            else 0.0
        )
    return out


def domain(o, S):
    T = o["T"]
    x, y, z = np.moveaxis(T, -1, 0)
    a = abs(x)
    jl = modelb.jawline(z)
    cl = modelb.line(z, modelb.default())
    safe = (guides.safe_area(T, S["ok"]) > 0.4) & ~o["lip"] & (z > 12) & (a < 73)
    lip = (a < 33) & (z > 73) & (y < np.interp(a, [0, 10, 22, 33], [-15, -15, -20, -27])) & (y > -35)
    chin = (a < 27) & (y < -43) & (y > -82) & (z > 78)
    neck = (y < jl - 1) & (y > jl - 22) & (z > 24) & (a < 59) & (y < -58)
    cheek = (a > 25) & (y < cl - 1) & (y > jl - 4) & (y > -82) & (z > 17) & (y < 1) & (a < 70)
    return {
        "lip": safe & lip,
        "chin": safe & chin,
        "cheek": safe & cheek & ~(lip | chin | neck),
        "neck": safe & neck & ~(lip | chin),
    }


def cells(p):
    i = np.floor(p / CELL).astype("i4") + 150
    return (i[:, 0] * 400 + i[:, 1]) * 400 + i[:, 2]


class Field:
    def __init__(self, o, S, mesh):
        self.o = o
        self.S = S
        self.mesh = mesh
        self.masks = domain(o, S)
        self.chart = anchors.Skin(*mesh)
        self.photo = light.coded(o["photo"]) / 255
        self.lum = self.photo @ light.GREY
        self.obs = observe(o)
        signal = 0.42 * ramp((o["rough"] - 1.8) / 4) + 0.37 * o["a"] + 0.21 * o["conf"]
        self.strength = blur(signal * o["w"], 6) / np.maximum(blur(o["w"], 6), 0.06)
        self.seen = blur(o["w"], 7)
        self.grey = blur(self.lum * o["w"], 6) / np.maximum(self.seen, 0.06)
        self.variation = blur(abs(self.lum - blur(self.lum, 3)), 4)
        self.areas = {}

    def area(self, k):
        if k in self.areas:
            return self.areas[k]
        mask = self.masks[k]
        v, u = np.where(mask)
        p = self.S["xyz"][v, u]
        t = self.o["T"][v, u]
        x, y, z = t.T
        a = abs(x)
        keys = cells(p)
        unique, inv, freq = np.unique(keys, return_inverse=True, return_counts=True)
        ok = freq[inv] >= 9
        v, u, p, t, keys = [b[ok] for b in (v, u, p, t, keys)]
        x, y, z = t.T
        a = abs(x)
        if k == "chin":
            prior = ramp((27 - a) / 9) * ramp((-y - 45) / 18) * ramp((z - 78) / 20)
            prior += 0.4 * ramp((12 - a) / 5) * ramp((-y - 42) / 5)
        elif k == "lip":
            prior = ramp((33 - a) / 9) * ramp((-y - 13) / 6)
        elif k == "cheek":
            prior = ramp((modelb.line(z, modelb.default()) - y) / 20) * ramp((z - 15) / 18)
        else:
            prior = ramp((y - modelb.jawline(z) + 23) / 18)
        seen = self.seen[v, u]
        support = self.strength[v, u]
        score = 0.075 + 0.42 * prior + 0.96 * (support - 0.3) * seen
        # Even an explicit user request on a clean-shaven face can generate
        # hair. Never invent occupancy outside the selected footprint.
        if k == "chin":
            rim = ramp((27 - a) / 7) * ramp((z - 77) / 20.0)
            score *= rim * (0.12 + 0.88 * np.maximum(ramp((-y - 52.0) / 15.0), ramp((12 - a) / 5)))
        score = np.maximum(0.012, score)
        uniq, idx, count = np.unique(keys, return_inverse=True, return_counts=True)
        value = (np.bincount(idx, weights=score) / count) * np.minimum(1, count / 50) ** 0.28
        order = np.argsort(-value * follicles.rng("cell." + k).uniform(0.79, 1.21, len(value)))
        rank = np.argsort(order)[idx]
        area = (np.stack([u, v], 1), p, t, uniq, keys, rank, score, count[order])
        self.areas[k] = area
        return area

    def generate(self, k, request):
        uv, p, t, keys, cell, rank, score, freq = self.area(k)
        ncell = int(round(len(keys) * request["coverage"]))
        if request["coverage"] > 0 and not ncell:
            raise ValueError(f"{k}: coverage below one cell ({1 / len(keys):.6f})")
        if not ncell:
            return {}, 0
        rng = follicles.rng("seed." + k)
        # Take a deterministic weighted permutation within each 3 mm cell.
        pick = np.flatnonzero(rank < ncell)
        cost = -np.log(rng.uniform(1.0e-9, 1.0, len(pick))) / score[pick]
        order = pick[np.lexsort((cost, rank[pick]))]
        block = rank[order]
        first = np.r_[0, np.flatnonzero(np.diff(block)) + 1]
        local = np.arange(len(order)) - first[block]
        # Fixed per-region quota; unused capacity is never taken from any
        # other component. Compact patches get more fibers per active cell.
        cap = {"lip": 2100, "chin": 5150, "cheek": 10400, "neck": 2700}[k]
        qty = {"lip": 1850, "chin": 4450, "cheek": 9100, "neck": 2150}[k]
        goal = int(min(cap, qty * request.get("strength", 1.0) * (request["coverage"] / 0.75) ** 0.75))
        if goal < ncell:
            goal = ncell
        if goal > cap:
            raise ValueError("need at least one root per cell in " + k)
        priority = (
            (local + rng.random(len(order)))
            / np.sqrt(np.maximum(1, freq[block]))
            / np.maximum(0.18, score[order]) ** 0.55
        )
        priority[local == 0] = -1
        seed = order[np.argsort(priority, kind="stable")[:goal]]
        # Use the exact persistent barycentric triangle for every guide.
        face, w, bound, dist = self.chart.attach(p[seed])
        xyz = (self.mesh[0][face] * w[..., None]).sum(1)
        if dist.max() > 0.01:
            raise ValueError("root projection mismatch " + k + " " + str(dist.max()))
        q = uv[seed]
        T = t[seed]
        normal = unit(at(self.S["normal"], q))
        n = len(q)
        shift = xyz - 0.12 * normal
        mm = request.get("mm", {"lip": 5.0, "chin": 7.0, "cheek": 4.0, "neck": 2.8}[k])
        style = self.obs[k]
        # Geometry prior on the tangent plane. Axial orientation has no sign.
        sign = np.tanh(T[:, 0] / 4.0)
        direction = np.stack([sign * (0.88 if k == "lip" else 0.12), -np.ones(n), np.full(n, 0.19)], 1)
        if k == "cheek":
            direction[:, 0] = -0.25 * sign
        if k == "neck":
            direction[:, 2] = 0.68
        tangent = lambda d: unit(d - normal * (normal * d).sum(1, keepdims=True))
        d = tangent(direction)
        if k != "neck":
            f = at(self.o["flow"], q)
            u = unit(at(self.S["du"], q))
            v = unit(at(self.S["dv"], q))
            observed = tangent(np.cos(f)[:, None] * u + np.sin(f)[:, None] * v)
            a = (d * observed).sum(1, keepdims=True)
            amount = (at(self.o["conf"], q) * at(self.o["w"], q))[:, None] * ramp((abs(a) - 0.33) / 0.48)
            d = unit(d + 0.85 * amount * np.sign(a) * observed)
        # Adjacent curves have a shared bend and wave, plus independent residuals.
        guides = rng.choice(n, max(1, n // 14), replace=False)
        near = cKDTree(xyz[guides]).query(xyz)[1]
        span = np.linspace(0, 1, self.stations)
        phase = rng.uniform(0, 2 * np.pi, len(guides))[near]
        lean = rng.normal(0, 0.16, len(guides))[near] + rng.normal(0, 0.15, n)
        across = unit(np.cross(normal, d))
        rise = rng.uniform(0.35, 0.84, n)
        under = ramp((-normal[:, 1] - 0.52) / 0.44)
        rise += 0.54 * under
        along = rng.uniform(0.69, 1.29, n)
        if k == "chin":
            along *= 0.60 + 0.48 * ramp((-T[:, 1] - 45) / 21)
            along *= 1.0 - 0.26 * ramp((abs(T[:, 0]) - 18) / 10)
        elif k == "cheek":
            along *= 0.70 + 0.42 * ramp((-T[:, 1] - 16) / 42)
        elif k == "lip":
            along *= 0.75 + 0.31 * ramp((abs(T[:, 0]) - 2) / 13)
        taper = np.ones(n)
        if k == "chin":
            low = ramp((95.0 - T[:, 2]) / 15.0)
            outside = ramp((abs(T[:, 0]) - 16.0) / 11)
            upper = ramp((T[:, 1] + 65.0) / 17.0)
            taper = (
                (1.0 - 0.74 * low)
                * (1.0 - 0.62 * outside)
                * (1.0 - 0.74 * upper * (0.28 + 0.72 * ramp((abs(T[:, 0]) - 7.0) / 9)))
            )
            along *= taper**0.71
            lean += 0.18 * sign * np.sin(phase * 0.86) + 0.13 * sign
        amps = 0.22 + 0.26 * ramp((mm - 4) / 12)
        y = [shift]
        for s in span[1:]:
            wave = amps * np.sin(phase + 7 * s + rng.normal(0, 0.52, n))
            tangent3 = d + across * (lean + wave)[:, None]
            slope = rise * (1.0 - 0.44 * s) + 0.06
            u = (
                tangent3
                + normal * slope[:, None]
                + np.array([0, -0.85, 0.03]) * s * np.clip(mm / 10, 0, 1.35)
            )
            u += normal * np.maximum(0.14 - (u * normal).sum(1), 0)[:, None]
            y.append(y[-1] + unit(u) * (mm * along[:, None] / (self.stations - 1)))
        paths = np.stack(y, 1).astype("f")
        lum = at(self.grey, q)
        vis = ramp((at(self.seen, q) - 0.19) / 0.59)
        raw = at(self.photo, q)
        white = at(self.o["white"], q)
        # Do not take skin visibility, flash and skin tone as white hairs.
        high = at(self.variation, q)
        local = np.clip((lum - 0.19) / 0.59, 0.0, 1.0)
        pale = style["white"]
        lightness = 0.67 * local + 0.33 * white
        chance = (0.09 + 0.81 * lightness) * (0.48 + 0.52 * ramp(high / 0.052))
        chance = chance * vis + (0.10 + 0.40 * pale) * (1.0 - vis)
        if pale > 0.65:
            chance = np.maximum(chance, 0.48 + 0.42 * local)
        if k == "chin" and style["light"] > 1.35:
            chance = np.maximum(chance, 0.94)
        if k == "chin":
            prior = 0.88 if pale > 0.88 and style["light"] > 0.82 else 0.55 if pale > 0.25 else 0.21
            chance = chance * vis + prior * (1.0 - vis)
            if pale > 0.80 and style["light"] > 0.81:
                chance = np.maximum(chance, 0.94)
            if pale > 0.25 and self.obs["high"]["a"] < 0.1:
                chance = np.maximum(chance, 0.50 + 0.41 * ramp((abs(T[:, 0]) - 6) / 15))
            if style["light"] < 0.36 and style["white"] < 0.35:
                chance *= 0.63
        dark = np.clip(0.46 * lum + 0.04, 0.07, 0.40)
        if k == "chin" and style["light"] > 0.8:
            dark = np.maximum(dark, 0.52)
        if k == "lip" and style["a"] < 0.43:
            dark = np.maximum(0.31, dark)
        if request.get("white") is not None:
            chance = np.full(n, request["white"])
        val = np.where(rng.random(n) < chance, rng.uniform(0.76, 1.0, n), dark * rng.uniform(0.6, 1.38, n))
        color = val[:, None] * (1.0 + 0.17 * (raw / np.maximum(0.1, (raw @ light.GREY))[:, None] - 1.0))
        c = light.linear(
            255 * color[:, None] * np.linspace(0.88, 1.06, self.stations)[None, :, None]
        ).clip(0, 1)
        radius = rng.uniform(0.037, 0.071, n)
        if k == "chin":
            width = 27.0 - 0.008 * (T[:, 1] + 68.0) ** 2
            radial = ramp((width - abs(T[:, 0])) / 8.0)
            radius *= taper**0.78 * (0.26 + 0.74 * radial)
            radius *= 0.59 + 0.41 * ramp((mm - 4) / 12.0)
            if (
                request.get("white") is None
                and style["white"] > 0.32
                and style["light"] > 0.51
                and self.obs["high"]["a"] < 0.12
            ):
                white = rng.uniform(0.70, 0.97, len(c))
                c = light.linear(
                    255
                    * white[:, None, None]
                    * np.array([1, 0.97, 0.94])[None, None, :]
                    * np.linspace(0.9, 1.03, self.stations)[None, :, None]
                ).clip(0, 1)
            if request.get("white") is None and style["light"] > 0.5:
                # Correlated tufts interrupt the overly uniform high-key layer.
                radius *= np.clip(0.90 + 0.34 * np.cos(phase) + rng.normal(0, 0.102, n), 0.35, 1.3)
                c *= np.clip(0.94 + 0.24 * np.cos(phase) + rng.normal(0, 0.12, n), 0.4, 1.0)[:, None, None]
            # Spatially coherent wisps rather than vertical bundles.
            step = span[None, :]
            wave = np.sin(phase[:, None] + step * 8.0) - np.sin(phase)[:, None]
            paths[:, :, 0] += (0.53 * wave + step * lean[:, None] * 2.3) * min(1.0, mm / 12.0)
            paths[:, :, 2] += 0.36 * wave * min(1.0, mm / 12.0)
            if style["light"] < 0.4:
                radial = ramp((abs(T[:, 0]) - 7) / 18.0)
                paths[:, :, 0] += (sign * (1.0 - radial))[:, None] * span[None] * 1.65
                radius *= 0.94 - 0.37 * radial
                c = np.minimum(1.0, c * 1.29)

        if k == "lip" and style["a"] < 0.43:
            radius *= 0.75
        if k == "neck":
            radius *= 0.70
        radius = np.minimum(radius, 0.108)
        h = dict(
            x=paths,
            no=np.repeat(normal[:, None], self.stations, 1).astype("f"),
            r=radius.astype("f"),
            c=c.astype("f"),
            face=face,
            w=w.astype("f"),
            uv=bound.astype("f"),
        )
        # Preserve the same fine group names for all downstream controls.
        names = np.full(n, k, dtype="U8")
        if k == "cheek":
            names[T[:, 2] < 39] = "side"
            names[(T[:, 2] >= 39) & (T[:, 1] < modelb.line(T[:, 2], modelb.default()) - 13)] = "jaw"
            names[(abs(T[:, 0]) < 37) & (T[:, 1] > -55)] = "corner"
        elif k == "chin":
            names[T[:, 1] > -55] = "gap"
            names[(T[:, 1] > -55) & (abs(T[:, 0]) < 11)] = "soul"
        parts = {}
        for zone in np.unique(names):
            ix = names == zone
            g = "beard." + zone
            parts[g] = follicles.reserve({key: a[ix] for key, a in h.items()}, self.mesh[0], g)
        return parts, ncell

    def measure(self, bank, k):
        keys = self.area(k)[3]
        groups = [bank["beard." + z] for z in ZONES[k] if "beard." + z in bank]
        n = int(sum(h["base"][0] for h in groups))
        if not n:
            return dict(roots=0, cells=0, available=len(keys), coverage=0.0, mm=None, outside=0)
        arcs = []
        positions = []
        for h in groups:
            m = int(h["base"][0])
            arcs.append(length(h)[:m])
            positions.append((self.mesh[0][h["face"][:m]] * h["w"][:m, :, None]).sum(1))
        bins = cells(np.concatenate(positions))
        occupied = len(np.intersect1d(keys, bins))
        return dict(
            roots=n,
            cells=occupied,
            available=len(keys),
            coverage=round(occupied / len(keys), 6),
            mm=round(float(np.median(np.concatenate(arcs))), 5),
            outside=int((~np.isin(bins, keys)).sum()),
        )

    def apply(self, bank, personal, clean, zones, target):
        validate(target)
        self.stations = next((h["x"].shape[1] for g, h in bank.items() if g.startswith("beard.")), 9)
        before = {k: self.measure(bank, k) for k in ZONES}
        result = bank.copy()
        for k in ZONES:
            if k not in target:
                continue
            request = target[k]
            if "coverage" in request:
                new, count = self.generate(k, request)
                for z in ZONES[k]:
                    result.pop("beard." + z, None)
                result.update(new)
            elif set(request) != {"mm"}:
                raise ValueError("coverage required for reseeding " + k)
            if "mm" in request:
                mm = self.measure(result, k)["mm"]
                if not mm:
                    raise ValueError("set coverage before length for " + k)
                for z in ZONES[k]:
                    name = "beard." + z
                    if name not in result:
                        continue
                    h = dict(result[name])
                    x = h["x"]
                    base = x[:, :1]
                    h["x"] = (base + (x - base) * (request["mm"] / mm)).astype("f")
                    result[name] = h
        if sum(len(h["id"]) for h in result.values()) > 32000:
            raise ValueError("root reserve exceeds viewer budget, reduce strength")
        after = {k: self.measure(result, k) for k in ZONES}
        for k, params in target.items():
            obs = after[k]
            if (
                "coverage" in params
                and abs(params["coverage"] - obs["coverage"]) > 0.501 / obs["available"] + 1e-6
            ):
                raise ValueError(f"{k} coverage not attained {obs}")
            if "mm" in params and abs(obs["mm"] - params["mm"]) > 0.002:
                raise ValueError("length not attained")
        for k in ZONES:
            if "coverage" not in target.get(k, {}):
                continue
            ids = [follicles.GROUPS.index("beard." + z) for z in ZONES[k]]
            old = np.isin(zones, ids)
            if not target[k]["coverage"]:
                # Match only at the affected texels and fade to zero at their
                # boundaries. The unedited neighboring skin is byte-identical.
                d = cv2.distanceTransform(old.astype("u1"), cv2.DIST_L2, 5)
                alpha = ramp(d / 44.0)[..., None] * 0.68
                plate = personal[:1280, :1280]
                plate[old] = np.rint(
                    plate[old] + alpha[old] * (clean[old].astype("f") - plate[old])
                ).astype("u1")
            else:
                mask = self.masks[k]
                good = mask & ((zones == 255) | old)
                zones[good] = follicles.GROUPS.index("beard." + k)
        bank.clear()
        bank.update(result)
        return dict(before=before, after=after, request=target)
