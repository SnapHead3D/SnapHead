"""Fit once in neutral space. Every revision reuses stable root IDs and barycentric weights."""

from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image

from core.dermis.synthesis import load
from core.wholehead import light
from . import maps, split, grow, model, beard, pskin, fitbeard, fitbrow, pbeard, lash
from . import evidence, anchors, helpers, follicles, delivery, guides

STYLES = dict(
    stubble="胡茬",
    heavy="重胡茬",
    moustache="唇上胡",
    goatee="唇上胡加山羊胡",
    circle="环口胡",
    short="短络腮",
    full="中络腮",
    long="长络腮",
    curly="卷曲络腮",
)


def auto_style(stats, amount):
    """Conservative evidence from texture, relative darkness and local coverage."""
    lip, chin, jaw = (np.nan_to_num(stats[k]) for k in ("lip", "chin", "jaw"))

    def supported(v):
        return v[1] > 1.6 and (v[0] > 0.67 or v[2] > 0.46) or v[1] > 4.2 and v[0] > 0.25

    upper, lower = supported(lip), supported(chin)
    sides = supported(jaw) or jaw[2] > 0.52 or jaw[0] > 0.85 and amount > 0.28
    if not upper and not lower and not sides:
        return "none"
    if sides and (lower or upper or amount > 0.28):
        if amount < 0.17 and max(jaw[0], chin[0]) < 0.8:
            return "stubble"
        if amount < 0.35 and max(jaw[0], chin[0]) < 1.05:
            return "heavy"
        return "full" if amount > 0.68 and chin[0] > 1.45 else "short"
    if lower and not sides:
        return "goatee" if amount > 0.16 or chin[1] > 3.5 else "heavy"
    if upper:
        return "moustache" if lip[0] > 0.72 or lip[1] > 5 else "none"
    return "none"


def collect(v, f, g, tc, surface, hair, photo, params):
    bank = {}
    chart = anchors.Skin(v, f, g, tc)
    T = photo["place"]
    x, y, z = np.moveaxis(T, -1, 0)
    safe = guides.safe_area(T, photo["ok"])
    zones = helpers.zone_map(T, params) if params else np.full(x.shape, 255, "u1")
    brow_area = (y > 28) & (y < 85) & (abs(x) < 71) & (z > 10) & photo["ok"]
    zones[safe <= 0] = 255
    zones[brow_area & (x < 0)] = 0
    zones[brow_area & (x >= 0)] = 1
    for h in hair:
        name = h["name"]
        good = np.isfinite(h["x"]).all((1, 2)) & np.isfinite(h["c"]).all((1, 2))
        good &= (np.linalg.norm(h["no"], axis=2).min(1) > 0.8) & (
            np.linalg.norm(h["x"][:, 0], axis=1) > 10
        )
        source = np.flatnonzero(good)
        if not len(source):
            continue
        face, w, uv, d = chart.attach(h["x"][source, 0])
        valid = d < 0.70
        if name.startswith("Eyelashes"):
            ids = np.full(len(d), follicles.GROUPS.index("lash." + name.split()[1]))
        elif name.startswith("Eyebrow"):
            ids = np.full(len(d), follicles.GROUPS.index("brow." + name.split()[1]))
        else:
            point = np.rint(uv[:, ::-1]).astype(int).clip(0, 1279)
            ids = zones[tuple(point.T)]
            valid &= (ids >= 2) & (ids < 255) & (grow.at(safe, uv) > 0.18)
        for idx in np.unique(ids[valid]):
            pick = (ids == idx) & valid
            sel = source[pick]
            a = {k: h[k][sel].astype("f") for k in ("x", "no", "r", "c")}
            a.update(face=face[pick], w=w[pick], uv=uv[pick])
            key = follicles.GROUPS[idx]
            if key.startswith("beard."):
                # Thin the underside and taper the cheek transition in the absence of a side view.
                normal = a["no"][:, 0]
                a["r"] *= 1 - 0.36 * grow.ramp((-normal[:, 1] - 0.2) / 0.55)
                a["r"] *= 1 - 0.45 * grow.ramp((57 - a["x"][:, 0, 2]) / 35)
            bank[key] = follicles.reserve(a, v, key)
    return bank, zones, safe, brow_area


def fit(root, dst, style):
    cv2.setNumThreads(1)
    src = load(root / "head")
    v, f, g, tc = src
    C = maps.project(root)
    Z = split.split(root, C)
    ref = (root, C, Z)
    S = grow.surface(*src)
    rng = np.random.default_rng(7)
    raw = np.asarray(Image.open(root / "skin/base.png").convert("RGB")).copy()
    cut = np.s_[:1280, :1280]
    P, nb, o = fitbrow.fit(ref)
    if not P:
        P = {k: model.default() for k in ("left", "right")}
        nb["inferred"] = True
    if not np.isfinite(Z["brow_color"]).all():
        Z["brow_color"] = np.full(3, 0.033, dtype="f")
        nb["inferred"] = True
    P = evidence.balance(P, o, nb)
    z = np.zeros((1280, 1280), "f")
    for side, k in ((-1, "right"), (1, "left")):
        X, Y = model.grid((0, 0, 1280, 1280), 1, side)
        z = np.maximum(z, model.density(P[k], X, Y)[0] * (X > 0))
    K, w = pskin.clean(raw[cut], o["a"], z)
    clean = np.where(w[..., None] > 0.002, np.rint(light.coded(K).clip(0, 255)), raw[cut]).astype("u1")
    b = fitbeard.observe(ref)
    if not np.isfinite(b["H"]).all() or b["H"] @ light.GREY < 0.0001:
        b["H"] = np.maximum(b["S"] * 0.025, 0.001).astype("f")
    inferred = auto_style(b["stat"], Z["amount"])
    inferred, signals, kind = evidence.resolve(b, Z["amount"], inferred)
    from . import appearance, semantics

    camera = np.load(root / "head/evidence.npz")["cam"]
    scores = None
    # A dark side of a smooth face can look like uniform stubble. Require
    # independent evidence before rejecting that interpretation.
    if (
        style == "auto"
        and inferred == "heavy"
        and max(k["rough"] for k in signals.values()) < 4
        and signals["chin"]["cover"] < 0.2
        and signals["lip"]["cover"] < 0.26
        and max(k["pale"] for k in signals.values()) < 0.06
        and abs(appearance.direction(light.coded(b["photo"]), b["w"])) > 22
    ):
        scores = semantics.scores(root / "crop/source.png", Path(__file__).parent)
        values = {k: float(np.mean(scores[k])) for k in ("full", "long", "clean", "stubble")}
        if max(values["full"], values["long"]) + 1 < max(values["clean"], values["stubble"]):
            inferred, kind = "none", "shadow"
    selected = inferred if style == "auto" else style
    params = None
    if selected != "none":
        template = STYLES[selected]
        _, params = fitbeard.solve(b, fitbeard.templates()[template])
        helpers.follow(params, b, fitbeard.templates()[template], {})
        evidence.adjust(params, signals, kind if style == "auto" else "explicit")
        t = pbeard.target(b, params)[0]
        full = params["d_jaw"] > 0.05
        extent = (61, 41) if full else (201, 181)
        upper = clean[:420].copy()
        clean = beard.skin(
            clean,
            C,
            Z,
            dict(
                a=np.maximum(t, 0.1 * cv2.dilate((t > 0.05).astype("u1"), np.ones(extent, "u1"))),
                u=t * 0,
                H=np.broadcast_to(b["H"], (*t.shape, 3)),
                full=full,
                lip=b["lip"],
            ),
        )
        clean = helpers.match(raw[cut], clean, t, full, b)
        clean[:420] = upper
    from . import fallback

    hair, _, shade = fallback.sample(S, P, o, nb, rng)
    L = light.linear(clean.astype("f"))
    L = L * (1 - shade[..., None]) + Z["brow_color"] * shade[..., None]
    if params:
        h, _, A = pbeard.make(S, {**b, "raw": light.linear(raw[cut].astype("f")), "clean": L}, params, rng)
        hair += h
        if A:
            m = A["keep"][..., None]
            L = helpers.lips(L * (1 - m) + A["raw"] * m, b, params)
            u = A["u"][..., None]
            L = L * (1 - u) + A["H"] * u
    L = evidence.residual(raw[cut], L, C["place"], z, t if params else None, b["w"], kind, b["lip"])
    low_brow = (
        max(float(k.get("symmetry_weight", 0)) for k in nb.get("side", {}).values())
        if nb.get("side")
        else 0.0
    )
    L, filled = evidence.repair_occlusion(L, b, low_brow > 0.75)
    H = Z["brow_color"] * 0.45
    H = H * min(1, 0.030 / max(float(H @ light.GREY), 1e-4))
    hair += lash.make(S, v, f, g, H, np.random.default_rng(3))
    bank, zones, safe, brow_area = collect(v, f, g, tc, S, hair, C, params)
    required = {"brow.left", "brow.right", "lash.left", "lash.right"}
    if not required.issubset(bank):
        raise ValueError("Missing attached groups: " + ", ".join(sorted(required - bank.keys())))
    if params and not any(k.startswith("beard.") for k in bank):
        raise ValueError("Beard evidence too weak for selected style. Try --beard none.")
    personal = raw.copy()
    alpha = np.maximum(brow_area.astype("f"), safe if params else 0)[..., None]
    if not np.isfinite(L).all():
        raise ValueError("Invalid skin evidence")
    color = np.rint(light.coded(L).clip(0, 255))
    personal[cut] = np.rint(color * alpha + raw[cut] * (1 - alpha)).astype("u1")
    clean = np.rint(clean * alpha + raw[cut] * (1 - alpha)).astype("u1")
    from . import regions

    before_count = sum(len(h["id"]) for h in bank.values())
    fld = regions.Field(b, S, src)
    # Evaluate density only on a distributed beard. Do not tint healthy brows
    # or turn a bare or localized fit into a full beard from image semantics.
    refine = style == "auto" and selected in ("short", "heavy", "full", "long", "curly")
    if refine:
        from . import density

        if scores is None:
            scores = semantics.scores(root / "crop/source.png", Path(__file__).parent)
        regional = density.choose(src, camera, b, bank, personal, clean, zones, scores)
    else:
        regional = fld.apply(bank, personal, clean, zones, {})
        regional["method"] = "explicit style" if style != "auto" else "preserve"
    regional.update(signals=fld.obs)
    appearance.balance(root, personal, clean, b, bank, params is not None, camera)
    dst.mkdir(exist_ok=False)
    np.savez_compressed(
        dst / "region_inputs.npz",
        **{key: b[key] for key in ("a", "w", "white", "rough", "lip", "T", "photo", "S", "flow", "conf")},
    )
    arrays = {group + "/" + k: a for group, item in bank.items() for k, a in item.items()}
    np.savez(dst / "roots.npz", clean=clean, zones=zones, **arrays)
    Image.fromarray(personal).save(dst / "personal.png")
    receipt = delivery.package(root, bank, personal, clean, zones, {}, dst)
    receipt.update(regional=regional, targets={})
    receipt.update(
        calibration=dict(
            mode="automatic" if style == "auto" else "explicit",
            held=regional["method"] in ("explicit style", "preserve", "keep"),
            reason=regional["method"],
            inserted=before_count < sum(len(h["id"]) for h in bank.values()),
        ),
        repaired_texels=round(filled),
        observations=signals,
        reason=kind,
        style=selected,
        requested=style,
        automatic=inferred,
        beard_signal=b["stat"],
        amount=float(Z["amount"]),
        brows=nb,
        source=delivery.dig((root / "skin/skin.glb").read_bytes()),
    )
    delivery.save_json(dst / "receipt.json", receipt)
    return receipt


def run(rev, plan):
    """Bind once on v001. Derive every child from that bind, never from a rendered preview."""
    dst = rev / "groom"
    first = rev.parent / "v001"
    if rev == first:
        return fit(rev, dst, plan["beard"])
    bound = first / "groom"
    if not bound.is_dir():
        raise ValueError("This head predates strand fitting. Build again from the portrait.")
    v, f, g, _ = load(first / "head")
    new, faces, groups, _ = load(rev / "head")
    if not np.array_equal(faces, f) or not np.array_equal(groups, g):
        raise ValueError("Hair roots require the original topology")
    receipt = json.loads((bound / "receipt.json").read_text())
    controls = plan["groom"]
    with np.load(bound / "roots.npz", allow_pickle=False) as data:
        clean, zones = data["clean"], data["zones"]
        bank = {}
        for key in data.files:
            if "/" in key:
                group, name = key.split("/")
                bank.setdefault(group, {})[name] = data[key]
    from . import regions

    base = np.array(Image.open(bound / "personal.png").convert("RGB"))
    field = None
    targets = plan.get("regions", {})
    guides = plan.get("guides", {})
    report = receipt.get("regional", {})
    lip_zero = (
        targets.get("lip", {}).get("coverage") == 0 or controls.get("beard.lip", {}).get("density") == 0
    )
    erase_lip = lip_zero and ("beard.lip" in bank or targets.get("lip", {}).get("coverage", 0) > 0)
    if targets or guides or (erase_lip and (bound / "region_inputs.npz").is_file()):
        geo = load(first / "head")
        with np.load(bound / "region_inputs.npz", allow_pickle=False) as z:
            field = regions.Field({k: z[k] for k in z.files}, grow.surface(*geo), geo)
        prior = base.copy() if erase_lip else None
        report = field.apply(bank, base, clean, zones, targets)
        from . import erase

        cleanup = erase.finish(
            field, bank, base, clean, zones, targets, receipt["style"], report["before"]
        )
        if erase_lip:
            from . import undercoat

            # Evaluate the zero-lip plate against the same unedited texture on each replay.
            core = prior.copy()
            result = undercoat.restore(field.o, core, clean, zones)
            mask = np.any(core != prior, axis=2)
            if not set(targets) - {"lip"}:
                base[:] = core
            else:
                base[mask] = core[mask]
            cleanup["lip"] = result
        if guides:
            from . import styling

            report["guides"] = styling.sculpt(field, bank, dict(targets, **guides), zones)
            report["after"] = {k: field.measure(bank, k) for k in regions.ZONES}
        report.update(method="explicit regions", signals=field.obs, cleanup=cleanup)
    moved = {}
    for key, layer in bank.items():
        face, w = layer["face"], layer["w"]
        if not np.allclose(w.sum(1), 1) or w.min() < -1e-6:
            raise ValueError("Invalid follicle binding")
        active = (v[face] != new[face]).any((1, 2))
        if active.any():
            x, no = anchors.move(layer["x"], layer["no"], face, w, v, new)
            layer["x"][active] = x[active]
            layer["no"][active] = no[active]
        moved[key] = int(active.sum())
    if report:
        # The final readout includes group multipliers and the rebind. Keep
        # the acquisition frame for occupied cells so edits remain comparable.
        if field is None and (bound / "region_inputs.npz").is_file():
            geo = load(first / "head")
            with np.load(bound / "region_inputs.npz", allow_pickle=False) as z:
                field = regions.Field({k: z[k] for k in z.files}, grow.surface(*geo), geo)
        if field is not None:
            visible = follicles.compose(bank, controls)
            active = {
                k: dict(h, base=np.array([len(h["id"])])) for k, h in visible.items() if len(h["id"])
            }
            report["active"] = {k: field.measure(active, k) for k in regions.ZONES}
    dst.mkdir()

    info = delivery.package(rev, bank, base, clean, zones, controls, dst)
    info.update(
        {
            k: receipt[k]
            for k in (
                "style",
                "requested",
                "automatic",
                "amount",
                "brows",
                "beard_signal",
                "observations",
                "reason",
                "repaired_texels",
            )
        }
    )
    if "calibration" in receipt:
        info["calibration"] = receipt["calibration"]
    info.update(regional=report, targets=targets, guides=guides)
    info.update(
        moved_root_slots=moved,
        binding=receipt["glb_sha"],
        source=delivery.dig((rev / "skin/skin.glb").read_bytes()),
    )
    delivery.save_json(dst / "receipt.json", info)
