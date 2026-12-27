import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from . import atlas, show, audit, rest, repair, eyes, skull, lower, lip
from .atlas import head, look, read, sha, N
from core.mesh.render import surround, camera, scene
from core.multiview import agent as several_photos, shape, solve
from headio.common import check

# Turn, height of the picture in mm and its center.
CLOSE = dict(
    clay=(0, 274, (0, 18, 27)),
    oblique=(-42, 274, (0, 18, 27)),
    eye=(-15, 96, (0, 32, 95)),
    mouth=(-22, 109, (0, -20, 104)),
)


def prepare(base, choice, dest):
    from core.vectorfit.agent import verify

    (rec, _, _) = verify(base)
    check("parent" in rec["source"], "base must contain the original gain project")
    source = base / "gain/source.png"
    if choice != base:
        (alt, _, _) = verify(choice)
        check(
            alt["source"].get("previous") == rec["id"]
            and alt["source"]["rgb"] == rec["source"]["rgb"],
            "unrelated edit",
        )
    dest.mkdir(parents=True, exist_ok=False)
    folder = dest / "reference"
    folder.mkdir()
    rgb = np.asarray(Image.open(source).convert("RGB"))
    params = np.load(base / "gain/surface.npz")["coeff"]
    decoded = head.model().decode(params)
    d = head.detect(rgb)
    d["v"] = surround(decoded, np.load(base / "geometry.npz")["original"])
    d["cam"] = camera(d["v"], d)
    mat = look.material(rgb, d, {}, None, N=N)
    Image.fromarray(mat["clean"]).save(folder / "skin.png")
    Image.fromarray(look.iris()).save(folder / "iris.png")
    colors = scene(d["v"], d, mat, folder / "original.glb")
    np.savez_compressed(folder / "original.npz", v=d["v"][:24591], color=colors[:24591])
    selected = surround(decoded, np.load(choice / "geometry.npz")["applied"])
    scene(selected, d, mat, folder / "selected.glb")
    return (selected[:24591], folder, "selected", source, dict(cam=d["cam"].tolist()))


def manifest(dest):
    return {
        str(p.relative_to(dest)): sha(p)
        for p in sorted(dest.rglob("*"))
        if p.is_file() and p != dest / "receipt.json"
    }


def outline(dest, form, still, move):
    """Camera of the photo, and the move with the skull brought to the outline that the photo shows."""
    from core.sliders.camera import Photo, locate

    where = locate(dest.parent, form=form)
    photo = Photo(dest.parent, 620, where, form, skull.ABOVE)
    more, seen = skull.seen(photo, photo.v[: lower.SKIN] + photo.expression[: lower.SKIN], still + move[: lower.SKIN])
    if not seen["directions"]:
        return where, None
    skin, note = lower.guard(still, move[: lower.SKIN] + more, rounds=10)
    moved = move.copy()
    moved[: lower.SKIN] = skin
    return where, (moved, dict(note, **seen))


def level(dest, where, seen, move, points):
    """The move with the eyes at the height that the photo shows. The fit of the face leaves them a little low.
    Lids, socket and eyeball go together. The brows stay."""
    from core.sliders.camera import Lens
    from core.sliders.fields import eye_weight

    lens = Lens(np.load(dest / "evidence.npz")["cam"], where["center"], where["q"])
    full = np.zeros_like(seen)
    full[: len(move)] = move
    lids = np.asarray(head.model().L)[36:48]
    low = (lens((seen + full)[lids])[:, 1] - points[head.I][36:48, 1]) / lens.mm / np.exp(lens.q[3])
    turn = np.degrees(np.arctan2(lens.axes[0, 2], lens.axes[2, 2]))
    far = atlas.ramp((50 - abs(turn)) / 25)
    share = np.array([far if turn > 0 else 1, far if turn < 0 else 1])
    up = float(np.clip(share @ low.reshape(2, 6).mean(1) / share.sum(), -2, 3.5))
    full[:, 1] += up * eye_weight()[:, 1]
    return full, round(up, 2)


def build(args, controls):
    base = args.base
    choice = args.choice or base
    dest = args.out
    ctx = prepare(base, choice, dest)
    mat = atlas.make("draft", dest, ctx)
    (dest / "material.json").write_text(json.dumps(mat, indent=2))
    coeff = np.load(base / "gain/surface.npz")["coeff"]
    data = np.load(dest / "evidence.npz")
    plain = ctx[0] - rest.expression(coeff)[1][:24591]
    blink, lids = eyes.closing(data["p"], plain, data["cam"], read(dest / "eyes.json")["blend"])
    calm, offset = rest.expression(coeff)
    auto, still = [
        surround(calm, cage[:9409] - offset[:9409])[:24591]
        for cage in (np.load(base / "geometry.npz")["applied"], ctx[0])
    ]
    code = np.load(base / "signals.npz")["id"]
    several = several_photos.load(args.views, base) if getattr(args, "views", None) else None
    if several:
        move, note = shape.apply(auto, code, still, several["identity"])
    else:
        identity, _ = solve.solve([solve.View(base / "gain/donors/photo")])
        move, note = shape.single(auto, code, still, identity)
    raw, f, g, reference = rest.neutral(ctx[0], coeff, blink, move)
    where, bent = outline(dest, (raw, f, g), still[: lower.SKIN], move)
    if bent is not None:
        move, note["skull"] = bent
    move, note["eyes"] = level(dest, where, ctx[0], move, data["p"])
    raw, f, g, reference = rest.neutral(ctx[0], coeff, blink, move)
    (dest / "camera.json").write_text(json.dumps(where))
    (dest / "lower.json").write_text(json.dumps(note))
    final, contact = rest.relax(raw, f, g, reference[0] + reference[4])
    show.atlas_for(dest, ctx[1], f, g, reference[3], data["eyes"])
    tc, tex, weight, views = rest.texture(dest, dest, final, f, g, coeff)
    texture, report = repair.process(
        dict(
            rgb=np.asarray(Image.open(ctx[3]).convert("RGB")),
            safe=np.asarray(Image.open(dest / "source-valid.png")) > 0,
            cam=data["cam"],
            p=data["p"][:, :2],
            v=np.load(ctx[1] / "original.npz")["v"],
            mesh=final,
            tex=tex,
            c=coeff,
        ),
        **controls,
    )
    xyz, inside = look.skin_uv(N, final[:24591])
    texture[:N, :N] = eyes.lash_line(texture[:N, :N], xyz, inside, views)
    # No light reaches the teeth behind closed lips. Where a hair of a gap stays, it has to look like a seam.
    gap = lip.counts(lip.measure(final, f, g, final[head.model().L[[62, 66]]].mean(0), full=False))
    if max(gap) > 40:
        texture = show.lit(texture, 0.25)
    contact = dict(contact, gap=gap)
    if several:
        support = np.asarray(Image.open(dest / "support.png"))
        Image.fromarray(support).save(dest / "support-main.png")
        texture, support, note = several_photos.color(several, texture, support, final)
        Image.fromarray(support).save(dest / "support.png")
        (dest / "photos.json").write_text(json.dumps(note, indent=2))
    Image.fromarray(texture).save(dest / "newAtlas.png")
    show.export(dest, final, f, tc, g)
    for key, view in CLOSE.items():
        show.draw_view(final, f, tc, None, *view).save(dest / f"whole-{key}.png")
    np.savez_compressed(
        dest / "form.npz",
        v=final,
        new=final,
        f=f,
        g=g,
        identity=coeff[:100],
        expression=np.zeros(53),
    )
    (dest / "detail.json").write_text(
        json.dumps(
            dict(
                material=report,
                controls=controls,
                contact=contact,
                crease_weight=weight,
                lids=lids,
                mode="neutral_static",
            ),
            allow_nan=False,
        )
    )
    info = audit.inspect("draft", folder=dest, inputs=(final[:24591], *ctx[1:]))
    receipt = dict(
        version=1,
        source=sha(ctx[3]),
        base=sha(base / "decision.json"),
        selection=sha(choice / "decision.json"),
        artifacts=manifest(dest),
        audit=info,
        scope="Static head with estimated hidden surfaces.",
    )
    (dest / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2)
    )
    print(dest / "whole.glb", info["whole"])


def validate(dest):
    rec = read(dest / "receipt.json")
    check(rec["version"] == 1 and rec["artifacts"] == manifest(dest), "modified files")
    g = np.load(dest / "form.npz")
    ctx = (g["v"][:24591], dest / "reference", "selected", None, None)
    result = audit.inspect("draft", folder=dest, inputs=ctx)
    check(result == rec["audit"], "audit mismatch")
    print("PASS", result["whole"])
