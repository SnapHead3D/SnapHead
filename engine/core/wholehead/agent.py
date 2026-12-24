import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from . import atlas, show, audit, rest, repair, eyes, lower
from .atlas import head, look, read, sha, N
from core.mesh.render import surround, camera, scene
from core.multiview import agent as several_photos, shape
from headio.common import check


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
        move, note = lower.apply(auto[: lower.SKIN], code, still[: lower.SKIN])
    (dest / "lower.json").write_text(json.dumps(note))
    raw, f, g, reference = rest.neutral(ctx[0], coeff, blink, move)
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
    if several:
        support = np.asarray(Image.open(dest / "support.png"))
        Image.fromarray(support).save(dest / "support-main.png")
        texture, support, note = several_photos.color(several, texture, support, final)
        Image.fromarray(support).save(dest / "support.png")
        (dest / "photos.json").write_text(json.dumps(note, indent=2))
    Image.fromarray(texture).save(dest / "newAtlas.png")
    show.export(dest, final, f, tc, g)
    for key, yaw, span, center in [
        ("clay", 0, 274, (0, 18, 27)),
        ("oblique", -42, 274, (0, 18, 27)),
        ("eye", -15, 96, (0, 32, 95)),
        ("mouth", -22, 109, (0, -20, 104)),
    ]:
        show.draw_view(final, f, tc, None, yaw, span, center).save(
            dest / f"whole-{key}.png"
        )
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
