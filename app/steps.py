"""CPU worker. Keep numerical libraries out of the stdio control process."""

import sys
import os
import json
from pathlib import Path
from types import SimpleNamespace

engine = Path(__file__).resolve().parents[1] / "engine"
os.chdir(engine)
sys.path[:0] = [
    str(engine),
    str(engine / "snaphead/src"),
]
if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])


def run(stage, rev):
    plan = json.loads((rev / "plan.json").read_text())
    parent = rev.parent / "v001"
    base = parent / "vector"
    vec = rev / "vector"
    head = rev / "head"
    skin = rev / "skin"
    if (plan.get("sliders") or ("groom" in plan and plan.get("parent"))) and stage in ("head", "skin"):
        from core.sliders import agent

        previous = rev.parent / plan["parent"]
        if not plan.get("sliders"):
            import shutil
            shutil.copytree(previous/stage, rev/stage)
        elif stage == "head":
            agent.head(parent, previous, head, plan["sliders"], plan["keep"])
        else:
            agent.skin(previous, rev)
    elif stage == "groom":
        from core.groom.agent import run as fit
        fit(rev,plan)
    elif stage == "crop":
        from core.portrait.crop import crop

        crop(rev.parent / "input", rev / "crop", plan["box"])
    elif stage == "vector":
        from core.vectorfit import agent

        if rev != parent:
            raise ValueError("Edits by region ended with SnapHead 0.3.0. Start this edit again with sliders")
        agent.build(rev / "crop/source.png", vec)
    elif stage == "views":
        from core.multiview.agent import build

        more = [rev.parent / f"input-{i}" for i in range(2, len(plan["more_photos"]) + 2)]
        build(more, base, rev / "views")
    elif stage == "head":
        from core.wholehead.agent import build

        views = parent / "views" if plan.get("more_photos") else None
        build(SimpleNamespace(base=base, choice=vec, out=head, views=views), plan["material"])
    elif stage in ("skin", "check"):
        from core.dermis.agent import run as apply

        apply(
            SimpleNamespace(
                action="check" if stage == "check" else "build", head=head, out=skin
            )
        )
    elif stage == "preview":
        from core.wholehead.show import draw_view
        from core.dermis.synthesis import load
        from PIL import Image
        import numpy as np

        from core.sliders.camera import locate
        from core.sliders.picture import compare

        folder = rev / "preview"
        folder.mkdir()
        v, f, _, tc = load(head)
        mat = np.asarray(Image.open(skin / "base.png"))
        if "groom" not in plan:
            for view, yaw in [("front", 0), ("turn", -52), ("profile", 90), ("back", 160)]:
                draw_view(v, f, tc, mat, yaw).save(folder / (view + ".png"))
            image = Image.open(parent / "crop/source.png").convert("RGB")
            image.thumbnail((714, 764))
            board = Image.new("RGB", (714 * 3, 764), (25, 30, 35))
            board.paste(image, ((714 - image.width) // 2, (764 - image.height) // 2))
            for x, k in enumerate(["front", "turn"], 1):
                board.paste(Image.open(folder / (k + ".png")), (714 * x, 0))
            board.save(folder / "review.jpg", quality=94)
        known = [p for p in (parent / "head/camera.json", *sorted(rev.parent.glob("v*/preview/camera.json"))) if p.is_file()]
        camera = json.loads(known[0].read_text()) if known else locate(parent)
        (folder / "camera.json").write_text(json.dumps(camera))
        heads = {rev.name: v}
        if plan.get("sliders"):
            heads = {plan["parent"]: load(rev.parent / plan["parent"] / "head")[0], **heads}
        if "groom" in plan:
            from core.groom.preview import update
            update(rev,folder)
        else:
            compare(parent, camera, heads, tc, mat, folder)
        if plan.get("more_photos"):
            from core.multiview import agent as several

            photos = several.load(parent / "views", base)
            if photos:
                several.compare(photos, v, f, tc, mat, folder / "photos.jpg")
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from core.wholehead.exchange import write

        print(json.dumps(write(*sys.argv[2:])))
    else:
        rev = Path(sys.argv[2])
        try:
            run(sys.argv[1], rev)
        except Exception as e:
            (rev / ".error").write_text(str(e)[-600:], encoding="utf-8")
            raise
