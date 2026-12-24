import argparse
import json
from pathlib import Path
from .synthesis import bake
from .export import export, verify
from .assess import measure
from headio.common import sha, read, check
from core.wholehead.agent import validate as validate_head, manifest


def run(args):
    source = args.head.resolve()
    validate_head(source)
    folder = args.out.resolve()
    check(not folder.is_relative_to(source), "输出目录不能写入原工程")
    if args.action == "build":
        folder.mkdir(parents=True, exist_ok=False)
        recipe = bake(source, folder)
        (folder / "synthesis.json").write_text(json.dumps(recipe, indent=2))
        model = export(source, folder)
        stats = measure(source, folder)
        receipt = dict(
            schema=1,
            source=sha(source / "receipt.json"),
            model=model,
            stats=stats,
            files=manifest(folder),
            scope="Full-head texture with synthesized normal and roughness maps.",
        )
        (folder / "receipt.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2)
        )
        print(folder / "skin.glb", model["export"])
    else:
        receipt = read(folder / "receipt.json")
        check(
            receipt["schema"] == 1
            and receipt["source"] == sha(source / "receipt.json"),
            "基础工程绑定变化",
        )
        check(receipt["files"] == manifest(folder), "输出不一致")
        check(receipt["model"] == verify(source, folder), "导出结果不一致")
        check(receipt["stats"] == measure(source, folder), "纹理复核不一致")
        print("PASS", receipt["model"]["export"])
