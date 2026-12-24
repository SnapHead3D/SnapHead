from pathlib import Path
from functools import lru_cache
from core.noserig.common import sha, unbox, read, check
from . import vector, geometry, fit, photos
from .extra import out


def versions():
    return {
        p.stem: sha(p)
        for p in [Path(m.__file__) for m in (vector, geometry, fit, photos)]
        + [Path(__file__)]
    }


@lru_cache(None)
def config():
    a = unbox(read(out / "choice.json"))
    b = unbox(read(out / "learn/seal.json"))
    check(
        a["seal"] == b["id"] and b["method"] == sha(Path(fit.__file__)), "changed model"
    )
    return a["choice"]
