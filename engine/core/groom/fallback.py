"""Restore a failed brow profile before sampling. Leave delivered healthy groups alone."""

import numpy as np
from . import pbrow, model


def sample(S, P, o, note, rng):
    hair, info, shade = pbrow.make(S, P, o, rng, 0.8)
    missing = sorted(set(P) - set(info))
    if not missing:
        return hair, info, shade
    # Do not perturb the subsequent beard RNG or change its source image.
    params = {k: dict(v) for k, v in P.items()}
    weak = [k for k in params if info.get(k, {}).get("hairs", 0) < 30]
    template = model.default()
    for k in weak:
        p = params[k]
        mix = 0.55 if len(weak) == 2 else 0.18
        for key in ["inner", "outer", *[f"{a}{j}" for a in "ywd" for j in range(5)]]:
            p[key] = (1 - mix) * p[key] + mix * template[key]
        p["amount"] = max(0.68, p["amount"])
    spare, nums, back = pbrow.make(S, params, o, np.random.default_rng(804), 0.15)
    if not all(k in nums for k in missing):
        return hair, info, shade
    repaired = [k for k in weak if k in nums]
    hair = [h for h in hair if h["name"].split()[-1] not in repaired] + [
        h for h in spare if h["name"].split()[-1] in repaired
    ]
    for k in repaired:
        side = np.s_[:, :640] if k == "right" else np.s_[:, 640:]
        shade[side] = back[side]
        info[k] = nums[k]
    note.update(
        inferred=True,
        repair=dict(
            missing=missing,
            replaced=repaired,
            source="fitted profile plus prior",
            active={k: v["hairs"] for k, v in info.items()},
        ),
    )
    return hair, info, shade
