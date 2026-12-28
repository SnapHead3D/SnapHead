"""Restrict the mask change to gross, off-mouth occlusion."""

import numpy as np
from . import controls, pigment, exclusion, regions


def choose(mesh, cam, o, bank, plate, clean, zones, sem):
    new, n, extra = exclusion.clean_mask(o)
    # Reuse the identical eligibility mask on reopening. w remains zero on hidden tissue.
    source = dict(o, lip=new) if n > 9000 else o
    obs = regions.observe(source)
    field = regions.Field(source, controls.grow.surface(*mesh), mesh)
    pre = field.measure(bank, "chin")
    light = obs["chin"]["white"] > 0.56 and obs["cheek"]["white"] > 0.37
    mean = lambda k: float(np.mean(sem[k]))
    dense = max(mean("full"), mean("long")) - max(mean("clean"), mean("stubble"))
    if light and dense > 3.3 and obs["chin"]["light"] > 1.15:
        r = pigment.choose(mesh, cam, source, bank, plate, clean, zones, sem, "reseed")
        mode = "extend pale volume"
    elif n > 9000:
        r = controls.choose(mesh, cam, source, bank, plate, clean, zones, sem)
        mode = "recover occluded footprint"
    elif (
        0 < (pre["mm"] or 0) < 3.1
        and obs["chin"]["a"] > 0.80
        and dense > 1.65
        and mean("full") > mean("short")
    ):
        r = controls.choose(mesh, cam, source, bank, plate, clean, zones, sem, "extend")
        mode = "preserve roots and increase volume"
    else:
        r = pigment.choose(mesh, cam, source, bank, plate, clean, zones, sem)
        mode = "regional comparison"
    if n > 9000:
        o["lip"] = new
    r["excluded"] = dict(released=n if n > 9000 else 0, added=extra if n > 9000 else 0)
    r["decision"] = dict(reason=mode, preliminary_action=r["automatic"])
    return r
