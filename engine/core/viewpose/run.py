import numpy as np
import cv2
from pathlib import Path
from . import core
from .core import (
    donor,
    check,
    sha,
    template,
    view,
    pose_set,
    topology,
    project,
    matrix,
    chart,
)
from core.transfer.bridge import model
from core.gnm_compare.geometry import weights


def build(img, folder):
    (raw, t, r) = donor(img, folder)
    frame = cv2.imdecode(
        np.frombuffer(img.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    pix = frame.shape[:2]
    z = template(raw, t)
    V = z["skin"]
    (poses, meta, X, good) = pose_set(V, raw, t, z.pop("donor"), pix)
    F = chart()[1]
    (_, _, _, _, tri, test, nose) = topology()
    per = {}
    for key, camera in poses.items():
        (mask, cos, _) = view(V, camera, pix)
        (R, trans, f, c) = camera
        check(
            np.isfinite(matrix(camera)).all() and (V @ R.T + trans)[:, 2].min() > 0,
            "camera depth",
        )
        d = np.linalg.norm(project(X, camera) - t["points"], axis=1)
        per[key] = dict(
            yaw=float(np.degrees(np.arcsin(R[0, 2].clip(-1, 1)))),
            focal=float(f),
            median=float(np.median(d[good & test])),
            nose=float(np.median(d[good & test & nose])),
            kept=int(mask[tri[good & test]].sum()),
            projection=matrix(camera).tolist(),
        )
        z["mask_" + key] = mask
        z["front_" + key] = cos > 0
        z["uv_" + key] = project(V, camera)
    z["marks"] = project(V[model().L], poses["adaptive"])
    z["glr"] = t["points"]
    z["use"] = good
    z["test"] = test
    z["area"] = weights(V, F)
    return (
        dict(
            rgb=r["input"],
            donor=r["raw"],
            glr=r["tensors"],
            method=sha(Path(core.__file__)),
            adapter=sha(Path(__file__)),
            cameras=per,
            info=meta,
        ),
        z,
    )
