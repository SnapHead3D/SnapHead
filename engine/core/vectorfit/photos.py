import cv2
import numpy as np
from core.gain import policy as P
from core.gain import observe
from core.gain.field import skin
from core.foresee.projection import affine, embed
from core.transfer.bridge import model
from core.noserig.common import check


def feature(z, img, bfm):
    f = P.sense(z, bfm)
    h = skin(z)[model().L] @ z["P"][0, :, :3].T + z["P"][0, :, 3]
    xy = h[:, :2] / h[:, 2:]
    frame = cv2.imdecode(
        np.frombuffer(img.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    check(frame is not None, "unreadable")
    face = embed(cv2.warpAffine(frame, affine(xy), (112, 112))).mean(0)
    f["face"] = face / np.linalg.norm(face).clip(1e-08)
    return f
