"""A projected lip label outside the possible mouth is not a geometric hole."""

import numpy as np, cv2
from core.groom import beard


def clean_mask(o):
    x, y, z = o["T"].transpose(2, 0, 1)
    mouth = beard.lips(o["T"])
    # Retain anatomical lips with a safety border AND observed mouth pixels near the oral aperture.
    safe = cv2.dilate(mouth.astype("uint8"), np.ones((7, 7), "u1")) > 0
    possible = (abs(x) < 31) & (y > -48) & (y < -16) & (z > 75)
    impossible = (~possible) & (o["w"] < 0.02) & (y < -26) & (z > 30)
    new = (o["lip"] & ~impossible) | safe
    assert np.all(new[mouth])
    return new, int(np.sum(o["lip"] & ~new)), int(np.sum(new & ~o["lip"]))
