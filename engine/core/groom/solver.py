"""Estimate visible facial hair coverage from local image evidence."""

import numpy as np
from . import optics
from .grow import ramp


def predict(view):
    # A conservative fractional foreground estimate. Absolute darkening
    # is unreliable on cheeks or where the original plate already has hair.
    confidence = view.obs * view.valid
    smooth = lambda a, s: optics.weightblur(a, confidence, s)
    texture = smooth(view.pattern, 3.2)
    shade = smooth(view.a, 2.4)
    grey = smooth(view.white, 3.0)
    bright = ramp((view.light - 0.64) / 0.36) * grey * texture
    strength = np.maximum(shade, bright * 0.79)
    matte = np.clip(strength * (0.19 + 0.81 * texture), 0.0, 0.97)
    # Estimate how much of the contrast is already in the skin layer.
    baked = smooth(np.clip(1 - view.lightbed, -0.1, 0.80), 3.0)
    dark = np.clip((matte - 0.86 * baked) / np.maximum(0.36, 1 - 0.76 * baked), 0.015, 0.94)
    alpha = np.maximum(dark, bright * 0.62)
    # Use two scales so that changes do not homogenize the subject's tufts.
    fine = smooth(alpha, 1.25) - smooth(alpha, 7.0)
    spread = smooth(view.I, 1.6) - smooth(view.I, 6.5)
    detail = (fine - 0.78 * spread * (1 - 2 * bright)) * texture
    goal = np.clip(0.80 * alpha + 0.15 * texture + 0.42 * detail, 0, 0.87)
    return goal, matte, detail, confidence, texture
