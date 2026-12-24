"""Adapted cropping helpers from 3DDFA-V2. See notices/3DDFA-V2-LICENSE."""
import numpy as np


def crop_img(img, roi_box):
    (h, w) = img.shape[:2]
    (sx, sy, ex, ey) = [int(round(_)) for _ in roi_box]
    (dh, dw) = (ey - sy, ex - sx)
    if len(img.shape) == 3:
        res = np.zeros((dh, dw, 3), dtype=np.uint8)
    else:
        res = np.zeros((dh, dw), dtype=np.uint8)
    if sx < 0:
        (sx, dsx) = (0, -sx)
    else:
        dsx = 0
    if ex > w:
        (ex, dex) = (w, dw - (ex - w))
    else:
        dex = dw
    if sy < 0:
        (sy, dsy) = (0, -sy)
    else:
        dsy = 0
    if ey > h:
        (ey, dey) = (h, dh - (ey - h))
    else:
        dey = dh
    res[dsy:dey, dsx:dex] = img[sy:ey, sx:ex]
    return res


def parse_roi_box_from_bbox(bbox):
    (left, top, right, bottom) = bbox[:4]
    old_size = (right - left + bottom - top) / 2
    center_x = right - (right - left) / 2.0
    center_y = bottom - (bottom - top) / 2.0 + old_size * 0.14
    size = int(old_size * 1.58)
    roi_box = [0] * 4
    roi_box[0] = center_x - size / 2
    roi_box[1] = center_y - size / 2
    roi_box[2] = roi_box[0] + size
    roi_box[3] = roi_box[1] + size
    return roi_box
