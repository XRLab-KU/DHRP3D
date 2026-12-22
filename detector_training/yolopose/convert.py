"""Annotation -> Ultralytics pose label rows, one per object, normalized to 0..1 by the image size:
    cls cx cy w h  x1 y1 v1 ... x16 y16 v16
"""
import numpy as np

from .skeleton import NUM_JOINTS, from_coco17


def format_row(row):
    return ' '.join('%g' % v for v in row)


def coco_rows(anns, w, h):
    """COCO person annotations of one image -> rows. Crowds, empty boxes and persons without a labeled joint are skipped;
    the COCO visibility (0 unlabeled, 1 occluded, 2 visible) is kept."""
    rows = []
    for ann in anns:
        if ann.get('iscrowd', False):
            continue
        box = np.array(ann['bbox'], np.float64)
        box[:2] += box[2:] / 2  # top-left -> center
        box[[0, 2]] /= w
        box[[1, 3]] /= h
        if box[2] <= 0 or box[3] <= 0:
            continue
        k = from_coco17(ann['keypoints'])
        if not (k[:, 2] > 0).any():
            continue
        rows.append((0, *box.tolist(), *(k / [w, h, 1]).reshape(-1).tolist()))
    return list(dict.fromkeys(rows))


def robot_box(pts, w, h, pad):
    """Box around the joints, scaled by pad = [x, y] about its center (y is larger: it also covers the head above the nose
    and the feet below the ankles) and clipped to the image. -> x0, y0, x1, y1"""
    if len(pts) < 2:
        return 0.0, 0.0, float(w), float(h)
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) / 2 * pad[0], (y1 - y0) / 2 * pad[1]
    return max(cx - rx, 0.0), max(cy - ry, 0.0), min(cx + rx, float(w)), min(cy + ry, float(h))


def visible(key, w, h):
    """Joints that are trained: v = 1 (inside the image, occluded ones too)."""
    x, y, v = key.T
    return (v >= 0.5) & (x >= 0) & (x <= w) & (y >= 0) & (y <= h)


def robot_row(key, w, h, pad):
    """The 16 joints [16, 3] of a robot in pixels -> row, or None if no joint has v = 1 (image without a robot).
    The box covers every joint with a position, those outside the image too; the joints with v = 0 are written as (0, 0, 0),
    which Ultralytics leaves out of the keypoint loss."""
    if not (key[:, 2] >= 0.5).any():
        return None
    x0, y0, x1, y1 = robot_box(key[(key != 0).any(1), :2], w, h, pad)
    m = visible(key, w, h)
    kpts = np.zeros((NUM_JOINTS, 3))
    kpts[m, 0] = key[m, 0] / w
    kpts[m, 1] = key[m, 1] / h
    kpts[m, 2] = 2
    return (0, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h, *kpts.reshape(-1).tolist())
