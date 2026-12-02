"""Drawing (BGR images): box + skeleton (left = blue, right = red, center = green), text, status border."""
import cv2
import numpy as np

from dhrp3d.skeleton import BONES, side

COLORS = {'L': (255, 128, 0), 'R': (0, 0, 255), 'C': (0, 200, 0)}
YELLOW, GRAY = (0, 255, 255), (160, 160, 160)
# filter result of a frame / image (see yolopose/filters.py REASONS)
STATUS_COLORS = {0: (0, 200, 0), 1: (0, 0, 255), 2: (0, 140, 255), 3: (255, 0, 255)}


def draw_pose(img, box, kpts=None, thr=0.5, color=YELLOW, label=None):
    """box xyxy, kpts [K, 3] (x, y, conf) in pixels; joints with conf < thr are not drawn."""
    s = max(1, round(max(img.shape[:2]) / 640))
    x0, y0, x1, y1 = map(int, np.round(box))
    cv2.rectangle(img, (x0, y0), (x1, y1), color, s)
    if label:
        cv2.putText(img, label, (x0, max(y0 - 4 * s, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, color, s)
    if kpts is None:
        return img
    k = np.asarray(kpts, np.float64)
    ok = k[:, 2] >= thr
    for a, b in BONES:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(map(int, k[a, :2])), tuple(map(int, k[b, :2])), COLORS[side(b)], s, cv2.LINE_AA)
    for j in np.flatnonzero(ok):
        cv2.circle(img, tuple(map(int, k[j, :2])), 2 * s + 1, COLORS[side(j)], -1, cv2.LINE_AA)
    return img


def draw_record(img, rec, thr):
    """A prediction record (see common.record): the other boxes in gray, the top-1 box and its joints."""
    for o in rec.get('others') or []:
        draw_pose(img, o['box'], color=GRAY, label=f'{o["score"]:.2f}')
    if rec['box'] is not None:
        draw_pose(img, rec['box'], rec['keypoints'], thr, label=f'{rec["score"]:.2f}')
    return img


def put_text(img, text, org, scale):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_status(img, text, reason):
    """Status text at the top left; a border in the reason color on dropped frames / images."""
    H, W = img.shape[:2]
    scale = max(0.5, 0.6 * max(W, H) / 1280)
    put_text(img, text, (10, int(30 * scale)), scale)
    if reason:
        t = max(4, round(min(W, H) / 120))
        cv2.rectangle(img, (t // 2, t // 2), (W - 1 - t // 2, H - 1 - t // 2), STATUS_COLORS[reason], t)
    return img


def draw_skeleton(img, kpts, thr=0.5, color=None):
    """kpts [K, 3] (x, y, conf) in pixels, without a box; color None = left / right / center colors."""
    s = max(1, round(max(img.shape[:2]) / 640))
    k = np.asarray(kpts, np.float64)
    ok = k[:, 2] >= thr
    for a, b in BONES:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(map(int, k[a, :2])), tuple(map(int, k[b, :2])), color or COLORS[side(b)], s,
                     cv2.LINE_AA)
    for j in np.flatnonzero(ok):
        cv2.circle(img, tuple(map(int, k[j, :2])), 2 * s + 1, color or COLORS[side(j)], -1, cv2.LINE_AA)
    return img
