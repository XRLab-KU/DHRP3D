"""Automatic filtering (Section 3.4). First pass: judge_* on one frame at each stage of the pipeline. Second pass, videos only:
judge_interval on the timeline of the whole sequence."""
from collections import Counter

import numpy as np

from .skeleton import BODY, CORE

PER_FRAME = {   # reason -> what fails
    'p_bbox': 'no detection with a box score >= box_conf',
    'multi_robot': 'top-2 / top-1 box score >= multi_ratio (independent images only)',
    'few_core': 'fewer than min_core valid core keypoints',
    'few_body': 'fewer than min_body valid body keypoints',
    'no_torso': 'the torso normalization length is undefined',
    'shape_init': 'max |beta| of the PromptHMR shape > max_shape, not fitted',
    'no_eligible': 'no initial candidate with a reprojection error <= max_error',
    'error': 'reprojection error of the fitted result > max_error',
    'shape': 'max |beta| of the fitted shape > max_shape',
}
INTERVAL = {
    'multi_err': 'inside a multi-robot interval',
    'short': 'the valid interval is shorter than min_keep_sec',
}


def judge_detection(det, cfg, independent):
    """Eq. 13. -> the first reason the detection fails, None = valid."""
    if 'key' not in det or det['score'] < cfg['box_conf']:
        return 'p_bbox'
    if independent and det['score2'] / det['score'] >= cfg['multi_ratio']:
        return 'multi_robot'
    v = det['key'][:, 2] > 0
    if v[CORE].sum() < cfg['min_core']:
        return 'few_core'
    if v[BODY].sum() < cfg['min_body']:
        return 'few_body'
    return None


def judge_fit(error, shape, cfg):
    """Eq. 14."""
    if not error <= cfg['max_error']:   # also a fit that diverged to NaN
        return 'error'
    if not np.abs(shape).max() <= cfg['max_shape']:
        return 'shape'
    return None


def runs(mask):
    """bool (N,) -> (start, end) of every run of True, end exclusive."""
    d = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, np.int8), 0]))
    return list(zip(d[::2].tolist(), d[1::2].tolist()))


def judge_interval(timeline, fps, box_conf, cfg):
    """timeline: 'score', 'score2' and the per-frame 'reason' (None = valid) of every frame of the video -> the final reasons.
    multi_err (Eq. 15): in the window of window_sec around a frame at least multi_frac of the frames have a score ratio
    >= multi_ratio (0 without a detection); such frames, extended by pad_sec on both sides, are excluded.
    short (Eq. 16): runs of valid frames shorter than min_keep_sec are excluded."""
    reasons = list(timeline['reason'])
    valid = np.array([r is None for r in reasons], bool)
    n, s1, s2 = len(valid), np.array(timeline['score'], float), np.array(timeline['score2'], float)

    def drop(mask, reason):
        for i in np.flatnonzero(valid & mask):
            reasons[i] = reason
        valid[mask] = False

    if cfg['multi_ratio']:
        ratio = np.divide(s2, s1, out=np.zeros(n), where=s1 >= box_conf)
        w, pad = max(1, round(cfg['window_sec'] * fps)), round(cfg['pad_sec'] * fps)
        count = np.convolve(ratio >= cfg['multi_ratio'], np.ones(w))[(w - 1) // 2:][:n]   # centered window of w frames
        excluded = np.zeros(n, bool)
        for s, e in runs(count / w >= cfg['multi_frac']):
            excluded[max(0, s - pad):e + pad] = True
        drop(excluded, 'multi_err')
    short = np.zeros(n, bool)
    for s, e in runs(valid):
        short[s:e] = e - s < round(cfg['min_keep_sec'] * fps)
    drop(short, 'short')
    return reasons


def sample_frames(valid, fps, sample_fps):
    """Indices of the valid frames at sample_fps: of each run the first frame, then the one nearest to every 1 / sample_fps s."""
    if not sample_fps:
        return np.flatnonzero(valid)
    out = []
    for s, e in runs(valid):
        i = s + np.round(np.arange(0, e - s, fps / sample_fps)).astype(int)
        out += sorted(set(i[i < e].tolist()))
    return np.array(out, int)


def summary(reasons, names):
    """Counts per reason; a frame counts once, at the first check it fails."""
    count = Counter(r for r in reasons if r)
    n_valid = sum(r is None for r in reasons)
    return {'num_input': len(reasons), 'reasons': {r: count[r] for r in names}, 'num_valid': n_valid,
            'valid_ratio': round(n_valid / max(len(reasons), 1), 4)}
