"""Annotation json files."""
import json
from pathlib import Path

import numpy as np

from .filters import INTERVAL, PER_FRAME, judge_interval, sample_frames, summary
from .skeleton import HEADER


def rounded(x, digits=4):
    """Arrays -> lists, floats rounded."""
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return np.round(x.astype(np.float64), digits).tolist()
    return round(float(x), digits) if isinstance(x, (float, np.floating)) else x


def annotation(img_name, result, **more):
    """The json entry of a valid frame from AnnotPipeline.process_frame."""
    points = lambda k: [[x, y, int(v)] for x, y, v in rounded(k)]
    smplx = result['smplx']
    x, y, w, h = map(float, result['bbox'])
    return {'img': img_name, **more, 'ann_valid': True, 'score': result['score'], 'score2': result['score2'], 'bbox': [x, y, w, h], 'area': round(w * h, 2),
            'key': points(result['key']), 'key_conf': rounded(result['key_conf']), 'smplx': {**rounded(smplx), 'smplx_kpts': points(smplx['smplx_kpts'])}}


def save_json(path, data):
    """One line per top-level entry and per annotation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for k, v in data.items():
        text = '[\n' + ',\n'.join('  ' + json.dumps(a) for a in v) + '\n ]' if k == 'annotations' and v else json.dumps(v)
        lines.append(f' {json.dumps(k)}: {text}')
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text('{\n' + ',\n'.join(lines) + '\n}\n', encoding='utf-8')
    tmp.replace(path)   # an interrupted run leaves no half-written json


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def per_frame_json(annotations, reasons, cfg, **info):
    """The result of the first pass. For images this is the final json."""
    settings = {k: v for k, v in cfg.items() if k != 'paths'}
    return {**info, **HEADER, 'config': settings, 'filter': summary(reasons, PER_FRAME), 'num_images': len(annotations), 'annotations': annotations}


def final_json(per_frame, rules, sample_fps):
    """The second pass: the per_frame_annot json of a video -> its final_annot json."""
    cfg, fps = per_frame['config'], per_frame['fps']
    reasons = judge_interval(per_frame['timeline'], fps, cfg['per_frame_filter']['box_conf'], rules)
    keep = set(sample_frames([r is None for r in reasons], fps, sample_fps).tolist())
    annots = [a for a in per_frame['annotations'] if a['frame'] in keep]
    return {**per_frame, 'config': {**cfg, 'interval_filter': rules, 'sample_fps': sample_fps},
            'timeline': {**per_frame['timeline'], 'reason': reasons},
            'filter': {**summary(reasons, [*PER_FRAME, *INTERVAL]), 'num_final': len(annots)}, 'num_images': len(annots), 'annotations': annots}
