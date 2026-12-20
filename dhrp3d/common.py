"""Shared by image_infer.py and video_infer.py: config, files, YOLO model and its top-1 detection, output json."""
import argparse
import json
import os

import numpy as np

from dhrp3d.skeleton import DHRP_HEADER, JOINT_NAMES, NUM_JOINTS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def repo_path(p):
    """A path as given if it exists, else relative to this repo."""
    return p if os.path.exists(p) else os.path.join(REPO, p)


def load_config(default):
    """-config <json> (keys starting with '_' are comments), -input / -out_dir override the config.
    -> (cfg dict, config text)."""
    ap = argparse.ArgumentParser()
    ap.add_argument('-config', default=default)
    ap.add_argument('-input', default=None, help='overrides "input" of the config')
    ap.add_argument('-out_dir', default=None, help='overrides "out_dir" of the config')
    ap.add_argument('-ckpt', default=None, help='overrides "ckpt" of the config')
    args = ap.parse_args()
    with open(args.config, encoding='utf-8') as f:
        text = f.read()
    cfg = {k: v for k, v in json.loads(text).items() if not k.startswith('_')}
    for k in ('input', 'out_dir', 'ckpt'):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if not os.path.exists(cfg['input']):
        raise FileNotFoundError(cfg['input'])
    root = os.path.abspath(cfg['input'] if os.path.isdir(cfg['input']) else os.path.dirname(os.path.abspath(cfg['input'])))
    out = os.path.abspath(cfg['out_dir'])
    if os.path.splitdrive(root)[0].lower() == os.path.splitdrive(out)[0].lower() and \
            os.path.commonpath([root, out]) == root:
        raise SystemExit(f'out_dir {out} is inside the input folder {root}: outputs would mix with the inputs')
    print(f'config: {args.config} | input {cfg["input"]} -> {out}')
    return cfg, text


def list_files(path, exts):
    """A file -> [it]; a folder -> every file with one of exts under it (any depth), sorted."""
    if os.path.isfile(path):
        return [path]
    out = []
    for d, subdirs, files in os.walk(path):
        subdirs.sort()
        out += [os.path.join(d, f) for f in sorted(files) if f.lower().endswith(exts)]
    if not out:
        raise SystemExit(f'no {"/".join(exts)} files under {path}')
    return out


def load_yolo(weights):
    """-> (Ultralytics YOLO pose model with 16 joints, weights path)."""
    from ultralytics import YOLO

    p = repo_path(weights)
    if not os.path.isfile(p):
        raise FileNotFoundError(weights)
    model = YOLO(p)
    kpt = list(getattr(model.model, 'kpt_shape', [0]))
    if kpt[0] != NUM_JOINTS:
        raise SystemExit(f'{p}: kpt_shape {kpt}, expected {NUM_JOINTS} joints')
    print(f'yolo: {p}')
    return model, p


def yolo_args(cfg):
    """Top-1 only: max_det 1 keeps the highest scoring box after NMS; boxes below conf_thr count as not detected.
    rect False: every image letterboxed to the imgsz square, as trained (Ultralytics otherwise pads a batch of
    same-size images only to a stride multiple, so the result would depend on the other images of the batch)."""
    a = dict(imgsz=cfg['imgsz'], conf=cfg['conf_thr'], max_det=1, rect=False, verbose=False)
    if cfg.get('device') is not None:
        a['device'] = cfg['device']
    return a


def top1(r):
    """Ultralytics Results of one image -> {'box': xyxy, 'score', 'keypoints': [16, 3] (x, y, conf)} or None."""
    if not len(r.boxes):
        return None
    i = int(np.argmax(r.boxes.conf.cpu().numpy()))
    return dict(box=r.boxes.xyxy.cpu().numpy()[i].astype(np.float64),
                score=float(r.boxes.conf.cpu().numpy()[i]),
                keypoints=r.keypoints.data.cpu().numpy()[i].astype(np.float64))


def annotation(img, det, pred, W, H, cfg, **extra):
    """One image / frame -> its annotation.
    det: top-1 YOLO detection or None; pred: PEAR prediction (dhrp3d.pear.model.PEAR.predict) or None."""
    a = dict(img=img, **extra, ann_valid=det is not None)
    if det is None:
        return a
    k = det['keypoints']
    inside = (k[:, 0] >= 0) & (k[:, 0] <= W) & (k[:, 1] >= 0) & (k[:, 1] <= H)
    v = ((k[:, 2] >= cfg['kpt_thr']) & inside).astype(float)
    x0, y0, x1, y1 = det['box']
    a.update(
        score=round(det['score'], 4),
        bbox=[round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)],
        key=[[round(float(x), 4), round(float(y), 4), float(vv)] for (x, y), vv in zip(k[:, :2], v)],
        key_conf=[round(float(c), 4) for c in k[:, 2]],
    )
    if pred is not None:
        a.update(
            crop_bbox=rnd(pred['crop_bbox'], 2),
            camera=dict(R=rnd(pred['R'], 6), T=rnd(pred['T'], 6), K=rnd(pred['K'], 4), img_size=[W, H]),
            smplx=dict(global_orient=rnd(pred['global_orient'], 6), body_pose=rnd(pred['body_pose'], 6),
                       betas=rnd(pred['betas'], 6)),
            joints_3d=rnd(pred['joints_3d'], 6),
            joints_2d=rnd(pred['joints_2d'], 4),
        )
    return a


def rnd(x, n):
    """numpy array -> nested list of floats rounded to n decimals (PEAR outputs are float32: ~7 significant digits)."""
    return np.round(np.asarray(x, np.float64), n).tolist()


def write_json(path, annots, **info):
    """DHRP3D header + PEAR body-model info + info (weights, source video, ...) + annotations,
    indented like the DHRP3D dataset jsons (indent 3)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    body = {'type': 'smplx', 'betas': 200, 'hand_pose': 'SMPL-X hands mean (flat_hand_mean=False)',
            'expression': 'zero', 'joints': 'COCO-17 regressor + SMPL-X neck (LBS joint 12) -> joint_names order'}
    with open(path, 'w') as f:
        f.write(json.dumps(dict(DHRP_HEADER, **info, body_model=body, num_images=len(annots), annotations=annots),
                           indent=3))


__all__ = ['REPO', 'repo_path', 'load_config', 'list_files', 'load_yolo', 'yolo_args', 'top1', 'annotation', 'rnd',
           'write_json', 'JOINT_NAMES']
