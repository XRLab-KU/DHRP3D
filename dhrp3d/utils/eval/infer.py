"""DHRP3D test inference: every GT image -> YOLO top-1 box -> SMPL-X parameters (same as image_infer.py).

Reads <data_root>/test.json and the images <data_root>/<img>, writes <out_dir>/test_pred.json (image_infer.py
annotations with img = the GT img; ann_valid false and no smplx when YOLO finds no robot with score >= conf_thr).
Run by eval.py.
"""
import json
import os.path as osp

import cv2
from tqdm import tqdm

from dhrp3d.common import write_json
from dhrp3d.pipeline import DHRP3D


def run(cfg):
    """cfg (configs/eval.json): data_root, out_dir, yolo_weights, ckpt, smplx_dir, device, imgsz, batch
    -> <out_dir>/test_pred.json. kpt_thr (key v in the pred json only, no effect on the metrics) defaults to 0.5.
    conf_thr is fixed at 0.0 (every test image gets its top-1 box, as Table 6)."""
    cfg = {'kpt_thr': 0.5, **cfg, 'conf_thr': 0.0, 'vis': False}
    gt_path = osp.join(cfg['data_root'], 'test.json')
    if not osp.isfile(gt_path):
        raise SystemExit(f'no GT: {gt_path}')
    imgs = [a['img'] for a in json.load(open(gt_path))['annotations'] if a.get('ann_valid', True) and 'smplx' in a]
    missing = [i for i in imgs if not osp.isfile(osp.join(cfg['data_root'], i))]
    if missing:
        raise SystemExit(f'{len(missing)} test images missing under {cfg["data_root"]}, e.g. {missing[:3]}')

    m = DHRP3D(cfg)
    annots = []
    for i in tqdm(range(0, len(imgs), cfg['batch']), desc='inference', unit='batch'):
        chunk = imgs[i:i + cfg['batch']]
        ims = [cv2.imread(osp.join(cfg['data_root'], p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
               for p in chunk]
        bad = [p for p, im in zip(chunk, ims) if im is None]
        if bad:
            raise IOError(f'cannot read {bad}')
        for p, im, det in zip(chunk, ims, m.detect(ims)):
            annots.append(m.process(im, det, p)[0])
    path = osp.join(cfg['out_dir'], 'test_pred.json')
    write_json(path, annots, **m.info())
    m.close()
    print(f'{path}: {sum(a["ann_valid"] for a in annots)}/{len(imgs)} images with a robot')
