"""DHRP3D test: MPJPE / PA-MPJPE / PVE / PA-PVE of predicted SMPL-X parameters -> <out_dir>/eval.txt.

GT: <data_root>/test.json; predictions: <out_dir>/test_pred.json (annotations with img and
smplx {global_orient, body_pose, betas}). Samples are paired by img; GT samples with ann_valid false are skipped,
GT samples without a prediction are counted as missing. Metrics = mean over all evaluated samples. Run by eval.py.
"""
import json
import os.path as osp

from dhrp3d.common import repo_path
from dhrp3d.utils.eval.metrics import Evaluator, smplx_params

GROUPS = [('MPJPE', 'mpjpe'), ('PA-MPJPE', 'pa_mpjpe'), ('PVE', 'pve'), ('PA-PVE', 'pa_pve')]


def load_pairs(gt_path, pred_path):
    """-> GT params, pred params (paired by img), number of valid GT samples."""
    gt = [a for a in json.load(open(gt_path))['annotations'] if a.get('ann_valid', True) and 'smplx' in a]
    pred = {a['img']: a['smplx'] for a in json.load(open(pred_path))['annotations'] if 'smplx' in a}
    pairs = [(smplx_params(a['smplx']), smplx_params(pred[a['img']])) for a in gt if a['img'] in pred]
    return [p[0] for p in pairs], [p[1] for p in pairs], len(gt)


def report(res, n_gt, gt_path, pred_path):
    n = len(res['mpjpe_all'])
    lines = ['DHRP3D test  [mm]',
             f'GT:          {osp.abspath(gt_path)}',
             f'predictions: {osp.abspath(pred_path)}',
             f'N = {n} of {n_gt} GT samples (no prediction: {n_gt - n})',
             '',
             f'{"":10s} {"All":>7s} {"Body":>7s} {"Head":>7s}']
    for name, k in GROUPS:
        lines.append(f'{name:10s} ' + ' '.join(f'{res[f"{k}_{g}"].mean():7.2f}' for g in ('all', 'body', 'head')))
    return '\n'.join(lines) + '\n'


def run(cfg):
    """cfg: data_root, out_dir, smplx_dir, device; <data_root>/test.json + <out_dir>/test_pred.json -> <out_dir>/eval.txt."""
    gt_path, pred_path = osp.join(cfg['data_root'], 'test.json'), osp.join(cfg['out_dir'], 'test_pred.json')
    for p in (gt_path, pred_path):
        if not osp.isfile(p):
            raise SystemExit(f'not found: {p}')
    gp, pp, n_gt = load_pairs(gt_path, pred_path)
    if not gp:
        raise SystemExit(f'no prediction matches a GT img: {pred_path}')
    ev = Evaluator(repo_path(cfg['smplx_dir']), cfg.get('device'))
    text = report(ev.evaluate(gp, pp), n_gt, gt_path, pred_path)
    path = osp.join(cfg['out_dir'], 'eval.txt')
    with open(path, 'w') as f:
        f.write(text)
    print('\n' + text + f'saved {path}')
