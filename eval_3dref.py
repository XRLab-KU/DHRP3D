"""DHRP3D 3D reference subsets (paper Table 7): YOLO top-1 + model on every video frame, then S-MPJPE / PA-MPJPE / OR.

    python eval_3dref.py [-robots DARwIn-OP HRP-RV3] [-data_root data/DHRP3D_dataset_eval_ref/3D] [-out_dir outputs/eval_3dref]
                         [-skip_infer] [-ckpt <checkpoint>] [-batch 32] [-max_frames N]

Output:
    <out_dir>/<robot>/<seq>/video_<cam>.json   predictions (video_infer.py annotations)
    <out_dir>/eval_3dref.txt                   ALL rows + height-normalized average (both robots)
Console: every camera + ALL per robot. -skip_infer evaluates the predictions already in <out_dir>.
"""
import argparse
import os
import os.path as osp

import numpy as np

from dhrp3d.common import repo_path, write_json
from dhrp3d.utils.eval.metrics import Evaluator
from dhrp3d.utils.eval.ref3d import ROBOTS, evaluate, infer_video, load_gt, load_pred

COLS = [('S-MPJPE', 's_mpjpe', 9), ('PA-MPJPE', 'pa_mpjpe', 10), ('OR (%)', 'OR', 9)]   # txt table: header, key, width
NAME_W, NT_W = 32, 19                                # name column, n / total column


def table_row(name, m):
    """One txt table row: name, the COLS values, n / total (blank without n)."""
    nt = f'{m["n"]} / {m["total"]}' if 'n' in m else ''
    return f'{name:{NAME_W}s}' + ''.join(f'{m[k]:{w}.2f}' for _, k, w in COLS) + f'{nt:>{NT_W}s}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-robots', nargs='+', default=list(ROBOTS), choices=list(ROBOTS))
    ap.add_argument('-data_root', default='data/DHRP3D_dataset_eval_ref/3D')
    ap.add_argument('-out_dir', default='outputs/eval_3dref')
    ap.add_argument('-skip_infer', action='store_true', help='only evaluate the predictions already in <out_dir>')
    ap.add_argument('-ckpt', default='pretrained_models/dhrp3d.pt')
    ap.add_argument('-yolo_weights', default='pretrained_models/detector.pt')
    ap.add_argument('-smplx_dir', default='assets/SMPLX')
    ap.add_argument('-device', default=None)
    ap.add_argument('-imgsz', type=int, default=640)
    ap.add_argument('-batch', type=int, default=32, help='frames per YOLO forward pass (the model runs per frame)')
    ap.add_argument('-max_frames', type=int, default=None, help='only the first N frames of each video (quick checks)')
    args = ap.parse_args()
    data_root = repo_path(args.data_root)
    preds = {robot: osp.join(args.out_dir, robot) for robot in args.robots}

    if not args.skip_infer:
        infer(args, args.robots, data_root)
    ev = Evaluator(repo_path(args.smplx_dir), args.device)
    summary = {}                                             # robot -> ALL means (for E_HN)
    lines = (['DHRP3D 3D reference subsets  [mm]'] + [f'{r:10s} pred: {d}' for r, d in preds.items()] +
             ['', f'{"":{NAME_W}s}' + ''.join(f'{h:>{w}s}' for h, _, w in COLS) + f'{"n / total":>{NT_W}s}'])
    for robot, pred_dir in preds.items():
        rc, robot_dir = ROBOTS[robot], osp.join(data_root, robot)
        errs = {k: [] for k in ('s_mpjpe', 'pa_mpjpe')}     # per-frame errors of every camera and sequence
        total = 0
        for cam in rc['cams']:
            ce, tc = {k: [] for k in errs}, 0
            for seq in rc['seqs']:
                G = load_gt(robot_dir, seq, cam)
                fr, params = load_pred(pred_dir, seq, cam)
                tc += len(G)
                if not params:                               # no valid frame: in the output rate only
                    continue
                P = ev.J16 @ ev.vertices([p for p, _ in params], [b for _, b in params])
                res = evaluate(P, G[fr], rc['joints'])       # s per (method, camera, sequence)
                for k in errs:
                    ce[k].append(res[k])
            for k in errs:
                errs[k] += ce[k]
            report(robot, cam, ce, tc)
            total += tc
        summary[robot] = report(robot, 'ALL', errs, total)
        lines.append(table_row(robot, summary[robot]))
        print()

    if len(summary) == len(ROBOTS):                          # E_HN = 1000 / 2 * (E_DARwIn / 360 + E_RV3 / 1150)
        hn = {k: 1000 / len(ROBOTS) * sum(summary[r][k] / ROBOTS[r]['height_mm'] for r in ROBOTS)
              for k in ('s_mpjpe', 'pa_mpjpe')}
        hn['OR'] = np.mean([summary[r]['OR'] for r in ROBOTS])
        print(f'{"Height-Normalized Avg. (x10^3)":46s}S-MPJPE {hn["s_mpjpe"]:7.2f}  PA-MPJPE {hn["pa_mpjpe"]:7.2f}  '
              f'OR {hn["OR"]:6.2f}')
        lines.append(table_row('Height-Normalized Avg. (x10^3)', hn))

    out = osp.join(args.out_dir, 'eval_3dref.txt')
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(l.rstrip() for l in lines) + '\n')
    print(f'saved {out}')


def infer(args, robots, data_root):
    """Every video of the robots -> <out_dir>/<robot>/<seq>/video_<cam>.json (YOLO top-1 + model, as video_infer.py)."""
    from dhrp3d.pipeline import DHRP3D
    m = DHRP3D(dict(yolo_weights=args.yolo_weights, ckpt=args.ckpt, smplx_dir=args.smplx_dir, device=args.device,
                    imgsz=args.imgsz, conf_thr=0.1, kpt_thr=0.5, batch=args.batch, vis=False))
    for robot in robots:
        for seq in ROBOTS[robot]['seqs']:
            for cam in ROBOTS[robot]['cams']:
                name = f'video_{cam}'
                annots = infer_video(m, osp.join(data_root, robot, seq, f'{name}.mp4'), name, args.batch,
                                     args.max_frames, desc=f'{robot} {seq} {cam}')
                path = osp.join(args.out_dir, robot, seq, f'{name}.json')
                write_json(path, annots, **m.info(), video=f'{name}.mp4', num_frames=len(annots))
                print(f'{robot} {seq} {cam}: {sum(a["ann_valid"] for a in annots)}/{len(annots)} frames with a robot '
                      f'-> {path}')
    m.close()


def report(robot, scope, errs, total):
    e = {k: np.concatenate(v) if v else np.zeros(0) for k, v in errs.items()}
    n = len(e['s_mpjpe'])
    mean = {k: v.mean() if n else float('nan') for k, v in e.items()}
    print(f'{robot:10s} {scope:15s} n {n:6d} / {total:6d}  S-MPJPE {mean["s_mpjpe"]:7.2f}  '
          f'PA-MPJPE {mean["pa_mpjpe"]:7.2f}  OR {100 * n / total:6.2f}')
    return dict(mean, OR=100 * n / total, n=n, total=total)


if __name__ == '__main__':
    main()
