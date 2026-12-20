"""DHRP3D test evaluation: YOLO top-1 + model on every test image, then MPJPE / PA-MPJPE / PVE / PA-PVE (mm).
Settings come from a JSON config (single-dash -config): data_root (test.json and the images), out_dir, and the
model / detection options of configs/image_infer.json.

    python eval.py -config configs/eval.json [-data_root <dataset>] [-ckpt <checkpoint>] [-out_dir <folder>] [-skip_infer]

Output:
    <out_dir>/test_pred.json         predictions (image_infer.py annotations)
    <out_dir>/eval.txt               metrics (all / body / head)
"""
import argparse
import json

from dhrp3d.utils.eval import infer, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-config', default='configs/eval.json')
    for k in ('data_root', 'ckpt', 'out_dir'):
        ap.add_argument(f'-{k}', default=None, help=f'overrides "{k}" of the config')
    ap.add_argument('-skip_infer', action='store_true', help='only evaluate the predictions already in <out_dir>/test_pred.json')
    args = ap.parse_args()
    with open(args.config, encoding='utf-8') as f:
        cfg = {k: v for k, v in json.load(f).items() if not k.startswith('_')}
    for k in ('data_root', 'ckpt', 'out_dir'):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    print(f'config: {args.config} | data_root {cfg["data_root"]} -> {cfg["out_dir"]}')

    if not args.skip_infer:
        infer.run(cfg)
    test.run(cfg)


if __name__ == '__main__':
    main()
