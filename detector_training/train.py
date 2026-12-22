"""Train the detector with Ultralytics.

    python train.py -config configs/2_dhrp3d.json [-device 0] [-resume] [KEY=VALUE ...]

KEY=VALUE overrides an entry of "ultra" (Ultralytics training arguments), e.g. batch=16 workers=4.
-resume continues outputs/<name>/weights/last.pt with the arguments of that run.
Output: outputs/<name>/ config.json (with the overrides), args.yaml, results.csv, weights/{last,best,epoch*}.pt, plots
"""
import argparse
import json
import os

import yaml

from yolopose.config import load_config, resolve_weights
from yolopose.dataset import ensure_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument('-config', default='configs/2_dhrp3d.json')
    p.add_argument('-device', default=None, help='GPU ids, e.g. 0 or 0,1')
    p.add_argument('-resume', action='store_true')
    a, overrides = p.parse_known_args()
    bad = [o for o in overrides if '=' not in o]
    if bad:
        p.error(f'unknown arguments (overrides are KEY=VALUE): {bad}')
    cfg = load_config(a.config)
    cfg['ultra'].update({k: yaml.safe_load(v) for k, v in (o.split('=', 1) for o in overrides)})

    from ultralytics import YOLO, settings
    settings.update({'tensorboard': True})

    out = os.path.join('outputs', cfg['name'])
    last = os.path.join(out, 'weights', 'last.pt')
    if a.resume:
        if not os.path.isfile(last):
            raise SystemExit(f'nothing to resume: {last} not found')
        YOLO(last).train(resume=True, device=a.device)
        return
    if os.path.exists(last):
        raise SystemExit(f'{last} exists: use -resume, or another "name" in the config')

    pretrained = resolve_weights(cfg['pretrained'])
    data = ensure_dataset(cfg['dataset'])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=1)
    # layers whose name and shape match are copied from the pretrained weights
    YOLO(cfg['model']).train(data=data, pretrained=pretrained, project=os.path.abspath('outputs'), name=cfg['name'],
                             exist_ok=True, device=a.device, **cfg['ultra'])


if __name__ == '__main__':
    main()
