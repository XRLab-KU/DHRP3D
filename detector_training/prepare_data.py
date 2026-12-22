"""Build the Ultralytics dataset of a config and check it with Ultralytics' own label check.

    python prepare_data.py -config configs/2_dhrp3d.json [-force]

train.py builds a missing dataset by itself; this script does it as a separate step, so that missing images and corrupt
files are found before the training. -force rebuilds a dataset that is up to date (e.g. after adding images).
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

from yolopose.config import load_config
from yolopose.dataset import ensure_dataset, load_summary
from yolopose.skeleton import NUM_JOINTS


def check(spec, split):
    from ultralytics.data.utils import verify_image_label
    out = os.path.abspath(spec['out'])
    with open(os.path.join(out, f'{split}.txt')) as f:
        imgs = [line.strip()[len('./images/'):] for line in f]
    args = [(os.path.join(out, 'images', i), os.path.join(out, 'labels', os.path.splitext(i)[0] + '.txt'), '', True, 1,
             NUM_JOINTS, 3, False) for i in imgs]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(verify_image_label, args))
    missing, _, empty, corrupt = (sum(r[k] for r in res) for k in (5, 6, 7, 8))
    for m in [r[9] for r in res if r[9]][:10]:
        print(f'[check]   {m}')
    print(f'[check] {split}: {len(imgs)} images, {empty} without an object, {missing} without a label, {corrupt} corrupt')
    if missing or corrupt or empty != load_summary(spec)[split]['background']:
        raise SystemExit(f'{split}: check failed')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('-config', default='configs/2_dhrp3d.json')
    p.add_argument('-force', action='store_true', help='rebuild even if the dataset is up to date')
    a = p.parse_args()
    spec = load_config(a.config)['dataset']
    data = ensure_dataset(spec, a.force)
    for split in ('train', 'val'):
        check(spec, split)
    print(f'[done] {data}')


if __name__ == '__main__':
    main()
