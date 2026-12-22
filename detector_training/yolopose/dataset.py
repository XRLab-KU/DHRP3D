"""Builds the Ultralytics dataset of a config in its "out" folder:

    images  -> link to the source folder (symlink; Windows: junction), nothing is copied
    labels/<path of the image>.txt
    train.txt, val.txt      image lists
    data.yaml               given to Ultralytics
    summary.json            counts and the "dataset" entry it was built from

Ultralytics finds the label of an image by replacing the last /images/ of its path with /labels/.
"""
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml
from PIL import Image

from .convert import coco_rows, format_row, robot_row, visible
from .skeleton import FLIP_IDX, JOINT_NAMES, JSON_NAMES, KPT_SHAPE, NUM_JOINTS, SIGMAS


def ensure_dataset(spec, force=False):
    """-> absolute path of data.yaml; (re)builds the dataset if it is missing or the config entry changed."""
    data = os.path.abspath(os.path.join(spec['out'], 'data.yaml'))
    summary = os.path.join(spec['out'], 'summary.json')
    if force or not os.path.isfile(summary) or load_summary(spec)['spec'] != spec:
        build(spec)
    return data


def load_summary(spec):
    with open(os.path.join(spec['out'], 'summary.json'), encoding='utf-8') as f:
        return json.load(f)


def build(spec):
    out, root = spec['out'], spec['root']
    print(f'[dataset] {os.path.abspath(root)} -> {os.path.abspath(out)}')
    load = {'coco': _load_coco, 'dhrp3d': _load_dhrp3d}[spec['type']]
    splits = {s: load(spec, s) for s in ('train', 'val')}  # before anything is written: stops on missing files
    both = set(splits['train']) & set(splits['val'])
    if both:
        raise SystemExit(f'{len(both)} images are in train and val, e.g. {sorted(both)[0]}')

    os.makedirs(out, exist_ok=True)
    if os.path.isfile(os.path.join(out, 'summary.json')):  # written last: marks a complete build
        os.remove(os.path.join(out, 'summary.json'))
    shutil.rmtree(os.path.join(out, 'labels'), ignore_errors=True)
    _dir_link(os.path.join(out, 'images'), root)
    summary = {'spec': spec}
    for split, rows in splits.items():
        for d in {os.path.dirname(img) for img in rows}:
            os.makedirs(os.path.join(out, 'labels', d), exist_ok=True)
        for img, rs in rows.items():
            with open(os.path.join(out, 'labels', os.path.splitext(img)[0] + '.txt'), 'w') as f:
                f.writelines(format_row(r) + '\n' for r in rs)
        with open(os.path.join(out, f'{split}.txt'), 'w') as f:
            f.writelines(f'./images/{img}\n' for img in sorted(rows))
        summary[split] = dict(images=len(rows), objects=sum(map(len, rows.values())),
                              background=sum(not r for r in rows.values()))
        if spec['type'] == 'dhrp3d' and split == 'train':
            summary[split]['by_folder'] = dict(Counter(img.split('/')[1] for img in rows))
        print(f'[dataset]   {split}: {summary[split]}')
    with open(os.path.join(out, 'data.yaml'), 'w') as f:
        yaml.safe_dump(dict(train='train.txt', val='val.txt', names={0: 'person' if spec['type'] == 'coco' else 'robot'},
                            kpt_shape=KPT_SHAPE, flip_idx=FLIP_IDX, kpt_names={0: JOINT_NAMES}, kpt_oks_sigmas=SIGMAS),
                       f, sort_keys=False)
    with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1)


def _dir_link(link, target):
    target = os.path.abspath(target)
    if os.path.lexists(link):
        if os.path.realpath(link) == os.path.realpath(target):
            return
        raise SystemExit(f'{os.path.abspath(link)} exists but does not point to {target}: remove it')
    try:
        os.symlink(os.path.relpath(target, os.path.dirname(link)), link, target_is_directory=True)
    except OSError:
        if os.name != 'nt':
            raise
        import _winapi  # Windows without the symlink privilege: a junction needs none
        _winapi.CreateJunction(target, os.path.abspath(link))


def _load_coco(spec, split):
    """-> {image: rows}. train: only the images whose single person annotation is a person with labeled joints (the other
    people of an image would be trained as background, so whole images are left out). val: all images with such a person."""
    folder = f'{split}2017'
    ann_file = os.path.join(spec['root'], 'annotations', f'person_keypoints_{folder}.json')
    for p in (ann_file, os.path.join(spec['root'], folder)):
        if not os.path.exists(p):
            raise SystemExit(f'missing: {os.path.abspath(p)}')
    with open(ann_file, encoding='utf-8') as f:
        data = json.load(f)
    images = {im['id']: im for im in data['images']}
    by_img = defaultdict(list)
    for ann in data['annotations']:
        by_img[ann['image_id']].append(ann)
    out = {}
    for i, anns in by_img.items():
        rows = coco_rows(anns, images[i]['width'], images[i]['height'])
        if rows and (split == 'val' or len(anns) == 1):
            out[f'{folder}/{images[i]["file_name"]}'] = rows
    return out


def _load_dhrp3d(spec, split):
    """-> {image: rows}, no rows for an image without a robot."""
    root, path = spec['root'], os.path.join(spec['root'], spec[split])
    if not os.path.isfile(path):
        raise SystemExit(f'missing: {os.path.abspath(path)}')
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    if data['joint_names'] != JSON_NAMES:
        raise SystemExit(f'{path}: joint_names are not the {NUM_JOINTS} joints of DHRP3D')
    # detector_train.json: key = projected SMPL-X joints; the other DHRP3D jsons have them in smplx.smplx_kpts
    keys = {a['img']: np.array(a['smplx']['smplx_kpts'] if 'smplx' in a else a['key'], np.float64)
            for a in data['annotations']}
    if len(keys) != len(data['annotations']):
        raise SystemExit(f'{path}: several annotations of the same image')

    missing = [img for img in keys if not os.path.isfile(os.path.join(root, img))]
    if missing:
        n = Counter(os.path.dirname(img) for img in missing)
        print(f'[dataset] {spec[split]}: {len(missing)} of {len(keys)} images are not in {os.path.abspath(root)}:')
        for d, c in sorted(n.items()):
            print(f'    {c:6d}  {d}/')
        if not spec['skip_missing']:
            raise SystemExit('Get them as described in README.md, or set "skip_missing": true in the config.')
        for img in missing:
            del keys[img]
    if not keys:
        raise SystemExit(f'{path}: no images')

    def size(img):
        with Image.open(os.path.join(root, img)) as im:
            return im.size

    with ThreadPoolExecutor(16) as ex:
        sizes = list(ex.map(size, keys))
    out = {}
    for (img, key), (w, h) in zip(keys.items(), sizes):
        row = robot_row(key, w, h, spec['bbox_pad'])
        out[img] = [] if row is None else [row]
        if row is not None:  # the text label gives the json joints back
            k = np.array(format_row(row).split(), np.float64)[5:].reshape(-1, 3)
            m = visible(key, w, h)
            err = np.abs(k[m, :2] * [w, h] - key[m, :2]).max() if m.any() else 0
            assert err < 0.5 and (k[~m] == 0).all(), (img, err)
    return out
