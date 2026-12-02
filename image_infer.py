"""Images -> top-1 robot (YOLO) -> PEAR SMPL-X parameters + camera -> json + mesh overlay.
Settings come from a JSON config (single-dash -config; options are explained in its _README).

    python image_infer.py -config configs/image_infer.json [-input <image or folder>] [-out_dir <folder>]

Input: one image, or every image under a folder (any depth). Output for each folder <rel> (relative to the input
folder) that holds images:

    <out_dir>/<rel>/<folder name>.json      one annotation per image (see README), img = image path relative to <rel>
    <out_dir>/<rel>/vis/<image stem>.jpg    the image with the mesh overlay (vis)
    <out_dir>/summary.txt                   counts and timing
"""
import json
import os
import time

import cv2

from dhrp3d.common import list_files, load_config, write_json
from dhrp3d.pipeline import DHRP3D

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def main():
    cfg, cfg_text = load_config('configs/image_infer.json')
    root = cfg['input'] if os.path.isdir(cfg['input']) else os.path.dirname(os.path.abspath(cfg['input']))
    folders = {}
    for p in list_files(cfg['input'], IMAGE_EXTS):
        folders.setdefault(os.path.relpath(os.path.dirname(p), root), []).append(p)
    out = cfg['out_dir']
    m = DHRP3D(cfg)

    rows = []
    for k, (rel, paths) in enumerate(folders.items(), 1):
        stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
        dup = sorted({s for s in stems if stems.count(s) > 1})
        if cfg['vis'] and dup:
            raise SystemExit(f'{rel}: same name with several extensions, vis/<stem>.jpg would be overwritten: {dup}')
        dst = os.path.normpath(os.path.join(out, rel))
        name = os.path.basename(os.path.normpath(os.path.join(os.path.abspath(root), rel)))
        print(f'[{k}/{len(folders)}] {rel}: {len(paths)} images')
        t0, annots = time.time(), []
        for i in range(0, len(paths), cfg['batch']):
            chunk = paths[i:i + cfg['batch']]
            imgs = [cv2.imread(p, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) for p in chunk]
            bad = [p for p, im in zip(chunk, imgs) if im is None]
            if bad:
                raise IOError(f'cannot read {bad}')
            for p, im, det in zip(chunk, imgs, m.detect(imgs)):
                ann, vis = m.process(im, det, os.path.basename(p))
                annots.append(ann)
                if vis is not None:
                    os.makedirs(os.path.join(dst, 'vis'), exist_ok=True)
                    q = os.path.join(dst, 'vis', os.path.splitext(os.path.basename(p))[0] + '.jpg')
                    if not cv2.imwrite(q, vis):
                        raise IOError(f'cannot write {q}')
        write_json(os.path.join(dst, f'{name}.json'), annots, **m.info())
        n_ok = sum(a['ann_valid'] for a in annots)
        rows.append((rel, len(paths), n_ok))
        print(f'  done in {time.time() - t0:.1f}s: {n_ok}/{len(paths)} with a robot -> {os.path.join(dst, name)}.json')

    t = m.timing()
    m.close()
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write(f'{json.dumps(m.info(), indent=1)}\nmean ms per image (warm-up excluded): {t}\n\n')
        f.write(f'{"folder":40s} {"images":>8s} {"robot":>8s}\n')
        for r in rows:
            f.write(f'{r[0]:40s} {r[1]:8d} {r[2]:8d}\n')
        f.write(f'\nconfig:\n{cfg_text}')
    print(f'{out}: {sum(r[1] for r in rows)} image(s) in {len(folders)} folder(s), ms per image {t}')


if __name__ == '__main__':
    main()
