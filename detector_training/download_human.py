"""Get the 2,000 COCO train2017 images that are used as human negatives (listed in detector_train.json).

    python download_human.py                              # from images.cocodataset.org (0.3 GB)
    python download_human.py -coco <folder>/train2017     # copies them from a local COCO

They go to <root>/train/human/. Re-running gets only the missing ones.
"""
import argparse
import http.client
import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

URL = 'http://images.cocodataset.org/train2017/'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('-root', default='../data/DHRP3D_dataset', help='folder of detector_train.json')
    p.add_argument('-coco', default=None, help='local train2017 folder')
    p.add_argument('-workers', type=int, default=8)
    a = p.parse_args()
    ann = os.path.join(a.root, 'detector_train.json')
    if not os.path.isfile(ann):
        raise SystemExit(f'missing: {os.path.abspath(ann)}')
    with open(ann, encoding='utf-8') as f:
        imgs = [x['img'] for x in json.load(f)['annotations'] if x['img'].startswith('train/human/')]
    todo = [i for i in imgs if not os.path.isfile(os.path.join(a.root, i))]
    print(f'{len(imgs)} images, {len(imgs) - len(todo)} already in {a.root}')

    def get(img):
        dst, name = os.path.join(a.root, img), os.path.basename(img)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            if a.coco:
                shutil.copyfile(os.path.join(a.coco, name), dst + '.part')
            else:
                with urllib.request.urlopen(URL + name, timeout=60) as r:
                    data = r.read()
                with open(dst + '.part', 'wb') as f:
                    f.write(data)
            os.replace(dst + '.part', dst)
        except (OSError, http.client.HTTPException) as e:
            return f'{name}: {e}'

    with ThreadPoolExecutor(a.workers) as ex:
        failed = [e for e in tqdm(ex.map(get, todo), total=len(todo), unit='image') if e]
    if failed:
        raise SystemExit(f'{len(failed)} images failed, e.g. {failed[0]}. Re-run to retry.')


if __name__ == '__main__':
    main()
