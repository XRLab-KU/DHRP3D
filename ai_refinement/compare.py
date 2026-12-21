"""Compare your responses with the expected ones: per listed joint, the distance between the two coordinates in pixels
and as a fraction of the longer box side. Model output is not deterministic, so the coordinates will not be identical.

    python compare.py [-mine work/responses] [-expected samples/expected]
"""
import argparse
import glob
import json
import os

import numpy as np


def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def answers(resp):
    out = {c['id']: tuple(c['to']) for c in resp.get('corrections') or []}
    out.update({u['id']: 'unchanged' for u in resp.get('unchanged') or []})
    out.update({u['id']: 'uncertain' for u in resp.get('uncertain') or []})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-mine', default='work/responses')
    ap.add_argument('-expected', default='samples/expected')
    ap.add_argument('-frames', default='work/frames', help='for the box size; run -step prepare first')
    args = ap.parse_args()
    dist, frac = [], []
    for p in sorted(glob.glob(os.path.join(args.expected, '*.json'))):
        name = os.path.splitext(os.path.basename(p))[0]
        q = os.path.join(args.mine, name + '.json')
        if not os.path.isfile(q):
            print(f'{name}: no response in {args.mine}')
            continue
        size = max(load(os.path.join(args.frames, name + '.json'))['annotations'][0]['bbox'][2:])
        exp, mine = answers(load(p)), answers(load(q))
        cells = []
        for j in sorted(set(exp) | set(mine)):
            a, b = mine.get(j, 'missing'), exp.get(j, 'not expected')
            if isinstance(a, tuple) and isinstance(b, tuple):
                d = float(np.linalg.norm(np.subtract(a, b)))
                dist.append(d)
                frac.append(d / size)
                cells.append(f'{j}: {d:.1f} px')
            else:
                cells.append(f'{j}: {a if isinstance(a, str) else "moved"} / expected {b if isinstance(b, str) else "moved"}')
        print(f'{name}: ' + ', '.join(cells))
    if dist:
        d, f = np.array(dist), np.array(frac)
        print(f'{len(d)} joints moved in both: median {np.median(d):.1f} px ({100 * np.median(f):.1f}% of box), '
              f'within 5% of box {100 * (f <= 0.05).mean():.0f}%, within 10% {100 * (f <= 0.1).mean():.0f}%')


if __name__ == '__main__':
    main()
