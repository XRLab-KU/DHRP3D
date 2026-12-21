"""AI-assisted keypoint refinement, standalone: a person lists the wrong joints per image, an AI agent proposes
coordinates for those joints only, code checks them, and a person accepts or holds each result. This is the
image-set path of the code used in the paper, without its video reader and project-specific
imports; the rules and file formats are the same. Needs Python 3, numpy and opencv-python. cwd = this folder.

    python annot_refine.py -step prepare                      # work/frames/, work/requests/
    python annot_refine.py -step zoom -name <name> -box x0 y0 x1 y1 [-grid 20] [-pose] [-set "3=622,556"]
                                                              # work/zoom/<name>_<x0>_<y0>[_pose | _set].jpg
    python annot_refine.py -step check                        # work/check.txt, work/review/<name>_compare.png
    python annot_refine.py -step export                       # accept lines -> work/export/, work/log.txt

Fix list, one image per line ('#' starts a note, which goes into the request):
    <set>  <image file>  <joints>  todo | accept | hold        e.g. real  google0001-0324_0074.jpg  7  todo
<name> = <set>_<image stem>. The image is in image_dir and its model keypoints in image_annot (16 joints, x y v).

Response file work/responses/<name>.json: {agent, agent_version, date, instruction, corrections: [{id, to: [x, y],
basis, reason}], unchanged: [{id, reason}], uncertain: [{id, reason}]}. id and the coordinates are numbers. basis:
visible, or estimated when the joint is hidden or has no visible feature. A response never changes v.
check holds an image for: an id that is not a joint number or a to that is not [x, y] numbers, joints outside the
list, listed joints without an answer or with two, a joint in uncertain, a bad basis, a joint with v = 1 outside the
image, left / right bones of length_ratio or more apart, a joint on the old position of its left / right partner (unless
that partner is moved too), a missing agent, agent_version or date, or another instruction sha than the current file
(line endings ignored). It cannot see a point on the wrong limb, so a person looks at every compare image (listed
joints ringed in yellow).
export: moved joints inside the image get v = 1, outside it v = 0; ann_valid is true; a box that misses a moved joint
grows to it plus box_margin (the old box stays in bbox_model); key_source, key_basis, key_weight per joint.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil

import cv2
import numpy as np

STATUS = ('todo', 'accept', 'hold')
BASIS = ('visible', 'estimated')
JOINT_NAMES = ('Nose', 'Neck', 'RShoulder', 'RElbow', 'RWrist', 'LShoulder', 'LElbow', 'LWrist', 'RHip', 'RKnee', 'RAnkle',
               'LHip', 'LKnee', 'LAnkle', 'REye', 'LEye')  # as in the instruction
BONES = ((1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
         (0, 14), (0, 15))
FLIP_PAIRS = ((2, 5), (3, 6), (4, 7), (8, 11), (9, 12), (10, 13), (14, 15))
BONE_PAIRS = (((2, 3), (5, 6)), ((3, 4), (6, 7)), ((8, 9), (11, 12)), ((9, 10), (12, 13)))  # right, left
COLORS = {'L': (255, 128, 0), 'R': (0, 0, 255), 'C': (0, 200, 0)}  # BGR: left blue, right red, center green
HEADER_KEYS = ('joint_names', 'joint_parents', 'joint_sigma', 'joint_k', 'num_classes', 'num_joints')


def side(j):
    return 'L' if JOINT_NAMES[j].startswith('L') else 'R' if JOINT_NAMES[j].startswith('R') else 'C'


def inside(xy, W, H):
    return 0 <= xy[0] < W and 0 <= xy[1] < H


def load_fix_list(path):
    """-> [dict(video, frame, joints, status, name, note)]. Format errors stop the run, with their line numbers."""
    rows, seen, errors = [], set(), []
    with open(path, encoding='utf-8-sig') as f:
        for ln, line in enumerate(f, 1):
            tok = line.split('#', 1)[0].split()
            if not tok:
                continue
            try:
                video, frame, joints, status = tok
                joints = sorted(int(j) for j in joints.split(','))
            except ValueError:
                errors.append(f'line {ln}: expected "<set> <image> <joints> <status>", got {line.strip()!r}')
                continue
            name = f'{video}_{os.path.splitext(frame)[0]}'
            if status not in STATUS:
                errors.append(f'line {ln}: status {status!r}, not one of {STATUS}')
            if name in seen:
                errors.append(f'line {ln}: second line for {name}')
            seen.add(name)
            note = line.split('#', 1)[1].strip() if '#' in line else ''
            rows.append(dict(video=video, frame=frame, joints=joints, status=status, name=name, note=note))
    if errors:
        raise SystemExit(f'{path}:\n  ' + '\n  '.join(errors))
    return rows


def draw_pose(img, key, mark=()):
    """All placed joints with their IDs (v < 0.5: hollow); joints in mark get a yellow ring."""
    img = img.copy()
    s = max(1, round(max(img.shape[:2]) / 640))
    k = np.asarray(key, np.float64)
    placed, low = k.any(1), k[:, 2] < 0.5
    p = k[:, :2].astype(int)
    for a, b in BONES:
        if placed[a] and placed[b]:
            cv2.line(img, tuple(map(int, p[a])), tuple(map(int, p[b])), COLORS[side(b)], s, cv2.LINE_AA)
    for j in np.flatnonzero(placed):
        c = tuple(map(int, p[j]))
        cv2.circle(img, c, 2 * s + 1, COLORS[side(j)], 1 if low[j] else -1, cv2.LINE_AA)
        if j in mark:
            cv2.circle(img, c, 6 * s, (0, 255, 255), s, cv2.LINE_AA)
        for col, t in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(img, str(j), (c[0] + 2 * s + 2, c[1] - 2 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * s, col, t, cv2.LINE_AA)
    return img


def save_image(path, img):
    if not cv2.imwrite(path, img):
        raise IOError(f'cannot write {path}')


def prepare(rows, cfg):
    """work/frames/<name>.png (original), _pred.png (joint IDs), .json (annotation); work/requests/<name>.txt."""
    out = os.path.join(cfg['out_dir'], 'frames')
    os.makedirs(out, exist_ok=True)
    with open(cfg['header_json']) as f:
        header = {k: v for k, v in json.load(f).items() if k in HEADER_KEYS}
    with open(cfg['image_annot']) as f:
        annots = {os.path.splitext(os.path.basename(a['img']))[0]: a for a in json.load(f)['annotations']}
    for row in rows:
        stem, base = os.path.splitext(row['frame'])[0], f'{out}/{row["name"]}'
        if os.path.isfile(base + '.json'):
            continue
        if stem not in annots:
            raise SystemExit(f'{row["frame"]}: not in {cfg["image_annot"]}')
        name = os.path.basename(annots[stem]['img'])
        src = os.path.join(cfg['image_dir'], name)
        im = cv2.imread(src)
        if im is None:
            raise IOError(f'cannot read {src}')
        a = dict(annots[stem], img=f'train/{row["video"]}/{name}')
        save_image(base + '.png', im)
        save_image(base + '_pred.png', draw_pose(im, a['key']))
        with open(base + '.json', 'w') as f:
            json.dump(dict(header, video=row['video'], frame=name, source=src, width=im.shape[1], height=im.shape[0],
                           annotations=[a]), f, indent=1)
        print(row['name'])
    write_requests(rows, cfg)


def instruction_sha(cfg):
    """sha256 prefix of the instruction with LF line endings, so a CRLF checkout (git on Windows) gives the same sha."""
    with open(cfg['instruction'], 'rb') as f:
        return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()[:12]


def write_requests(rows, cfg):
    """work/requests/<name>.txt: image, size, keypoints, listed joints, and the core rules of the instruction."""
    out = os.path.join(cfg['out_dir'], 'requests')
    os.makedirs(out, exist_ok=True)
    with open(cfg['instruction'], encoding='utf-8') as f:
        core = f.read().split('## Core rules\n', 1)[1].split('\n## ', 1)[0].strip()
    sha = instruction_sha(cfg)
    for row in rows:
        d, p = load_frame(cfg, row)
        p = p.replace(os.sep, '/')
        key = d['annotations'][0]['key']
        lines = [f'Instruction: {cfg["instruction"]} (sha {sha})', '', 'Core rules:', core, '',
                 f'Image: {p}.png, width {d["width"]}, height {d["height"]}', f'Numbered image: {p}_pred.png', '',
                 'Existing keypoints (id name x y v):']
        lines += [f'{j} {JOINT_NAMES[j]} {x} {y} {v:g}' for j, (x, y, v) in enumerate(key)]
        lines += ['', 'Joints to correct: ' + ', '.join(f'{j} {JOINT_NAMES[j]}' for j in row['joints'])]
        if row['note']:
            lines.append(f'Note: {row["note"]}')
        lines += ['', f'Write {cfg["out_dir"]}/responses/{row["name"]}.json:',
                  json.dumps(dict(video=row['video'], frame=row['frame'], agent='<agent, model>', agent_version='<version>',
                                  date='<YYYY-MM-DD>', instruction=sha,
                                  corrections=[dict(id='<id>', to=['<x>', '<y>'], basis='visible | estimated', reason='<reason>')],
                                  unchanged=[dict(id='<id>', reason='<reason>')], uncertain=[dict(id='<id>', reason='<reason>')])),
                  'id and the coordinates in to are numbers (e.g. "id": 6, "to": [622, 556]), not strings.']
        with open(os.path.join(out, row['name'] + '.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')


def load_frame(cfg, row):
    p = os.path.join(cfg['out_dir'], 'frames', row['name'])
    if not os.path.isfile(p + '.json'):
        raise SystemExit(f'{p}.json: run -step prepare first')
    with open(p + '.json') as f:
        return json.load(f), p


def zoom(row, cfg, args):
    """work/zoom/<name>_<x0>_<y0>.jpg: a crop with a grid labeled in original pixels."""
    d, p = load_frame(cfg, row)
    im = cv2.imread(p + '.png')
    H, W = im.shape[:2]
    x0, y0, x1, y1 = max(0, args.box[0]), max(0, args.box[1]), min(W, args.box[2]), min(H, args.box[3])
    z = 1400 / max(x1 - x0, y1 - y0)
    key = np.array(d['annotations'][0]['key'], np.float64)
    for item in filter(None, args.set.split(';')):
        j, xy = item.split('=')
        key[int(j), :2] = [float(v) for v in xy.split(',')]
    if args.pose or args.set:
        im = draw_pose(im, key)
    c = cv2.resize(im[y0:y1, x0:x1], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    for axis, lo, hi in ((0, x0, x1), (1, y0, y1)):
        for g in range((lo // args.grid + 1) * args.grid, hi, args.grid):
            q = int((g - lo) * z)
            ends, org = (((q, 0), (q, c.shape[0])), (q + 2, 14)) if axis == 0 else (((0, q), (c.shape[1], q)), (2, q - 3))
            cv2.line(c, *ends, (0, 255, 255), 1)
            for col, t in (((0, 0, 0), 3), ((0, 255, 255), 1)):
                cv2.putText(c, str(g), org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, t, cv2.LINE_AA)
    os.makedirs(os.path.join(cfg['out_dir'], 'zoom'), exist_ok=True)
    suffix = '_set' if args.set else '_pose' if args.pose else ''  # so that the views of one box do not overwrite
    out = os.path.join(cfg['out_dir'], 'zoom', f'{row["name"]}_{x0}_{y0}{suffix}.jpg')
    save_image(out, c)
    print(out)


def corrected_key(d, resp):
    key = np.array(d['annotations'][0]['key'], np.float64)
    for c in resp['corrections']:
        key[c['id'], :2] = c['to']
    return key


def format_issues(resp, n):
    """-> problems with the shape of a response (ids, coordinates) that would stop the other checks."""
    issues = []
    is_num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    for k in ('corrections', 'unchanged', 'uncertain'):
        items = resp.get(k) or []
        if not isinstance(items, list):
            issues.append(f'{k} is not a list')
            continue
        for c in items:
            j = c.get('id') if isinstance(c, dict) else c
            if not (isinstance(j, int) and not isinstance(j, bool) and 0 <= j < n):
                issues.append(f'{k}: id {j!r} is not a joint number 0-{n - 1}')
            elif k == 'corrections' and not (isinstance(c.get('to'), list) and len(c['to']) == 2
                                             and all(map(is_num, c['to']))):
                issues.append(f'corrections: joint {j}: to {c.get("to")!r} is not [x, y] in numbers')
    return issues


def check_response(row, d, resp, cfg):
    """-> list of reasons to hold this image."""
    old = np.array(d['annotations'][0]['key'], np.float64)
    new = corrected_key(d, resp)
    moved = [c['id'] for c in resp['corrections']]
    kept = [u['id'] for u in resp.get('unchanged') or []]
    unsure = [u['id'] for u in resp.get('uncertain') or []]
    answered = moved + kept + unsure
    issues = [f'joint {j} is not in the fix list' for j in answered if j not in row['joints']]
    issues += [f'joint {j} has no answer' for j in row['joints'] if j not in answered]
    issues += [f'joint {j} answered twice' for j in set(answered) if answered.count(j) > 1]
    issues += [f'joint {j} is uncertain' for j in unsure]
    issues += [f'joint {c["id"]}: basis {c.get("basis")!r}' for c in resp['corrections'] if c.get('basis') not in BASIS]
    W, H = d['width'], d['height']
    issues += [f'joint {j}: v = 1 outside the image' for j in moved if new[j, 2] >= 0.5 and not inside(new[j], W, H)]
    length = lambda a, b: float(np.linalg.norm(new[a, :2] - new[b, :2]))
    for r, l in BONE_PAIRS:
        if set(moved) & set(r + l) and all(new[j, 2] >= 0.5 for j in r + l):
            lr, ll = length(*r), length(*l)
            if max(lr, ll) >= cfg['length_ratio'] * max(min(lr, ll), 1):
                issues.append(f'bones {r[0]}-{r[1]} / {l[0]}-{l[1]}: {lr:.0f} / {ll:.0f} px')
    size = max(d['annotations'][0]['bbox'][2:])
    partner = {a: b for p in FLIP_PAIRS for a, b in (p, p[::-1])}
    for j in moved:  # a partner that is moved too had a wrong old position, so it is no reference
        if j in partner and partner[j] not in moved and \
                np.linalg.norm(new[j, :2] - old[partner[j], :2]) < cfg['swap_frac'] * size:
            issues.append(f'joint {j} sits on the old position of {partner[j]}')
    issues += [f'no {k}' for k in ('agent', 'agent_version', 'date') if not resp.get(k)]
    if resp.get('instruction') != instruction_sha(cfg):
        issues.append(f'instruction {resp.get("instruction")}, current {instruction_sha(cfg)}')
    return issues


def compare_image(p, d, resp, listed):
    """before | after, cropped to the robot; the listed joints get a yellow ring."""
    img = cv2.imread(p + '.png')
    old, new = np.array(d['annotations'][0]['key'], np.float64), corrected_key(d, resp)
    pts = np.vstack([old[:, :2], new[:, :2]])
    pts = pts[pts.any(1)]
    (x0, y0), (x1, y1) = np.maximum(pts.min(0) - 60, 0).astype(int), (pts.max(0) + 60).astype(int)
    tiles = []
    for t, k in (('before', old), ('after', new)):
        c = np.ascontiguousarray(draw_pose(img, k, listed)[y0:y1, x0:x1])
        for col, w in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv2.putText(c, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, col, w, cv2.LINE_AA)
        tiles.append(c)
    return np.hstack([tiles[0], np.full((tiles[0].shape[0], 8, 3), 255, np.uint8), tiles[1]])


def load_response(cfg, row):
    p = os.path.join(cfg['out_dir'], 'responses', row['name'] + '.json')
    if not os.path.isfile(p):
        return None
    with open(p, encoding='utf-8') as f:
        resp = json.load(f)
    resp.setdefault('corrections', [])  # empty lists may be left out
    return resp


def check(rows, cfg):
    out = os.path.join(cfg['out_dir'], 'review')
    os.makedirs(out, exist_ok=True)
    lines = []
    for row in rows:
        resp = load_response(cfg, row)
        if resp is None:
            lines.append(f'{row["name"]:45s} no response')
            continue
        d, p = load_frame(cfg, row)
        issues = format_issues(resp, len(d['annotations'][0]['key']))
        comp = f'{out}/{row["name"]}_compare.png'
        if not issues:
            issues = check_response(row, d, resp, cfg)
            save_image(comp, compare_image(p, d, resp, row['joints']))
        elif os.path.isfile(comp):
            os.remove(comp)  # an image of an earlier response
        lines.append(f'{row["name"]:45s} {"hold" if issues else "pass"}' + ''.join(f'\n    {i}' for i in issues))
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(cfg['out_dir'], 'check.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(text, end='')


def grown_box(bbox, points, size, margin):
    """[x, y, w, h] grown on the sides that miss points, by margin x its longer side, kept inside size (W, H)."""
    lo, hi = np.array(bbox[:2], np.float64), np.array(bbox[:2], np.float64) + bbox[2:]
    m = margin * max(bbox[2:])
    new_lo = np.where(points.min(0) < lo, np.maximum(points.min(0) - m, 0), lo)
    new_hi = np.where(points.max(0) > hi, np.minimum(points.max(0) + m, size), hi)
    return [round(float(v), 2) for v in (*new_lo, *(new_hi - new_lo))]


def refined_annotation(d, resp, cfg):
    """-> annotation of an accepted image, joint IDs that went from v = 0 to 1, joint IDs that went from v = 1 to 0."""
    a = dict(d['annotations'][0])
    by_id = {c['id']: c for c in resp['corrections']}
    unsure = {u['id'] for u in resp.get('uncertain') or []}
    ids, size = sorted(by_id), (d['width'], d['height'])
    key = corrected_key(d, resp)
    shown = [j for j in ids if inside(key[j], *size)]
    raised = [j for j in shown if key[j, 2] < 0.5]
    lowered = [j for j in ids if j not in shown and key[j, 2] >= 0.5]
    key[shown, 2] = 1
    key[lowered, 2] = 0
    a['key'] = [[round(v, 4) for v in k] for k in key.tolist()]
    a['key_source'] = ['human_verified_ai' if j in by_id else 'model' for j in range(len(key))]
    a['key_basis'] = [by_id[j]['basis'] if j in by_id else 'uncertain' if j in unsure else None for j in range(len(key))]
    a['key_weight'] = [cfg['key_weight'][b or 'model'] for b in a['key_basis']]
    a['ann_valid'] = True
    box = grown_box(a['bbox'], key[ids, :2], size, cfg['box_margin']) if ids else a['bbox']
    if box != a['bbox']:
        a['bbox_model'], a['bbox'], a['area'] = a['bbox'], box, round(box[2] * box[3], 2)
    return a, raised, lowered


def export(rows, cfg):
    """work/export/train/<set>/<image>, annot/<name>.json (one image each), train_set_robot_failure_all.json."""
    root = cfg['export_dir']
    os.makedirs(os.path.join(root, 'annot'), exist_ok=True)
    with open(cfg['header_json']) as f:
        header = {k: v for k, v in json.load(f).items() if k in HEADER_KEYS}
    agents, annots, written = set(), [], set()
    joints, raised, lowered = 0, 0, 0
    for row in [r for r in rows if r['status'] == 'accept']:
        resp = load_response(cfg, row)
        if resp is None:
            raise SystemExit(f'{row["name"]}: accept without a response')
        d, p = load_frame(cfg, row)
        bad = format_issues(resp, len(d['annotations'][0]['key']))
        if bad:
            raise SystemExit(f'{row["name"]}: accept, but the response is malformed: ' + '; '.join(bad))
        a, up, down = refined_annotation(d, resp, cfg)
        img = os.path.normpath(os.path.join(root, a['img']))
        os.makedirs(os.path.dirname(img), exist_ok=True)
        shutil.copy2(d['source'], img)
        path = os.path.normpath(os.path.join(root, 'annot', row['name'] + '.json'))
        with open(path, 'w') as f:
            json.dump(dict(d, num_images=1, annotations=[a]), f, indent=1)
        written |= {img, path}
        annots.append(a)
        agents.add(resp.get('agent', '?'))
        joints += len(resp['corrections'])
        raised += len(up)
        lowered += len(down)
    with open(os.path.join(root, 'train_set_robot_failure_all.json'), 'w') as f:
        json.dump(dict(header, num_images=len(annots), annotations=annots), f, indent=1)
    made = glob.glob(os.path.join(root, 'annot', '*.json')) + glob.glob(os.path.join(root, 'train', '*', '*'))
    stale = {os.path.normpath(p) for p in made} - written  # images that are no longer accept
    for p in stale:
        os.remove(p)
    n = {s: sum(r['status'] == s for r in rows) for s in STATUS}
    basis = {b: sum(a['key_basis'].count(b) for a in annots) for b in ('visible', 'estimated', 'uncertain')}
    text = (f'fix list: {cfg["fix_list"]}\nagent: {", ".join(sorted(agents))}\n'
            f'instruction: {cfg["instruction"]} {instruction_sha(cfg)}\n'
            f'images: {len(rows)} ({n["accept"]} accept, {n["hold"]} hold, {n["todo"]} todo)\n'
            f'joints listed: {sum(len(r["joints"]) for r in rows)}\njoints changed in accepted images: {joints}\n'
            f'basis in accepted images: {basis}\nexport: {root}\nv 0 -> 1: {raised} joints\n'
            f'v 1 -> 0 (outside the image): {lowered} joints\nold files removed: {len(stale)}\n')
    with open(os.path.join(cfg['out_dir'], 'log.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(text, end='')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-config', default='config.json')
    ap.add_argument('-step', required=True, choices=('prepare', 'zoom', 'check', 'export'))
    ap.add_argument('-name', help='zoom: <set>_<image stem>')
    ap.add_argument('-box', type=int, nargs=4, help='zoom: x0 y0 x1 y1 in original pixels')
    ap.add_argument('-grid', type=int, default=20, help='zoom: grid step in pixels')
    ap.add_argument('-pose', action='store_true', help='zoom: draw the keypoints')
    ap.add_argument('-set', default='', help='zoom: draw joints moved, "3=622,556;4=580,612"')
    args = ap.parse_args()
    with open(args.config, encoding='utf-8') as f:
        cfg = {k: v for k, v in json.load(f).items() if not k.startswith('_')}
    rows = load_fix_list(cfg['fix_list'])
    if args.step == 'prepare':
        prepare(rows, cfg)
    elif args.step == 'zoom':
        row = next((r for r in rows if r['name'] == args.name), None)
        if row is None or args.box is None:
            raise SystemExit('zoom needs -box and a -name from the fix list')
        zoom(row, cfg, args)
    elif args.step == 'check':
        check(rows, cfg)
    else:
        export(rows, cfg)


if __name__ == '__main__':
    main()
