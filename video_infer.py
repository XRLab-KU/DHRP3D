"""Videos -> top-1 robot (YOLO) per frame -> PEAR SMPL-X parameters + camera -> json + mesh overlay video.
Settings come from a JSON config (single-dash -config; options are explained in its _README).

    python video_infer.py -config configs/video_infer.json [-input <video or folder>] [-out_dir <folder>]

Every frame is processed on its own (no tracking or smoothing). Input: one video, or every video under a folder (any
depth). Output (flat, so two videos of the same name stop the run):

    <out_dir>/<video>.json    one annotation per frame (see README), img = <video>/<frame + 1>, frame = index from 0
    <out_dir>/<video>.mp4     the frames with the mesh overlay (vis)
    <out_dir>/summary.txt     counts and timing
"""
import json
import os
import time

import cv2

from dhrp3d.common import list_files, load_config, write_json
from dhrp3d.pipeline import DHRP3D

VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm')


def run_video(m, path, name, out, cfg):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f'cannot open {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_max = cfg['max_frames'] or int(1e12)
    n_total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), n_max)
    print(f'  {W}x{H}, {fps:.2f} fps, {n_total} frames')
    writer, annots, t0 = None, [], time.time()
    if cfg['vis']:
        q = os.path.join(out, f'{name}.mp4')
        writer = cv2.VideoWriter(q, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
        if not writer.isOpened():
            raise IOError(f'cannot write {q}')
    while len(annots) < n_max:
        frames = []
        while len(frames) < min(cfg['batch'], n_max - len(annots)):
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        if not frames:
            break
        for f, det in zip(frames, m.detect(frames)):
            i = len(annots)
            ann, vis = m.process(f, det, f'{name}/{i + 1}', frame=i)
            annots.append(ann)
            if writer is not None:
                writer.write(vis)
        print(f'  {len(annots)}/{n_total} frames, {len(annots) / (time.time() - t0):.1f} fps')
    cap.release()
    if writer is not None:
        writer.release()
    write_json(os.path.join(out, f'{name}.json'), annots, **m.info(), video=os.path.basename(path), fps=fps,
               width=W, height=H, num_frames=len(annots))
    return len(annots), sum(a['ann_valid'] for a in annots)


def main():
    cfg, cfg_text = load_config('configs/video_infer.json')
    videos = list_files(cfg['input'], VIDEO_EXTS)
    names = [os.path.splitext(os.path.basename(v))[0] for v in videos]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise SystemExit(f'videos of the same name (outputs are flat): {dup}')
    out = cfg['out_dir']
    os.makedirs(out, exist_ok=True)
    m = DHRP3D(cfg)

    rows = []
    for k, (path, name) in enumerate(zip(videos, names), 1):
        print(f'[{k}/{len(videos)}] {path}')
        t0 = time.time()
        n, n_ok = run_video(m, path, name, out, cfg)
        rows.append((name, n, n_ok))
        print(f'  done in {time.time() - t0:.1f}s: {n_ok}/{n} frames with a robot -> {os.path.join(out, name)}.json')

    t = m.timing()
    m.close()
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write(f'{json.dumps(m.info(), indent=1)}\nmean ms per frame (warm-up excluded): {t}\n\n')
        f.write(f'{"video":40s} {"frames":>8s} {"robot":>8s}\n')
        for r in rows:
            f.write(f'{r[0]:40s} {r[1]:8d} {r[2]:8d}\n')
        f.write(f'\nconfig:\n{cfg_text}')
    print(f'{out}: {len(videos)} video(s), ms per frame {t}')


if __name__ == '__main__':
    main()
