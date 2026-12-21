"""Automatic 3D annotation of humanoid robots: videos or images -> DHRP3D annotation json files with one SMPL-X body per frame.

    python run_annot.py --input <video | image | folder> --output <folder> [--vis]

Each frame runs through the whole pipeline before the next frame is read. Results, <name> = video name or image folder name:

    <output>/per_frame_annot/<name>.json   videos: the frames that pass the per-frame filter, and the timeline of all frames
    <output>/final_annot/<name>.json       the final annotations (videos: after the interval filter)
    <output>/images/<name>/...             the images of the final annotations (--no_images: not written)
    <output>/vis/<name>.mp4 or <name>/     overlay with the filter result (--vis)
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from dhrp_annot.output import annotation, final_json, load_json, per_frame_json, save_json
from dhrp_annot.pipeline import REPO, AnnotPipeline, VideoState

VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm'}
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f'cannot open {path}')
    return cap


def read_frames(path, max_frames=None):
    """(index, image) of the frames of a video, one at a time."""
    cap, i = open_video(path), 0
    while max_frames is None or i < max_frames:
        ok, img = cap.read()
        if not ok:
            break
        yield i, img
        i += 1
    cap.release()


def write_image(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, img)
    if not ok:
        raise IOError(f'cannot write {path}')
    data.tofile(path)   # unlike cv2.imwrite, also for non-ASCII paths on Windows


def print_filter(name, flt):
    print(f'{name}: {flt["num_input"]} frames, {flt["num_valid"]} valid ({100 * flt["valid_ratio"]:.1f}%)')
    excluded = {r: n for r, n in flt['reasons'].items() if n}
    if excluded:
        print(f'  excluded: {", ".join(f"{r} {n}" for r, n in excluded.items())}')
    if flt.get('num_final', flt['num_valid']) != flt['num_valid']:
        print(f'  after sampling: {flt["num_final"]}')


def fit_video(pipeline, path, max_frames):
    """First pass: every frame through the pipeline. -> the per_frame_annot json."""
    cap = open_video(path)
    fps, W, H, count = (cap.get(p) for p in (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    state, annots, timeline = VideoState(), [], {'score': [], 'score2': [], 'reason': []}
    pipeline.reset_timing()
    t = time.perf_counter()
    for i, img in tqdm(read_frames(path, max_frames), total=int(min(count, max_frames or count)), desc=path.stem, unit='frame'):
        result = pipeline.process_frame(img, state)
        for k, v in timeline.items():
            v.append(result[k])
        if result['reason'] is None:
            annots.append(annotation(f'images/{path.stem}/{i + 1}.jpg', result, frame=i))
    n = pipeline.frames
    if not n:
        raise IOError(f'no frames in {path}')
    ms = {k: round(1000 * s / n, 2) for k, s in {**pipeline.seconds, 'total': time.perf_counter() - t}.items()}   # total: with the decoding
    return per_frame_json(annots, timeline['reason'], pipeline.cfg, video=path.name, fps=fps or 30.0, width=int(W), height=int(H), num_frames=n,
                          ms_per_frame=ms, timeline=timeline)


def annotate_video(pipeline, path, opts):
    name = f'{path.stem}.json'
    per_frame_path = opts.output / 'per_frame_annot' / name
    if per_frame_path.exists() and not opts.overwrite:
        print(f'{path.stem}: {per_frame_path} exists, not fitted again (--overwrite)')
        per_frame = load_json(per_frame_path)
    else:
        per_frame = fit_video(pipeline, path, opts.max_frames)
        save_json(per_frame_path, per_frame)
    final = final_json(per_frame, pipeline.cfg['interval_filter'], pipeline.cfg['sample_fps'])   # second pass
    save_json(opts.output / 'final_annot' / name, final)
    print_filter(path.stem, final['filter'])
    if opts.images or opts.renderer:
        export_video(path, final, opts)


def export_video(path, final, opts):
    """The frames of the final annotations as images, and the overlay video."""
    by_frame, writer = {a['frame']: a for a in final['annotations']}, None
    for i, img in tqdm(read_frames(path, final['num_frames']), total=final['num_frames'], desc='  export', unit='frame'):
        annot = by_frame.get(i)
        if annot and opts.images:
            write_image(opts.output / annot['img'], img)
        if opts.renderer:
            if writer is None:
                out = opts.output / 'vis' / f'{path.stem}.mp4'
                out.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), final['fps'], (img.shape[1], img.shape[0]))
            state = 'valid' if annot else final['timeline']['reason'][i] or 'not sampled'
            writer.write(opts.renderer.draw(img, annot, f'{i}  {state}'))
    if writer:
        writer.release()


def annotate_images(pipeline, files, root, name, opts):
    """Independent images: no state between them and no interval filter."""
    annots, reasons = [], {}
    for path in tqdm(files, desc=name, unit='image'):
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f'cannot read {path}')
        rel, annot = path.relative_to(root), None
        result = pipeline.process_frame(img)
        reasons[rel.as_posix()] = result['reason']
        if result['reason'] is None:
            annot = annotation(f'images/{name}/{rel.as_posix()}', result)
            annots.append(annot)
            if opts.images:
                write_image(opts.output / annot['img'], img) if path.suffix.lower() == '.bmp' else copy(path, opts.output / annot['img'])
        if opts.renderer:
            write_image(opts.output / 'vis' / name / f'{rel.as_posix()}.jpg', opts.renderer.draw(img, annot, result['reason'] or 'valid'))
    data = per_frame_json(annots, list(reasons.values()), pipeline.cfg, inputs=reasons)
    save_json(opts.output / 'final_annot' / f'{name}.json', data)
    print_filter(name, data['filter'])


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', type=Path, required=True, help='a video, an image, or a folder: every video and every image under it')
    ap.add_argument('--output', type=Path, required=True, help='output folder, not inside the input folder')
    ap.add_argument('--config', type=Path, default=REPO / 'configs' / 'annot.yaml')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--vis', action='store_true', help='also write the SMPL-X overlay')
    ap.add_argument('--no_images', dest='images', action='store_false', help='do not write the images of the final annotations')
    ap.add_argument('--max_frames', type=int, help='only the first N frames of each video')
    ap.add_argument('--overwrite', action='store_true', help='fit videos again whose per_frame_annot json exists')
    opts = ap.parse_args()

    if not opts.input.exists():
        ap.error(f'{opts.input} does not exist')
    is_dir = opts.input.is_dir()
    if is_dir and opts.output.resolve().is_relative_to(opts.input.resolve()):
        ap.error('--output must not be inside --input')
    files = sorted(p for p in opts.input.rglob('*') if p.is_file()) if is_dir else [opts.input]
    videos, images = ([p for p in files if p.suffix.lower() in exts] for exts in (VIDEO_EXTS, IMAGE_EXTS))
    if not videos and not images:
        ap.error(f'no video or image in {opts.input}')
    root, set_name = (opts.input, opts.input.resolve().name) if is_dir else (opts.input.parent, opts.input.stem)
    names = [v.stem for v in videos] + [set_name] * bool(images)
    same = sorted({n for n in names if names.count(n) > 1})
    if same:
        ap.error(f'outputs are named after the videos and the image folder; rename those that share a name: {same}')

    pipeline = AnnotPipeline(yaml.safe_load(opts.config.read_text(encoding='utf-8')), opts.device)
    opts.renderer = None
    if opts.vis:
        from dhrp_annot.render import Renderer
        opts.renderer = Renderer(pipeline.body)
    for v in videos:
        annotate_video(pipeline, v, opts)
    if images:
        annotate_images(pipeline, images, root, set_name, opts)


if __name__ == '__main__':
    main()
