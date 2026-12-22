"""Web demo (Gradio): upload an image or a video -> top-1 robot (YOLO) -> SMPL-X mesh overlay + json.

    python demo.py [-config configs/demo.json] [--output_root outputs/demo] [--port 7860] [--share]

Open http://localhost:7860, upload an image or a video (examples in example/) and click Run. Each run is written to
<output_root>/<session id>/: <name>_mesh.png|mp4 (overlay), <name>_merged.png|mp4 (input | overlay side by side) and
<name>.json (same format as image_infer.py / video_infer.py, see README).

The model, the detector and the pyrender renderer live on one worker thread: the OpenGL context of pyrender belongs
to the thread that created it, so every request runs there, one at a time.
"""
import argparse
import contextvars
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import cv2
import gradio as gr
import imageio
import numpy as np
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from dhrp3d.common import write_json
from dhrp3d.pipeline import DHRP3D

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm')
EXAMPLE_DIR = 'example'


class Demo:
    """Loads YOLO, the 3D pose estimator and the renderer once, then runs any number of images / videos."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.m = DHRP3D(cfg)

    def close(self):
        self.m.close()

    def run_image(self, path, out_dir):
        """-> (overlay png, json) paths, or None if the image cannot be read."""
        img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            return None
        name = os.path.basename(path)
        stem = os.path.splitext(name)[0]
        ann, vis = self.m.process(img, self.m.detect([img])[0], name)
        mesh = os.path.join(out_dir, f'{stem}_mesh.png')
        cv2.imwrite(mesh, vis)
        cv2.imwrite(os.path.join(out_dir, f'{stem}_merged.png'), np.hstack([img, vis]))
        js = os.path.join(out_dir, f'{stem}.json')
        write_json(js, [ann], **self.m.info())
        print(f'{name}: {"robot" if ann["ann_valid"] else "no robot"} -> {js}')
        return mesh, js

    def run_video(self, path, out_dir, progress_cb=None):
        """-> (overlay mp4, json) paths, or None if the video cannot be opened. progress_cb(done, total) per frame."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 30.0
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        name = os.path.splitext(os.path.basename(path))[0]
        print(f'{path}: {W}x{H}, {fps:.1f} fps, {total} frames')

        # H.264 + yuv420p + faststart so that browsers play it (cv2's mp4v is not played by gr.Video);
        # yuv420p needs even sizes, so an odd width / height loses its last pixel
        ew, eh = W - W % 2, H - H % 2
        kw = dict(fps=fps, codec='libx264', quality=8, pixelformat='yuv420p',
                  ffmpeg_params=['-movflags', 'faststart'], macro_block_size=None)
        mesh = os.path.join(out_dir, f'{name}_mesh.mp4')
        w_mesh = imageio.get_writer(mesh, **kw)
        w_merged = imageio.get_writer(os.path.join(out_dir, f'{name}_merged.mp4'), **kw)
        annots = []
        try:
            while True:
                frames = []
                while len(frames) < self.cfg['batch']:
                    ok, f = cap.read()
                    if not ok:
                        break
                    frames.append(f)
                if not frames:
                    break
                for f, det in zip(frames, self.m.detect(frames)):
                    i = len(annots)
                    ann, vis = self.m.process(f, det, f'{name}/{i + 1}', frame=i)
                    annots.append(ann)
                    w_mesh.append_data(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)[:eh, :ew])
                    w_merged.append_data(cv2.cvtColor(np.hstack([f, vis]), cv2.COLOR_BGR2RGB)[:eh])
                    if progress_cb is not None:
                        progress_cb(len(annots), total)
        finally:
            cap.release()
            w_mesh.close()
            w_merged.close()
        js = os.path.join(out_dir, f'{name}.json')
        write_json(js, annots, **self.m.info(), video=os.path.basename(path), fps=fps, width=W, height=H,
                   num_frames=len(annots))
        print(f'{name}: {sum(a["ann_valid"] for a in annots)}/{len(annots)} frames with a robot -> {js}')
        return mesh, js


# ---- Gradio: every request runs on the one worker thread that owns the model and the renderer ----
_worker = ThreadPoolExecutor(max_workers=1)
_demo = None
_cfg = None
_output_root = 'outputs/demo'


def _get_demo():
    global _demo
    if _demo is None:
        _demo = Demo(_cfg)
    return _demo


def _session_dir():
    d = os.path.join(_output_root, uuid.uuid4().hex[:8])
    os.makedirs(d, exist_ok=True)
    return d


def _image_job(path):
    r = _get_demo().run_image(path, _session_dir())
    if r is None:
        raise gr.Error('Could not read the uploaded image.')
    return r


def _video_job(path, progress=None):
    cb = None
    if progress is not None:
        def cb(done, total):
            progress((done, total if total > 0 else None), unit='frames')
    r = _get_demo().run_video(path, _session_dir(), progress_cb=cb)
    if r is None:
        raise gr.Error('Could not open the uploaded video.')
    return r


def ui_run_image(path):
    if path is None:
        raise gr.Error('Upload an image first.')
    return _worker.submit(_image_job, path).result()   # re-raises worker exceptions (gr.Error too) here


def ui_run_video(path, progress=gr.Progress()):
    if path is None:
        raise gr.Error('Upload a video first.')
    ctx = contextvars.copy_context()                     # gr.Progress needs the request context on the worker
    return _worker.submit(ctx.run, _video_job, path, progress).result()


# Gradio picks its UI language from the browser locale; force English by patching navigator.language in the HTML
_FORCE_EN_SCRIPT = (b"<script>"
                    b"Object.defineProperty(navigator,'language',{get:()=>'en-US'});"
                    b"Object.defineProperty(navigator,'languages',{get:()=>['en-US','en']});"
                    b"</script>")


class _ForceEnglishMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        if not response.headers.get('content-type', '').startswith('text/html'):
            return response
        body = b''
        async for chunk in response.body_iterator:
            body += chunk
        body = body.replace(b'<head>', b'<head>' + _FORCE_EN_SCRIPT, 1)
        headers = dict(response.headers)
        headers.pop('content-length', None)
        return Response(content=body, status_code=response.status_code, headers=headers, media_type='text/html')


def _examples(exts):
    if not os.path.isdir(EXAMPLE_DIR):
        return []
    return [[os.path.join(EXAMPLE_DIR, f)] for f in sorted(os.listdir(EXAMPLE_DIR)) if f.lower().endswith(exts)]


def build_ui():
    with gr.Blocks(title='DHRP3D Demo') as ui:
        gr.Markdown('# DHRP3D Demo\n'
                    'Upload an image or a video of a humanoid robot; the SMPL-X mesh recovered for the most confident '
                    'robot is rendered on top of it, and its parameters are saved as JSON.')
        with gr.Tab('Image'):
            with gr.Row():
                img_in = gr.Image(label='Input Image', type='filepath', sources=['upload', 'clipboard'])
                img_out = gr.Image(label='Mesh Overlay', interactive=False)
            img_btn = gr.Button('Run', variant='primary')
            img_json = gr.File(label='JSON', interactive=False)
            img_btn.click(ui_run_image, inputs=[img_in], outputs=[img_out, img_json])
            ex = _examples(IMAGE_EXTS)
            if ex:
                gr.Examples(ex, inputs=[img_in])
        with gr.Tab('Video'):
            with gr.Row():
                vid_in = gr.Video(label='Input Video', sources=['upload'])
                vid_out = gr.Video(label='Mesh Overlay', interactive=False)
            vid_btn = gr.Button('Run', variant='primary')
            vid_json = gr.File(label='JSON', interactive=False)
            vid_btn.click(ui_run_video, inputs=[vid_in], outputs=[vid_out, vid_json])
            ex = _examples(VIDEO_EXTS)
            if ex:
                gr.Examples(ex, inputs=[vid_in])
    return ui


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('-config', default='configs/demo.json', help='models, detection and overlay settings')
    ap.add_argument('--output_root', default='outputs/demo', help='each run is written to <output_root>/<session id>')
    ap.add_argument('--port', default=7860, type=int)
    ap.add_argument('--share', action='store_true', help='also create a public Gradio link')
    args = ap.parse_args()
    with open(args.config, encoding='utf-8') as f:
        _cfg = {k: v for k, v in json.load(f).items() if not k.startswith('_')}
    _output_root = args.output_root

    print('Loading models ...')
    _worker.submit(_get_demo).result()
    print('Models ready.')
    try:
        build_ui().queue().launch(server_port=args.port, share=args.share, inbrowser=True, theme=gr.themes.Soft(),
                                  app_kwargs={'middleware': [Middleware(_ForceEnglishMiddleware)]},
                                  allowed_paths=[os.path.abspath(_output_root)])
    finally:
        _worker.submit(_get_demo().close).result()
