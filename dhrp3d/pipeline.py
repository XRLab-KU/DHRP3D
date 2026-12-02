"""One image / frame: YOLO top-1 -> PEAR -> annotation + overlay. Shared by image_infer.py and video_infer.py."""
import os
import time

import cv2
import numpy as np

from dhrp3d.common import annotation, load_yolo, repo_path, top1, yolo_args
from dhrp3d.vis import YELLOW, draw_pose, draw_skeleton, put_text


class DHRP3D:
    def __init__(self, cfg):
        from dhrp3d.pear.model import PEAR
        from dhrp3d.render import MeshRenderer

        self.cfg = cfg
        self.yolo, self.yolo_weights = load_yolo(cfg['yolo_weights'])
        self.ya = yolo_args(cfg)
        dev = cfg.get('device')
        dev = 'cuda' if dev is None else (f'cuda:{dev}' if isinstance(dev, int) or str(dev).isdigit() else dev)
        self.pear = PEAR(repo_path(cfg['pear_ckpt']), repo_path(cfg['smplx_dir']), device=dev)
        self.renderer = MeshRenderer(self.pear.faces)
        self.t = dict(yolo=[], pear=[], render=[])

    def info(self):
        return dict(yolo_weights=os.path.abspath(self.yolo_weights), pear=self.pear.info)

    def detect(self, imgs_bgr):
        """BGR images -> top-1 detection (or None) of each."""
        t0 = time.perf_counter()
        dets = [top1(r) for r in self.yolo.predict(imgs_bgr, **self.ya)]
        self.t['yolo'].append((time.perf_counter() - t0) / max(1, len(imgs_bgr)))
        return dets

    def process(self, img_bgr, det, name, **extra):
        """-> (annotation, vis image). The vis image is a copy of img_bgr with the mesh (and box / joints)."""
        cfg = self.cfg
        H, W = img_bgr.shape[:2]
        pred = None
        vis = img_bgr.copy() if cfg['vis'] else None
        if det is not None:
            t0 = time.perf_counter()
            pred = self.pear.predict(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), det['box'])
            self.t['pear'].append(time.perf_counter() - t0)
            if vis is not None:
                t0 = time.perf_counter()
                self.renderer.overlay(vis, pred['vertices'], pred['K'], cfg['mesh_alpha'])
                self.t['render'].append(time.perf_counter() - t0)
                if cfg['draw_box']:
                    draw_pose(vis, det['box'], label=f'{det["score"]:.2f}' if cfg.get('draw_score', True) else None)
                if cfg['draw_yolo_kpts']:
                    draw_skeleton(vis, det['keypoints'], cfg['kpt_thr'])
                if cfg['draw_pear_kpts']:
                    draw_skeleton(vis, np.c_[pred['joints_2d'], np.ones(len(pred['joints_2d']))], 0.5, YELLOW)
        if vis is not None and cfg.get('draw_name', True):
            sc = max(0.5, 0.6 * max(W, H) / 1280)
            put_text(vis, name if det is not None else f'{name} | no robot (top-1 < {cfg["conf_thr"]})',
                     (10, int(30 * sc)), sc)
        return annotation(name, det, pred, W, H, cfg, **extra), vis

    def timing(self):
        """Mean ms per image of each stage (first 3 calls of each excluded as warm-up)."""
        return {k: round(1000 * float(np.mean(v[3:] if len(v) > 3 else v)), 2) for k, v in self.t.items() if v}

    def close(self):
        self.renderer.close()
