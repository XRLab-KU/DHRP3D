"""One image / frame: YOLO top-1 -> 3D pose estimator -> annotation + overlay. Shared by image_infer.py and video_infer.py."""
import os

import cv2
import numpy as np

from dhrp3d.common import annotation, load_yolo, repo_path, top1, yolo_args
from dhrp3d.vis import YELLOW, draw_pose, draw_skeleton, put_text


class DHRP3D:
    def __init__(self, cfg):
        from dhrp3d.estimator.model import PoseEstimator
        from dhrp3d.render import MeshRenderer

        self.cfg = cfg
        self.yolo, self.yolo_weights = load_yolo(cfg['yolo_weights'])
        self.ya = yolo_args(cfg)
        dev = cfg.get('device')
        dev = 'cuda' if dev is None else (f'cuda:{dev}' if isinstance(dev, int) or str(dev).isdigit() else dev)
        self.estimator = PoseEstimator(repo_path(cfg['ckpt']), repo_path(cfg['smplx_dir']), device=dev)
        self.renderer = MeshRenderer(self.estimator.faces)

    def info(self):
        return dict(yolo_weights=os.path.abspath(self.yolo_weights), estimator=self.estimator.info)

    def detect(self, imgs_bgr):
        """BGR images -> top-1 detection (or None) of each."""
        return [top1(r) for r in self.yolo.predict(imgs_bgr, **self.ya)]

    def process(self, img_bgr, det, name, **extra):
        """-> (annotation, vis image). The vis image is a copy of img_bgr with the mesh (and box / joints)."""
        cfg = self.cfg
        H, W = img_bgr.shape[:2]
        pred = None
        vis = img_bgr.copy() if cfg['vis'] else None
        if det is not None:
            pred = self.estimator.predict(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), det['box'])
            if vis is not None:
                self.renderer.overlay(vis, pred['vertices'], pred['K'], cfg['mesh_alpha'])
                if cfg['draw_box']:
                    draw_pose(vis, det['box'], label=f'{det["score"]:.2f}' if cfg.get('draw_score', True) else None)
                if cfg['draw_yolo_kpts']:
                    draw_skeleton(vis, det['keypoints'], cfg['kpt_thr'])
                if cfg['draw_estimator_kpts']:
                    draw_skeleton(vis, np.c_[pred['joints_2d'], np.ones(len(pred['joints_2d']))], 0.5, YELLOW)
        if vis is not None and cfg.get('draw_name', True):
            sc = max(0.5, 0.6 * max(W, H) / 1280)
            put_text(vis, name if det is not None else f'{name} | no robot (top-1 < {cfg["conf_thr"]})',
                     (10, int(30 * sc)), sc)
        return annotation(name, det, pred, W, H, cfg, **extra), vis

    def close(self):
        self.renderer.close()
