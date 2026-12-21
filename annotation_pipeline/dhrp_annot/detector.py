"""YOLO26L-Pose: the top-1 robot box with its 16 keypoints, and the top-2 box score for the multi-robot filter (Section 3.2)."""
import numpy as np
from ultralytics import YOLO

from .skeleton import NUM_JOINTS


class Detector:
    def __init__(self, weights, cfg, device):
        self.model, self.cfg = YOLO(str(weights)), cfg
        self.args = dict(imgsz=cfg['imgsz'], conf=cfg['conf_min'], max_det=2, rect=False, device=device, verbose=False)   # rect False: padded to imgsz x imgsz

    def __call__(self, img):
        """img: BGR. -> dict: score, score2 (0 = no such detection), and with a detection bbox [x, y, w, h],
        key (16, 3) x, y, v (v = 1: confidence >= kpt_conf and inside the image) and key_conf (16,)."""
        r = self.model.predict(img, **self.args)[0]
        conf = r.boxes.conf.cpu().numpy()
        order = np.argsort(-conf)
        out = {'score': 0.0, 'score2': round(float(conf[order[1]]), 4) if len(order) > 1 else 0.0}
        if not len(order):
            return out
        H, W = img.shape[:2]
        x0, y0, x1, y1 = np.round(r.boxes.xyxy.cpu().numpy()[order[0]].astype(np.float64), 2)
        k = np.round(r.keypoints.data.cpu().numpy()[order[0]].astype(np.float64), 3)
        assert k.shape == (NUM_JOINTS, 3), f'the detector gives {k.shape} keypoints, expected ({NUM_JOINTS}, 3)'
        valid = (k[:, 2] >= self.cfg['kpt_conf']) & (k[:, 0] >= 0) & (k[:, 0] <= W) & (k[:, 1] >= 0) & (k[:, 1] <= H)
        out.update(score=round(float(conf[order[0]]), 4), bbox=np.round([x0, y0, x1 - x0, y1 - y0], 2),
                   key=np.column_stack([k[:, :2], valid]), key_conf=k[:, 2])
        return out
