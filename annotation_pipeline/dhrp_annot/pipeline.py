"""The annotation pipeline of one frame: detection -> 3D initialization -> SMPL-X body fit -> head refinement, with the per-frame
filter at each stage (Figure 2). Every model is loaded once; a frame passes through all stages before the next one starts."""
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .body_model import NUM_BETAS, BodyModel
from .detector import Detector
from .filters import judge_detection, judge_fit
from .fitting import Fitter
from .geometry import Camera, root_tilt, torso_length
from .motionbert import MotionBERT
from .prompthmr import PromptHMR

REPO = Path(__file__).resolve().parent.parent
STAGES = ('detection', 'initialization', 'fitting')


class VideoState:
    """What a frame takes over from the earlier frames of its video: the online mean of the PromptHMR shapes (Eq. 4) and the number n
    of processed frames (Eq. 12). Only frames that reach the fit count."""

    def __init__(self):
        self.n, self.mean_shape = 0, np.zeros(NUM_BETAS, dtype=np.float32)

    def update(self, shape):
        self.n += 1
        self.mean_shape += (shape - self.mean_shape) / self.n


class AnnotPipeline:
    def __init__(self, cfg, device='cuda:0'):
        self.cfg, self.device = cfg, torch.device(device)
        path = {k: (REPO / p).resolve() for k, p in cfg['paths'].items()}   # an absolute path stays as it is
        missing = [str(p) for p in path.values() if not p.exists()]
        if missing:
            raise FileNotFoundError('missing files, see "Weights and body model" in README.md:\n  ' + '\n  '.join(missing))
        torch.cuda.set_device(self.device)
        self.detector = Detector(path['detector'], cfg['detector'], self.device)
        self.prompthmr = PromptHMR(path['prompthmr']).to(self.device)
        self.motionbert = MotionBERT(path['motionbert']).to(self.device)
        self.body = BodyModel(path['smplx'], path['joint_regressor']).to(self.device)
        self.fitter = Fitter(self.body, cfg['fitting'])
        self.detector(np.zeros((720, 1280, 3), np.uint8))   # the first call builds the predictor
        self.reset_timing()

    def reset_timing(self):
        self.seconds, self.frames = dict.fromkeys(STAGES, 0.0), 0

    @contextmanager
    def timed(self, stage):
        t = time.perf_counter()
        yield
        torch.cuda.synchronize(self.device)
        self.seconds[stage] += time.perf_counter() - t

    def process_frame(self, img, state=None):
        """img: BGR. state: the VideoState of the video, None for an independent image.
        -> dict: the detection (score, score2, bbox, key, key_conf), reason (None = valid) and, for a valid frame, smplx."""
        self.frames += 1
        flt = self.cfg['per_frame_filter']
        with self.timed('detection'):
            det = self.detector(img)
        reason = judge_detection(det, flt, independent=state is None)
        if reason:
            return {**det, 'reason': reason}
        torso, torso_from = torso_length(det['key'])
        if torso is None:
            return {**det, 'reason': 'no_torso'}

        cam = Camera(img.shape[1], img.shape[0], self.cfg['camera']['focal_ratio'])
        with self.timed('initialization'):
            init, reason = self.initialize(img, det, cam, torso)
        if reason:
            return {**det, 'reason': reason}

        with self.timed('fitting'):
            pose, shape = self.fit(det, cam, init, state)
            joints = self.body.numpy(pose, shape)[1]
            error = cam.reprojection_error(joints, init['T'], det['key'])
        reason = judge_fit(error / torso, shape, flt)
        if reason:
            return {**det, 'reason': reason}

        uv, (H, W) = cam.project(joints.astype(np.float64), init['T']), img.shape[:2]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        return {**det, 'reason': None, 'smplx': {
            'pose': pose, 'shape': shape,
            'cam': {'f': cam.f, 'c': cam.c, 'T': init['T'], 'mpjpe': error, 'norm_len': torso, 'norm_type': torso_from, 'mpjpe_norm': error / torso},
            'init': init['pose_from'], 'root_init': init['root_from'],
            'smplx_kpts': np.column_stack([uv, inside])}}

    def initialize(self, img, det, cam, torso):
        """-> the initial pose, shape and translation, or the reason the frame is excluded."""
        flt = self.cfg['per_frame_filter']
        ph_pose, ph_shape = self.prompthmr(img, det['bbox'])
        shape = np.pad(ph_shape, (0, NUM_BETAS - len(ph_shape)))
        if np.abs(shape).max() > flt['max_shape']:
            return None, 'shape_init'
        eligible = []   # each candidate with the PromptHMR shape, its own translation (Eq. 3) and its error (Eq. 5)
        for name, pose in (('prompthmr', ph_pose), ('motionbert', self.motionbert(det['key']))):
            joints = self.body.numpy(pose, shape)[1]
            T = cam.solve_translation(joints, det['key'])
            error = cam.reprojection_error(joints, T, det['key']) / torso
            if error <= flt['max_error'] and T[2] > 0:   # T[2] > 0: in front of the camera
                eligible.append({'name': name, 'pose': pose, 'T': T, 'error': error})
        if not eligible:
            return None, 'no_eligible'
        body = min(eligible, key=lambda c: c['error'])                     # Eq. 5
        root = min(eligible, key=lambda c: abs(root_tilt(c['pose'][:3])))  # Eq. 6: root orientation with its translation
        return {'pose': np.concatenate([root['pose'][:3], body['pose'][3:]]), 'shape': shape, 'T': root['T'],
                'pose_from': body['name'], 'root_from': root['name']}, None

    def fit(self, det, cam, init, state):
        """The reference shape of Eq. 4 and the weights of Eq. 12, then the body and the head fit. -> pose (66,), shape (200,)."""
        c, n, shape_ref = self.cfg['fitting'], 1, init['shape']
        if state is not None:
            state.update(init['shape'])
            n, shape_ref = state.n, state.mean_shape
        w_ref = c['w_ref_base'] + c['w_ref_gain'] * (n - 1) / (n - 1 + c['w_ref_k'])
        w_init = c['w_init_first'] if state is not None and n == 1 else c['w_init']
        kpts, side = det['key'], float(max(det['bbox'][2:]))
        pose, shape = self.fitter.fit_body(kpts, side, cam, init['T'], init['pose'], shape_ref, w_ref, w_init)
        return self.fitter.fit_head(kpts, side, cam, init['T'], pose, shape, w_init), shape
