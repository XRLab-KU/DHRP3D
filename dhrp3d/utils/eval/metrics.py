"""MPJPE / PA-MPJPE / PVE / PA-PVE (mm; all / body / head) of SMPL-X parameters against the DHRP3D GT.

Same definitions as the DHRP3D test evaluation (Eval_Humanoid eval.py):
  - SMPL-X neutral, betas 200, global + body pose only (jaw, eyes and hands 0 = flat hands), transl 0.
  - 16 joints = COCO-17 regressor (ears dropped) + neck (SMPL-X J_regressor[12]), both from the posed vertices,
    in the DHRP3D opose16 order; head = Nose, Neck, REye, LEye, body = the other 12.
  - PVE vertices: body = SMPL-X verts with a 1:1 SMPL match (common_body_verts.npz), head = SMPL-X FLAME verts
    (common_head_verts.npz).
  - MPJPE / PVE: root aligned (root = COCO hip midpoint); PA-*: one Procrustes per sample on all points.
rigid_transform_3D / rigid_align: SMPLFX_Evaluation common/utils/transforms.py.
"""
import os.path as osp

import numpy as np
import torch

from dhrp3d.estimator.smplx.SMPLX import SMPLX
from dhrp3d.estimator.smplx.lbs import lbs

METRICS = ('mpjpe_all', 'mpjpe_body', 'mpjpe_head',
           'pa_mpjpe_all', 'pa_mpjpe_body', 'pa_mpjpe_head',
           'pve_all', 'pve_body', 'pve_head',
           'pa_pve_all', 'pa_pve_body', 'pa_pve_head')
JOINT_NAMES = ['Nose', 'Neck', 'RShoulder', 'RElbow', 'RWrist', 'LShoulder', 'LElbow', 'LWrist',
               'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'REye', 'LEye']
KEY_ROWS = [0, 17, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1]   # rows of [COCO-17 ..., neck (17)]
HEAD_IDX = [JOINT_NAMES.index(n) for n in ('Nose', 'Neck', 'REye', 'LEye')]
NECK, COCO_LHIP, COCO_RHIP = 12, 11, 12
NUM_BETAS = 200


def rigid_transform_3D(A, B):
    n, dim = A.shape
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    H = np.dot(np.transpose(A - centroid_A), B - centroid_B) / n
    U, s, V = np.linalg.svd(H)
    R = np.dot(np.transpose(V), np.transpose(U))
    if np.linalg.det(R) < 0:
        s[-1] = -s[-1]
        V[2] = -V[2]
        R = np.dot(np.transpose(V), np.transpose(U))

    varP = np.var(A, axis=0).sum()
    c = 1 / varP * np.sum(s)

    t = -np.dot(c * R, np.transpose(centroid_A)) + np.transpose(centroid_B)
    return c, R, t


def rigid_align(A, B):
    c, R, t = rigid_transform_3D(A, B)
    A2 = np.transpose(np.dot(c * R, np.transpose(A))) + t
    return A2


def point_error(pred, gt, mask):
    """Mean L2 (mm) over the masked points; pred, gt (N, 3) meters, already aligned."""
    return np.sqrt(np.sum((pred - gt) ** 2, 1))[mask].mean() * 1000


def smplx_params(p):
    """Annotation 'smplx' -> (pose (66,), betas): GT {pose, shape} or prediction {global_orient, body_pose, betas}."""
    if 'pose' in p:
        return np.asarray(p['pose'], np.float32), np.asarray(p['shape'], np.float32)
    return (np.asarray(list(p['global_orient']) + list(p['body_pose']), np.float32),
            np.asarray(p['betas'], np.float32))


class Evaluator:
    def __init__(self, smplx_dir, device=None, batch=256):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.batch = batch
        self.smplx = SMPLX(smplx_dir, n_shape=NUM_BETAS, n_exp=0).to(self.device).eval()
        Jreg = self.smplx.J_regressor.cpu().numpy().astype(np.float64)
        coco = np.load(osp.join(smplx_dir, 'J_regressor_coco_smplx.npy')).astype(np.float64)
        self.J16 = np.vstack([coco, Jreg[NECK]])[KEY_ROWS]               # (16, V)
        self.J_root = 0.5 * (coco[COCO_LHIP] + coco[COCO_RHIP])           # (V,)
        body = np.load(osp.join(smplx_dir, 'common_body_verts.npz'))['smplx_idx']
        head = np.load(osp.join(smplx_dir, 'common_head_verts.npz'))['smplx_idx']
        self.vidx = np.concatenate([body, head])
        nv = len(self.vidx)
        self.vmasks = {'all': np.ones(nv, bool), 'body': np.arange(nv) < len(body), 'head': np.arange(nv) >= len(body)}
        nj = len(JOINT_NAMES)
        self.jmasks = {'all': np.ones(nj, bool), 'body': ~np.isin(np.arange(nj), HEAD_IDX),
                       'head': np.isin(np.arange(nj), HEAD_IDX)}

    @torch.no_grad()
    def vertices(self, pose66, betas):
        """pose66 (B, 66) axis-angle, betas (B, <=200) -> posed vertices (B, 10475, 3) float64, meters."""
        s = self.smplx
        pose66, betas = np.asarray(pose66, np.float32), np.asarray(betas, np.float32)
        if betas.shape[1] < NUM_BETAS:
            betas = np.pad(betas, ((0, 0), (0, NUM_BETAS - betas.shape[1])))
        V = []
        for i in range(0, len(pose66), self.batch):
            p = torch.from_numpy(pose66[i:i + self.batch]).to(self.device)
            b = torch.from_numpy(betas[i:i + self.batch, :NUM_BETAS]).to(self.device)
            full = torch.cat([p, p.new_zeros(len(p), 165 - 66)], 1)       # + jaw, eyes, hands = 0
            v = lbs(b, full, s.v_template[None], s.shapedirs, s.posedirs, s.J_regressor, s.parents,
                    s.lbs_weights)[0]
            V.append(v.cpu().numpy())
        return np.concatenate(V).astype(np.float64)

    def points(self, params):
        """[(pose66, betas)] -> joints16 (B, 16, 3), root (B, 3), PVE verts (B, 7532, 3)."""
        V = self.vertices([p for p, _ in params], [b for _, b in params])
        return self.J16 @ V, self.J_root @ V, V[:, self.vidx]

    def evaluate(self, gt_params, pred_params):
        """Lists of (pose66, betas) -> {metric: (N,) mm}."""
        Jg, Rg, Vg = self.points(gt_params)
        Jp, Rp, Vp = self.points(pred_params)
        res = {k: np.zeros(len(gt_params)) for k in METRICS}
        for i in range(len(gt_params)):
            Ja, Va = rigid_align(Jp[i], Jg[i]), rigid_align(Vp[i], Vg[i])
            Jr = Jp[i] - Rp[i] + Rg[i]                                     # root aligned
            Vr = Vp[i] - Rp[i] + Rg[i]
            for g in ('all', 'body', 'head'):
                res[f'mpjpe_{g}'][i] = point_error(Jr, Jg[i], self.jmasks[g])
                res[f'pa_mpjpe_{g}'][i] = point_error(Ja, Jg[i], self.jmasks[g])
                res[f'pve_{g}'][i] = point_error(Vr, Vg[i], self.vmasks[g])
                res[f'pa_pve_{g}'][i] = point_error(Va, Vg[i], self.vmasks[g])
        return res
