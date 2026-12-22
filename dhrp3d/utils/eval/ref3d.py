"""DHRP3D 3D reference subsets (DARwIn-OP, HRP-RV3; paper Table 7): dataset constants, GT and prediction loading.

GT: <data_root>/<robot>/<seq>/gt_jnt3d_world.json (opose16, world, cm), rotated into the camera by the Extrinsic R of
cam_pose_<cam>.json; the camera T is dropped (cancelled by the hip-center alignment of S-MPJPE).
Predictions: <pred_dir>/<seq>/video_<cam>_pred.json or video_<cam>.json (annotations with img and smplx);
img <k> = GT frame k - 1; annotations with valid / ann_valid false are skipped.
"""
import json
import os.path as osp

import cv2
import numpy as np
from tqdm import tqdm

from dhrp3d.utils.eval.metrics import rigid_align, rigid_transform_3D, smplx_params

# robot -> cameras, sequences, height (mm; height-normalized average), evaluated joints ('all' 16 | 'body' 12)
ROBOTS = {
    'DARwIn-OP': dict(cams=['Hik_1', 'Hik_2', 'Hik_3', 'USB_Sync_Left', 'USB_Sync_Right'], seqs=['seq1', 'seq2'],
                      height_mm=360, joints='all'),
    'HRP-RV3': dict(cams=[f'V{i}' for i in range(1, 11)], seqs=['seq1', 'seq2'], height_mm=1150, joints='body'),
}
PRED_SUFFIXES = ('_pred.json', '.json')
R_HIP, L_HIP = 8, 11
JOINTS = {'all': list(range(16)), 'body': list(range(2, 14))}   # body: without Nose, Neck, REye, LEye


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def load_gt(robot_dir, seq, cam):
    """-> (F, 16, 3) meters, camera axes."""
    S = load_json(osp.join(robot_dir, seq, 'gt_jnt3d_world.json'))['Set']
    J = np.array([s['J'] for s in S], np.float64)[..., :3] * 0.01
    E = load_json(osp.join(robot_dir, seq, f'cam_pose_{cam}.json'))['Extrinsic']
    R = np.array([e['R'] for e in E], np.float64).reshape(-1, 3, 3)
    return np.einsum('fij,fkj->fki', R, J)


def infer_video(m, video, name, batch, max_frames=None, desc=None):
    """DHRP3D pipeline m on every frame of one video -> annotations (img = <name>/<frame + 1>), as video_infer.py.
    desc: label of the tqdm progress bar (frames)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise IOError(f'cannot open {video}')
    annots, n_max = [], max_frames or int(1e12)
    bar = tqdm(total=min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), n_max), desc=desc, unit='frame', dynamic_ncols=True)
    while len(annots) < n_max:
        frames = []
        while len(frames) < min(batch, n_max - len(annots)):
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        if not frames:
            break
        for f, det in zip(frames, m.detect(frames)):
            i = len(annots)
            annots.append(m.process(f, det, f'{name}/{i + 1}', frame=i)[0])
        bar.update(len(frames))
    bar.close()
    cap.release()
    return annots


def load_pred(pred_dir, seq, cam):
    """-> frames (N,) GT frame indices, [(pose66, betas)] of the valid smplx annotations."""
    base = osp.join(pred_dir, seq, f'video_{cam}')
    path = next((base + s for s in PRED_SUFFIXES if osp.isfile(base + s)), None)
    if path is None:
        raise SystemExit(f'no prediction: {base}[{"|".join(PRED_SUFFIXES)}]')
    anns = [a for a in load_json(path)['annotations']
            if 'smplx' in a and a.get('valid', a.get('ann_valid', True))]
    frames = np.array([int(osp.splitext(osp.basename(a['img']))[0]) - 1 for a in anns], int)
    return frames, [smplx_params(a['smplx']) for a in anns]


def evaluate(P, G, joints):
    """P, G (N, 16, 3) m, same frames of one sequence -> s, s_mpjpe (N,) mm, pa_mpjpe (N,) mm.
    S-MPJPE: s = mean Procrustes scale over the frames; s * P, per-frame hip-center alignment, no rotation.
    PA-MPJPE: per-frame Procrustes (rotation, translation, scale). Both on the joints of `joints`."""
    idx = JOINTS[joints]
    s = float(np.mean([rigid_transform_3D(p[idx], g[idx])[0] for p, g in zip(P, G)]))
    hp, hg = 0.5 * (P[:, R_HIP] + P[:, L_HIP]), 0.5 * (G[:, R_HIP] + G[:, L_HIP])
    Js = s * (P - hp[:, None]) + hg[:, None]
    Jpa = np.stack([rigid_align(p[idx], g[idx]) for p, g in zip(P, G)])
    return dict(s=s, s_mpjpe=np.linalg.norm(Js[:, idx] - G[:, idx], axis=-1).mean(1) * 1000,
                pa_mpjpe=np.linalg.norm(Jpa - G[:, idx], axis=-1).mean(1) * 1000)
