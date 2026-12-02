"""PEAR (Humanoid repo) for one robot per image: box -> crop -> ViT-H + transformer head -> SMPL-X body + camera.

The model is built from the meta_cfg saved in the training checkpoint and loaded strictly (any missing, unexpected or
mis-shaped key stops), so the architecture always matches the weights (HEAD depth 6 for the DHRP checkpoints).

Crop = training crop (Humanoid dataset/base_dataset.py + dataset_utils.get_example without augmentation, with bbox):
a square of side max(w, h) * 1.25 centered on the top-1 box (robot_dataset.parse_robot), not clipped to the image, cv2.warpAffine INTER_LINEAR with black borders, RGB / 255; the model then normalizes with the
ImageNet mean / std and cuts 32 px off left and right.

Camera: the head predicts T for a fixed R = diag(-1, -1, 1) and a focal 24 on a 1024 px screen that covers the crop
square (training projection u = 512 + 12288 (X - tx) / tz, crop keypoints / 256). In the original image with OpenCV
axes (x right, y down) that is a standard pinhole camera:
    R = I, T = diag(-1, -1, 1) T_head, K = [[12 s, 0, cx], [0, 12 s, cy], [0, 0, 1]],
s = crop side, (cx, cy) = crop center, so uv = K (R X + T) / z (same as Humanoid inference_json.py).
"""
import os

import cv2
import numpy as np
import torch
import torchvision
from omegaconf import OmegaConf
from pytorch3d.transforms import matrix_to_axis_angle

from .head import SMPLXTransformerDecoderHead
from .smplx_body import SMPLXBody
from .vit import ViT

BBOX_RESCALE = 1.25
PATCH = 256
# COCO-17 + SMPL-X neck (index 17) -> DHRP opose16 (Nose, Neck, RSh, REl, RWr, LSh, LEl, LWr, RHip, RKnee, RAnkle,
# LHip, LKnee, LAnkle, REye, LEye)
COCO18_TO_DHRP16 = [0, 17, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1]
SMPLX_FILES = ['SMPLX_NEUTRAL.npz', 'J_regressor_coco_smplx.npy', 'SMPLX_to_J14.pkl', 'SMPL-X__FLAME_vertex_ids.npy',
               'MANO_SMPLX_vertex_ids.pkl', 'flame_l_eyelid.npy', 'flame_r_eyelid.npy',
               'mediapipe_landmark_embedding.npz', 'lbs_map_smplx_512.npy', 'smplx_uv.obj', 'smplx_faces.npy',
               os.path.join('uv_masks', 'uv_mask512_with_faceid_smplx.npy')]


def check_smplx_dir(d):
    missing = [f for f in SMPLX_FILES if not os.path.isfile(os.path.join(d, f))]
    if missing:
        raise SystemExit(f'SMPL-X assets missing in {os.path.abspath(d)}: {missing}')


def crop_square(box_xyxy):
    """Top-1 box (x0, y0, x1, y1) -> crop square (x, y, s, s): center of the box, side max(w, h) * 1.25."""
    x0, y0, x1, y1 = [float(v) for v in box_xyxy]
    s = max(x1 - x0, y1 - y0) * BBOX_RESCALE
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return np.array([cx - s / 2, cy - s / 2, s, s], np.float64)


def crop_patch(img_rgb, sq):
    """Square (x, y, s, s) of an RGB image -> PATCH x PATCH float32 patch (black outside the image).
    The 3-point affine of Humanoid gen_trans_from_patch_cv without augmentation is this scale + shift."""
    x, y, s, _ = sq
    a = PATCH / s
    trans = np.array([[a, 0, -x * a], [0, a, -y * a]], np.float32)
    return cv2.warpAffine(img_rgb, trans, (PATCH, PATCH), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)


class PEAR(torch.nn.Module):
    def __init__(self, ckpt, smplx_dir, device='cuda'):
        super().__init__()
        check_smplx_dir(smplx_dir)
        state = torch.load(ckpt, map_location='cpu', weights_only=False)  # training ckpt: backbone, head, meta_cfg
        cfg = state.get('meta_cfg')
        if cfg is None:
            raise SystemExit(f'{ckpt}: no meta_cfg (expected a Humanoid training checkpoint)')
        bb, hd = dict(cfg['BACKBONE']), dict(cfg['HEAD'])
        if not dict(cfg['DATASET']).get('use_bbox', True):
            raise SystemExit(f'{ckpt}: DATASET.use_bbox false (whole-image checkpoint); only with-bbox checkpoints '
                             f'(crop around the YOLO top-1 box) are supported')
        self.info = dict(ckpt=os.path.abspath(ckpt), epoch=state.get('epoch'), backbone_depth=bb['depth'],
                         embed_dim=bb['embed_dim'], head_depth=hd['depth'])
        print(f'pear: {ckpt} (epoch {state.get("epoch")}, ViT depth {bb["depth"]} dim {bb["embed_dim"]}, '
              f'head depth {hd["depth"]})')

        self.backbone = ViT(**bb)
        self.head = SMPLXTransformerDecoderHead(OmegaConf.create(hd), 1)
        for name, module in (('backbone', self.backbone), ('head', self.head)):
            sd, ck = module.state_dict(), state[name]
            bad = ([f'missing {k}' for k in sd if k not in ck] + [f'unexpected {k}' for k in ck if k not in sd] +
                   [f'shape {k}: model {tuple(sd[k].shape)} ckpt {tuple(ck[k].shape)}'
                    for k in sd if k in ck and sd[k].shape != ck[k].shape])
            if bad:
                raise SystemExit(f'{ckpt}: {name} does not match the model built from its meta_cfg: {bad[:10]}')
            module.load_state_dict(ck, strict=True)
        del state
        self.normalize = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.body = SMPLXBody(smplx_dir)
        self.device = torch.device(device)
        self.to(self.device).eval()

    @torch.no_grad()
    def forward_patch(self, patch):
        """[B, 3, 256, 256] RGB in [0, 1] -> head outputs (Humanoid Smplx_Pipeline.forward)."""
        x = self.normalize(patch)
        return self.head(self.backbone(x[:, :, :, 32:-32]))

    @torch.no_grad()
    def predict(self, img_rgb, box_xyxy):
        """One RGB image (H, W, 3 uint8) and its top-1 box -> numpy dict:
            crop_bbox [x, y, s, s]; R [3, 3], T [3], K [3, 3] (OpenCV, original image pixels);
            global_orient [3], body_pose [63] (axis-angle), betas [200];
            vertices [10475, 3], joints_3d [16, 3] in the camera frame; joints_2d [16, 2] pixels; faces [F, 3]."""
        sq = crop_square(box_xyxy)
        patch = torch.from_numpy(crop_patch(img_rgb, sq) / 255.).permute(2, 0, 1)[None].to(self.device)
        out = self.forward_patch(patch)
        bp = out['body_param']
        body = self.body(bp)
        verts = body['vertices'][0]                                     # [10475, 3] body frame
        joints = body['coco_joints'][0, COCO18_TO_DHRP16]               # [16, 3]

        flip = torch.diag(torch.tensor([-1., -1., 1.], device=verts.device))
        R = flip @ out['pd_cam'][0, :3, :3]                             # = I
        T = flip @ out['pd_cam'][0, :3, 3]
        s = float(sq[2])
        K = np.array([[12. * s, 0., sq[0] + s / 2], [0., 12. * s, sq[1] + s / 2], [0., 0., 1.]])
        verts_c = (verts @ R.T + T).cpu().numpy().astype(np.float64)
        joints_c = (joints @ R.T + T).cpu().numpy().astype(np.float64)
        p = joints_c @ K.T
        return dict(
            crop_bbox=sq, R=R.cpu().numpy().astype(np.float64), T=T.cpu().numpy().astype(np.float64), K=K,
            global_orient=matrix_to_axis_angle(bp['global_pose'][0]).reshape(-1).cpu().numpy(),
            body_pose=matrix_to_axis_angle(bp['body_pose'][0]).reshape(-1).cpu().numpy(),
            betas=bp['shape'][0].cpu().numpy(),
            vertices=verts_c, joints_3d=joints_c, joints_2d=p[:, :2] / p[:, 2:],
        )

    @property
    def faces(self):
        return self.body.smplx.faces_tensor.cpu().numpy()
