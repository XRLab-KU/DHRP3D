import os
import sys
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from dhrp3d.utils.train.dataset_utils import get_example


def long_path(path):
    """Add \\\\?\\ prefix on Windows to support paths beyond MAX_PATH (260)."""
    if sys.platform == 'win32' and not path.startswith('\\\\?\\'):
        return '\\\\?\\' + os.path.abspath(path)
    return path

DEFAULT_MEAN = 255. * np.array([0., 0., 0.])
DEFAULT_STD = 255. * np.array([1., 1., 1.])
DEFAULT_IMG_SIZE = 256

# COCO-17 + neck (17) left/right swap for horizontal flip
FLIP_KEYPOINT_PERMUTATION = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17]


class BaseDataset(Dataset):
    """Base dataset with shared __getitem__ and build_tracking_info logic.

    Subclasses must populate self.datalist in __init__.
    Each element: {'img_path': str (absolute), 'annot': dict}
    """

    def __init__(self, cfg, split, data_root, ratio=1.0):
        self.cfg = cfg
        self.split = split
        self.data_root = data_root
        self.ratio = ratio
        self.datalist = []

    def _load_datalist(self):
        raise NotImplementedError

    def _apply_ratio(self, datalist):
        if self.ratio < 1.0:
            total = len(datalist)
            n = max(1, int(total * self.ratio))
            indices = np.linspace(0, total - 1, n).astype(int)
            datalist = [datalist[i] for i in indices]
        return datalist

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        data = self.datalist[idx]
        annot = data['annot']

        tracking_info = self.build_tracking_info(annot)

        img_path = data['img_path']
        image = np.array(Image.open(long_path(img_path)).convert('RGB'))

        if self.cfg.DATASET.get('use_bbox', True):
            # crop around the bbox (square, longer side x 1.2; see robot_dataset.parse_robot)
            bbox_size = annot['scale'].max()
            center_x, center_y = annot['center'][0], annot['center'][1]
        else:
            # whole image, padded to a square
            h, w = image.shape[:2]
            bbox_size = max(h, w)
            center_x, center_y = w / 2, h / 2

        smpl_params = {
            'global_orient': tracking_info['smplx_coeffs']['global_pose'].numpy(),
            'body_pose': tracking_info['smplx_coeffs']['body_pose'].reshape(-1).numpy(),
            'betas': tracking_info['smplx_coeffs']['shape'].numpy(),
        }

        aug_cfg = self.cfg.DATASET.get('augment', None) or {}
        do_augment = self.split == 'train' and aug_cfg.get('enable', True)

        img_patch, keypoints_2d, smpl_params, img_size, trans = get_example(
            image,
            center_x, center_y,
            bbox_size, bbox_size,
            annot['keypoints_2d'].copy(),
            smpl_params,
            FLIP_KEYPOINT_PERMUTATION,
            256, 256,
            DEFAULT_MEAN, DEFAULT_STD,
            do_augment=do_augment,
            is_bgr=False, return_trans=True,
            border_mode=0,
            aug_cfg=aug_cfg,
        )

        tracking_info['smplx_coeffs']['global_pose'] = torch.tensor(smpl_params['global_orient'])
        tracking_info['smplx_coeffs']['body_pose'] = torch.tensor(smpl_params['body_pose'].reshape(-1, 3))
        tracking_info['smplx_coeffs']['shape'] = torch.tensor(smpl_params['betas'])

        # keypoints
        tracking_info['coco_kp2d'] = torch.tensor(keypoints_2d, dtype=torch.float32)  # [18,3] COCO-17 + neck, crop coords in [0,1]

        # output
        tracking_info['smplx_image'] = torch.tensor(img_patch, dtype=torch.float32)  # [3,256,256] model input
        tracking_info['image_name'] = data.get('image_name', os.path.basename(img_path))
        tracking_info['img_path'] = img_path
        tracking_info['id'] = data['id']

        return tracking_info

    def build_tracking_info(self, annot):
        tracking_info = {}

        sp = annot['smplx_params']
        idp = annot['id_params']

        raw_shape = idp['smplx_shape']
        if len(raw_shape) >= 200:
            smplx_shape = raw_shape[:200].copy()
        else:
            smplx_shape = np.concatenate([raw_shape, np.zeros(200 - len(raw_shape), dtype=np.float32)])

        tracking_info['smplx_coeffs'] = {
            'global_pose': torch.tensor(sp['global_pose']),
            'body_pose': torch.tensor(sp['body_pose']),
            'shape': torch.tensor(smplx_shape),
            # +0.1 as PEAR: body pose loss x 1.21 (multiplies pred and GT before MSE); float32 so the loss stays float32
            'has_body': torch.tensor(int(annot['pose_valid']) + 0.1, dtype=torch.float32),
        }

        return tracking_info