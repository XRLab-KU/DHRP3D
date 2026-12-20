import os
import json

import numpy as np

from dhrp3d.utils.train.base_dataset import BaseDataset

BBOX_RESCALE = 1.2  # square crop: longer bbox side x 1.2 (same as PEAR training; inference uses 1.25)
SPLIT_JSON = {'train': 'train.json', 'valid': 'valid.json'}  # same split as PEAR
# robot 16 joints (OpenPose order) -> COCO-17 + neck (index 17); -1 = ears, not annotated
COCO_FROM_ROBOT = [0, 15, 14, -1, -1, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10, 1]


def parse_robot(ann):
    """Convert one robot annotation to the dict format BaseDataset expects.

    Robot JSON: bbox [x, y, w, h], smplx.pose (66 = global 3 + body 63), smplx.shape (200),
    smplx.smplx_kpts (16, 3) in OpenPose order.
    Hands, jaw, eyes and expression are not stored (fixed inside SMPLXBody).
    """
    x, y, w, h = ann['bbox']
    size = max(w, h) * BBOX_RESCALE
    sp = ann['smplx']
    pose = np.array(sp['pose'], dtype=np.float32)

    # 2D GT: smplx_kpts in COCO-17 + neck order; ears stay zero
    robot_kpts = np.array(sp['smplx_kpts'], dtype=np.float32)
    keypoints_2d = np.zeros((len(COCO_FROM_ROBOT), 3), dtype=np.float32)
    for coco_idx, robot_idx in enumerate(COCO_FROM_ROBOT):
        if robot_idx >= 0:
            keypoints_2d[coco_idx] = robot_kpts[robot_idx]

    return {
        'scale': np.array([size, size], dtype=np.float32),
        'center': np.array([x + w / 2, y + h / 2], dtype=np.float32),
        'smplx_params': {
            'global_pose': pose[:3],
            'body_pose': pose[3:].reshape(21, 3),
        },
        'id_params': {
            'smplx_shape': np.array(sp['shape'], dtype=np.float32),
        },
        'keypoints_2d': keypoints_2d,  # [18, 3] COCO-17 + neck, original image pixels
        'pose_valid': 1,
    }


class RobotDataset(BaseDataset):
    """Robot images with SMPL-X annotations.

    data_root/
        train.json, valid.json   annotations per split
        train/, test/            images (JSON 'img' is relative to data_root)
    """

    def __init__(self, cfg, split, data_root, ratio=1.0):
        super().__init__(cfg, split, data_root, ratio)
        self.datalist = self._load_datalist()
        print(f'[Robot/{split}] {len(self.datalist)} samples loaded. (ratio={ratio})')

    def _json_files(self):
        return [os.path.join(self.data_root, SPLIT_JSON[self.split])]

    def _load_datalist(self):
        datalist = []
        for jp in self._json_files():
            with open(jp, 'r', encoding='utf-8') as f:
                anns = json.load(f)['annotations']
            src = os.path.splitext(os.path.basename(jp))[0]
            for i, ann in enumerate(anns):
                if ann.get('ann_valid', True) is False:
                    continue
                datalist.append({
                    'img_path': os.path.join(self.data_root, ann['img']),
                    'image_name': ann['img'],
                    'id': f'{src}_{i}',
                    'annot': parse_robot(ann),
                })
        return self._apply_ratio(datalist)