"""The 16 joints of DHRP3D (OpenPose COCO-18 order without the ears) and their mapping from COCO-17. The data.yaml given
to Ultralytics (kpt_shape, flip_idx, kpt_oks_sigmas) is generated from here."""
import numpy as np

JOINT_NAMES = ['nose', 'neck',
               'right_shoulder', 'right_elbow', 'right_wrist',
               'left_shoulder', 'left_elbow', 'left_wrist',
               'right_hip', 'right_knee', 'right_ankle',
               'left_hip', 'left_knee', 'left_ankle',
               'right_eye', 'left_eye']
# the same joints as named in the DHRP3D jsons
JSON_NAMES = ['Nose', 'Neck', 'RShoulder', 'RElbow', 'RWrist', 'LShoulder', 'LElbow', 'LWrist',
              'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'REye', 'LEye']
NUM_JOINTS = len(JOINT_NAMES)
KPT_SHAPE = [NUM_JOINTS, 3]

# joint i of the flipped image is joint FLIP_IDX[i] of the original
FLIP_IDX = [0, 1, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10, 15, 14]

# COCO OKS sigmas, neck = shoulder
SIGMAS = [.026, .079, .079, .072, .062, .079, .072, .062, .107, .087, .089, .107, .087, .089, .025, .025]

# COCO-17 index of each joint; a tuple is the mean of these joints (neck = both shoulders)
FROM_COCO17 = [0, (5, 6), 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1]


def from_coco17(kpts):
    """COCO-17 [17, 3] (x, y, v) -> [16, 3]. The neck is labeled only if both shoulders are (v = the smaller of the two),
    otherwise it is (0, 0, 0)."""
    kpts = np.asarray(kpts, np.float64).reshape(17, 3)
    out = np.zeros((NUM_JOINTS, 3), np.float64)
    for i, src in enumerate(FROM_COCO17):
        if isinstance(src, tuple):
            v = kpts[list(src), 2].min()
            if v > 0:
                out[i, :2] = kpts[list(src), :2].mean(0)
                out[i, 2] = v
        else:
            out[i] = kpts[src]
    return out
