"""The 16-joint DHRP skeleton, the json header, and the mapping to the 17 H36M joints that MotionBERT takes."""
import numpy as np

JOINT_NAMES = ['Nose', 'Neck', 'RShoulder', 'RElbow', 'RWrist', 'LShoulder', 'LElbow', 'LWrist',
               'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'REye', 'LEye']
NUM_JOINTS = len(JOINT_NAMES)
NOSE, NECK, RSHO, LSHO, RHIP, LHIP, REYE, LEYE = 0, 1, 2, 5, 8, 11, 14, 15

CORE = [NOSE, NECK, RSHO, LSHO, RHIP, LHIP]          # N_core of Eq. 13
BODY = list(range(14))                               # N_body of Eq. 13: all joints but the eyes
HEAD_KPTS = [NOSE, REYE, LEYE]                       # keypoints of the head refinement
V_JOINTS = [j for j in range(NUM_JOINTS) if j not in HEAD_KPTS]   # joints of Eq. 3 and Eq. 5: no nose, no eyes
LEGS = [8, 9, 10, 11, 12, 13]

BONES = [(1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (0, 14), (0, 15)]

# rows of [17 COCO joints of the SMPL-X joint regressor, SMPL-X neck] in DHRP order
REGRESSOR_ROWS = [0, 17, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1]

HEADER = {
    'joint_names': JOINT_NAMES,
    'joint_parents': [1, -1, 1, 2, 3, 1, 5, 6, 1, 8, 9, 1, 11, 12, 0, 0],
    'joint_sigma': [0.0395, 0.0395, 0.0395, 0.036, 0.031, 0.0395, 0.036, 0.031, 0.0535, 0.0435, 0.0445, 0.0535, 0.0435, 0.0445, 0.0395, 0.0395],
    'joint_k': [0.079, 0.079, 0.079, 0.072, 0.062, 0.079, 0.072, 0.062, 0.107, 0.087, 0.089, 0.107, 0.087, 0.089, 0.079, 0.079],
    'num_joints': NUM_JOINTS,
}


def to_h36m(kpts):
    """(16, 3) x, y, v in DHRP order -> (17, 3) in H36M order. Pelvis = mid hip, spine = mid of neck and pelvis; the head has
    no DHRP keypoint, so it copies the nose with v = 0."""
    k = np.asarray(kpts, dtype=np.float64)
    pelvis = (k[RHIP] + k[LHIP]) / 2
    pelvis[2] = k[RHIP, 2] * k[LHIP, 2]
    spine = (k[NECK] + pelvis) / 2
    spine[2] = k[NECK, 2] * pelvis[2]
    head = np.array([*k[NOSE, :2], 0.0])
    return np.stack([pelvis, *k[8:14], spine, k[NECK], k[NOSE], head, *k[5:8], *k[2:5]])
