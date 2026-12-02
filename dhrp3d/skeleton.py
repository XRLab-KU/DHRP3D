"""The 16-joint DHRP skeleton (opose16: OpenPose order without the ears) predicted by the model, and the header of
the DeepRobot-format annotation json (copied from DeepRobot_dataset2024_v3/test_set_robot_all.json)."""

JOINT_NAMES = ['Nose', 'Neck', 'RShoulder', 'RElbow', 'RWrist', 'LShoulder', 'LElbow', 'LWrist',
               'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'REye', 'LEye']
NUM_JOINTS = len(JOINT_NAMES)
BONES = [(1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
         (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (0, 14), (0, 15)]

DHRP_HEADER = {
    'joint_names': JOINT_NAMES,
    'joint_parents': [1, -1, 1, 2, 3, 1, 5, 6, 1, 8, 9, 1, 11, 12, 0, 0],
    'joint_sigma': [0.0395, 0.0395, 0.0395, 0.036, 0.031, 0.0395, 0.036, 0.031,
                    0.0535, 0.0435, 0.0445, 0.0535, 0.0435, 0.0445, 0.0395, 0.0395],
    'joint_k': [0.079, 0.079, 0.079, 0.072, 0.062, 0.079, 0.072, 0.062,
                0.107, 0.087, 0.089, 0.107, 0.087, 0.089, 0.079, 0.079],
    'num_classes': 11,
    'num_joints': NUM_JOINTS,
}


def side(i):
    """'L', 'R' or 'C' (center), for the colors of the drawings."""
    n = JOINT_NAMES[i]
    return 'L' if n.startswith('L') else 'R' if n.startswith('R') else 'C'
