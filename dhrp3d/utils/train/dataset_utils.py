"""
Parts of the code are taken or adapted from
https://github.com/mkocabas/EpipolarPose/blob/master/lib/utils/img_utils.py
"""
import numpy as np
import random
import cv2
from typing import List, Dict, Tuple


# default augmentation params, used when cfg.DATASET.augment (or one of its keys) is missing
DEFAULT_AUG = {
    'flip_rate': 0.5,
    'rot_rate': 0.5,
    'scale_range': [0.7, 1.3],
    'trans_range': [-0.02, 0.02],
    'rot_range': [-60, 60],
    'color_range': [0.8, 1.2],
    'extreme_crop_rate': 0.0,
}

# PEAR extreme crop (EXTREME_CROP_AUG_LEVEL 1 = extreme_cropping_aggressive), reproduced as it actually behaves.
# PEAR feeds robot keypoints (OpenPose-18 order) to crop functions written for the HMR2 44-joint layout, so the
# joints it keeps differ from the function names. The lists below are those kept joints in COCO-17 + neck order.
_PEAR_FULL_BODY = [6, 8, 10, 5, 7, 9, 16, 11, 15, 2]   # all visible -> full-body table
_PEAR_UPPER_HIDDEN = [16, 11, 15, 2]                   # none visible ...
_PEAR_UPPER_VISIBLE = [0, 17, 1]                       # ... and >= 2 visible -> upper-body table
_PEAR_CROPS = {  # PEAR function name: (kept joints, box rescale on top of 1.2)
    'hips':      ([0, 1, 5, 6, 7, 8, 9, 10, 12, 13, 14, 17], 1.1),  # actually head to knees
    'shoulders': ([0, 1, 5, 6, 17], 1.2),                          # head + shoulders
    'head':      ([0, 1, 5, 6, 17], 1.3),                          # head + shoulders
    'torso':     ([5, 6, 12, 13, 14, 17], 1.1),                    # neck to knees
    'rightarm':  ([6, 8, 10], 1.1),
    'leftarm':   ([5, 7, 9], 1.1),
    'legs':      ([2, 11, 12, 13, 14, 15, 16], 1.1),               # right eye to ankles (almost full body)
    'rightleg':  ([11, 14, 16], 1.1),                              # left hip + right knee/ankle
    'leftleg':   ([2, 13, 15], 1.1),                               # right eye to left knee/ankle
}
_PEAR_FULL_BODY_P = [(0.2, 'hips'), (0.3, 'shoulders'), (0.4, 'head'), (0.5, 'torso'), (0.6, 'rightarm'),
                     (0.7, 'leftarm'), (0.8, 'legs'), (0.9, 'rightleg'), (1.0, 'leftleg')]
_PEAR_UPPER_BODY_P = [(0.2, 'shoulders'), (0.4, 'head'), (0.6, 'torso'), (0.8, 'rightarm'), (1.0, 'leftarm')]


def extreme_crop_pear(center_x: float, center_y: float, width: float, height: float, keypoints_2d: np.array) -> Tuple:
    """PEAR extreme crop. keypoints_2d: [18, 3] COCO-17 + neck in original image pixels (conf > 0 = visible).
    Returns a square box (center_x, center_y, size, size)."""
    vis = keypoints_2d[:, 2] > 0
    if vis[_PEAR_FULL_BODY].all():
        table = _PEAR_FULL_BODY_P
    elif not vis[_PEAR_UPPER_HIDDEN].any() and vis[_PEAR_UPPER_VISIBLE].sum() >= 2:
        table = _PEAR_UPPER_BODY_P
    else:
        table = None
    if table is not None:
        p = random.random()
        keep, rescale = _PEAR_CROPS[next(name for thresh, name in table if p < thresh)]
        kp = keypoints_2d[keep]
        if kp[:, 2].sum() > 1:
            valid = kp[kp[:, 2] > 0, :2]
            lo, hi = valid.min(axis=0), valid.max(axis=0)
            center_x, center_y = (lo + hi) / 2
            width, height = (hi - lo) * 1.2 * rescale
    size = max(width, height)
    return center_x, center_y, size, size


def _sample_clipped_normal(lo: float, hi: float, center: float, n_sigma: float) -> float:
    """Normal sample clipped at +-n_sigma, mapped so that -n_sigma -> lo, 0 -> center, +n_sigma -> hi."""
    n = np.clip(np.random.randn(), -n_sigma, n_sigma) / n_sigma
    return center + n * (hi - center) if n > 0 else center + n * (center - lo)

def do_augmentation(aug_cfg=None) -> Tuple:
    """
    Compute random augmentation parameters.
    Args:
        aug_cfg (dict): cfg.DATASET.augment; missing keys fall back to DEFAULT_AUG.
    Returns:
        scale (float): Box rescaling factor.
        rot (float): Random image rotation.
        do_flip (bool): Whether to flip image or not.
        color_scale (List): Color rescaling factor
        tx (float): Random translation along the x axis.
        ty (float): Random translation along the y axis. 
    """


    aug_cfg = aug_cfg or {}
    get = lambda k: aug_cfg.get(k, DEFAULT_AUG[k])
    t_lo, t_hi = get('trans_range')
    s_lo, s_hi = get('scale_range')
    r_lo, r_hi = get('rot_range')
    c_lo, c_hi = get('color_range')

    # scale/trans: clipped at +-1 sigma, rot: clipped at +-2 sigma (same shape as the original HMR2 aug)
    tx = _sample_clipped_normal(t_lo, t_hi, 0.0, 1.0)
    ty = _sample_clipped_normal(t_lo, t_hi, 0.0, 1.0)
    scale = _sample_clipped_normal(s_lo, s_hi, 1.0, 1.0)
    rot = _sample_clipped_normal(r_lo, r_hi, 0.0, 2.0) if random.random() <= get('rot_rate') else 0
    do_flip = random.random() < get('flip_rate')
    color_scale = [random.uniform(c_lo, c_hi) for _ in range(3)]
    do_extreme_crop = random.random() < get('extreme_crop_rate')
    return scale, rot, do_flip, color_scale, tx, ty, do_extreme_crop

def rotate_2d(pt_2d: np.array, rot_rad: float) -> np.array:
    """
    Rotate a 2D point on the x-y plane.
    Args:
        pt_2d (np.array): Input 2D point with shape (2,).
        rot_rad (float): Rotation angle
    Returns:
        np.array: Rotated 2D point.
    """
    x = pt_2d[0]
    y = pt_2d[1]
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)
    xx = x * cs - y * sn
    yy = x * sn + y * cs
    return np.array([xx, yy], dtype=np.float32)


def gen_trans_from_patch_cv(c_x: float, c_y: float,
                            src_width: float, src_height: float,
                            dst_width: float, dst_height: float,
                            scale: float, rot: float) -> np.array:
    """
    Create transformation matrix for the bounding box crop.
    Args:
        c_x (float): Bounding box center x coordinate in the original image.
        c_y (float): Bounding box center y coordinate in the original image.
        src_width (float): Bounding box width.
        src_height (float): Bounding box height.
        dst_width (float): Output box width.
        dst_height (float): Output box height.
        scale (float): Rescaling factor for the bounding box (augmentation).
        rot (float): Random rotation applied to the box.
    Returns:
        trans (np.array): Target geometric transformation.
    """
    # augment size with scale
    src_w = src_width * scale
    src_h = src_height * scale
    src_center = np.zeros(2)
    src_center[0] = c_x
    src_center[1] = c_y
    # augment rotation
    rot_rad = np.pi * rot / 180
    src_downdir = rotate_2d(np.array([0, src_h * 0.5], dtype=np.float32), rot_rad)
    src_rightdir = rotate_2d(np.array([src_w * 0.5, 0], dtype=np.float32), rot_rad)

    dst_w = dst_width
    dst_h = dst_height
    dst_center = np.array([dst_w * 0.5, dst_h * 0.5], dtype=np.float32)
    dst_downdir = np.array([0, dst_h * 0.5], dtype=np.float32)
    dst_rightdir = np.array([dst_w * 0.5, 0], dtype=np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = src_center
    src[1, :] = src_center + src_downdir
    src[2, :] = src_center + src_rightdir

    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0, :] = dst_center
    dst[1, :] = dst_center + dst_downdir
    dst[2, :] = dst_center + dst_rightdir

    trans = cv2.getAffineTransform(np.float32(src), np.float32(dst))

    return trans


def trans_point2d(pt_2d: np.array, trans: np.array):
    """
    Transform a 2D point using translation matrix trans.
    Args:
        pt_2d (np.array): Input 2D point with shape (2,).
        trans (np.array): Transformation matrix.
    Returns:
        np.array: Transformed 2D point.
    """
    src_pt = np.array([pt_2d[0], pt_2d[1], 1.]).T
    dst_pt = np.dot(trans, src_pt)
    return dst_pt[0:2]

def generate_image_patch_cv2(img: np.array, c_x: float, c_y: float,
                             bb_width: float, bb_height: float,
                             patch_width: float, patch_height: float,
                             do_flip: bool, scale: float, rot: float,
                             border_mode=cv2.BORDER_CONSTANT, border_value=0) -> Tuple[np.array, np.array]:
    """
    Crop the input image and return the crop and the corresponding transformation matrix.
    Args:
        img (np.array): Input image of shape (H, W, 3)
        c_x (float): Bounding box center x coordinate in the original image.
        c_y (float): Bounding box center y coordinate in the original image.
        bb_width (float): Bounding box width.
        bb_height (float): Bounding box height.
        patch_width (float): Output box width.
        patch_height (float): Output box height.
        do_flip (bool): Whether to flip image or not.
        scale (float): Rescaling factor for the bounding box (augmentation).
        rot (float): Random rotation applied to the box.
    Returns:
        img_patch (np.array): Cropped image patch of shape (patch_height, patch_height, 3)
        trans (np.array): Transformation matrix.
    """

    img_height, img_width, img_channels = img.shape
    if do_flip:
        img = img[:, ::-1, :]
        c_x = img_width - c_x - 1
    org_trans = gen_trans_from_patch_cv(c_x, c_y, bb_width, bb_height, bb_width, bb_height, 1.0, 0)

    trans = gen_trans_from_patch_cv(c_x, c_y, bb_width, bb_height, patch_width, patch_height, scale, rot)

    img_patch = cv2.warpAffine(img, trans, (int(patch_width), int(patch_height)), 
                        flags=cv2.INTER_LINEAR,  # 1
                        borderMode=border_mode, # 0
                        borderValue=border_value, # 0
                )
    # Force borderValue=cv2.BORDER_CONSTANT for alpha channel 
    if (img.shape[2] == 4) and (border_mode != cv2.BORDER_CONSTANT):
        img_patch[:,:,3] = cv2.warpAffine(img[:,:,3], trans, (int(patch_width), int(patch_height)), 
                                            flags=cv2.INTER_LINEAR, 
                                            borderMode=cv2.BORDER_CONSTANT,
                        )

    return img_patch, trans


def convert_cvimg_to_tensor(cvimg: np.array):
    """
    Convert image from HWC to CHW format.
    Args:
        cvimg (np.array): Image of shape (H, W, 3) as loaded by OpenCV.
    Returns:
        np.array: Output image of shape (3, H, W).
    """
    # from h,w,c(OpenCV) to c,h,w
    img = cvimg.copy()
    img = np.transpose(img, (2, 0, 1))
    # from int to float
    img = img.astype(np.float32)
    return img


def fliplr_params(smpl_params: Dict) -> Tuple[Dict, Dict]:
    """
    Flip SMPL parameters when flipping the image.
    Args:
        smpl_params (Dict): SMPL parameter annotations.
        has_smpl_params (Dict): Whether SMPL annotations are valid.
    Returns:
        Dict, Dict: Flipped SMPL parameters and valid flags.
    """
    global_orient = smpl_params['global_orient'].copy()
    body_pose = smpl_params['body_pose'].copy()
    betas = smpl_params['betas'].copy()

    body_pose_permutation = [6, 7, 8, 3, 4, 5, 9, 10, 11, 15, 16, 17, 12, 13,
                             14 ,18, 19, 20, 24, 25, 26, 21, 22, 23, 27, 28, 29, 33,
                             34, 35, 30, 31, 32, 36, 37, 38, 42, 43, 44, 39, 40, 41,
                             45, 46, 47, 51, 52, 53, 48, 49, 50, 57, 58, 59, 54, 55,
                             56, 63, 64, 65, 60, 61, 62]            # 69, 70, 71, 66, 67, 68          #  丢掉  
    
    body_pose_permutation = body_pose_permutation[:len(body_pose)]
    body_pose_permutation = [i-3 for i in body_pose_permutation]

    body_pose = body_pose[body_pose_permutation]

    global_orient[1::3] *= -1
    global_orient[2::3] *= -1
    body_pose[1::3] *= -1
    body_pose[2::3] *= -1

    return {'global_orient': global_orient.astype(np.float32),
            'body_pose': body_pose.astype(np.float32),
            'betas': betas.astype(np.float32)}


def fliplr_keypoints(joints: np.array, width: float, flip_permutation: List[int]) -> np.array:
    """
    Flip 2D or 3D keypoints.
    Args:
        joints (np.array): Array of shape (N, 3) or (N, 4) containing 2D or 3D keypoint locations and confidence.
        flip_permutation (List): Permutation to apply after flipping.
    Returns:
        np.array: Flipped 2D or 3D keypoints with shape (N, 3) or (N, 4) respectively.
    """
    joints = joints.copy()
    # Flip horizontal
    joints[:, 0] = width - joints[:, 0] - 1
    joints = joints[flip_permutation, :]

    return joints

def rot_aa(aa: np.array, rot: float) -> np.array:
    """
    Rotate axis angle parameters.
    Args:
        aa (np.array): Axis-angle vector of shape (3,).
        rot (np.array): Rotation angle in degrees.
    Returns:
        np.array: Rotated axis-angle vector.
    """
    # pose parameters
    R = np.array([[np.cos(np.deg2rad(-rot)), -np.sin(np.deg2rad(-rot)), 0],
                  [np.sin(np.deg2rad(-rot)), np.cos(np.deg2rad(-rot)), 0],
                  [0, 0, 1]])
    # find the rotation of the body in camera frame
    per_rdg, _ = cv2.Rodrigues(aa)
    # apply the global rotation to the global orientation
    resrot, _ = cv2.Rodrigues(np.dot(R,per_rdg))
    aa = (resrot.T)[0]
    return aa.astype(np.float32)

def smpl_param_processing(smpl_params: Dict, rot: float, do_flip: bool) -> Tuple[Dict, Dict]:
    """
    Apply random augmentations to the SMPL parameters.
    Args:
        smpl_params (Dict): SMPL parameter annotations.
        has_smpl_params (Dict): Whether SMPL annotations are valid.
        rot (float): Random rotation applied to the keypoints.
        do_flip (bool): Whether to flip keypoints or not.
    Returns:
        Dict, Dict: Transformed SMPL parameters and valid flags.
    """
    if do_flip:
        smpl_params = fliplr_params(smpl_params)
    smpl_params['global_orient'] = rot_aa(smpl_params['global_orient'], rot)
    return smpl_params



def get_example(img_path: str, center_x: float, center_y: float,
                width: float, height: float,
                keypoints_2d: np.array,
                smpl_params: Dict,
                flip_kp_permutation: List[int],
                patch_width: int, patch_height: int,
                mean: np.array, std: np.array,
                do_augment: bool,
                is_bgr: bool = True,
                border_mode: int = cv2.BORDER_CONSTANT,
                return_trans: bool = False,
                aug_cfg=None) -> Tuple:
    """
    Get an example from the dataset and (possibly) apply random augmentations.
    Args:
        img_path (str): Image filename
        center_x (float): Bounding box center x coordinate in the original image.
        center_y (float): Bounding box center y coordinate in the original image.
        width (float): Bounding box width.
        height (float): Bounding box height.
        keypoints_2d (np.array): Array with shape (N,3) containing the 2D keypoints in the original image coordinates.
        smpl_params (Dict): SMPL parameter annotations.
        has_smpl_params (Dict): Whether SMPL annotations are valid.
        flip_kp_permutation (List): Permutation to apply to the keypoints after flipping.
        patch_width (float): Output box width.
        patch_height (float): Output box height.
        mean (np.array): Array of shape (3,) containing the mean for normalizing the input image.
        std (np.array): Array of shape (3,) containing the std for normalizing the input image.
        do_augment (bool): Whether to apply data augmentation or not.
        aug_cfg (dict): Augmentation params (cfg.DATASET.augment), see do_augmentation.
    Returns:
        return img_patch, keypoints_2d, smpl_params, img_size (, trans)
        img_patch (np.array): Cropped image patch of shape (3, patch_height, patch_height)
        keypoints_2d (np.array): Array with shape (N,3) containing the transformed 2D keypoints.
        smpl_params (Dict): Transformed SMPL parameters.
        has_smpl_params (Dict): Valid flag for transformed SMPL parameters.
        img_size (np.array): Image size of the original image.
        """
    if isinstance(img_path, str):
        # 1. load image
        cvimg = cv2.imread(img_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if not isinstance(cvimg, np.ndarray):
            raise IOError("Fail to read %s" % img_path)
    elif isinstance(img_path, np.ndarray):
        cvimg = img_path
    else:
        raise TypeError('img_path must be either a string or a numpy array')
    img_height, img_width, img_channels = cvimg.shape

    img_size = np.array([img_height, img_width])

    # 2. get augmentation params
    if do_augment:
        scale, rot, do_flip, color_scale, tx, ty, do_extreme_crop = do_augmentation(aug_cfg)
    else:
        scale, rot, do_flip, color_scale, tx, ty, do_extreme_crop = 1.0, 0, False, [1.0, 1.0, 1.0], 0., 0., False

    if do_extreme_crop:
        center_x1, center_y1, width1, height1 = extreme_crop_pear(center_x, center_y, width, height, keypoints_2d)
        if width1 >= 4 and height1 >= 4:  # PEAR: skip boxes smaller than 4 px
            center_x, center_y, width, height = center_x1, center_y1, width1, height1

    center_x += width * tx
    center_y += height * ty

    # 3. generate image patch
    img_patch_cv, trans = generate_image_patch_cv2(cvimg,
                                                    center_x, center_y,
                                                    width, height,
                                                    patch_width, patch_height,
                                                    do_flip, scale, rot, 
                                                    border_mode=border_mode)

    image = img_patch_cv.copy()
    if is_bgr:
        image = image[:, :, ::-1]
    img_patch_cv = image.copy()
    img_patch = convert_cvimg_to_tensor(image)


    smpl_params = smpl_param_processing(smpl_params, rot, do_flip)

    # apply normalization
    for n_c in range(min(img_channels, 3)):
        img_patch[n_c, :, :] = np.clip(img_patch[n_c, :, :] * color_scale[n_c], 0, 255)
        if mean is not None and std is not None: # 后处理 加均值 除以标准差
            img_patch[n_c, :, :] = (img_patch[n_c, :, :] - mean[n_c]) / std[n_c]
    if do_flip:
        keypoints_2d = fliplr_keypoints(keypoints_2d, img_width, flip_kp_permutation)

    for n_jt in range(len(keypoints_2d)):
        keypoints_2d[n_jt, 0:2] = trans_point2d(keypoints_2d[n_jt, 0:2], trans)
    # keypoints pushed out of the patch by augmentation keep their conf (same as PEAR): still supervised in the 2D loss
    keypoints_2d[:, :-1] = keypoints_2d[:, :-1] / patch_width  # normalize to [0, 1]

    if not return_trans:
        return img_patch, keypoints_2d, smpl_params, img_size
    else:
        return img_patch, keypoints_2d, smpl_params, img_size, trans
