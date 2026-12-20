from typing import Optional

import torch
import torch.nn as nn
from pytorch3d.transforms import axis_angle_to_matrix


class Keypoint2DLoss(nn.Module):

    def __init__(self, loss_type: str = 'l1'):
        """
        2D keypoint loss module.
        Args:
            loss_type (str): Choose between l1 and l2 losses.
        """
        super(Keypoint2DLoss, self).__init__()
        if loss_type == 'l1':
            self.loss_fn = nn.L1Loss(reduction='none')
        elif loss_type == 'l2':
            self.loss_fn = nn.MSELoss(reduction='none')
        else:
            raise NotImplementedError('Unsupported loss function')

    def forward(self, pred_keypoints_2d: torch.Tensor, gt_keypoints_2d: torch.Tensor, keep: Optional[torch.Tensor] = None, conf_thresh: float = 0.5) -> torch.Tensor:
        """
        Compute 2D reprojection loss on the keypoints.
        Args:
            pred_keypoints_2d (torch.Tensor): Tensor of shape [B, N, 2] containing projected 2D keypoints.
            gt_keypoints_2d (torch.Tensor): Tensor of shape [B, N, 3] containing the ground truth 2D keypoints and confidence.
            keep (torch.Tensor): Optional [N] bool mask of keypoints used in the loss.
            conf_thresh (float): Keypoints with confidence above this get weight 1, others 0.
        Returns:
            torch.Tensor: 2D keypoint loss.
        """
        valid = (gt_keypoints_2d[:, :, -1:] > conf_thresh).float()
        if keep is not None:
            valid = valid * keep.view(1, -1, 1).float()
        return (valid * self.loss_fn(pred_keypoints_2d, gt_keypoints_2d[:, :, :-1])).sum()


class Keypoint3DLoss(nn.Module):

    def __init__(self, loss_type: str = 'l1'):
        """
        3D keypoint loss module.
        Args:
            loss_type (str): Choose between l1 and l2 losses.
        """
        super(Keypoint3DLoss, self).__init__()
        if loss_type == 'l1':
            self.loss_fn = nn.L1Loss(reduction='none')
        elif loss_type == 'l2':
            self.loss_fn = nn.MSELoss(reduction='none')
        else:
            raise NotImplementedError('Unsupported loss function')

    def forward(self, pred_keypoints_3d: torch.Tensor, gt_keypoints_3d: torch.Tensor, pred_root: torch.Tensor, gt_root: torch.Tensor, keep: Optional[torch.Tensor] = None):
        """
        Compute root-relative 3D keypoint loss.
        Args:
            pred_keypoints_3d (torch.Tensor): Tensor of shape [B, N, 3] containing the predicted 3D keypoints.
            gt_keypoints_3d (torch.Tensor): Tensor of shape [B, N, 3] containing the ground truth 3D keypoints.
            pred_root (torch.Tensor): [B, 1, 3] root (pelvis) of the prediction.
            gt_root (torch.Tensor): [B, 1, 3] root (pelvis) of the ground truth.
            keep (torch.Tensor): Optional [N] bool mask of keypoints used in the loss.
        Returns:
            torch.Tensor: 3D keypoint loss.
        """
        loss = self.loss_fn(pred_keypoints_3d - pred_root, gt_keypoints_3d - gt_root)
        if keep is not None:
            loss = loss * keep.view(1, -1, 1).float()
        return loss.sum()


class BodyParameterLoss(nn.Module):
    def __init__(self):
        """
        SMPL parameter loss module.
        """
        super(BodyParameterLoss, self).__init__()
        self.loss_fn = nn.MSELoss(reduction='sum')

    def smooth_bounded_exp_loss(self, param, threshold=0.5, scale_in=1.0, scale_out=5.0):
        abs_param = torch.abs(param)
        inside = scale_in * abs_param ** 2
        excess = torch.relu(abs_param - threshold)
        outside = torch.exp(scale_out * excess) - 1
        return torch.where(abs_param <= threshold, inside, outside)


    def forward(self, pred_param: torch.Tensor, gt_param: torch.Tensor):
        """
        Compute SMPL parameter loss.
        Args:
            pred_param (torch.Tensor): Tensor of shape [B, S, ...] containing the predicted parameters (body pose / global orientation / betas)
            gt_param (torch.Tensor): Tensor of shape [B, S, ...] containing the ground truth SMPL parameters.
        Returns:
            torch.Tensor: L2 parameter loss loss.
        """

        pd_pose =  gt_param['has_body'].reshape(-1,1,1,1) * pred_param['body_pose'] 
        pd_ori_pose = gt_param['has_body'].reshape(-1,1,1,1 ) * pred_param['global_pose']

        pd_shape =  pred_param['shape'] # gt_param['has_body'].reshape(-1,1) * pred_param['shape']

        gt_pose = gt_param['has_body'].reshape(-1,1,1,1) *  axis_angle_to_matrix(gt_param['body_pose'])
        gt_ori_pose =  gt_param['has_body'].reshape(-1,1 ,1,1) *  axis_angle_to_matrix(gt_param['global_pose'][:,None])
        
        gt_shape =   gt_param['shape'] # gt_param['has_body'].reshape(-1,1) * gt_param['shape']

        loss_pose =  self.loss_fn(pd_pose, gt_pose)
        loss_shape = self.loss_fn(pd_shape, gt_shape)  
        # HSMR loss weight  ; {'kp3d': 0.05, 'kp2d': 0.01, 'prior': 0.0, 'poses_orient': 0.002, 'poses_body': 0.001, 'betas': 0.0005}

        # Hand pose and expression are fixed in SMPLXBody, so they have no loss.
        loss_all =  loss_pose + loss_shape * 0.5  # loss_ori_pose * 2

        return loss_all * 0.001
