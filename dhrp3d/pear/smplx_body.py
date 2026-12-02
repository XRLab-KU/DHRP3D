import os
import torch
import numpy as np
import torch.nn as nn
from .smplx.SMPLX import SMPLX
from .smplx.lbs import lbs_wobeta, find_dynamic_lmk_idx_and_bcoords, blend_shapes, vertices2joints, vertices2landmarks
import time
from pytorch3d.transforms import matrix_to_rotation_6d, matrix_to_axis_angle, axis_angle_to_matrix, rotation_6d_to_matrix
class SMPLXBody(nn.Module):
    def __init__(self, smplx_assets_dir,
                       n_shape=300, n_exp=50, with_texture=False,
                       check_pose=True, use_pca=True, num_pca_comps=6, flat_hand_mean=False, uv_size= 512, with_laplacian=False):
        super().__init__()
        self.smplx = SMPLX(smplx_assets_dir, n_shape=n_shape, n_exp=n_exp, check_pose=check_pose, with_texture = with_texture, uv_size= uv_size, with_laplacian=with_laplacian)
        # Hand pose and expression are fixed: hands use the SMPL-X mean pose, expression is zero.
        smplx_npz = np.load(os.path.join(smplx_assets_dir, 'SMPLX_NEUTRAL.npz'), allow_pickle=True)
        self.register_buffer('left_hand_mean', torch.tensor(smplx_npz['hands_meanl'], dtype=torch.float32).reshape(15, 3))
        self.register_buffer('right_hand_mean', torch.tensor(smplx_npz['hands_meanr'], dtype=torch.float32).reshape(15, 3))
        # COCO-17 joints
        coco_regressor = np.load(os.path.join(smplx_assets_dir, 'J_regressor_coco_smplx.npy'))
        self.register_buffer('coco_regressor', torch.tensor(coco_regressor, dtype=torch.float32))  # [17, 10475]

    def forward(self, body_param_dict:dict):
        # body paramerters
        shape_params      = body_param_dict['shape']            # torch.Size([1, 200])
        global_pose       = body_param_dict['global_pose']      # torch.Size([1, 1, 3, 3])
        body_pose         = body_param_dict['body_pose']        # torch.Size([1, 21, 3, 3])
        jaw_pose          = body_param_dict.get('jaw_pose',None)         # torch.Size([1, 1, 3, 3])
        eye_pose          = body_param_dict.get('eye_pose',None)         # torch.Size([1, 2, 3, 3])
        joints_offset     = body_param_dict.get('joints_offset',None)
        batch_size = shape_params.shape[0]

        # Fixed: expression is zero and hands use the mean pose; inputs for these are ignored.
        expression_params = torch.zeros((batch_size, self.smplx.n_exp), device=shape_params.device)
        left_hand_pose    = self.left_hand_mean.expand(batch_size, -1, -1)
        right_hand_pose   = self.right_hand_mean.expand(batch_size, -1, -1)

        if global_pose is None:
            global_pose = torch.zeros((batch_size, 1, 3)).to(shape_params.device)
        if jaw_pose is None: 
            jaw_pose = torch.zeros((batch_size, 1, 3)).to(shape_params.device)
        if body_pose is None: 
            body_pose = torch.zeros((batch_size, 21, 3)).to(shape_params.device)
        if len(global_pose.shape) == 2: 
            global_pose = global_pose.unsqueeze(1)
        if len(jaw_pose.shape) == 2: 
            jaw_pose = jaw_pose.unsqueeze(1)

        if len(global_pose.shape) == 3:
            pose2rot = True
            jaw_pose = torch.zeros((batch_size, 1, 3)).to(shape_params.device)
            eye_pose = torch.zeros((batch_size, 2, 3)).to(shape_params.device)
        else:
            pose2rot = False
            jaw_pose = axis_angle_to_matrix(torch.zeros((batch_size, 1, 3)).to(shape_params.device))
            eye_pose = axis_angle_to_matrix(torch.zeros((batch_size, 2, 3)).to(shape_params.device))
            left_hand_pose = axis_angle_to_matrix(left_hand_pose)
            right_hand_pose = axis_angle_to_matrix(right_hand_pose)

        if shape_params.shape[-1] < self.smplx.n_shape:
            t_shape_params = torch.cat([shape_params, torch.zeros(shape_params.shape[0], self.smplx.n_shape - shape_params.shape[1]).to(shape_params.device)], dim=1)
        else:
            t_shape_params = shape_params[:, :self.smplx.n_shape] # torch.Size([1, 300])
        
        shape_components = torch.cat([t_shape_params, expression_params], dim=1)  # [1, 300+50]
        
        full_pose = torch.cat([global_pose,  # [B,1,3]
                               body_pose,  # [B,21,3]
                               jaw_pose,   # [B,1,3]
                               eye_pose, # [B,2,3]
                               left_hand_pose,  # [B,15,3]
                               right_hand_pose], dim=1) # # [B, 1+21+1+2+15+15, 3]
        
        template_vertices = self.smplx.v_template.unsqueeze(0).expand(batch_size, -1, -1)
        new_template_vertices = template_vertices + blend_shapes(shape_components, self.smplx.shapedirs) # [1,10475,3]
        tbody_joints = vertices2joints(self.smplx.J_regressor, new_template_vertices)

        if joints_offset is not None: 
            tbody_joints = tbody_joints + joints_offset # [B, 55, 3 ]   

        # new_template_vertices, tbody_joints = lbs(shape_components, torch.zeros_like(full_pose), template_vertices,
        #                                           self.smplx.shapedirs, self.smplx.posedirs,        # shapedirs[10475, 3, 20]
        #                                           self.smplx.J_regressor, self.smplx.parents,       # J_regressor([55, 10475])
        #                                           self.smplx.lbs_weights,joints_offset=joints_offset, dtype=self.smplx.dtype)   # template_vertices（10475x3）
        
        vertices, joints, J, ver_transform_mat, joint_transform_mat = lbs_wobeta( full_pose, new_template_vertices,#
                                            self.smplx.posedirs,       
                                            self.smplx.J_regressor, self.smplx.parents,       # J_regressor([55, 10475])
                                            self.smplx.lbs_weights,joints_offset=joints_offset, pose2rot = pose2rot , dtype=self.smplx.dtype)   # template_vertices（10475x3）
        # SMPL-X neck (joint 12) from LBS; taken here because joints[:, 12] is overwritten by the J14 regressor below
        lbs_neck = joints[:, [12]]  # [B,1,3]

        # head_vert = vertices[:, self.smplx.smplx2flame_ind]
        ret_dict = {}

        lmk_faces_idx = self.smplx.lmk_faces_idx.unsqueeze(dim=0).expand(batch_size, -1)
        lmk_bary_coords = self.smplx.lmk_bary_coords.unsqueeze(dim=0).expand(batch_size, -1, -1)
        dyn_lmk_faces_idx, dyn_lmk_bary_coords = (
                find_dynamic_lmk_idx_and_bcoords(
                    vertices, full_pose,
                    self.smplx.dynamic_lmk_faces_idx,
                    self.smplx.dynamic_lmk_bary_coords,
                    self.smplx.head_kin_chain)
            )#dyn_lmk_faces_idx([1, 17])
        lmk_faces_idx = torch.cat([lmk_faces_idx, dyn_lmk_faces_idx], 1)
        lmk_bary_coords = torch.cat([lmk_bary_coords, dyn_lmk_bary_coords], 1)
        landmarks = vertices2landmarks(vertices, self.smplx.faces_tensor,
                                       lmk_faces_idx,   #  faces_tensor([20908, 3])
                                       lmk_bary_coords)

        final_joint_set = [joints, landmarks]  # [1, 55, 3] [1, 68, 3]
        if hasattr(self.smplx, 'extra_joint_selector'):
            # Add any extra joints that might be needed，extra_joints([1, 22, 3])
            extra_joints = self.smplx.extra_joint_selector(vertices, self.smplx.faces_tensor)
            final_joint_set.append(extra_joints)  # [1, 22, 3]     
        # Create the final joint set  
        joints = torch.cat(final_joint_set, dim=1) # [1, 145, 3]      

        if self.smplx.use_joint_regressor:
            reg_joints = torch.einsum(
                'ji,bik->bjk', self.smplx.extra_joint_regressor, vertices)
            replace_idxs = torch.tensor([2,3,6,7,8,9,10,11,12,13],device=joints.device).long() # [2, 3, 4, ..., 145]
            joints[:, self.smplx.source_idxs[replace_idxs].long()] = ( 
                joints[:, self.smplx.source_idxs[replace_idxs].long()].detach() * 0.0 +
                reg_joints[:, self.smplx.target_idxs[replace_idxs].long()] * 1.0
            )


        # landmarks = torch.cat([landmarks[:, -17:], landmarks[:, :-17]], dim=1)

        # save predcition
        prediction = {  #  [B,10475,3]
            'vertices': vertices,
            'joints': joints,  # [B,145,3]
            'coco_joints': torch.cat([torch.einsum('jv,bvk->bjk', self.coco_regressor, vertices),
                                      lbs_neck], dim=1),  # [B,18,3] COCO-17 + SMPL-X neck
            'ver_transform_mat':ver_transform_mat, # transform matrix per vertex
        }

        ret_dict.update(prediction)
        
        return ret_dict
