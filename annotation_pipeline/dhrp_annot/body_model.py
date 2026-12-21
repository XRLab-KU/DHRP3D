"""SMPL-X body: 21 body joints and 200 betas, hands, jaw, eyes and expression at rest; the 16 DHRP joints come from a vertex regressor."""
import numpy as np
import smplx
import torch

from .skeleton import REGRESSOR_ROWS

NUM_BETAS = 200


class BodyModel(torch.nn.Module):
    def __init__(self, model_path, regressor_path):
        super().__init__()
        self.smplx = smplx.SMPLX(str(model_path), gender='neutral', use_pca=False, num_betas=NUM_BETAS, flat_hand_mean=True, batch_size=1)
        self.smplx.requires_grad_(False)
        self.faces = self.smplx.faces.astype(np.int64)
        coco = np.load(regressor_path)   # (17, 10475)
        neck = self.smplx.J_regressor[12].cpu().numpy()
        self.register_buffer('regressor', torch.tensor(np.vstack([coco, neck])[REGRESSOR_ROWS], dtype=torch.float32))

    def forward(self, pose, shape):
        """pose (1, 66): root orientation + 21 body joints, axis-angle; shape (1, 200) -> vertices (10475, 3), joints (16, 3) in m,
        without the translation."""
        verts = self.smplx(betas=shape, body_pose=pose[:, 3:], global_orient=pose[:, :3]).vertices[0]
        return verts, self.regressor @ verts

    @torch.no_grad()
    def numpy(self, pose, shape):
        """The same for (66,) and (200,) arrays, as arrays."""
        dev = self.regressor.device
        return [x.cpu().numpy() for x in self(torch.as_tensor(pose, dtype=torch.float32, device=dev)[None], torch.as_tensor(shape, dtype=torch.float32, device=dev)[None])]
