# Derived from MotionBERT (https://github.com/Walter0807/MotionBERT), Apache License 2.0, see the LICENSE file in this folder.
#
# Changes for DHRP_Annot: only the inference path of the mesh model up to the SMPL pose is kept, on single frames. The 3D pose
# head, the shape branch and the SMPL layer are removed. Parameter names match the released checkpoint.
"""MotionBERT mesh model: SMPL pose from the 2D keypoints of one frame."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import matrix_to_axis_angle, rot6d_to_matrix
from ..skeleton import to_h36m
from ..weights import load_weights

DIM, DEPTH, HEADS, MAXLEN, JOINTS = 512, 5, 8, 243, 17


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(DIM, 2 * DIM), nn.Linear(2 * DIM, DIM)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Attention(nn.Module):
    """Attention over the second-to-last axis of (..., N, DIM)."""

    def __init__(self):
        super().__init__()
        self.qkv, self.proj = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (HEADS, -1)).transpose(-3, -2) for t in self.qkv(x).chunk(3, dim=-1))
        attn = (q @ k.transpose(-2, -1) * (DIM // HEADS) ** -0.5).softmax(dim=-1)
        return self.proj((attn @ v).transpose(-3, -2).flatten(-2))


class Block(nn.Module):
    """Spatial and temporal attention, in this order or reversed. x: (T, J, DIM)."""

    def __init__(self, order):
        super().__init__()
        self.order = order
        for m in 'st':
            setattr(self, f'norm1_{m}', nn.LayerNorm(DIM, eps=1e-6))
            setattr(self, f'attn_{m}', Attention())
            setattr(self, f'norm2_{m}', nn.LayerNorm(DIM, eps=1e-6))
            setattr(self, f'mlp_{m}', MLP())

    def forward(self, x):
        for m in self.order:
            h = getattr(self, f'norm1_{m}')(x)
            attn = getattr(self, f'attn_{m}')
            x = x + (attn(h) if m == 's' else attn(h.transpose(0, 1)).transpose(0, 1))
            x = x + getattr(self, f'mlp_{m}')(getattr(self, f'norm2_{m}')(x))
        return x


class DSTformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.joints_embed = nn.Linear(3, DIM)
        self.pos_embed = nn.Parameter(torch.zeros(1, JOINTS, DIM))
        self.temp_embed = nn.Parameter(torch.zeros(1, MAXLEN, 1, DIM))
        self.blocks_st = nn.ModuleList([Block('st') for _ in range(DEPTH)])
        self.blocks_ts = nn.ModuleList([Block('ts') for _ in range(DEPTH)])
        self.ts_attn = nn.ModuleList([nn.Linear(2 * DIM, 2) for _ in range(DEPTH)])
        self.norm = nn.LayerNorm(DIM, eps=1e-6)
        self.pre_logits = nn.Sequential()
        self.pre_logits.add_module('fc', nn.Linear(DIM, DIM))
        self.pre_logits.add_module('act', nn.Tanh())

    def forward(self, x):
        """(T, J, 3) -> (T, J, DIM)."""
        x = self.joints_embed(x) + self.pos_embed + self.temp_embed[0, :len(x)]
        for st, ts, fuse in zip(self.blocks_st, self.blocks_ts, self.ts_attn):
            a, b = st(x), ts(x)
            alpha = fuse(torch.cat([a, b], dim=-1)).softmax(dim=-1)
            x = a * alpha[..., :1] + b * alpha[..., 1:]
        return self.pre_logits(self.norm(x))


class PoseHead(nn.Module):
    def __init__(self, hidden=1024):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(JOINTS * DIM, hidden), nn.BatchNorm1d(hidden)
        self.head_pose = nn.Linear(hidden, 24 * 6)
        self.register_buffer('init_pose', torch.zeros(1, 24 * 6))

    def forward(self, x):
        return self.head_pose(F.relu(self.bn1(self.fc1(x.flatten(1))))) + self.init_pose


def normalize(kpts):
    """(17, 3) x, y, v -> x, y scaled to [-1, 1] by the square around the valid joints."""
    xy = kpts[kpts[:, 2] > 0, :2]
    if len(xy) < 4 or (size := (xy.max(0) - xy.min(0)).max()) == 0:
        return np.zeros_like(kpts)
    out = kpts.copy()
    out[:, :2] = ((kpts[:, :2] - (xy.min(0) + xy.max(0) - size) / 2) / size - 0.5) * 2
    return np.clip(out, -1, 1)


class MotionBERT(nn.Module):
    UNUSED = ('backbone.head.', 'head.smpl.', 'head.fc2.', 'head.bn2.', 'head.head_shape.', 'head.init_shape')   # checkpoint entries of the removed parts

    def __init__(self, checkpoint):
        super().__init__()
        self.backbone, self.head = DSTformer(), PoseHead()
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model']
        load_weights(self, {k.removeprefix('module.'): v for k, v in state.items()}, lambda k: k.startswith(self.UNUSED))
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, kpts):
        """kpts (16, 3) x, y, v px, DHRP order. -> pose (66,) axis-angle: root and the 21 body joints that SMPL shares with SMPL-X."""
        x = torch.from_numpy(normalize(to_h36m(kpts)).astype(np.float32)).to(self.head.init_pose.device)
        d6 = self.head(self.backbone(x[None])).view(24, 3, 2)
        return matrix_to_axis_angle(rot6d_to_matrix(d6[..., 0], d6[..., 1], dim=-1))[:66]
