# Derived from PromptHMR (https://github.com/yufu-wang/PromptHMR), Copyright (c) Meshcapade: non-commercial scientific research
# use only, see the LICENSE file in this folder. The decoder follows Segment Anything (Meta Platforms, Apache 2.0), the camera
# encoder Multi-HMR (NAVER Corp., CC BY-NC-SA 4.0).
#
# Changes for DHRP_Annot: only the inference path for one person with a box prompt is kept, up to the SMPL-X pose and shape. The
# text, keypoint and mask prompts, the interaction layer, the translation heads and the SMPL / SMPL-X layers are removed, and the
# attention uses PyTorch instead of xFormers. Parameter names match the released checkpoint.
"""PromptHMR: SMPL-X body pose and shape of the person in a box."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

from ..geometry import matrix_to_axis_angle, rot6d_to_matrix
from ..weights import load_weights
from .dinov2 import DinoViTL14

DIM, IMG_SIZE, PATCH = 1024, 896, 14
GRID = IMG_SIZE // PATCH


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        x = (x - u) / torch.sqrt((x - u).pow(2).mean(1, keepdim=True) + 1e-6)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DinoViTL14()


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.neck = nn.Sequential(nn.Conv2d(DIM, DIM, kernel_size=1, bias=False), LayerNorm2d(DIM))

    def forward(self, x):
        x = self.backbone.encoder(x)
        return self.neck(x.transpose(1, 2).reshape(len(x), DIM, GRID, GRID).contiguous())


class CameraEncoder(nn.Module):
    """Adds the Fourier-encoded viewing ray of every patch to the image features."""

    def __init__(self, num_bands=16, max_resolution=64):
        super().__init__()
        self.num_bands, self.max_resolution = num_bands, max_resolution
        self.conv = nn.Conv2d(DIM + 3 + 2 * 3 * num_bands, DIM, kernel_size=1, bias=False)
        self.norm = LayerNorm2d(DIM)

    def forward(self, x, K):
        r = torch.arange(GRID, device=x.device).float() * PATCH + PATCH // 2
        a, b = torch.meshgrid(r, r, indexing='ij')
        points = torch.stack([a, b, torch.ones_like(a)], -1).reshape(1, -1, 3)   # (row, column), as in the training code
        rays = torch.einsum('bij,bkj->bki', torch.inverse(K), points)
        freq = torch.linspace(1.0, self.max_resolution / 2, steps=self.num_bands, device=x.device)
        f = (rays[..., None] * freq).reshape(1, GRID * GRID, -1)
        enc = torch.cat([rays, torch.sin(np.pi * f), torch.cos(np.pi * f)], dim=-1)
        enc = enc.transpose(1, 2).reshape(1, -1, GRID, GRID).contiguous()
        return self.norm(self.conv(torch.cat([x, enc], dim=1)))


class RandomPositionEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('positional_encoding_gaussian_matrix', torch.zeros(2, DIM // 2))

    def forward(self, coords):
        """(..., 2) x, y in [0, 1] -> (..., DIM)."""
        coords = 2 * np.pi * ((2 * coords - 1) @ self.positional_encoding_gaussian_matrix)
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)


class PromptEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe_layer = RandomPositionEmbedding()
        self.point_embeddings = nn.ModuleList([nn.Embedding(1, DIM) for _ in range(2)])   # the 2 box corners
        self.not_embeddings = nn.Embedding(1, DIM)                                        # no text prompt
        self.no_mask_embed = nn.Embedding(1, DIM)

    def dense_pe(self):
        r = (torch.arange(GRID, device=self.not_embeddings.weight.device).float() + 0.5) / GRID
        y, x = torch.meshgrid(r, r, indexing='ij')
        return self.pe_layer(torch.stack([x, y], dim=-1)).reshape(1, GRID * GRID, DIM)

    def forward(self, box):
        """box (4,) xyxy in the network input -> prompt tokens (1, 3, DIM), dense embedding (1, 1, DIM)."""
        corners = self.pe_layer(((box + 0.5) / IMG_SIZE).reshape(1, 2, 2))
        corners = corners + torch.stack([e.weight for e in self.point_embeddings], dim=1)
        return torch.cat([corners, self.not_embeddings.weight[None]], dim=1), self.no_mask_embed.weight[None]


class Attention(nn.Module):
    def __init__(self, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(DIM, DIM // 2) for _ in range(3))
        self.out_proj = nn.Linear(DIM // 2, DIM)

    def forward(self, q, k, v):
        q, k, v = self.q_proj(q), self.k_proj(k), self.v_proj(v)
        split = lambda t: t.float().reshape(*t.shape[:2], self.num_heads, -1).transpose(1, 2)
        with torch.autocast('cuda', enabled=False):   # full precision, as in the original
            x = F.scaled_dot_product_attention(split(q), split(k), split(v))
        return self.out_proj(x.transpose(1, 2).reshape(q.shape).to(q.dtype))


class MLPBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1, self.lin2 = nn.Linear(DIM, DIM), nn.Linear(DIM, DIM)

    def forward(self, x):
        return self.lin2(F.relu(self.lin1(x)))


class DecoderLayer(nn.Module):
    def __init__(self, first):
        super().__init__()
        self.first = first
        self.self_attn, self.cross_attn_token_to_image, self.cross_attn_image_to_token = Attention(), Attention(), Attention()
        self.mlp = MLPBlock()
        self.norm1, self.norm3, self.norm4, self.norm5 = (nn.LayerNorm(DIM) for _ in range(4))

    def forward(self, x, img, pe, img_pe):
        if self.first:
            x = self.norm1(self.self_attn(x, x, x))
        else:
            x = self.norm1(x + self.self_attn(x + pe, x + pe, x))
        x = self.norm3(x + self.cross_attn_token_to_image(x + pe, img + img_pe, img))
        x = self.norm4(x + self.mlp(x))
        img = self.norm5(img + self.cross_attn_image_to_token(img + img_pe, x + pe, x))
        return x, img


class Transformer(nn.Module):
    def __init__(self, depth=4):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(i == 0) for i in range(depth)])
        self.final_attn_token_to_image = Attention()
        self.norm_final_attn = nn.LayerNorm(DIM)

    def forward(self, tokens, img, img_pe):
        x = tokens
        for layer in self.layers:
            x, img = layer(x, img, tokens, img_pe)
        return self.norm_final_attn(x + self.final_attn_token_to_image(x + tokens, img + img_pe, img))


class Head(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(DIM, DIM), nn.Linear(DIM, out)])

    def forward(self, x):
        return self.layers[1](F.relu(self.layers[0](x)))


class SMPLDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = Transformer()
        self.smpl_token = nn.Embedding(2, DIM)   # pose + shape token, location token
        self.pose_head, self.shape_head = Head(22 * 6), Head(10)
        self.register_buffer('init_pose', torch.zeros(1, 22 * 6))
        self.register_buffer('init_betas', torch.zeros(1, 10))

    def forward(self, img, img_pe, prompt, dense):
        tokens = torch.cat([self.smpl_token.weight[None], prompt], dim=1)
        x = self.transformer(tokens, img.flatten(2).transpose(1, 2) + dense, img_pe)[:, 0]
        return self.pose_head(x) + self.init_pose, self.shape_head(x) + self.init_betas


class PromptHMR(nn.Module):
    UNUSED = ('smpl.', 'smplx.', 'smplx2smpl', 'prompt_encoder.clip_encoder.', 'prompt_encoder.mask_downscaling.', 'smpl_decoder.transl_head.',
              'smpl_decoder.depth_head.', 'smpl_decoder.init_transl', 'smpl_decoder.init_depth', 'image_encoder.backbone.encoder.mask_token')
    UNUSED_IN_LAYERS = ('.cross_person_attn.', '.norm2.', '.pe.pos_table')   # checkpoint entries of the removed parts

    def __init__(self, checkpoint):
        super().__init__()
        self.image_encoder, self.cam_encoder = ImageEncoder(), CameraEncoder()
        self.prompt_encoder, self.smpl_decoder = PromptEncoder(), SMPLDecoder()
        state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)['state_dict']
        load_weights(self, state, lambda k: k.startswith(self.UNUSED) or (
            k.startswith('smpl_decoder.transformer.layers.') and any(u in k for u in self.UNUSED_IN_LAYERS)))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1), persistent=False)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, img, bbox):
        """img: BGR; bbox [x, y, w, h] px. -> pose (66,) axis-angle of the root and the 21 body joints, shape (10,)."""
        dev = self.mean.device
        h, w = img.shape[:2]
        scale, focal = IMG_SIZE / max(h, w), math.hypot(h, w)   # the network's own camera: focal = image diagonal
        ox, oy = (IMG_SIZE - scale * w) / 2, (IMG_SIZE - scale * h) / 2
        pil = ImageOps.contain(Image.fromarray(img[:, :, ::-1]), (IMG_SIZE, IMG_SIZE))
        x = torch.from_numpy(np.array(ImageOps.pad(pil, (IMG_SIZE, IMG_SIZE)))).to(dev).permute(2, 0, 1).float() / 255
        x = ((x - self.mean) / self.std)[None]
        K = torch.tensor([[[focal * scale, 0, w / 2 * scale + ox], [0, focal * scale, h / 2 * scale + oy], [0, 0, 1]]], dtype=torch.float32, device=dev)
        bx, by, bw, bh = bbox
        box = torch.tensor([bx * scale + ox, by * scale + oy, (bx + bw) * scale + ox, (by + bh) * scale + oy], dtype=torch.float32, device=dev).clip(0, IMG_SIZE)
        with torch.autocast('cuda'):
            feat = self.cam_encoder(self.image_encoder(x), K)
            pose, shape = self.smpl_decoder(feat, self.prompt_encoder.dense_pe(), *self.prompt_encoder(box))
        pose = pose.float().view(22, 6)
        return matrix_to_axis_angle(rot6d_to_matrix(pose[:, :3], pose[:, 3:], dim=-2)), shape[0].float().cpu().numpy()
