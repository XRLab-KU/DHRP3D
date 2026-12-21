"""Rotations and the perspective camera of the pipeline (Eq. 2, 3, 5): f = focal_ratio * max(W, H), principal point = image
center, R = I (OpenCV axes: x right, y down, z forward). A 3D point X (m) without translation projects from X + T."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from .skeleton import LHIP, LSHO, RHIP, RSHO, V_JOINTS


def axis_angle_to_matrix(aa):
    """(..., 3) -> (..., 3, 3), through quaternions as in PyTorch3D (BSD license, Meta Platforms)."""
    angle = torch.norm(aa, p=2, dim=-1, keepdim=True)
    q = torch.cat([torch.cos(angle * 0.5), aa * 0.5 * torch.sinc(angle * 0.5 / torch.pi)], dim=-1)
    r, i, j, k = torch.unbind(q, -1)
    s = 2.0 / (q * q).sum(-1)
    return torch.stack([1 - s * (j * j + k * k), s * (i * j - k * r), s * (i * k + j * r),
                        s * (i * j + k * r), 1 - s * (i * i + k * k), s * (j * k - i * r),
                        s * (i * k - j * r), s * (j * k + i * r), 1 - s * (i * i + j * j)], -1).reshape(q.shape[:-1] + (3, 3))


def rot6d_to_matrix(a1, a2, dim):
    """Gram-Schmidt on two (..., 3) vectors; b1, b2, b3 are the columns (dim = -1) or the rows (dim = -2) of the matrix."""
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=dim)


def matrix_to_axis_angle(R):
    """(N, 3, 3) tensor -> (3N,) float32 array."""
    return Rotation.from_matrix(R.detach().double().cpu().numpy()).as_rotvec().reshape(-1).astype(np.float32)


def root_tilt(root_aa):
    """Forward / backward tilt of the body in degrees, 0 = upright; turning and leaning sideways are ignored (Eq. 6)."""
    up = Rotation.from_rotvec(np.asarray(root_aa, dtype=np.float64)).as_matrix() @ [0, 1, 0]   # body up axis; upright = (0, -1, 0)
    return float(np.degrees(np.arctan2(-up[2], -up[1])))


class Camera:
    """Intrinsics of a W x H image."""

    def __init__(self, W, H, focal_ratio):
        self.f, self.c = float(focal_ratio * max(W, H)), np.array([W / 2, H / 2])

    def project(self, joints, T):
        """(J, 3) m without translation -> (J, 2) px. Arrays or tensors."""
        P = joints + T
        c = self.c if isinstance(P, np.ndarray) else torch.as_tensor(self.c, dtype=P.dtype, device=P.device)
        return self.f * P[..., :2] / P[..., 2:3] + c

    def solve_translation(self, joints, kpts):
        """Eq. 3: linear least squares for T (m) on the valid joints without nose and eyes. joints: (16, 3) m, kpts: (16, 3) x, y, v."""
        use = [j for j in V_JOINTS if kpts[j, 2] > 0]
        X, uv, f = joints[use].astype(np.float64), kpts[use, :2] - self.c, self.f
        A, b = np.zeros((2 * len(use), 3)), np.zeros(2 * len(use))
        A[0::2, 0], A[0::2, 2], b[0::2] = f, -uv[:, 0], uv[:, 0] * X[:, 2] - f * X[:, 0]
        A[1::2, 1], A[1::2, 2], b[1::2] = f, -uv[:, 1], uv[:, 1] * X[:, 2] - f * X[:, 1]
        return np.linalg.lstsq(A, b, rcond=None)[0]

    def reprojection_error(self, joints, T, kpts):
        """Mean 2D distance in px over the valid joints without nose and eyes: the numerator of Eq. 5."""
        use = [j for j in V_JOINTS if kpts[j, 2] > 0]
        return float(np.linalg.norm(self.project(joints[use].astype(np.float64), T) - kpts[use, :2], axis=1).mean())


def torso_length(kpts):
    """l_torso of Eq. 5 in px and its source: the mean shoulder-hip distance over the valid sides, or the shoulder width if neither
    hip is valid and both shoulders are. (None, None): undefined, the frame is excluded."""
    v = kpts[:, 2] > 0
    dist = lambda a, b: float(np.linalg.norm(kpts[a, :2] - kpts[b, :2]))
    sides = [(name, dist(s, h)) for name, s, h in (('left', LSHO, LHIP), ('right', RSHO, RHIP)) if v[s] and v[h]]
    if sides:
        length, kind = float(np.mean([d for _, d in sides])), 'both' if len(sides) == 2 else sides[0][0]
    elif v[LSHO] and v[RSHO] and not v[LHIP] and not v[RHIP]:
        length, kind = dist(LSHO, RSHO), 'shoulder'
    else:
        return None, None
    return (length, kind) if length > 0 else (None, None)
