"""SMPL-X fitting to the 2D keypoints of one frame (Section 3.3): the body fit (Eq. 7-12), then the head refinement.
The root orientation and the translation stay at their initial values."""
import torch

from .geometry import axis_angle_to_matrix
from .skeleton import HEAD_KPTS, LEGS

SPINE, NECK, HEAD = [2, 5, 8], 11, 14          # in the 21 body joints (SMPL-X joint - 1)
KNEES_ANKLES = [3, 4, 6, 7]
LEG_JOINTS = [0, 1, 3, 4, 6, 7, 9, 10]         # hips, knees, ankles, feet


def lbfgs(params, loss_fn, masks, cfg, max_iters):
    """L-BFGS with line search until the relative change of the loss is below ftol. masks: 0 = frozen component of a parameter."""
    opt = torch.optim.LBFGS(params, lr=cfg['lr'], max_iter=max_iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        for p, m in zip(params, masks):
            if m is not None:
                p.grad *= m
        return loss

    prev = None
    for _ in range(max_iters):
        loss = opt.step(closure).item()
        if not loss < float('inf'):   # diverged: the fit error check drops the frame
            break
        if prev is not None and (prev - loss) / max(abs(prev), abs(loss), 1.0) <= cfg['ftol']:
            break
        prev = loss


class Fitter:
    def __init__(self, body, cfg):
        self.body, self.cfg, self.dev = body, cfg, body.regressor.device
        self.w_joint = self.tensor(cfg['joint_weights'])                       # lambda_i of Eq. 8
        w_rest = torch.zeros(21, 3, 3, device=self.dev)                        # W_j of Eq. 9
        w_rest[SPINE] = cfg['w_rest_spine']
        w_rest[[NECK, HEAD]] = cfg['w_rest_head']
        w_rest[[NECK, HEAD], 1:, 1:] = cfg['w_rest_head_flexion']
        self.w_rest, self.eye = w_rest, torch.eye(3, device=self.dev)

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.dev)

    def keypoint_loss(self, joints, kpts, T, cam, bbox_side, rows):
        """Eq. 8 on the keypoint rows: Geman-McClure of the 2D distances."""
        d2 = ((cam.project(joints[rows], T) - kpts[rows, :2]) ** 2).sum(-1)
        rho2 = self.cfg['rho'] ** 2
        return (1000.0 / bbox_side) ** 2 * torch.sum(self.w_joint[rows] * kpts[rows, 2] * d2 / (rho2 + d2))

    def pose_loss(self, R, R0, w_init, rows):
        """Eq. 9 on the body joints rows: toward the initial rotations, and spine, neck and head toward rest."""
        return w_init * torch.sum((R - R0)[rows] ** 2) + torch.sum((self.w_rest * (R - self.eye) ** 2)[rows])

    def fit_body(self, kpts, bbox_side, cam, T, pose0, shape_ref, w_ref, w_init):
        """kpts (16, 3) x, y, v; T (3,) m; pose0 (66,); shape_ref (200,): Eq. 4, also the initial shape. -> fitted pose (66,), shape (200,)."""
        kpts, T, pose0, shape_ref = self.tensor(kpts), self.tensor(T), self.tensor(pose0), self.tensor(shape_ref)
        root, theta = pose0[:3], pose0[3:].view(21, 3).clone()
        shape = shape_ref.clone().requires_grad_(True)
        free = torch.ones(21, 3, device=self.dev)
        free[KNEES_ANKLES, 1:] = 0                     # flexion only
        if not (kpts[LEGS, 2] > 0).any():              # no 2D on either leg: both legs stay at rest
            free[LEG_JOINTS] = 0
        theta = (theta * free).requires_grad_(True)
        forward = lambda: self.body(torch.cat([root, theta.view(-1)])[None], shape[None])[1]
        with torch.no_grad():
            R0, X0 = axis_angle_to_matrix(theta), forward()
        all_kpts, all_joints, c = list(range(16)), list(range(21)), self.cfg

        def loss():
            X = forward()
            l_kpts = self.keypoint_loss(X, kpts, T, cam, bbox_side, all_kpts)
            l_pose = self.pose_loss(axis_angle_to_matrix(theta), R0, w_init, all_joints)
            l_invis = c['w_invis'] * torch.sum((1 - kpts[:, 2:]) * ((X - X0) * 1000) ** 2)                  # Eq. 10, mm
            l_shape = w_ref * torch.sum((shape - shape_ref) ** 2) + c['w_zero'] * torch.sum(shape ** 2)     # Eq. 11
            return l_kpts + l_pose + l_invis + l_shape

        lbfgs([theta, shape], loss, [free, None], c, c['max_iters_body'])
        return torch.cat([root, theta.detach().view(-1)]).cpu().numpy(), shape.detach().cpu().numpy()

    def fit_head(self, kpts, bbox_side, cam, T, pose, shape, w_init):
        """Refines the neck and head rotations of the body fit on the nose and the eyes. -> pose (66,)."""
        if not (kpts[HEAD_KPTS, 2] > 0).any():
            return pose
        kpts, T, pose_t, shape = self.tensor(kpts), self.tensor(T), self.tensor(pose), self.tensor(shape)
        root, theta = pose_t[:3], pose_t[3:].view(21, 3).clone().requires_grad_(True)
        R0 = axis_angle_to_matrix(theta.detach())
        free = torch.zeros(21, 3, device=self.dev)
        free[[NECK, HEAD]] = 1

        def loss():
            X = self.body(torch.cat([root, theta.view(-1)])[None], shape[None])[1]
            return self.keypoint_loss(X, kpts, T, cam, bbox_side, HEAD_KPTS) + self.pose_loss(axis_angle_to_matrix(theta), R0, w_init, [NECK, HEAD])

        lbfgs([theta], loss, [free], self.cfg, self.cfg['max_iters_head'])
        return torch.cat([root, theta.detach().view(-1)]).cpu().numpy()
