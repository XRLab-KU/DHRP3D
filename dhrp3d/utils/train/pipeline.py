"""PEAR training loop on the robot dataset (Humanoid models/pipeline/pipeline.py, pear branch): ViT backbone + SMPL-X
transformer head of dhrp3d.pear, Lightning Fabric (DDP with several GPUs), AdamW.

Losses, summed over the batch (as in Humanoid):
    param_smplx  BodyParameterLoss: body pose rotation matrices + betas, MSE, x 0.001
    coco_3d      pelvis-relative COCO-17 + neck joints, L1, x 0.05
    coco_2d      the same joints projected on the crop (project_crop), L1 in crop units [0, 1], x 0.01
The ears (COCO 3, 4) are not annotated and are left out of both keypoint losses.

dump_dir: writers/train, writers/val (tensorboard), stage1_checkpoints/smplx_epNNN.pt and latest.pt
(backbone, head, meta_cfg, epoch, global_step [, optimizer, scheduler]); dhrp3d.pear.model.PEAR loads smplx_epNNN.pt.
"""
import os

import cv2
import lightning
import numpy as np
import torch
import torchvision
from lightning.fabric.strategies import DDPStrategy
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dhrp3d.pear.head import SMPLXTransformerDecoderHead
from dhrp3d.pear.smplx_body import SMPLXBody
from dhrp3d.pear.vit import ViT
from dhrp3d.render import MeshRenderer
from dhrp3d.utils.train.loss import BodyParameterLoss, Keypoint2DLoss, Keypoint3DLoss

LOSS_KEYS = ('total', 'param_smplx', 'coco_2d', 'coco_3d')
VIS_SIZE = 1024   # the crop is drawn at the head camera's screen size
# head camera (focal 24 on the 1024 px screen, R = diag(-1, -1, 1)) as an OpenCV pinhole camera (see dhrp3d.pear.model)
CROP_K = np.array([[12288., 0., 512.], [0., 12288., 512.], [0., 0., 1.]])
CV_FROM_HEAD = torch.tensor([-1., -1., 1.])


def project_crop(points, RT):
    """[B, N, 3] body-frame points, [B, 4, 4] head camera -> [B, N, 2] pixels on the 1024 px crop screen.
    Same as Humanoid GS_Camera.perspective_projection: focal 24 over the half screen, x and y flipped."""
    p = torch.einsum('bij,bkj->bki', RT[:, :3, :3], points) + RT[:, None, :3, 3]
    return 512 * (1 - 24 * p[..., :2] / p[..., 2:])


def cv_cam_verts(verts, RT):
    """[N, 3] body-frame vertices, [4, 4] head camera -> [N, 3] numpy in the OpenCV camera of CROP_K."""
    v = verts @ RT[:3, :3].T + RT[:3, 3]
    return (v * CV_FROM_HEAD.to(v)).cpu().numpy().astype(np.float64)


def draw_points(img, pts, color, index=False):
    """BGR image, [N, 2] pixels: filled circles (and their index)."""
    for j, (x, y) in enumerate(pts):
        p = (int(x), int(y))
        cv2.circle(img, p, 4, color, -1)
        if index:
            cv2.putText(img, str(j), (p[0] + 5, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def fit_gt_cam(joints_3d, kp2d, keep):
    """GT camera for visualization, fitted to the (augmented) GT 2D keypoints.

    The robot 2D GT is a weak-perspective projection of the GT SMPL-X COCO joints, so
    kp2d = k * joints_3d[..., :2] + b holds in crop coords [0, 1].
    The head camera (focal 24, 1024 px, R = diag(-1,-1,1)) projects u = 512 + 12288 * (X - tx) / tz,
    so tz = 12 / k and t_xy = (0.5 - b) / k.
    Args:
        joints_3d: [B, N, 3] GT joints. kp2d: [B, N, >=2] crop coords. keep: [N] bool.
    Returns:
        T: [B, 3] translation for R = diag(-1,-1,1).
    """
    X = joints_3d[:, keep, :2]
    Y = kp2d[:, keep, :2]
    Xm, Ym = X.mean(1, keepdim=True), Y.mean(1, keepdim=True)
    k = ((X - Xm) * (Y - Ym)).sum((1, 2)) / ((X - Xm) ** 2).sum((1, 2))
    b = (Ym - k[:, None, None] * Xm)[:, 0]
    return torch.cat([(0.5 - b) / k[:, None], (12. / k)[:, None]], dim=1)


class OurPipeline:
    def __init__(self, cfg, train_dataloader, val_dataloader, devices, dump_dir=None, base_ckpt=None):
        self.cfg = cfg
        self._dump_dir = dump_dir
        self._num_epochs = cfg.TRAIN.num_epochs
        self._val_interval = cfg.TRAIN.val_interval    # epochs
        self._save_interval = cfg.TRAIN.save_interval  # epochs
        smplx_dir = cfg.MODEL.smplx_dir
        self.backbone = ViT(**OmegaConf.to_container(cfg.BACKBONE, resolve=True))
        self.head = SMPLXTransformerDecoderHead(cfg.HEAD, cfg.TRAIN.batch_size,
                                                mean_params=os.path.join(smplx_dir, 'smpl_mean_params.npz'))
        self._init_backbone()
        if base_ckpt is not None:
            # start from a trained model (backbone + head); its architecture must match BACKBONE / HEAD
            state = torch.load(base_ckpt, map_location='cpu', weights_only=True)
            self.backbone.load_state_dict(state['backbone'], strict=True)
            self.head.load_state_dict(state['head'], strict=True)
            print(f'Load base model from: {base_ckpt}.')
        self.optimizer = self.configure_optimizers()
        self.normalize = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        # several GPUs -> DDP; one GPU -> single device (no process group, also works on Windows without NCCL)
        strategy = DDPStrategy(find_unused_parameters=True) if len(devices) > 1 else 'auto'
        self.lightning_fabric = lightning.Fabric(accelerator='cuda', strategy=strategy, devices=devices)
        self.lightning_fabric.launch()
        self.backbone, self.optimizer = self.lightning_fabric.setup(self.backbone, self.optimizer)
        self.head = self.lightning_fabric.setup(self.head)

        # StepLR (per epoch): lr *= lr_gamma every lr_step_size epochs; no lr_step_size in config -> constant lr
        lr_step_size = cfg.TRAIN.get('lr_step_size', None)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=int(lr_step_size),
                                                         gamma=float(cfg.TRAIN.get('lr_gamma', 0.1))) if lr_step_size else None

        self.train_dataloader = self.lightning_fabric.setup_dataloaders(train_dataloader, use_distributed_sampler=True)
        self.val_dataloader = self.lightning_fabric.setup_dataloaders(val_dataloader, use_distributed_sampler=True)

        self.smplx = SMPLXBody(smplx_dir).to(self.lightning_fabric.device)
        self.body_params_loss = BodyParameterLoss()
        self.keypoint_3d_loss = Keypoint3DLoss(loss_type='l1')
        self.keypoint_2d_loss = Keypoint2DLoss(loss_type='l1')
        # COCO-17 + neck (17) 2D/3D losses: drop ears (3, 4)
        self.coco_loss_keep = torch.ones(18, dtype=torch.bool, device=self.lightning_fabric.device)
        self.coco_loss_keep[[3, 4]] = False
        self.renderer = MeshRenderer(self.smplx.smplx.faces_tensor.cpu().numpy())

    def forward_step(self, x):
        """[B, 3, 256, 256] RGB in [0, 1] -> head outputs (pd_cam [B, 4, 4], body_param)."""
        x = self.normalize(x)
        # The input size is 256*256, but ViT needs 256*192.
        return self.head(self.backbone(x[:, :, :, 32:-32]))

    def compute_losses(self, batch):
        """One batch -> (losses {LOSS_KEYS}, dict(out, pd, gt, pred_coco_2d)) for the logs and the visualization."""
        out = self.forward_step(batch['smplx_image'])
        pd = self.smplx(out['body_param'])
        with torch.no_grad():
            gt = self.smplx(batch['smplx_coeffs'])
        keep = self.coco_loss_keep
        coco_3d = self.keypoint_3d_loss(pd['coco_joints'], gt['coco_joints'],
                                        pd['joints'][:, [0]], gt['joints'][:, [0]], keep=keep) * 0.05  # pelvis-relative
        pred_coco_2d = project_crop(pd['coco_joints'], out['pd_cam'])  # [B, 18, 2] pixels on the 1024 px crop
        coco_2d = self.keypoint_2d_loss(pred_coco_2d / 1024, batch['coco_kp2d'], keep=keep) * 0.01
        param = self.body_params_loss(out['body_param'], batch['smplx_coeffs'])
        losses = dict(total=param + coco_3d + coco_2d, param_smplx=param, coco_2d=coco_2d, coco_3d=coco_3d)
        return losses, dict(out=out, pd=pd, gt=gt, pred_coco_2d=pred_coco_2d)

    def configure_optimizers(self):

        params_main = filter(lambda p: p.requires_grad, self._params_main())
        optimizer_main = torch.optim.AdamW(lr=float(self.cfg.TRAIN.get('lr', 1e-5)),
                                           weight_decay=float(self.cfg.TRAIN.get('weight_decay', 1e-4)),
                                           params=params_main)


        return optimizer_main

    def _set_state(self,train=True):
        if train:
            self.backbone.train()
            self.head.train()
        else:
            self.backbone.eval()
            self.head.eval()

    def save_vis(self, path, batch, res, i):
        """Crop i of a batch -> path (half size): [crop + GT (green) / predicted (red) 2D joints | GT mesh | predicted mesh].
        GT mesh camera: fit_gt_cam (GT 2D joints) with the fixed R; predicted mesh: pd_cam."""
        img = (batch['smplx_image'][i].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (VIS_SIZE, VIS_SIZE), interpolation=cv2.INTER_LINEAR)
        kp = img.copy()
        gt_kp = batch['coco_kp2d'][i]
        draw_points(kp, gt_kp[(gt_kp[:, 2] > 0.5) & self.coco_loss_keep, :2].cpu().numpy() * VIS_SIZE, (0, 255, 0))
        draw_points(kp, res['pred_coco_2d'][i].detach().cpu().numpy(), (0, 0, 255), index=True)
        pd_RT = res['out']['pd_cam'][i].detach()
        gt_RT = pd_RT.clone()
        gt_RT[:3, 3] = fit_gt_cam(res['gt']['coco_joints'][i:i + 1], batch['coco_kp2d'][i:i + 1], self.coco_loss_keep)[0]
        meshes = [self.renderer.overlay(img.copy(), cv_cam_verts(res[k]['vertices'][i].detach(), RT), CROP_K, 0.7)
                  for k, RT in (('gt', gt_RT), ('pd', pd_RT))]
        out = np.hstack([kp] + meshes)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, cv2.resize(out, (out.shape[1] // 2, out.shape[0] // 2), interpolation=cv2.INTER_AREA))

    def run_fit(self):
        self._set_state(train=True)
        rank = self.lightning_fabric.global_rank
        # tensorboard on rank 0 only (DDP); train/val as separate runs -> same chart, different colors
        writer_dir = os.path.join(self._dump_dir, 'writers')
        writer = SummaryWriter(log_dir=os.path.join(writer_dir, 'train')) if rank == 0 else None
        self._val_writer = SummaryWriter(log_dir=os.path.join(writer_dir, 'val')) if rank == 0 else None
        num_batches = len(self.train_dataloader)
        global_step = 0

        for epoch in range(1, self._num_epochs + 1):
            # a different shuffle order every epoch (DistributedSampler)
            if hasattr(self.train_dataloader.sampler, 'set_epoch'):
                self.train_dataloader.sampler.set_epoch(epoch)
            # losses are sums over the batch -> accumulate sums and divide by #samples (per-sample, comparable with val)
            epoch_loss = dict.fromkeys(LOSS_KEYS, 0.)
            epoch_samples = 0
            is_save_epoch = (epoch % self._save_interval == 0) or (epoch == self._num_epochs)

            fit_bar = tqdm(self.train_dataloader, desc=f"epoch {epoch}/{self._num_epochs}", dynamic_ncols=True,
                           disable=(rank != 0))
            for batch_idx, batch in enumerate(fit_bar):
                global_step += 1
                losses, res = self.compute_losses(batch)
                for k in LOSS_KEYS:
                    epoch_loss[k] += losses[k].item()
                epoch_samples += len(batch['smplx_image'])

                self.optimizer.zero_grad()
                self.lightning_fabric.backward(losses['total'])
                self.optimizer.step()
                fit_bar.set_postfix(loss=f"{losses['total'].item():.4f}", coco3d=f"{losses['coco_3d'].item():.3f}",
                                    coco2d=f"{losses['coco_2d'].item():.3f}", param=f"{losses['param_smplx'].item():.3f}")
                # visualization: last batch of every save epoch
                if is_save_epoch and batch_idx == num_batches - 1:
                    with torch.no_grad():
                        self.save_vis(os.path.join(self._dump_dir, 'visual_train', f'smplx_ep{epoch}_0_{rank}.png'),
                                      batch, res, 0)

            # end of epoch: tensorboard (per-sample means over all GPUs), validation, checkpoint
            self._log_epoch_loss(writer, epoch_loss, epoch_samples, epoch)
            if writer is not None:
                writer.add_scalar("LR/lr", self.optimizer.param_groups[0]['lr'], epoch)
            with torch.no_grad():
                if epoch % self._val_interval == 0:
                    self.run_val(epoch, rank)
                if is_save_epoch:
                    # per-epoch weights, plus latest.pt with the optimizer state for resuming
                    self.save_checkpoints(f'smplx_ep{epoch:03d}.pt', epoch, global_step)
                    self.save_checkpoints('latest.pt', epoch, global_step, optimizer=True)
            if self.scheduler is not None:
                self.scheduler.step()  # lr for the next epoch

        if writer is not None:
            writer.close()
            self._val_writer.close()
        self.renderer.close()
        del self.optimizer, self.train_dataloader
        torch.cuda.empty_cache()

    def _log_epoch_loss(self, writer, loss_sums, n_samples, epoch):
        """Write per-sample epoch means (summed over all GPUs) as Loss/<key>; writer is None on rank != 0."""
        dev = self.lightning_fabric.device
        n = self.lightning_fabric.all_reduce(torch.tensor(float(n_samples), device=dev), reduce_op='sum').item()
        for k, v in loss_sums.items():
            s = self.lightning_fabric.all_reduce(torch.tensor(v, device=dev), reduce_op='sum').item()
            if writer is not None:
                writer.add_scalar(f"Loss/{k}", s / max(n, 1), epoch)

    def save_checkpoints(self, name='latest.pt', epoch=0, global_step=0, optimizer=False):
        saving_path = os.path.join(self._dump_dir, 'stage1_checkpoints')
        state = {'backbone': self.backbone, 'meta_cfg': OmegaConf.to_container(self.cfg, resolve=True),
                 'epoch': epoch, 'global_step': global_step, 'head': self.head}
        if optimizer:
            state['optimizer'] = self.optimizer
            if self.scheduler is not None:
                state['scheduler'] = self.scheduler

        self.lightning_fabric.save(os.path.join(saving_path, name), state)
        print('Model saved at {}.'.format(os.path.join(saving_path, name)))

    def run_val(self, cur_iter,rank):
        self._set_state(train=False)  # eval mode: no drop_path / dropout during validation
        try:
            self._run_val(cur_iter, rank)
        finally:
            self._set_state(train=True)

    def _run_val(self, cur_iter, rank):
        # same losses as training, over the whole val set (per-sample means -> tensorboard 'val' run)
        val_loss = dict.fromkeys(LOSS_KEYS, 0.)
        val_samples = 0
        val_bar = tqdm(self.val_dataloader, desc=f"val {cur_iter}", dynamic_ncols=True, leave=False, disable=(rank != 0))
        for batch_idx, batch in enumerate(val_bar):
            losses, res = self.compute_losses(batch)
            for k in LOSS_KEYS:
                val_loss[k] += losses[k].item()
            val_samples += len(batch['smplx_image'])
            if batch_idx < 2:   # visualization: first image of the first 2 batches
                self.save_vis(os.path.join(self._dump_dir, 'visual_val', f'val_ep{cur_iter}_{batch_idx}_{rank}.png'),
                              batch, res, 0)
        self._log_epoch_loss(self._val_writer, val_loss, val_samples, cur_iter)

    def _params_main(self):
        return list(self.head.parameters()) + list(self.backbone.parameters())

    def _init_backbone(self):
        ckpt = self.cfg.BACKBONE.backbone_ckpt
        state_dict = torch.load(ckpt, map_location='cpu')['state_dict']
        # Full ViTPose checkpoint (e.g. vitpose-h.pth): keep 'backbone.*' only, drop the heatmap 'keypoint_head.*',
        # and strip the prefix. A backbone-only file (no prefix) is used as is.
        if any(k.startswith('backbone.') for k in state_dict):
            state_dict = {k[len('backbone.'):]: v for k, v in state_dict.items() if k.startswith('backbone.')}
        self.backbone.load_state_dict(state_dict, strict=True)
        print(f'Loaded backbone from {ckpt}: {len(state_dict)} tensors')
