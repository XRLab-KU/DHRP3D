"""Train PEAR (ViT backbone + SMPL-X head of dhrp3d.pear) on the robot dataset (Humanoid train.py, pear branch).

    python train.py -config configs/train.yaml [-devices 0] [-smplx_model <ckpt>] [KEY=VALUE ...]

KEY=VALUE overrides the config, e.g. TRAIN.batch_size=8 DATASET.sources.0.data_root=<folder> (value read as YAML).
-devices     GPU ids: 0 / 0,1 / 0-3 (several -> DDP)
-smplx_model start from a trained checkpoint (backbone + head, loaded strictly)
Output: outputs/train/<YYYYMMDD_HHMMSS>/ config.yaml (with the overrides), writers/, stage1_checkpoints/
"""
import argparse
import os
from datetime import datetime

import lightning
import torch
import yaml
from omegaconf import OmegaConf

from dhrp3d.pear.model import check_smplx_dir
from dhrp3d.utils.train.build_dataset import build_dataset
from dhrp3d.utils.train.pipeline import OurPipeline


def device_parser(str_device):
    ids = []
    for part in str_device.split(','):
        a, _, b = part.partition('-')
        ids += list(range(int(a), int(b or a) + 1))
    return ids


def check_files(cfg):
    """Stop with the missing file before the data is loaded: SMPL-X assets (as inference), the head init and the
    ViTPose backbone."""
    check_smplx_dir(cfg.MODEL.smplx_dir)
    for p in (os.path.join(cfg.MODEL.smplx_dir, 'smpl_mean_params.npz'), cfg.BACKBONE.backbone_ckpt):
        if not os.path.isfile(p):
            raise SystemExit(f'missing: {os.path.abspath(p)}')


def train(cfg, devices, base_ckpt=None):
    lightning.fabric.seed_everything(10)
    print(OmegaConf.to_yaml(cfg))
    check_files(cfg)

    train_dataset = build_dataset(cfg, split='train')
    val_dataset = build_dataset(cfg, split='valid')
    num_workers = cfg.TRAIN.get('num_workers', 1)
    # persistent workers: not respawned every epoch / validation (slow on Windows)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=cfg.TRAIN.batch_size, num_workers=num_workers, shuffle=True,
        persistent_workers=num_workers > 0)
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=cfg.TRAIN.batch_size, num_workers=num_workers, persistent_workers=num_workers > 0)

    dump_dir = os.path.join('outputs', 'train', datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(dump_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(dump_dir, 'config.yaml'))

    model = OurPipeline(cfg, train_dataloader, val_dataloader, devices, dump_dir=dump_dir, base_ckpt=base_ckpt)
    model.run_fit()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('-config', default='configs/train.yaml')
    ap.add_argument('-devices', default='0')
    ap.add_argument('-smplx_model', default=None, help='base checkpoint (backbone + head)')
    args, overrides = ap.parse_known_args()
    bad = [o for o in overrides if '=' not in o]
    if bad:
        ap.error(f'unknown arguments (config overrides are KEY=VALUE): {bad}')
    cfg = OmegaConf.load(args.config)
    for o in overrides:
        k, v = o.split('=', 1)
        OmegaConf.update(cfg, k, yaml.safe_load(v), merge=True)
    torch.set_float32_matmul_precision('high')
    train(cfg, device_parser(args.devices), args.smplx_model)
