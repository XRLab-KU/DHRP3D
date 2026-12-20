from torch.utils.data import ConcatDataset

from dhrp3d.utils.train.robot_dataset import RobotDataset


def build_dataset(cfg, split='train'):
    type_map = {
        'robot': RobotDataset,
    }

    datasets = []
    for src in cfg.DATASET.sources:
        cls = type_map[src.type]
        ratio = src.get('ratio', 1.0) if hasattr(src, 'get') else getattr(src, 'ratio', 1.0)
        ds = cls(cfg, split, src.data_root, ratio)
        datasets.append(ds)

    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)
