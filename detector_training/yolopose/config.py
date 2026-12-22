"""JSON configs of the training stages.

    name        the run is written to outputs/<name>/
    model       architecture yaml of the Ultralytics package
    pretrained  weights to start from: a path, or an official Ultralytics file name (downloaded to ../pretrained_models/)
    dataset     source data and output folder of the Ultralytics dataset (yolopose/dataset.py)
    ultra       passed unchanged to Ultralytics model.train()
    _README     comments
"""
import json
import os

WEIGHTS_DIR = os.path.join('..', 'pretrained_models')


def load_config(path):
    with open(path, encoding='utf-8') as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith('_')}


def resolve_weights(name):
    if os.path.isfile(name):
        return name
    if os.path.basename(name) == name:
        from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES, attempt_download_asset
        if name in GITHUB_ASSETS_NAMES:
            os.makedirs(WEIGHTS_DIR, exist_ok=True)
            return str(attempt_download_asset(os.path.join(WEIGHTS_DIR, name)))
    raise SystemExit(f'pretrained weights not found: {os.path.abspath(name)} (see README.md)')
