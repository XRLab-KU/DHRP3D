# Detector Training

Training code of the robot detector (`pretrained_models/detector.pt`): YOLO26-L pose, which predicts the box and the 16 2D
keypoints of a humanoid robot (Section 3.2 of our paper). It is trained in two stages with
[Ultralytics](https://github.com/ultralytics/ultralytics):

| stage | config | starts from | data |
|---|---|---|---|
| 1. Human pose, 16 joints | [configs/1_coco.json](configs/1_coco.json) | official `yolo26l-pose.pt` | COCO train2017, images with one person (22,160), 100 epochs |
| 2. Humanoid robots | [configs/2_dhrp3d.json](configs/2_dhrp3d.json) | result of stage 1 | DHRP3D training set (24,031), 210 epochs |

The result of stage 1 is provided (`detector_init.pt`), so you can start with stage 2.

## Installation

The training runs in the `dhrp3d` environment of the [main README](../README.md#installation); PyTorch3D is not needed for it.
Run every command from this folder.

## Data

| images | number | how to get them |
|---|---|---|
| `train/robot` | 11,780 | `DHRP3D_dataset.zip` (eve frames) and [Dataset](../README.md#dataset) step 1 of the main README |
| `train/real`, `train/fake`, `train/synthetic` | 1,551 / 3,932 / 2,749 | [Dataset](../README.md#dataset) step 2 of the main README |
| `train/env`: backgrounds without a robot | 2,019 | `detector_data.zip` |
| `train/human`: people, who are not robots | 2,000 | COCO, `download_human.py` |

1. Prepare the DHRP3D dataset (`DHRP3D_dataset.zip` and the steps in [Dataset](../README.md#dataset) of the main README).

2. Complete the [Google Form][form] to receive the download links, then:

   - **Data**: Download `detector_data.zip` (3.2 GB: `detector_train.json` and `train/env/`) and unzip it into
     `data/DHRP3D_dataset/`.
   - **Weights**: Download `detector_init.pt` and place it in `pretrained_models/`.

3. Download the COCO images (0.3 GB). `-coco <folder>/train2017` copies them from a local COCO instead.

```Bash
python download_human.py
```

The files then look like this:

```
DHRP3D/
├── data/DHRP3D_dataset/
│   ├── detector_train.json
│   ├── test.json
│   ├── test/<video>/<N>.jpg
│   └── train/
│       ├── robot/<video>/<N>.jpg
│       ├── real/, fake/, synthetic/
│       ├── env/
│       └── human/
├── pretrained_models/detector_init.pt
└── detector_training/
```

`detector_train.json` holds the 2D keypoints that the released detector was trained on: `img` and `key`, 16 joints
`[x, y, v]` in pixels, with v = 1 inside the image (occluded joints too) and v = 0 for all joints of an image without a robot.
They differ slightly from the keypoints in `train.json`, which is used for the 3D pose model.

## Training

```Bash
python prepare_data.py -config configs/2_dhrp3d.json     # writes the labels and checks them (data/yolo/dhrp3d/)
python train.py -config configs/2_dhrp3d.json -device 0
```

The result is `outputs/dhrp3d/weights/last.pt`. To use it, set `yolo_weights` in the configs of the main code.

- `KEY=VALUE` overrides a training argument of Ultralytics. The batch size of 64 was used on an RTX 6000 Ada (48 GB); on a
  smaller GPU use e.g. `python train.py -config configs/2_dhrp3d.json batch=16`.
- `-resume` continues an interrupted run.
- If some images cannot be downloaded (e.g. removed YouTube videos), `prepare_data.py` lists them and stops. Set
  `"skip_missing": true` in the config to train without them.
- `test.json` is only used to monitor the training. Use `last.pt`, not `best.pt`, which is selected on the test set.

**Note**: The frames from YouTube are not pixel-identical to the original images, so the result can differ slightly from
the released detector, which was trained with PyTorch 2.7.1 and Ultralytics 8.4.194.

### Stage 1 (optional)

Download [COCO](https://cocodataset.org/#download) (2017 train and val images, train/val annotations) into `data/coco/`
(`annotations/`, `train2017/`, `val2017/`), then:

```Bash
python prepare_data.py -config configs/1_coco.json
python train.py -config configs/1_coco.json -device 0
```

To continue with stage 2, set `pretrained` in `configs/2_dhrp3d.json` to `outputs/coco/weights/last.pt`.

[form]: https://docs.google.com/forms/d/e/1FAIpQLSdnBUH0awYqyU-oUI6gsg_-WNlWULdZb-eksVcQfuxrVs0XiQ/viewform?usp=dialog
