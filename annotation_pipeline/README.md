# Automatic Annotation Pipeline

Give it videos or images of humanoid robots, and it writes DHRP3D annotations: the robot box, 16 2D keypoints and a
fitted SMPL-X body with its camera, for every frame that passes the automatic filters. This is the automatic 3D
annotation of Section 3 of our paper.

## Overview

**Stage 1. Per-frame annotation** (videos and images)

Each frame goes through all three steps before the next frame is read. A frame that fails a filter is dropped and skips
the remaining steps.

| step | what it does | dropped if |
|---|---|---|
| Detection | YOLO26 finds the robot box and 16 keypoints | low box score or too few keypoints; images: several robots |
| Initialization | PromptHMR and MotionBERT give the initial SMPL-X body | abnormal shape, or neither pose matches the keypoints |
| Fitting | SMPL-X is fitted to the keypoints, first the body, then the head | large error or abnormal shape |

**Stage 2. Interval filtering** (videos only)

After the last frame, parts of the video with several robots are removed, and then valid parts shorter than 1 second.

The exact rules are in [Filters](#filters).

## Installation

The pipeline runs in the `dhrp3d` environment of the [main README](../README.md#installation); PyTorch3D is not needed for
it. An NVIDIA GPU is required. Run every command from this folder.

```Bash
conda activate dhrp3d
pip install -r requirements.txt
```

On Linux, the overlay (`--vis`) also needs the GLU library; no display is needed:

```Bash
sudo apt install libglu1-mesa
```

Tested on Windows 11 and on Ubuntu 24.04 (WSL2).

## Weights and body model

| file | source |
|---|---|
| `detector.pt`, `SMPLX_NEUTRAL.npz`, `J_regressor_coco_smplx.npy` | the files of the main README ([Installation](../README.md#installation), step 2) |
| `phmr/checkpoint.ckpt` (2.2 GB) | [PromptHMR](https://github.com/yufu-wang/PromptHMR): `checkpoint.ckpt` in [its `phmr` folder](https://drive.google.com/drive/folders/1EQ7arZz135T-WpxkS_K1R_hjZp3prh-y) |
| `FT_MB_release_MB_ft_pw3d/best_epoch.bin` (250 MB) | [MotionBERT model zoo](https://github.com/Walter0807/MotionBERT#model-zoo), "Mesh (with 3DPW, ft)" |

Place them as follows, or change `paths` in [configs/annot.yaml](configs/annot.yaml). A missing file stops the run with its name.

```
DHRP3D/
├── assets/SMPLX/
│   ├── SMPLX_NEUTRAL.npz
│   └── J_regressor_coco_smplx.npy
├── pretrained_models/
│   ├── detector.pt
│   ├── phmr/checkpoint.ckpt
│   └── FT_MB_release_MB_ft_pw3d/best_epoch.bin
└── annotation_pipeline/
```

## Run

```Bash
python run_annot.py --input ../example/example_video.mp4 --output outputs/example --vis
```

This one command runs both stages: Stage 1 on every frame, then Stage 2 for each video.

`--input` is one of:

- a video
- an image
- a folder: every video and every image under it, any depth. Each video is annotated on its own; the images are
  independent of each other and share one json.

| option | |
|---|---|
| `--vis` | also writes the overlay of the mesh and the keypoints; dropped frames have a red border and the reason |
| `--no_images` | does not write the images of the final annotations |
| `--max_frames N` | only the first N frames of each video |
| `--overwrite` | runs Stage 1 again for videos that already have its result (default: only Stage 2 runs again) |
| `--config`, `--device` | default `configs/annot.yaml`, `cuda:0` |

Every frame of a video is processed, and most of the time is spent on the fitting. The mean time per frame of each step is
in `ms_per_frame` of the json.

## Output

```
<output>/
├── per_frame_annot/<name>.json   result of Stage 1 (videos only)
├── final_annot/<name>.json       final annotations: use this one
├── images/<name>/                images of the final annotations
└── vis/<name>.mp4 or <name>/     overlay (--vis)
```

`<name>` is the video name or the name of the image folder.

To train on the result with `train.py` of this repository, copy the final json to `<output>/train.json` or `valid.json` and
set `data_root` to `<output>`.

<details>
<summary><b>Json format</b> (click to open)</summary>

```
video, fps, width, height, num_frames, ms_per_frame                videos only
timeline       score, score2 and reason (null = valid) of every frame    videos only
inputs         {image: reason}                                     images only
joint_names, joint_parents, joint_sigma, joint_k, num_joints       DHRP header
config         the settings of the run
filter         number of input frames, of frames excluded by each reason, and of valid frames
annotations: [
  img          image path relative to <output>
  frame        frame index from 0 (videos only)
  score, score2   top-1 and top-2 box score
  bbox, area   [x, y, w, h] in pixels
  key          [[x, y, v]] x 16 in pixels; v = 1: confidence >= 0.5 and inside the image
  key_conf     keypoint confidences
  smplx:
    pose       [66] axis-angle: root orientation, then the 21 body joints
    shape      [200] betas
    cam        f, c [2]: focal length and principal point in pixels; T [3] in m
               mpjpe (px), norm_len (px), norm_type, mpjpe_norm = mpjpe / norm_len: reprojection error of Eq. 5
    init, root_init   candidate of the initial body pose, and of the root orientation and T
    smplx_kpts [[x, y, v]] x 16: projected joints of the fitted body; v = 1 inside the image
]
```

The body is SMPL-X with hands, jaw and eyes at identity (`flat_hand_mean=True`) and zero expression. A vertex `X` in m projects to
`f (X + T)_xy / (X + T)_z + c`.

</details>

## Filters

A dropped frame is recorded with the first reason it fails. The values are in [configs/annot.yaml](configs/annot.yaml);
equation numbers refer to the paper.

**Stage 1**

| step | reason | a frame is kept if |
|---|---|---|
| Detection (Eq. 13) | `p_bbox` | top-1 box score >= 0.5 |
| | `multi_robot` | images only: top-2 / top-1 box score < 0.1 |
| | `few_core` | at least 4 of nose, neck, shoulders and hips are valid |
| | `few_body` | at least 5 of the 14 keypoints without the eyes are valid |
| | `no_torso` | the torso normalization length of the reprojection error is defined |
| Initialization | `shape_init` | max \|beta\| of the PromptHMR shape <= 8 |
| | `no_eligible` | PromptHMR or MotionBERT has a normalized reprojection error <= 0.1607 |
| Fitting (Eq. 14) | `error` | normalized reprojection error of the fit <= 0.1607 |
| | `shape` | max \|beta\| of the fit <= 8 |

`shape_init` applies the shape limit of Eq. 14 already before the fit. The paper does not list it separately: a frame that
starts from such a shape is not fitted, and it does not enter the running mean shape of the video (Eq. 4).

**Stage 2** (Eq. 15, 16)

| reason | a frame is kept if |
|---|---|
| `multi_err` | it is not within 0.5 s of a frame whose 1 s window has >= 20% frames with top-2 / top-1 score >= 0.1 |
| `short` | the remaining valid interval lasts at least 1 s |

`run_annot.py` already runs Stage 2. This tool is optional: it runs only Stage 2 again on the `per_frame_annot` json, to try
other values in seconds without a new fit.
`--sample_fps` also thins out the final frames (0 = all):

```Bash
python tools/filter_interval.py --json outputs/example/per_frame_annot/<name>.json --out other.json --min_keep_sec 0 --sample_fps 5
```

Table of the dropped frames per reason, one row per json:

```Bash
python tools/filter_report.py outputs/example/final_annot --csv report.csv
```

## Use in Python

<details>
<summary><b>Example</b> (click to open)</summary>

```python
import cv2, yaml
from dhrp_annot.pipeline import AnnotPipeline, VideoState

pipeline = AnnotPipeline(yaml.safe_load(open('configs/annot.yaml', encoding='utf-8')))
result = pipeline.process_frame(cv2.imread('robot.jpg'))        # an independent image

state = VideoState()                                            # one per video: mean shape and frame count of Eq. 4 and 12
for img in frames:
    result = pipeline.process_frame(img, state)
    print(result['reason'] or result['smplx']['pose'])
```

</details>

## Acknowledgements

Parts of this pipeline are adapted from the following works. We thank the authors for releasing their code and models.

- [PromptHMR](https://github.com/yufu-wang/PromptHMR): initial SMPL-X shape and pose. Its code builds on
  [SAM](https://github.com/facebookresearch/segment-anything), [DINOv2](https://github.com/facebookresearch/dinov2) and
  [Multi-HMR](https://github.com/naver/multi-hmr).
- [MotionBERT](https://github.com/Walter0807/MotionBERT): initial body pose from the 2D keypoints
- [SMPL-X](https://smpl-x.is.tue.mpg.de): body model
- [Ultralytics](https://github.com/ultralytics/ultralytics): YOLO26 detector

If you use this pipeline, please also cite PromptHMR and MotionBERT.

## License

- `dhrp_annot/prompthmr` is derived from PromptHMR: **non-commercial scientific research use only**, see its
  [LICENSE](dhrp_annot/prompthmr/LICENSE). `dinov2.py` in it is from DINOv2 (Apache 2.0). In `model.py`, the
  decoder follows SAM (Apache 2.0) and the camera encoder Multi-HMR
  ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)).
- `dhrp_annot/motionbert` is derived from MotionBERT ([Apache 2.0](dhrp_annot/motionbert/LICENSE)).
- SMPL-X and the weights are under the licenses of their providers. The detector uses [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
