## DHRP3D

**Real-Time 3D Pose Estimation of Diverse Humanoid Robots from a Single Image**\
Youngwoon Cha, Seokhyeon Heo, Yunseong Oh, and Hyungseok Kim

[![ProjectPage](https://img.shields.io/badge/-Project%20Page-lightgrey?logo=Google%20Chrome&color=informational&logoColor=white)](https://xrlabku.webflow.io/papers/dhrp3d)
[![Youtube](https://img.shields.io/badge/-Youtube-red?logo=youtube&logoColor=white)](https://youtu.be/70PPg1X3aWg)

<p align="center">
  <img src="assets/img/teaser.png" width="800">
</p>

## Installation

1. Install the dependencies (Tested with Python 3.10 and CUDA 12.8.)

```Bash
conda create -n dhrp3d python=3.10 -y
conda activate dhrp3d
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation
```

**Note**: On Windows, install PyTorch3D from cmd, not PowerShell.

**Note**: On Linux, the mesh overlay needs the GLU library (`sudo apt install libglu1-mesa`). Without a display, also set
`export PYOPENGL_PLATFORM=egl` before running.

2. Download the dataset annotations, the pretrained models and the SMPL-X assets.

   Complete the [Google Form][form] to receive the download links, then:

   - **Dataset**: Download `DHRP3D_dataset.zip` and unzip it into `data/DHRP3D_dataset/`.
     - Annotations: `train.json`, `valid.json`, `test.json`, `frames.csv`
     - Frames of `eve-1x_test2` and `eve-1x_train4` (their source videos are unavailable on YouTube)
   - **Pretrained models**: Download `pretrained_model.zip`, unzip it and place
     the two `.pt` files in the `pretrained_models` folder.
   - **Assets**: Download `bodymodel_asset.zip` and unzip it into the `assets` folder.
   - **Reference subsets**: Download `DHRP3D_dataset_eval_ref.zip` and unzip it into `data/DHRP3D_dataset_eval_ref/`.
     - `3D/`: 3D reference subsets (DARwIn-OP, HRP-RV3)
     - `2D/`: 2D reference subset (HRP-2, 239 images)

Make sure the files match the structure below (a missing SMPL-X file stops the run with its name). The images under
`data/DHRP3D_dataset/` come from the steps in [Dataset](#dataset).

```
assets/
└── SMPLX/
    ├── SMPLX_NEUTRAL.npz
    ├── J_regressor_coco_smplx.npy
    ├── SMPLX_to_J14.pkl
    ├── smpl_mean_params.npz
    ├── common_body_verts.npz
    └── common_head_verts.npz
pretrained_models/
├── detector.pt                         YOLO26-L pose
└── dhrp3d.pt                           Model checkpoint
data/
├── DHRP3D_dataset/
│   ├── train.json, valid.json, test.json, frames.csv
│   ├── test/<video>/<N>.jpg
│   └── train/
│       ├── robot/<video>/<N>.jpg
│       └── real/, fake/, synthetic/
└── DHRP3D_dataset_eval_ref/
    ├── 2D/hrp2/                        hrp2.json, images/
    └── 3D/
        ├── DARwIn-OP/                  README.txt, seq1/, seq2/
        └── HRP-RV3/                    README.txt, seq1/, seq2/
```

### Dataset

Needed only for training and evaluation. After unzipping `DHRP3D_dataset.zip` (step 2 above):

1. Download the YouTube source videos and extract the annotated frames listed in `frames.csv` (from the
   repository root):

```Bash
python tools/prepare_dataset.py
```

   The frames go to `data/DHRP3D_dataset/` and the source videos to `data/sources/`. Failed downloads are listed in
   `data/failed.txt` with how to get them; re-running resumes.

2. The `real`, `fake` and `synthetic` images are from our previous work
   ([DHRP 2024][prev-paper]). Complete its [Google Form][images-form] (a different form from step 2 above) to
   download them, and put them into `data/DHRP3D_dataset/train/`.

## Demo

```Bash
python demo.py
```

1. Open `http://localhost:7860` in your browser.
2. Upload an image or a video, then click **Run**. Example images and videos are provided in `example/`.
3. The reconstructed mesh is overlaid on the input and saved under `outputs/demo/`, along with the predicted SMPL-X
   parameters (JSON, see [Output json](#output-json)).

<img src="assets/img/output.png" alt="Result" width="600">

`--port` changes the port, `--share` also creates a public Gradio link, and `-config` (default `configs/demo.json`)
sets the models, the detection thresholds and what the overlay draws.

## Batch inference

For many files, run from the repository root. Each script reads a JSON config (`-config`); `-input`, `-out_dir` and
`-ckpt` override it.

```Bash
# images: one image, or a folder (every image under it, any depth)
python image_infer.py -config configs/image_infer.json -input <image or folder> -out_dir outputs/image

# videos: one video, or a folder (every video under it)
python video_infer.py -config configs/video_infer.json -input <video or folder> -out_dir outputs/video
```

| script           | output                                                                                                               |
| ---------------- | -------------------------------------------------------------------------------------------------------------------- |
| `demo.py`        | per run `<id>`: `outputs/demo/<id>/<name>_mesh.png\|mp4`, `<name>_merged.png\|mp4` (input \| overlay), `<name>.json` |
| `image_infer.py` | per folder `<rel>`: `<out_dir>/<rel>/<folder name>.json`, `<out_dir>/<rel>/vis/<stem>.jpg`, `summary.txt`            |
| `video_infer.py` | `<out_dir>/<video>.json`, `<out_dir>/<video>.mp4`, `summary.txt`                                                     |

Main config options (all options are explained in the `_README` of each config):

| option                        | default |                                                                      |
| ----------------------------- | ------- | -------------------------------------------------------------------- |
| `conf_thr`                    | 0.1     | the top-1 box needs score >= `conf_thr`, else the image has no robot |
| `kpt_thr`                     | 0.5     | YOLO keypoint visibility threshold                                   |
| `imgsz`                       | 640     | YOLO input size (as trained)                                         |
| `device`                      | null    | null = GPU 0, else e.g. `"cuda:1"`                                   |
| `max_frames`                  | null    | `video_infer.py` only: only the first N frames                       |
| `vis`, `mesh_alpha`, `draw_*` |         | overlay output and what it draws                                     |

Every image / frame is processed on its own (no tracking or smoothing) and every one is written: without a robot the
annotation has `ann_valid: false` only and the overlay shows the image with "no robot" (no mesh).

## Output json

```
joint_names, joint_parents, joint_sigma, joint_k, num_classes, num_joints   DHRP3D header (opose16)
yolo_weights, estimator {ckpt, epoch, backbone_depth, embed_dim, head_depth}
video, fps, width, height, num_frames                                       videos only
body_model     SMPL-X, betas 200, hands mean pose, expression zero
num_images
annotations: [
  img          image name (images) or <video>/<frame + 1> (videos)
  frame        frame index from 0 (videos only)
  ann_valid    a top-1 box with score >= conf_thr
  -- YOLO (only if ann_valid)
  score        top-1 box score
  bbox         top-1 box [x, y, w, h]
  key          [[x, y, v]] x 16 in pixels; v = 1 if keypoint conf >= kpt_thr and inside the image
  key_conf     keypoint confidence of each joint
  -- 3D pose estimator (only if ann_valid)
  crop_bbox    input square [x, y, s, s] in the image (may exceed the image)
  camera       R [3x3] (= I), T [3], K [3x3], img_size [W, H]: OpenCV camera, uv = K (R X + T) / z in pixels
  smplx        global_orient [3], body_pose [63] (axis-angle, 21 joints), betas [200]
  joints_3d    [16, 3] in the camera frame (joint_names order)
  joints_2d    [16, 2] joints_3d projected with K, pixels
]
```

The mesh of an annotation is the SMPL-X body with `global_orient`, `body_pose`, `betas`, hands at the mean pose and zero
expression, moved to the camera frame by `R X + T`. The 16 joints are the COCO-17 regressor joints (ears dropped) plus
the SMPL-X neck.

## Training

`train.py` trains the 3D pose model used for inference. The training code is in `dhrp3d/utils/train/`.

1. Download the ViTPose-H weights (MS COCO, 256x192, classic decoder) from the
   [ViTPose model zoo](https://github.com/ViTAE-Transformer/ViTPose#results-from-this-repo-on-ms-coco-val-set-single-task-training)
   ([OneDrive](https://1drv.ms/u/s!AimBgYV7JjTlgShLMI-kkmvNfF_h?e=dEhGHe)), rename it to `vitpose-h.pth` and place it
   in `pretrained_models/`.

2. Set `data_root` in `configs/train.yaml` (`DATASET.sources`) to the dataset folder (`data/DHRP3D_dataset`, see
   [Dataset](#dataset)). It holds `train.json`, `valid.json` and the images.
   Each annotation needs `img` (relative to `data_root`), `bbox`, `smplx.pose`, `smplx.shape` and `smplx.smplx_kpts`.

3. Train (from the repository root):

```Bash
python train.py -config configs/train.yaml -devices 0            # GPU 0
```

Outputs go to `outputs/train/<YYYYMMDD_HHMMSS>/`:
- `config.yaml`: config used
- `writers/`: tensorboard logs
- `visual_train/`, `visual_val/`: GT vs. prediction
- `stage1_checkpoints/`: checkpoints

To run inference with a trained checkpoint, pass `-ckpt <checkpoint>`.

## Detector Training

`detector_training/` holds the training code of the robot detector (`detector.pt`, YOLO26-L pose with 16 joints). It uses the
images of the [Dataset](#dataset), images without a robot as negative samples, and its own annotation file. Its
[README](detector_training/README.md) explains the additional data and how to train.

```Bash
cd detector_training
python prepare_data.py -config configs/2_dhrp3d.json
python train.py -config configs/2_dhrp3d.json -device 0
```

## Evaluation

Both evaluations run the detector and the 3D pose estimator on every image or frame. The evaluation code is in
`dhrp3d/utils/eval/`. Run from the repository root.

### DHRP3D test set (`eval.py`)

MPJPE, PA-MPJPE, PVE and PA-PVE (mm) (Table 6 of the paper).
`data_root` in `configs/eval.json` (default `data/DHRP3D_dataset`, see [Dataset](#dataset)) holds `test.json` and its images.

```Bash
python eval.py -config configs/eval.json
```

- Outputs in `outputs/eval/`: `test_pred.json` (predictions, see [Output json](#output-json)), `eval.txt` (metrics)
- `-data_root`, `-ckpt`, `-out_dir` override the config; `-skip_infer` evaluates the existing predictions again

### 3D reference subsets (`eval_3dref.py`)

Videos with reference 3D joints reconstructed from multiple views (Table 7 of the paper). Needs
`data/DHRP3D_dataset_eval_ref/3D/` (see [Installation](#installation)).
- DARwIn-OP: seen in training, 5 cameras, 360 mm tall
- HRP-RV3: unseen, 10 cameras, 1150 mm tall

Metrics:
- S-MPJPE (mm): MPJPE after a per-sequence scale and hip alignment (no rotation)
- PA-MPJPE (mm): MPJPE after a per-frame Procrustes alignment
- OR (%): percentage of frames with a detected robot
- Height-Normalized Avg.: errors divided by the robot height, averaged over both robots (x10^3)

```Bash
python eval_3dref.py
```

- Outputs in `outputs/eval_3dref/`: `<robot>/<seq>/video_<cam>.json` (predictions), `eval_3dref.txt` (metrics)
- `-robots` selects the robots (default both), `-data_root` the dataset (default `data/DHRP3D_dataset_eval_ref/3D`);
  `-skip_infer` evaluates the existing predictions again

## Automatic Annotation

`annotation_pipeline/` holds the automatic 3D annotation pipeline of the paper: from a video or images of a robot, it
detects the 2D keypoints, initializes the pose with PromptHMR and MotionBERT, fits SMPL-X to every frame and filters out
unreliable frames. Its [README](annotation_pipeline/README.md) explains the additional weights, how to run it, the filters
and the output format. It includes code derived from PromptHMR, which is for non-commercial scientific research only.

```Bash
cd annotation_pipeline
python run_annot.py --input ../example/example_video.mp4 --output outputs/example --vis
```

## AI-Assisted Correction

`ai_refinement/` holds the instruction, prompts and code of the AI-assisted keypoint correction: a person lists
the wrong joints of a predicted 2D annotation, an AI coding agent (we used Claude Code) proposes coordinates for those
joints only, the code checks the result, and the person accepts or holds each before/after image. Its
[README](ai_refinement/README.md) has a run without an agent, the whole procedure on four sample frames, and how
to use it on your own images (needs only `numpy` and `opencv-python`).

The accepted corrections were added to the DHRP3D training set, on which our final 2D keypoint detector was trained.

## Acknowledgements

Parts of our code are adapted from the following works. We thank the authors for releasing their code and models.

- [PEAR](https://github.com/Pixel-Talk/PEAR), [4D-Humans](https://github.com/shubham-goel/4D-Humans) and
  [ViTPose](https://github.com/ViTAE-Transformer/ViTPose): 3D pose estimation model and training
- [SMPL-X](https://github.com/vchoutas/smplx): body model
- [Ultralytics](https://github.com/ultralytics/ultralytics): YOLO26 detector
- [PromptHMR](https://github.com/yufu-wang/PromptHMR) and [MotionBERT](https://github.com/Walter0807/MotionBERT):
  initialization in the [annotation pipeline](annotation_pipeline/README.md#acknowledgements)

## Citation

```bibtex
@article{cha2026dhrp3d,
  title = {Real-Time 3D Pose Estimation of Diverse Humanoid Robots from a Single Image},
  author = {Cha, Youngwoon and Heo, Seokhyeon and Oh, Yunseong and Kim, Hyungseok},
  journal = {Applied Sciences},
  volume = {16},
  number = {24},
  articleno = {12417},
  numpages = {27},
  year = {2026},
  issue_date = {December 2026},
  month = {dec},
  publisher = {MDPI},
  address = {Basel, Switzerland},
  keywords = {humanoid robots; monocular 3D pose estimation; human mesh recovery; parametric human model; dataset annotation},
  doi = {https://doi.org/10.3390/app162412417},
  url = {https://www.mdpi.com/2076-3417/16/24/12417}
}
```

[form]: https://docs.google.com/forms/d/e/1FAIpQLSdnBUH0awYqyU-oUI6gsg_-WNlWULdZb-eksVcQfuxrVs0XiQ/viewform?usp=dialog
[images-form]: https://forms.gle/otcm6saJJcYmaoUV9
[prev-paper]: https://xrlabku.webflow.io/papers/diverse-humanoid-robot-pose-estimation-using-only-sparse-datasets
