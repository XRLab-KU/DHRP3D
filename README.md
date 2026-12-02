## DHRP3D

**Real-Time 3D Pose Estimation of Diverse Humanoid Robots from a Single Image**\
Youngwoon Cha, Seokhyeon Heo, Yunseong Oh, Hyungseok Kim

[![ProjectPage](https://img.shields.io/badge/-Project%20Page-lightgrey?logo=Google%20Chrome&color=informational&logoColor=white)](https://xrlabku.webflow.io/papers/dhrp3d)
[![Youtube](https://img.shields.io/badge/-Youtube-red?logo=youtube&logoColor=white)](https://youtu.be/70PPg1X3aWg)

<p align="center">
  <img src="assets/img/teaser.png" width="800">
</p>

The top-1 robot of each image / video frame is detected by the finetuned YOLO26-L pose model, cropped, and passed to
PEAR (ViT-H + transformer head, trained on the DeepRobot robot data), which predicts its SMPL-X body parameters and
camera. The mesh is overlaid on the image / video and the parameters are written to a JSON.

```
image -> YOLO26-L (max_det 1) -> top-1 box -> square crop (box center, side max(w, h) x 1.25, 256 x 256)
      -> PEAR -> SMPL-X global_orient, body_pose, betas + camera -> mesh, 16 joints -> overlay
```

## Installation

1. Install the dependencies (Tested with Python 3.10 and CUDA 12.8.)

```Bash
conda create -n dhrp3d python=3.10 -y
conda activate dhrp3d
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation
```

2. Download the SMPL-X assets and the pretrained weights.

- Assets: Download [DHRP3D assets](https://drive.google.com/file/d/1XDHai_z7dpzTF5OhZBWYiPv34HnKvKF9/view?usp=sharing) and unzip it into the `assets` folder.
- Weights: Download [DHRP3D weights](https://drive.google.com/file/d/1UC7KoNAUdr0hKt-A08BqtjtIUxANY9c_/view?usp=sharing), unzip it, and place the two `.pt` files in `weights`.

**Note**: Both zip files are password-protected. Please use the password provided to you (check the
[project page](https://xrlabku.webflow.io/papers/dhrp3d)).

Make sure the files match the structure below (a missing SMPL-X file stops the run with its name).

```
assets/
└── SMPLX/
    ├── SMPLX_NEUTRAL.npz
    ├── J_regressor_coco_smplx.npy
    ├── SMPLX_to_J14.pkl
    ├── SMPL-X__FLAME_vertex_ids.npy
    ├── MANO_SMPLX_vertex_ids.pkl
    ├── flame_l_eyelid.npy, flame_r_eyelid.npy
    ├── mediapipe_landmark_embedding.npz
    ├── lbs_map_smplx_512.npy
    ├── smplx_uv.obj
    ├── smplx_faces.npy
    ├── smplx_extra_joints.yaml, 203_landmark_embeding.npz
    └── uv_masks/
        └── uv_mask512_with_faceid_smplx.npy
weights/
├── yolo26l_dhrp_opose16_v3_1111.pt     YOLO26-L pose, 16 joints
└── smplx_ep100.pt                      PEAR checkpoint (backbone, head, meta_cfg)
```

**Note**: The SMPL-X / FLAME files are under their own (MPI) licenses.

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
`-pear_ckpt` override it.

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
| `conf_thr`                    | 0.5     | the top-1 box needs score >= `conf_thr`, else the image has no robot |
| `kpt_thr`                     | 0.5     | YOLO keypoint visibility threshold                                   |
| `imgsz`                       | 640     | YOLO input size (as trained)                                         |
| `device`                      | null    | null = GPU 0, else e.g. `"cuda:1"`                                   |
| `max_frames`                  | null    | `video_infer.py` only: only the first N frames                       |
| `vis`, `mesh_alpha`, `draw_*` |         | overlay output and what it draws                                     |

Every image / frame is processed on its own (no tracking or smoothing) and every one is written: without a robot the
annotation has `ann_valid: false` only and the overlay shows the image with "no robot" (no mesh).

## Output json

```
joint_names, joint_parents, joint_sigma, joint_k, num_classes, num_joints   DeepRobot header (opose16)
yolo_weights, pear {ckpt, epoch, backbone_depth, embed_dim, head_depth}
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
  -- PEAR (only if ann_valid)
  crop_bbox    PEAR input square [x, y, s, s] in the image (may exceed the image)
  camera       R [3x3] (= I), T [3], K [3x3], img_size [W, H]: OpenCV camera, uv = K (R X + T) / z in pixels
  smplx        global_orient [3], body_pose [63] (axis-angle, 21 joints), betas [200]
  joints_3d    [16, 3] in the camera frame (joint_names order)
  joints_2d    [16, 2] joints_3d projected with K, pixels
]
```

The mesh of an annotation is the SMPL-X body with `global_orient`, `body_pose`, `betas`, hands at the mean pose and zero
expression, moved to the camera frame by `R X + T`. The 16 joints are the COCO-17 regressor joints (ears dropped) plus
the SMPL-X neck.

## AI-Assisted Correction

`annotation_refinement/` holds the instruction, prompts and code of the AI-assisted keypoint correction: a person lists
the wrong joints of a predicted 2D annotation, an AI coding agent (we used Claude Code) proposes coordinates for those
joints only, the code checks the result, and the person accepts or holds each before/after image. Its
[README](annotation_refinement/README.md) has a run without an agent, the whole procedure on four sample frames, and how
to use it on your own images (needs only `numpy` and `opencv-python`).

## Citation

```bibtex
@misc{cha2026dhrp3d,
  title  = {Real-Time 3D Pose Estimation of Diverse Humanoid Robots from a Single Image},
  author = {Cha, Youngwoon and Heo, Seokhyeon and Oh, Yunseong and Kim, Hyungseok},
  year   = {2026},
  note   = {Citation information will be updated upon publication}
}
```
