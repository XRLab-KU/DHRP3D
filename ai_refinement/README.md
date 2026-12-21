# AI-Assisted Keypoint Correction

Code and prompts for the AI-assisted keypoint correction step of our paper. A person lists the wrong joints of a 2D
keypoint annotation, an AI agent proposes new coordinates for those joints only, code checks the result, and the
person accepts or holds it.

This folder covers the 2D keypoint correction only. The SMPL-X initialization and fitting that the paper repeats with
the accepted keypoints are not included.

Requirements: Python 3 with `numpy` and `opencv-python`. Test B also needs an AI coding agent that can run shell
commands and view images; we used Claude Code with Claude Opus 5.5. Run every command from this folder.

```
annot_refine.py              prepare / zoom / check / export
compare.py                   compares your responses with the expected ones
config.json                  paths and check thresholds
prompts/
  annot_fix_instruction.md   instruction document (sha256 prefix 2bbcd30c5c66)
  agent_prompt.md            work order the agent reads first
samples/
  images/                    4 robot video frames
  annotations.json           model keypoints of these frames (16 joints, x y v)
  header.json                joint names and constants
  fix_list.txt               the joints a person listed as wrong
  expected/                  responses of the procedure for these frames
```

## What the agent receives and returns

For each image, `prepare` writes a request (`work/requests/<name>.txt`) from the instruction document and the fix list:
the core rules of the instruction, the image and its size, the existing keypoints, the joints to correct and a
response template. The agent reads the instruction, then the request, looks at the image, reads coordinates from
zoomed crops (`-step zoom`), and writes one JSON response per image:

```json
{"video": "robot", "frame": "apollo-apptronik_train2_1174.png", "agent": "Claude Code, claude-opus-5-5",
 "agent_version": "2.1.332", "date": "2026-12-01", "instruction": "2bbcd30c5c66",
 "corrections": [
  {"id": 6, "to": [1503, 678], "basis": "estimated", "reason": "far elbow, partly hidden by the near arm; ..."},
  {"id": 7, "to": [1604, 722], "basis": "visible", "reason": "end of the far forearm, base of the far hand ..."}]}
```

A listed joint that should stay goes in `unchanged`, and one that cannot be judged in `uncertain` (no coordinate is
invented). The agent never changes visibility (v); `export` sets it for the moved joints: 1 inside the image, 0
outside it.

## Test A: the code, without an agent (about a minute)

In bash or PowerShell:

```
python annot_refine.py -step prepare
mkdir work/responses
cp samples/expected/*.json work/responses/
python annot_refine.py -step check
python annot_refine.py -step export
```

- `prepare`: `work/frames/` (original, numbered joints, annotation) and `work/requests/`.
- `check`: `work/check.txt` and a before/after image per frame in `work/review/` (listed joints ringed in yellow).
  All four frames pass.
- `export`: `work/export/` (`annot/`, `train/`, `train_set_robot_failure_all.json`) for the frames whose status in
  `samples/fix_list.txt` is `accept`. Change `todo` to `accept` first to see it.

Given the same responses, these outputs are deterministic.

## Test B: the whole procedure, with an agent

1. `python annot_refine.py -step prepare`
2. Open the agent in this folder and send:

   ```
   Read prompts/agent_prompt.md and follow it exactly. Your images: robot_apollo-apptronik_train2_1174, robot_talos-pal_robotics_train_9836, robot_toro-dlr_train_259, robot_darwinop-robotis_train2_2_2443
   ```

   The agent writes `work/responses/<name>.json`.
3. `python annot_refine.py -step check`, then look at every image in `work/review/` and set `accept` or `hold` in
   `samples/fix_list.txt`. This is the human review of the procedure.
4. `python compare.py` prints the distance of each joint from the expected response.

The agent's output is not deterministic, so the coordinates will differ from `samples/expected/`, most on joints
hidden behind the body.

## Test C: your own images

Make the same files as in `samples/`: the images, their predicted keypoints in the format of `samples/annotations.json`
(16 joints, `[x, y, v]`, matched to the fix list by file name), and a fix list with one line per image:

```
<set>  <image file>  <joint IDs, comma separated>  todo
```

Point `config.json` at them and run the steps of test B. Joint IDs: 0 Nose, 1 Neck, 2 RShoulder, 3 RElbow, 4 RWrist,
5 LShoulder, 6 LElbow, 7 LWrist, 8 RHip, 9 RKnee, 10 RAnkle, 11 LHip, 12 LKnee, 13 LAnkle, 14 REye, 15 LEye.

## Rule check

`check` flags a response (`hold`) when a joint id or coordinate is not a number, a joint outside the list is answered,
a listed joint has no answer or two, a joint is `uncertain`, a basis is not `visible` or `estimated`, a corrected joint
with v = 1 is outside the image, a right/left bone pair differs by a factor of 1.4 or more, a corrected joint lies on
the old position of its left/right partner (unless that partner is corrected too), or the record fields are missing or
name another instruction file (the sha ignores line endings). The flag only helps the review: the check cannot see a
point placed on the wrong limb, so a person looks at every before/after image.

## Notes

- The instruction's examples mention before/after images and accepted corrections of the original project; they are
  not included.
- The files in `samples/expected/` were written in the original project, so their `video` and `frame` fields name the
  source video and frame number. The code does not read these two fields.
- The sample frames are from the DHRP dataset; please cite it when using them.
