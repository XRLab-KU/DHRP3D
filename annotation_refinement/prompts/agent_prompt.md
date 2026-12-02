# Work order: keypoint correction

You propose coordinates for joints that a person listed as wrong. Your images are in the message that sent you here.

Work with cwd = this folder (`annotation_refinement`). Use `python` (it needs numpy and opencv-python).

## First

Read `prompts/annot_fix_instruction.md` in full. It is the common instruction and it decides every question about
joints, coordinates and the answer format. The example images it mentions are not included; the example JSON in it is
enough.

## For each image, one at a time

1. Read `work/requests/<name>.txt`: core rules, image size, existing keypoints, joints to correct, note.
2. Look at `work/frames/<name>.png` (original) and `work/frames/<name>_pred.png` (existing joints with IDs).
3. Read coordinates from zoomed crops with a grid, in original pixels:
   `python annot_refine.py -step zoom -name <name> -box x0 y0 x1 y1 -grid 20 -pose`
   It prints the path of the crop, `work/zoom/<name>_<x0>_<y0>[_pose | _set].jpg`. `-grid` is the grid step in pixels. Use a box of
   about 150-300 px around each listed joint, with `-pose` to see the joints or without it to see the robot.
4. Check your answer before writing it, on the whole robot:
   `python annot_refine.py -step zoom -name <name> -box 0 0 <W> <H> -grid 100 -set "3=622,556;4=580,612"`
   This draws the joints moved. Look at it. Then zoom in again on anything doubtful. Bone lengths and left/right must
   make sense.
5. Write `work/responses/<name>.json` in the format at the end of the request. Fill in:
   - `agent`: your tool and model, e.g. `Claude Code, claude-opus-5-5`
   - `agent_version`: the version of your tool (for Claude Code, the output of `claude --version`)
   - `date`: today, `YYYY-MM-DD`
   - `instruction`: the sha in the request, unchanged
   - `video`, `frame`: as in the request
   Every listed joint goes in exactly one of `corrections`, `unchanged`, `uncertain`. Joint ids and coordinates are
   numbers, not strings. Leave
   out empty lists.

## Do not

- Do not open `samples/expected/`. It holds the expected answers, which your answers are compared with afterwards.
- Do not read `samples/annotations.json`; the request already gives you its coordinates.
- Do not change v, or any joint that is not listed.
- Do not edit the fix list, `annot_refine.py`, `config.json` or the instruction.
- Do not run `-step check` or `-step export`. The person runs them at the end.

## Report back

Keep it short: images and joints done; joints in `unchanged` or `uncertain` and why; the images you trust least and
why; any joint that is not listed but looks clearly wrong (image, joint, what is wrong). Do not fix those.
