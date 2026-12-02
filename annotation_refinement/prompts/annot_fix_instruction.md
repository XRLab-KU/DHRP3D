# Keypoint correction instruction

A person looked at the keypoint predictions of a humanoid robot and listed, per image, which joints are wrong. You propose new pixel coordinates for those joints only. A person then reviews every before/after image. The accepted results are reported in a paper as human-verified AI-assisted annotations, so a joint you are unsure of must be marked as such, not made to look certain.

## Joints

| ID | Name | Parent |
|---:|---|---|
| 0 | Nose | Neck (1) |
| 1 | Neck | none |
| 2 | RShoulder | Neck (1) |
| 3 | RElbow | RShoulder (2) |
| 4 | RWrist | RElbow (3) |
| 5 | LShoulder | Neck (1) |
| 6 | LElbow | LShoulder (5) |
| 7 | LWrist | LElbow (6) |
| 8 | RHip | Neck (1) |
| 9 | RKnee | RHip (8) |
| 10 | RAnkle | RKnee (9) |
| 11 | LHip | Neck (1) |
| 12 | LKnee | LHip (11) |
| 13 | LAnkle | LKnee (12) |
| 14 | REye | Nose (0) |
| 15 | LEye | Nose (0) |

The hips connect directly to the neck. There is no pelvis joint.

## Joint centers

| Joint | Where the point goes |
|---|---|
| Nose | Front center of the head at nose height. On a head without a face, the middle of the head front. |
| Eyes | Center of each eye or camera. On a head without eyes, the upper head front, on both sides of the nose. |
| Neck | Base of the neck, between the two shoulders. |
| Shoulder | Rotation center of the shoulder joint, not the outer edge of the shoulder cover. |
| Elbow, knee | Center of the hinge. |
| Wrist | Center of the forearm end, at the base of the hand. |
| Hip | Rotation center of the hip joint. |
| Ankle | Center of the ankle joint, above the foot. |

For a robot that was already corrected and accepted, follow where those accepted images put the joints. This matters most for heads.

## Core rules

- Joints: 0 Nose, 1 Neck, 2 RShoulder, 3 RElbow, 4 RWrist, 5 LShoulder, 6 LElbow, 7 LWrist, 8 RHip, 9 RKnee, 10 RAnkle, 11 LHip, 12 LKnee, 13 LAnkle, 14 REye, 15 LEye.
- Left and right are the robot's own sides. A robot facing the camera has its right side on the left of the image.
- Coordinates are pixels of the original image, origin at the top left. If you read them from a crop, read the grid values, which are original pixels.
- Answer only the listed joints, each in exactly one of `corrections`, `unchanged` or `uncertain`. Keep all other joints as they are.
- `basis` is `visible` if you can see the joint itself, and `estimated` if it is hidden or has no visible feature. Add `low confidence` to the reason when it is a guess.
- If you cannot judge the position at all, put the joint in `uncertain`. Do not invent a position.
- If moving a listed joint makes the limb less plausible, put it in `unchanged` with the reason.
- Never change v (visibility). Proposing a coordinate does not make a joint visible.
- Return the JSON format given in the request, nothing else.

## Working method

- Read coordinates from zoomed crops with the grid, not from whole-image views.
- Decide which arm or leg is near the camera before placing anything. Left/right swaps are common, and a length check cannot catch a point on the wrong limb, so follow the limb in the picture.
- Hidden far limb: look for any visible piece first (elbow knuckle, forearm edge, fingers). Then place the shoulder mirrored about the neck, the elbow from the upper arm length, and the wrist at the base of the far hand.
- Keep far upper arm and forearm lengths close to the near side. Earlier results were rejected when the far forearm came out much shorter than the near one, or when the far elbow sat on the near elbow.
- A hidden joint must lie where it can be hidden. A point on visible background is wrong.
- Neighboring frames of the same video are the same motion, so keep them consistent.
- Do not use hand labels or other annotation files of the image as a reference. Accepted corrections of the same robot are the only label reference.

## Examples

Accepted examples from the first round. Their before/after images are `results/DHRP_on_YOLOPose26l_16joints_hneg_thr50/annot_fix/review/<name>_compare.png`.

`toro-dlr_train_303`: a head without a face, a hidden far arm and leg, and a listed joint that stayed.

```json
{
 "corrections": [
  {"id": 0, "to": [1328, 170], "basis": "estimated", "reason": "middle of the head front (no face on this head)"},
  {"id": 6, "to": [1256, 405], "basis": "estimated", "reason": "far elbow, hidden by the near upper arm; line of the far forearm, length as the near forearm"}
 ],
 "unchanged": [
  {"id": 12, "reason": "moving it made the far leg a straight line and the shin too short"}
 ]
}
```

`apollo-apptronik_train_558`: a far arm hidden by the torso.

```json
{
 "corrections": [
  {"id": 2, "to": [823, 800], "basis": "estimated", "reason": "far shoulder, hidden by the chest; mirrored about the neck, checked with the upper arm length"},
  {"id": 3, "to": [876, 1008], "basis": "estimated", "reason": "far elbow, hidden by the torso; near elbow shifted toward the far shoulder, checked with the bone lengths"},
  {"id": 4, "to": [750, 975], "basis": "estimated", "reason": "far wrist, hidden; base of the far fingers next to the near hand"}
 ]
}
```
