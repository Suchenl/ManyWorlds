# Auditing motion timing

A render can follow the right path several frames late. The frozen v11 rule compares robot
keypoints at corresponding times, checks object trajectories when available, and uses optical
flow to detect temporal artifacts. Smooth motion can still be out of phase. The following
checks run separately, without changing the release decision, source indices, or actions.

## Compare a video pair

Install the package from the repository root with `pip install -e .` and put FFmpeg on your PATH.
The Python interface needs NumPy. No GPU or model weights are required.

```bash
python -m manyworlds.verify.timing output_source.mp4 output.mp4 --center -1
python -m manyworlds.verify.timing source_clip.mp4 output.mp4 --indices indices.json --center -1
```

Supply a single clip at a time. The first command uses the video actually fed to H3.
The second starts from the original source clip. Give it the recorded mapping as a JSON
array with one zero-based source index per render frame. Repeated indices are allowed.
The original frames must have the same crop and view as the generator input. Both commands
compare by frame index. Resampling by duration can introduce a delay. The public shards
contain the mapping and action labels, but the original source footage must be obtained
separately under its own terms. Decoding a source clip again can also change borderline scores.

```python
from manyworlds.verify.timing import audit

# Aligned grayscale arrays shaped (T, 54, 96), intensities 0 to 255.
report = audit(source, render, center=0)
print(report["whole_clip"], report["windowed"])
```

## Read the report

- Positive lags mean the render is late, in **render frames**. Set `--center -1` for the
  H3 audit, which allowed for a typical one-frame lead. Use `--center 0` for
  zero-delay reference replays. Changing the center only changes the flag thresholds.
- `lag` maximizes correlation of smoothed frame-difference energy. `lag_sp` maximizes
  cosine similarity of mean-centered motion maps pooled into 4 × 4 cells. The lag search
  covers ±16 frames with at least 11 overlapping differences. `whole_clip` is true
  when both peaks are nonnegative, both lags differ from the center by at least four
  frames, and the two lags agree within two frames. Inspect search-boundary hits manually.
- Each entry in `windows` is [start, energy lag, energy peak, map lag, map peak].
  Windows contain 32 differences, use a stride of eight and search ±12 frames. Maps use
  the quarter of cells with the highest temporal variation in the source. Constant source
  energy windows are skipped. `windowed` requires two successive scored windows satisfying
  the same lag conditions with energy peak ≥0.3 and map peak ≥0.5. Peaks are rounded to
  three decimal places before thresholding.
- True means **review the pair**. False means the test did not flag it. A null flag means
  insufficient evidence. Slow or repetitive motion, camera motion and moving backgrounds
  can make estimates ambiguous. These tests do not reliably measure finger closure or
  physical contact. The separate keypoint audit in the paper reports lags in source frames.

## Check the project page

Run this from a checkout containing the built site and its media manifest, with FFmpeg
and ffprobe on PATH.

```bash
python scripts/audit/check_site_timing.py --site site --out page-timing.json
```

This reproduces the simpler display check. For hero, gallery and combination clips, it
compares the motion energy of each edit with the first panel. It searches ±0.6 seconds
and marks absolute offsets of four frames or more, as well as unmeasurable signals,
for inspection. It does not modify the site or filter the dataset.

## When the fingers move at the wrong time

The arm can stay on its path while the fingers close too early. If the source
records **measured gripper opening**, you can test that finer timing separately.
This experimental diagnostic runs on CPU with NumPy and OpenCV (the `verify` extra).
It uses no generated joint states, masks or target annotations.

```bash
python -m manyworlds.verify.gripper_timing source.mp4 render.mp4 aperture.json
```

Use aligned, equal-length, equal-size videos from the same camera. Supply one
measured opening per source frame as a JSON array of numbers, or rows of openings
for multiple arms in common units. Apply the same frame mapping to the source video
and aperture before calling. Preserve the timing of the render. Commands can lead
the physical fingers, so command times alone can give a misleading lag.

1. At 320 × 240 grayscale resolution, subtract a blurred version of each frame.
   Compare local contrast between videos in 8 × 8 pixel tiles. Remove each tile's
   median discrepancy over time and average the eight strongest residuals per frame.
2. For each nonzero lag within ±16 frames, shift the aperture trace with edge
   hold. Take the largest absolute change across arms at each frame. Correlate
   this predicted disagreement with the observed visual residual over time.
3. A positive `lag` suggests late motion. A negative value suggests early motion.
   The best correlation is a ranking score. Even a correctly timed edit can have
   a nonzero best lag. A null lag means the test abstained. Inspect search
   boundaries manually. At the default radius the test needs at least 33 frames.

Pass `--threshold` to request a three-way `review` field. True means a score
strictly above your cutoff, false means below or equal, and null means insufficient
evidence. To reproduce the reference operating point, reserve entire trajectories
for calibration. On intact edited controls use the higher empirical 99th percentile
of scores, ranking abstentions below all scores. The reference cutoff was
0.6839750514944833. Recalibrate for the camera, frame rate and generator in use.

### Controlled replay check

The calibration and evaluation sets each contain 26 source trajectories from
RoboCasa and RoboTwin. Sort the source IDs within each simulator by the SHA-256
of their UTF-8 bytes, alternating from calibration to evaluation. Group all views
and edits from one source together. Apply the fixed cutoff once on the second set.
The denominators include abstentions.

| Evaluation set | Short-window flags | Aperture-based flags |
| --- | ---: | ---: |
| Gripper shifted by ±3, ±6 or ±12 frames | 1 / 468 | 186 / 468 |
| Of these, also visually edited | 0 / 156 | 43 / 156 |
| Intact visual edits | 0 / 780 | 18 / 780 |

Of the 186 flagged shifts, 183 had the correct direction and 127 were within
two frames of the imposed shift. The aperture test abstained on 29 shifted
and 296 intact pairs. The visual check has no access to measured aperture.
The two tests have different inputs and false-alarm rates. The reference
examples include 312 shifts without a visual edit, which are easier to detect.

This diagnostic assumes a common shift across arms and relies on visible
motion. Occlusion, camera motion, unrelated edits during a grasp, or an arm
moving out of view can invalidate the estimate. These controlled simulator
results do not measure performance on real robot videos or the H3 release.
The frozen v11 rule, clips, actions and frame indices are unchanged.
