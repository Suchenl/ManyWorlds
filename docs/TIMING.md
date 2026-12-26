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
