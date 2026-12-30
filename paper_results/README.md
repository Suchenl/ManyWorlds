# Recompute the ManyWorlds results

Run one command from the repository root with Python 3.9 or newer.

```sh
python3 paper_results/reproduce.py
```

The script runs offline with the Python standard library. It reads the two
CSVs next to it, verifies their checksums and prints the estimates. Add
`--json` for unrounded counts and estimates. You can also copy this folder
alone and run `python3 reproduce.py` inside it.

## RoboTwin

[robotwin.csv](robotwin.csv) gives success counts for each task, setting
and training seed. Each of the six training conditions has 50 test episodes
per row. Summing the three seeds reproduces the task-by-setting counts in
the appendix of *One Trajectory, Many Worlds*. The same trained policies
appear across settings.

| Training data | Successes out of 3,600 | Mean success |
|---|---:|---:|
| Source demonstrations | 562 | 15.6% |
| 2D Aug | 1,071 | 29.8% |
| 2D Aug+ | 1,185 | 32.9% |
| Unverified | 1,052 | 29.2% |
| Verified | 1,380 | 38.3% |
| Verified + 2D Aug | 1,363 | 37.9% |

Each gain in the output subtracts the control's integer count from the
Verified count before division and rounding.

- **Selection.** Unverified draws random variants from the same candidate
  pool as Verified, matching the number added to each demonstration.
  Screening gains 9.1 percentage points overall and leads in 22 of 24
  task-by-setting cells. This measures the whole selection rule, including
  any change in the mix of edits.
- **Image augmentation.** 2D Aug+ adds illumination and shadows to the
  image transformations in 2D Aug. The image controls match variant counts
  per task. Verified gains 5.4 points over 2D Aug+ on average. Omitting
  Bell changes the difference to −0.8 points.

### Change the evaluation mix

The post hoc analysis groups New background and Mixed together. Let
`q` be their combined weight. Each receives `q/2`, and each remaining
setting receives `(1 - q)/4`. The tasks in each comparison have equal
weight. The gain over 2D Aug+ in percentage points is
`(1 - q) * gain_pp_q0 + q * gain_pp_q1`.

| Tasks | Other four only, q = 0 | New background and Mixed only, q = 1 | Zero crossing |
|---|---:|---:|---:|
| All four | −0.5 | +17.3 | 3.0% |
| Without Bell | −6.2 | +10.0 | 38.4% |

The script uses unrounded counts for the crossings. We chose the grouping
after seeing the outcomes. Mixed changes both visual and physical conditions.
The crossings describe these tasks and policies only. They cannot determine
a deployment threshold or the value of generation at equal total cost.

## Independent human audit

[audit.csv](audit.csv) summarizes the primary reviewer's judgments across
100 videos in three strata. Screening kept 60 videos, rejected 25 solely
on the start-state check and rejected 15 for other reasons. A video
qualifies when the recorded actions fit and the requested edit is complete.
A partial edit fails this joint criterion.

The first two numeric columns are raw counts. The remaining columns sum
sampling weights for all videos, qualifying videos and action-incompatible
videos within each stratum. Use the weighted totals for the point estimates.

| Estimate | Computation | Result |
|---|---|---:|
| Joint qualification before screening | All qualifying weight / all weight | 67.2% |
| Joint precision after screening | Kept qualifying weight / kept weight | 87.7% |
| Recall | Kept qualifying weight / all qualifying weight | 79.2% |
| Action incompatibility | Incompatible weight / total weight, first across all strata and then within kept videos | 23.9% to 3.3% |

This audit uses a different video pool from the policy experiment. These
aggregates reproduce the reported point estimates. Reconstructing paired
episode outcomes, individual reviews or bootstrap intervals would require
the original records. The script performs no policy training or evaluation.
