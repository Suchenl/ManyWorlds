# Source collection licenses (for the ManyWorlds dataset card)

Checked 2026-10-09 against the official project page / dataset card listed in each row. LeRobot conversions on the Hub
(`lerobot/*`, `IPEC-COMMUNITY/*`) carry converter-default tags (often `apache-2.0`) that do **not** override the
upstream license; the upstream terms below govern.

| Collection (paper key) | License | Commercial use | Attribution / share-alike | Verified at |
|---|---|---|---|---|
| RoboCasa (`nasiriany2024robocasa`) | Code MIT; assets and datasets CC BY 4.0 | Allowed | Attribution | https://github.com/robocasa/robocasa (README, License) |
| RoboTwin 2.0 (`chen2025robotwin2`) | MIT (code repo and HF dataset) | Allowed | Keep copyright notice | https://github.com/RoboTwin-Platform/RoboTwin ; https://huggingface.co/datasets/TianxingChen/RoboTwin2.0 (tag `license:mit`) |
| DROID (`khazatsky2024droid`) | CC BY 4.0 | Allowed | Attribution | Paper (arXiv 2403.12945, "full dataset under CC-BY 4.0"); license file at `gs://gresearch/robotics/droid/1.0.0/CC-BY-4.0` (https://github.com/droid-dataset/droid/issues/62) |
| RoboMIND 2.0 (`hou2025robomind2`) | Apache 2.0 | Allowed | Attribution + license notice | https://modelscope.cn/datasets/X-Humanoid/RoboMIND2.0 (License: Apache License 2.0); https://huggingface.co/datasets/x-humanoid-robomind/RoboMIND2.0 |
| AgiBot World (`bu2025agibotworld`) | CC BY-NC-SA 4.0 (AgiBot World Community License Agreement, gated) | **Not allowed** | Attribution, share-alike | https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta |
| Galaxea Open-World Dataset (`jiang2025galaxea`) | CC BY-NC-SA 4.0 (gated) | **Not allowed** | Attribution, share-alike | https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset (tag `license:cc-by-nc-sa-4.0`) |
| RealSource-World (`realsourceworld2025`) | CC BY-NC-SA 4.0 (RealSource World Community License Agreement, gated) | **Not allowed** (commercial data sold separately by RealMan) | Attribution, share-alike | https://huggingface.co/datasets/RealSourceData/RealSource-World |
| RH20T (`fang2024rh20t`) | Mixed: split into RH20T-C (commercial) and RH20T-NC (non-commercial) subsets | **Unclear per config** — treat as non-commercial unless the used configs are confirmed RH20T-C | Not stated; cite paper | https://rh20t.github.io/ (License section; contact fhaoshu@gmail.com) |
| OXE Fractal / RT-1 (`brohan2023rt1`, `openx2023`) | CC BY 4.0 (OXE "all other materials"; software Apache 2.0) | Allowed | Attribution | https://github.com/google-deepmind/open_x_embodiment (README, License and Disclaimer) |
| OXE Bridge / BridgeData V2 (`walke2023bridgedata`, `openx2023`) | CC BY 4.0 via OXE release; training code MIT | Allowed | Attribution | https://github.com/google-deepmind/open_x_embodiment ; https://github.com/rail-berkeley/bridge_data_v2 (code LICENSE MIT). BridgeData project page states no data license. |
| RoboChallenge Table30 (`yakefu2025robochallenge`) | **No license stated** on the HF card (empty metadata); described as "fully open to the community" | **Unknown** — do not assume; ask support@robochallenge.ai | Cite tech report | https://huggingface.co/datasets/RoboChallenge/Table30 ; https://robochallenge.ai |
| Dexora (`zhang2026dexora`) | MIT | Allowed | Keep copyright notice | https://huggingface.co/datasets/Dexora/Dexora_Real-World_Dataset (tag `license:mit`) |

## Consequences for the release

- Units derived from AgiBot World, Galaxea, and RealSource-World inherit CC BY-NC-SA 4.0: the release (or at least
  these subsets) must be non-commercial and shared under the same license. `source.json` already marks them with
  `extra.license_non_commercial = true`.
- RH20T and RoboChallenge Table30 need confirmation from the owners before any license other than research-only
  is claimed for their derived units.
- All other sources permit redistribution of derivatives with attribution; the dataset card should cite each paper.
