"""Check the motion timing of source-first comparison grids on the project page."""
import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from manyworlds.verify.timing import motion_energy, peak_lag


def measure(path, cols, rows, names):
    info = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate", "-of", "json", str(path)])
    stream = json.loads(info)["streams"][0]
    fps = float(Fraction(stream["r_frame_rate"]))
    width = 96 * cols
    height = round(stream["height"] * width / stream["width"] / 2) * 2
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                                   f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    video = np.frombuffer(raw, np.uint8).reshape(-1, height, width)
    h = height // rows
    if len(names) > rows * cols or len(names) < 2 or len(video) < 12:
        raise ValueError(f"Invalid panel layout or clip too short: {path}")
    for i, name in enumerate(names):
        r, c = divmod(i, cols)
        energy = motion_energy(video[:, r*h:(r+1)*h, c*96:(c+1)*96])
        if i == 0:
            source = energy
            continue
        lag, peak = peak_lag(source, energy, round(0.6 * fps)) if energy.std() >= 1e-3 else (None, None)
        yield {"panel": name, "lag_xcorr": lag, "peak_corr": peak, "fps": fps,
               "review": lag is None or abs(lag) >= 4}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path("site"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    site = args.site.resolve()
    manifest = site / "data/media.json"
    if not manifest.exists():
        manifest = site.parent / "site_src/data/media.json"
    media = json.loads(manifest.read_text())
    result = []
    for group in ("hero", "gallery", "combo"):
        for item in media[group]:
            video = item["video"]
            path = (site / video["src"]).resolve()
            if not path.is_relative_to(site):
                raise ValueError("Video must be inside the site directory")
            names = item.get("panels") or ["source", item.get("family", "edit")]
            panels = list(measure(path, video["cols"], video["rows"], names))
            result.append({"kind": group, "src": video["src"], "panels": panels})
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    panels = [p for clip in result for p in clip["panels"]]
    print(f"{len(result)} clips, {len(panels)} comparisons, {sum(p['review'] for p in panels)} to review")


if __name__ == "__main__":
    main()
