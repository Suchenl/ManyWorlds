#!/usr/bin/env python3
"""Side-by-side review clips for the human audit: source reference (left) | generated video (right) stacked into ONE
H.264 file per item, so the two halves are frame-synchronous by construction. Both halves are the model-geometry
files of the generation dir (output_source.mp4 = the source as fed to the model, output.mp4 = the generation; same
frame count and fps), scaled to a common height. File names are the anonymous item ids. Run on a remote CPU node.

    python scripts/audit/build_media.py [--sample outputs/tmp/audit/sample.jsonl] [--practice scripts/audit/practice_items.json]

Writes <audit>/media/<item>.mp4 and <audit>/media_meta.json ({item: {frames, fps, seconds, src_wh, gen_wh}}).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", os.path.expandvars("${MANYWORLDS_OUTPUT}/prod")))


def ffmpeg_bin() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def probe(p: Path) -> dict:
    import cv2
    c = cv2.VideoCapture(str(p))
    d = {"w": int(c.get(3)), "h": int(c.get(4)), "fps": c.get(5), "frames": int(c.get(7))}
    c.release()
    return d


def build(item: str, gen_dir: Path, out: Path, height: int, ff: str) -> dict:
    src, gen = gen_dir / "output_source.mp4", gen_dir / "output.mp4"
    if not (src.exists() and gen.exists()):
        return {"error": f"missing {src.exists()=} {gen.exists()=}"}
    ps, pg = probe(src), probe(gen)
    dst = out / f"{item}.mp4"
    if not dst.exists():
        fc = (f"[0:v]scale=-2:{height},setsar=1,fps={pg['fps'] or 24}[a];"
              f"[1:v]scale=-2:{height},setsar=1,fps={pg['fps'] or 24}[b];"
              f"[a]pad=iw+8:ih:0:0:white[a2];[a2][b]hstack=inputs=2[v]")
        cmd = [ff, "-y", "-loglevel", "error", "-i", str(src), "-i", str(gen), "-filter_complex", fc, "-map", "[v]",
               "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "2",
               "-movflags", "+faststart", "-shortest", str(dst.with_suffix(".tmp.mp4"))]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            return {"error": p.stderr[-500:]}
        dst.with_suffix(".tmp.mp4").replace(dst)
    fps = pg["fps"] or 24
    return {"frames": min(ps["frames"], pg["frames"]), "fps": fps, "seconds": round(min(ps["frames"], pg["frames"]) / fps, 2),
            "src_wh": [ps["w"], ps["h"]], "gen_wh": [pg["w"], pg["h"]], "frame_mismatch": ps["frames"] != pg["frames"],
            "fps_mismatch": abs((ps["fps"] or 0) - (pg["fps"] or 0)) > 0.01}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default=str(REPO / "outputs/tmp/audit/sample.jsonl"))
    ap.add_argument("--practice", default=str(REPO / "scripts/audit/practice_items.json"))
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    audit = Path(args.sample).parent
    out = audit / "media"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s["item"], Path(s["gen_dir"])) for s in map(json.loads, open(args.sample))]
    jobs += [(p["item"], W / "generations" / p["run"] / p["unit"]) for p in json.load(open(args.practice))["items"]]
    ff = ffmpeg_bin()
    with ThreadPoolExecutor(args.workers) as ex:
        res = dict(zip([j[0] for j in jobs], ex.map(lambda j: build(j[0], j[1], out, args.height, ff), jobs)))
    (audit / "media_meta.json").write_text(json.dumps(res, indent=0))
    bad = {k: v for k, v in res.items() if "error" in v}
    secs = [v["seconds"] for v in res.values() if "seconds" in v]
    mismatch = {k: v for k, v in res.items() if v.get("frame_mismatch") or v.get("fps_mismatch")}
    print(json.dumps({"items": len(res), "errors": len(bad), "frame_or_fps_mismatch": len(mismatch),
                      "mean_s": round(sum(secs) / max(1, len(secs)), 2), "total_min": round(sum(secs) / 60, 1),
                      "first_errors": dict(list(bad.items())[:3]), "first_mismatch": dict(list(mismatch.items())[:3])}))
    if bad or mismatch:
        raise SystemExit("MEDIA QA FAILED: do not start human labeling until clips are repaired and rebuilt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
