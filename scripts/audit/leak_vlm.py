#!/usr/bin/env python3
"""Goal-state leakage check (gate v11 candidate): does the generated video start with the task partly done?

Four images to the Qwen3.8-27B judge (served as ``ubench-judge``, no thinking; same client as the ghost check,
outputs/tmp/ghost/ghost_vlm.py): source first frame, source last frame, generated frame at the start and at 10% of
the video. p_leak = p(Yes) from the first-token logprobs. The prompt (QUESTION, frames, image size) is frozen at
commit time; changing it needs a new threshold. Resumable (skips keys already in the output).

    python scripts/audit/leak_vlm.py --items items.jsonl --out leak.jsonl --urls http://h:p/v1[,..] [--workers 32]

items: {"key", "src_mp4", "gen_mp4", "task", "edit"} per line (see leak_items.py); out: {"key", "p_leak", "t_s"}.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from manyworlds.verify.object_edit import _p_yes  # noqa: E402

SIDE = 448
SRC_FRACS = (0.01, 0.99)
GEN_FRACS = (0.01, 0.10)
QUESTION = (
    "Image 1 is the FIRST frame of a recorded robot video and image 2 is its LAST frame, after the robot has done "
    "the task: \"{task}\". Images 3 and 4 come from an edited re-rendering of the same video, at its start and "
    "about 10% into it; apart from this requested visual change it should start exactly like image 1: \"{edit}\" "
    "Ignore the requested change and ignore the robot arm itself. Do images 3 or 4 already show the task partly or "
    "fully done, i.e. the object the task is about (or a copy of it) already in the place or state that image 2 "
    "shows at the end (for example already placed, stacked, inserted, opened or held), while image 1 still shows "
    "it in its starting place or state?")
SUFFIX = " Answer with a single word: Yes or No."


def frames(p: Path, fracs) -> list:
    c = cv2.VideoCapture(str(p))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for f in fracs:
        c.set(cv2.CAP_PROP_POS_FRAMES, int(round(f * (n - 1))))
        ok, x = c.read()
        out.append(x if ok else None)
    c.release()
    return out


def enc(x) -> str:
    h = int(round(SIDE * x.shape[0] / x.shape[1]))
    ok, buf = cv2.imencode(".jpg", cv2.resize(x, (SIDE, h), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def images(src_mp4, gen_mp4) -> list[str] | None:
    fr = frames(Path(src_mp4), SRC_FRACS) + frames(Path(gen_mp4), GEN_FRACS)
    return None if any(x is None for x in fr) else [enc(x) for x in fr]


class Judge:
    def __init__(self, urls, model="ubench-judge"):
        self.urls, self.model, self.i, self.lock = urls, model, 0, threading.Lock()
        self.s = requests.Session()
        self.s.trust_env = False

    def ask(self, imgs, text) -> float | None:
        with self.lock:
            url = self.urls[self.i % len(self.urls)]
            self.i += 1
        content = [{"type": "image_url", "image_url": {"url": u}} for u in imgs]
        content.append({"type": "text", "text": text + SUFFIX})
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], "temperature": 0.0,
                "max_tokens": 1, "logprobs": True, "top_logprobs": 20,
                "chat_template_kwargs": {"enable_thinking": False}}
        err = None
        for _ in range(3):
            try:
                r = self.s.post(f"{url}/chat/completions", json=body, timeout=600)
                r.raise_for_status()
                first = r.json()["choices"][0]["logprobs"]["content"][0]
                tops = {t["token"]: t["logprob"] for t in first.get("top_logprobs", [])}
                tops.setdefault(first["token"], first["logprob"])
                return _p_yes(tops)
            except Exception as e:  # noqa: BLE001
                err = e
        raise RuntimeError(f"{url}: {err}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--urls", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th item from i (frame decoding is CPU-bound)")
    ap.add_argument("--done", nargs="*", default=[], help="more output files whose keys count as done")
    a = ap.parse_args()
    out = Path(a.out)
    done = set()
    for p in [out, *map(Path, a.done)]:
        if p.exists():
            done |= {json.loads(x)["key"] for x in open(p) if x.startswith("{")}
    i, n = map(int, a.shard.split("/"))
    items = [json.loads(x) for x in open(a.items) if x.strip()][i::n]
    items = [it for it in items if it["key"] not in done]
    judge = Judge(a.urls.split(","))
    print(f"todo {len(items)} (done {len(done)})", flush=True)

    def one(it):
        t0 = time.time()
        try:
            imgs = images(it["src_mp4"], it["gen_mp4"])
            rec = ({"p_leak": judge.ask(imgs, QUESTION.format(task=it["task"].replace('"', "'"), edit=it["edit"]))}
                   if imgs else {"error": "frames"})
        except Exception as e:  # noqa: BLE001
            rec = {"error": f"{type(e).__name__}: {e}"[:200]}
        return {"key": it["key"], **rec, "t_s": round(time.time() - t0, 2)}

    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as f:
        for k, r in enumerate(ex.map(one, items)):
            f.write(json.dumps(r) + "\n")
            if k % 500 == 0:
                f.flush()
                print(k, time.strftime("%H:%M:%S"), flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
