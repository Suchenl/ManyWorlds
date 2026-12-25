#!/usr/bin/env python
"""Score one model's generations with the frozen realism metrics. Remote GPU only.

  tgpu --ip <ip from ssh_tunnel/nodes.tsv> bash -lc 'cd $REPO && CUDA_VISIBLE_DEVICES=k $ENV/bin/python \
      scripts/bench_realism_score.py --model cosmos_transfer2_5 [--phyjudge-api http://host:29673/v1]'

Per video -> ScoreRecord.metrics keys p_real, p_auth, phyjudge_* (merged, other keys untouched).
Set level -> outputs/bench/realism_sets/<model>.json (JEDi vs real pool, bootstrap CI).
--sources scores outputs/bench/sources/*/source.mp4 instead (writes the source_sim JEDi anchor, no ScoreRecords).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.paths import BENCH_OUT  # noqa: E402
from manyworlds.bench.realism import jedi as J  # noqa: E402
from manyworlds.bench.realism.features import N_FRAMES, DinoV3CLS, VJEPA21  # noqa: E402
from manyworlds.bench.realism.pool import load_pool  # noqa: E402
from manyworlds.bench.realism.preprocess import (  # noqa: E402
    FORENSIC, SPECS, cache_path, canonicalize_file, central_window, decode, uniform_indices)
from manyworlds.bench.realism.probe import Probe  # noqa: E402
from manyworlds.bench.realism.scoring import merge_metrics, write_set  # noqa: E402
from manyworlds.bench.schema import GenerationRecord, SourceRecord  # noqa: E402

MODELS = REPO / "outputs/bench/realism_models"


def collect(model: str | None, sources: bool) -> list[dict]:
    if sources:
        out = []
        for p in sorted((BENCH_OUT / "sources").glob("*/source.json")):
            s = SourceRecord(**json.loads(p.read_text()))
            out.append({"id": f"src/{s.source_id}", "path": s.video_path, "caption": s.task_sentence or s.task, "rec": None})
        return out
    out = []
    for p in sorted((BENCH_OUT / "generations" / model).glob("*/generation.json")):
        g = GenerationRecord(**json.loads(p.read_text()))
        if g.status != "ok" or not Path(g.output_path).exists():
            continue
        src = BENCH_OUT / "sources" / g.source_id / "source.json"
        cap = ""
        if src.exists():
            s = json.loads(src.read_text())
            cap = s.get("task_sentence") or s.get("task", "")
        out.append({"id": f"gen/{model}/{g.source_id}__{g.request_id}", "path": g.output_path, "caption": cap, "rec": g})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--sources", action="store_true")
    ap.add_argument("--pool", default=str(REPO / "configs/bench/realism_pool.json"))
    ap.add_argument("--pool-features", default=str(REPO / "outputs/bench/realism_cache/features/pool.npz"))
    ap.add_argument("--phyjudge-api", default=None)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    assert args.model or args.sources

    items = collect(args.model, args.sources)
    print(f"{len(items)} videos", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        canon = list(ex.map(lambda it: str(canonicalize_file(it["path"], cache_path(it["id"]))), items))

    dino, vj = DinoV3CLS(), VJEPA21()
    probe = Probe.load(MODELS / "p_real_probe.json")
    det = None
    det_cfg = MODELS / "p_auth_detector.json"
    if det_cfg.exists():
        from manyworlds.bench.realism import detectors as D

        c = json.loads(det_cfg.read_text())
        det = D.build(c["detector"], **({"ckpt": c["ckpt"]} if c.get("ckpt") and c["detector"] == "effort" else {}))
        det_spec, det_cache = SPECS[c.get("preprocess", {}).get("spec", "canon")]
        if det_spec is FORENSIC:
            det.decode_size = 0
        with ThreadPoolExecutor(args.workers) as ex:
            det_canon = list(ex.map(lambda it: str(canonicalize_file(it["path"], cache_path(it["id"], det_cache), c=det_spec)), items))
    judge = None
    if args.phyjudge_api:
        from manyworlds.bench.realism.phyjudge import PhyJudge

        judge = PhyJudge(api_base=args.phyjudge_api)

    feats = []
    for j, (it, cp) in enumerate(zip(items, canon)):
        v = decode(cp)
        cls = dino(v[uniform_indices(len(v), N_FRAMES)])
        vf = vj(v[central_window(len(v), N_FRAMES)][None])[0]
        feats.append(vf)
        if args.sources:
            continue
        m = {"p_real": float(probe.p_real(cls.mean(0))[0])}
        extra = {"canonical": cp}
        if det is not None:
            m["p_auth"] = det.video(det_canon[j])["p_auth"]
            extra["p_auth_input"] = det_canon[j]
        if judge is not None:
            pj = judge.score(it["path"], it["caption"] or "A robot manipulates objects on a table.")
            m.update(pj["metrics"])
            extra["phyjudge_raw"] = pj["raw"]
        g = it["rec"]
        merge_metrics(g.model, g.source_id, g.request_id, m, extra=extra)
    feats = np.stack(feats) if feats else np.zeros((0, 1024))

    pf = np.load(args.pool_features)
    entries, _ = load_pool(args.pool)
    real_ids = {e.id for e in entries if e.label == 1}
    ref = pf["vjepa"][[str(i) in real_ids for i in pf["ids"]]]
    name = "_source_sim" if args.sources else args.model
    payload = {"model": name, "reference": "realism pool, all real entries", "feature": "vjepa2_1_vitl mean tokens",
               **J.jedi_bootstrap(ref, feats)}
    np.savez(REPO / f"outputs/bench/realism_cache/features/{name}.npz", ids=np.array([i["id"] for i in items]), vjepa=feats)
    write_set(name, payload)
    print(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
