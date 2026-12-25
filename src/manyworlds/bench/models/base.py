"""Shared contract for UniRobo-Bench generator adapters.

An adapter turns (SourceRecord, EditRequest, track) into a backend job, sends it
to a resident GPU server, and writes generations/<run>/<source>__<request>/
{output.mp4, generation.json}. Adapters never run models in-process: the Cursor
host is shared, so all inference lives behind HTTP servers started with tgpu.
"""
from __future__ import annotations

import dataclasses
import json
import os
import queue
import re
import socket
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from manyworlds.bench.paths import BENCH_OUT, REPO
from manyworlds.bench.schema import EditRequest, GenerationRecord, SourceRecord, write_json

MODELS_CONFIG = REPO / "configs" / "bench" / "models_v1.json"
SERVERS_ROOT = BENCH_OUT / "servers"
SHARED_ROOT = BENCH_OUT / "generations" / "_shared"
SIM_CONTROLS = SHARED_ROOT / "sim_controls"
# producer provenance prefixes that must not condition any run (e.g. DROID FK renders, off by up to ~10% of width)
EXCLUDED_PROVENANCE = ("fk_render_approx",)
INPUTS_MARKER = "inputs_meta.json"            # written last by an input producer, next to source.json
REFERENCES_ROOT = BENCH_OUT / "references"     # per-request reference images: <request_id>.json + images


class Unsupported(Exception):
    """The model's interface cannot express this (request, track); record status=unsupported."""


class MissingInput(Exception):
    """A required input (FK render, sim control, reference) is absent; record status=failed."""


def load_models_config(path: str | Path | None = None) -> dict[str, Any]:
    return json.loads(Path(path or MODELS_CONFIG).read_text(encoding="utf-8"))


def unit_dir(out_root: str | Path, run: str, source_id: str, request_id: str) -> Path:
    return Path(out_root) / run / f"{source_id}__{request_id}"


def fill(template: str, **values: str) -> str:
    out = template
    for key, value in values.items():
        out = out.replace("{" + key + "}", str(value).strip())
    return out


def task_text(source: SourceRecord) -> str:
    return (source.task_sentence or source.task.replace("_", " ")).strip().rstrip(".")


HIDDEN_ARM_FRAC = 0.05   # an arm with >=2 visible keypoints in fewer frames than this is "out of view"
_BIMANUAL = re.compile(r"left arm: (?P<left>.+?); right arm: (?P<right>.+)")


def hidden_arm(gt_path: str) -> tuple[str, str] | None:
    """(visible side, hidden side) when exactly one of a left/right arm pair is ever in view."""
    try:
        with np.load(gt_path, allow_pickle=True) as g:
            names, vis = [str(n) for n in g["keypoint_names"]], g["keypoint_visible"].astype(bool)
    except (OSError, KeyError, ValueError):
        return None
    arms: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        if ":" in n:
            arms.setdefault(n.split(":")[0], []).append(i)
    if set(arms) != {"left", "right"}:
        return None
    seen = {a for a, ix in arms.items() if (vis[:, ix].sum(1) >= 2).mean() >= HIDDEN_ARM_FRAC}
    if len(seen) != 1:
        return None
    side = seen.pop()
    return side, "right" if side == "left" else "left"


def robot_text(source: SourceRecord) -> str:
    """Describing an arm that never enters the frame makes the generator draw one (a smeared ghost arm)."""
    desc = (source.robot_description or f"{source.embodiment} robot").strip().rstrip(".")
    h = hidden_arm(source.gt_path) if source.gt_path else None
    if h is None:
        return desc
    side, other = h
    m = _BIMANUAL.fullmatch(desc)
    if m:
        desc = f"{side} arm: {m[side]}"
    return f"{desc}; only the {side} arm is in view, the {other} arm stays outside the frame for the whole video " \
           f"and must not be drawn"


def text_prompt(template: str, source: SourceRecord, request: EditRequest) -> str:
    return fill(template, EDIT_TEXT=request.text, TASK_TEXT=task_text(source), ROBOT_DESCRIPTION=robot_text(source))


def fit_resolution(policy: dict[str, Any], width: int, height: int) -> tuple[int, int]:
    """Return (height, width) keeping the source aspect under a short-side or area policy."""
    m = int(policy.get("multiple", 16))
    if "short_side" in policy:
        scale = float(policy["short_side"]) / min(width, height)
    else:
        scale = (float(policy["area"]) / (width * height)) ** 0.5
    return max(m, round(height * scale / m) * m), max(m, round(width * scale / m) * m)


def linspace_indices(n_src: int, n_out: int) -> list[int]:
    if n_out <= 1 or n_src <= 1:
        return [0] * max(n_out, 1)
    return [round(i * (n_src - 1) / (n_out - 1)) for i in range(n_out)]


def h3_frame_count(n: int) -> int:
    n = max(int(n), 1)
    while n % 17 != 5:
        n += 1
    return n


def wan_frame_count(n: int, cap: int) -> int:
    """Largest 4k+1 <= min(n, cap) (Wan VAE temporal stride 4)."""
    n = max(1, min(int(n), int(cap)))
    return n - (n - 1) % 4


def source_dir(source: SourceRecord) -> Path:
    return Path(source.video_path).parent


def source_inputs(source: SourceRecord) -> dict[str, Any]:
    """Producer-supplied inputs next to the source (_queue/INPUT_SCHEMA.md); {} until the marker exists."""
    try:
        return json.loads((source_dir(source) / INPUTS_MARKER).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _entry(base: Path, entry: Any) -> tuple[list[str], str]:
    """Marker entry -> (existing absolute paths, provenance); entry is a path, a list, or {path|paths, provenance}."""
    if isinstance(entry, dict):
        paths, prov = entry.get("paths") or [entry.get("path")], str(entry.get("provenance", "provided"))
    else:
        paths, prov = entry if isinstance(entry, list) else [entry], "provided"
    out = [str(p if Path(p).is_absolute() else base / p) for p in paths if p]
    return (out if out and all(Path(p).exists() for p in out) else []), prov


def find_control(source: SourceRecord, kind: str) -> tuple[str | None, str]:
    """Sim/GT or producer control for ``kind``; provenance 'sim_gt', the producer's label, or 'missing'."""
    controls = source.extra.get("controls") or {}
    if controls.get(kind):
        return str(controls[kind]), str(source.extra.get("controls_provenance", "sim_gt"))
    entry = (source_inputs(source).get("controls") or {}).get(kind)
    if entry:
        paths, prov = _entry(source_dir(source), entry)
        if paths and prov.startswith(EXCLUDED_PROVENANCE):
            raise Unsupported(f"{source.source_id}: {kind} control is {prov}; excluded as conditioning input")
        if paths:
            return paths[0], prov
    if source.gt_kind == "exact":     # simulator sources may ship controls without a marker
        for name in (f"{kind}.mp4", f"{kind}.npz"):
            p = source_dir(source) / "controls" / name
            if p.exists():
                return str(p), "sim_gt"
    if (SIM_CONTROLS / source.source_id / "meta.json").exists():
        for name in (f"{kind}.mp4", f"{kind}.npz"):
            p = SIM_CONTROLS / source.source_id / "controls" / name
            if p.exists():
                return str(p), "sim_gt"
    return None, "missing"


def find_robot_only(source: SourceRecord) -> str:
    """Kinematics-rendered robot-only video (black background) for the action_only track."""
    for key in ("robot_only_video", "fk_render", "visual_action"):
        if source.extra.get(key):
            return str(source.extra[key])
    entry = source_inputs(source).get("robot_only")
    if entry:
        paths, prov = _entry(source_dir(source), entry)
        if paths and prov.startswith(EXCLUDED_PROVENANCE):
            raise Unsupported(f"{source.source_id}: robot-only render is {prov}; excluded from the action track")
        if paths:
            return paths[0]
    p = source_dir(source) / "robot_only.mp4"
    if source.gt_kind == "exact" and p.exists():
        return str(p)
    p = SIM_CONTROLS / source.source_id / "robot_only.mp4"
    if (SIM_CONTROLS / source.source_id / "meta.json").exists() and p.exists():
        return str(p)
    raise MissingInput(f"{source.source_id}: no robot-only FK render (extra.robot_only_video or robot_only.mp4)")


def find_references(source: SourceRecord, request: EditRequest) -> list[str]:
    """Reference images: per (source, request) marker entry > per-request marker > requests.jsonl."""
    entry = (source_inputs(source).get("references") or {}).get(request.request_id)
    if entry:
        paths, _prov = _entry(source_dir(source), entry)
        if paths:
            return paths
    try:
        meta = json.loads((REFERENCES_ROOT / f"{request.request_id}.json").read_text(encoding="utf-8"))
        paths, _prov = _entry(REFERENCES_ROOT, meta)
        if paths:
            return paths
    except (OSError, json.JSONDecodeError):
        pass
    return list(request.reference_images)


def with_references(source: SourceRecord, request: EditRequest) -> EditRequest:
    refs = find_references(source, request)
    return request if refs == list(request.reference_images) else dataclasses.replace(request, reference_images=refs)


class HttpClient:
    """POST JSON to a resident server; internal IPs must bypass http(s)_proxy."""

    def __init__(self, timeout: float = 4 * 3600):
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} from {url}: {exc.read().decode('utf-8', 'replace')[-4000:]}") from exc

    def healthy(self, url: str, timeout: float = 5.0) -> bool:
        try:
            with self._opener.open(url.rstrip("/") + "/health", timeout=timeout) as r:
                return bool(json.loads(r.read().decode("utf-8")).get("ok"))
        except Exception:
            return False


def discover(backend: str, root: str | Path | None = None, client: HttpClient | None = None) -> list[str]:
    """Healthy endpoints for ``backend``: a dir of endpoint JSONs, a URL file, or a comma list."""
    client = client or HttpClient()
    spec = str(root or SERVERS_ROOT / backend)
    path = Path(spec)
    urls: list[str] = []
    if path.is_dir():
        for f in sorted(path.glob("*.json")):
            try:
                payload = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if payload.get("variant", "full") == "full" or payload.get("backend") == backend:
                urls.append(payload["url"])
    elif path.is_file():
        urls = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        urls = [x.strip() for x in spec.split(",") if x.strip().startswith("http")]
    return sorted({u for u in urls if client.healthy(u)})


class EndpointPool:
    """Idle-endpoint queue; endpoints can join (``add``) and leave (``drop``) while jobs run."""

    def __init__(self, urls: list[str]):
        if not urls:
            raise RuntimeError("no healthy endpoints")
        self.urls: list[str] = []
        self._q: queue.Queue[str] = queue.Queue()
        for u in urls:
            self.add(u)

    def add(self, url: str) -> bool:
        if url in self.urls:
            return False
        self.urls.append(url)
        self._q.put(url)
        return True

    def drop(self, url: str) -> None:
        if url in self.urls:
            self.urls.remove(url)

    def acquire(self, timeout: float | None = None) -> str:
        while True:
            url = self._q.get(timeout=timeout)
            if url in self.urls:
                return url

    def release(self, url: str) -> None:
        if url in self.urls:
            self._q.put(url)


class EditedFirstFrame:
    """Shared, model-independent edited first frame (Qwen-Image-Edit on source frame 0).

    One image per (source, request), cached on disk and reused by every run that
    needs an image condition, so no evaluated video model feeds another.
    """

    def __init__(self, cfg: dict[str, Any], prompts: dict[str, str], *, pool: EndpointPool | None = None,
                 client: HttpClient | None = None, cache_dir: str | Path | None = None):
        self.cfg = cfg
        self.template = prompts[cfg["prompt"]]
        self.pool = pool
        self.client = client or HttpClient()
        self.cache_dir = Path(cache_dir or REPO / cfg["cache_dir"])

    def path_for(self, source: SourceRecord, request: EditRequest) -> Path:
        return self.cache_dir / f"{source.source_id}__{request.request_id}.png"

    def get(self, source: SourceRecord, request: EditRequest) -> str:
        out = self.path_for(source, request)
        if out.exists():
            return str(out)
        if self.pool is None:
            raise MissingInput(f"edited first frame {out.name} not cached and no qwen_image_edit endpoint")
        job = {
            "source_video": source.video_path,
            "frame_index": 0,
            "prompt": text_prompt(self.template, source, request),
            "steps": int(self.cfg["num_inference_steps"]),
            "seed": int(self.cfg["seed"]),
            "out": str(out.resolve()),
        }
        for _attempt in range(3):
            try:
                url = self.pool.acquire(timeout=3600)
            except queue.Empty:
                raise MissingInput(f"edited first frame {out.name}: no idle qwen_image_edit endpoint for 1 h") from None
            try:
                self.client.post(url.rstrip("/") + "/v1/generate", {"job": job})
            except (urllib.error.URLError, ConnectionError):
                self.pool.drop(url)   # server gone; the driver re-adds it if it comes back healthy
                continue
            finally:
                self.pool.release(url)
            break
        if not out.exists():
            raise MissingInput(f"image-edit server returned but {out} is missing")
        return str(out)


class Generator:
    """One (model, track) run. Subclasses implement ``prepare``; ``generate`` is shared."""

    tracks: tuple[str, ...] = ()
    backend: str = ""

    def __init__(self, run: str, cfg: dict[str, Any], prompts: dict[str, Any], *,
                 client: HttpClient | None = None, edited_first_frame: EditedFirstFrame | None = None,
                 config_version: str = "models_v1"):
        self.run = run
        self.cfg = cfg
        self.prompts = prompts
        self.client = client or HttpClient()
        self.eff = edited_first_frame
        self.config_version = config_version
        self.backend = cfg.get("backend", self.backend)
        if cfg["track"] not in self.tracks:
            raise ValueError(f"{run}: adapter {type(self).__name__} does not serve track {cfg['track']}")

    @property
    def track(self) -> str:
        return self.cfg["track"]

    def check(self, source: SourceRecord, request: EditRequest) -> None:
        domains = self.cfg.get("domains")
        if domains and source.domain not in domains:
            raise Unsupported(f"{self.cfg['model']} only runs on {domains}; source domain is {source.domain}")
        if self.track == "source_video_ref" and not request.reference_images:
            raise Unsupported("source_video_ref track needs a request with reference_images")

    def prepare(self, source: SourceRecord, request: EditRequest, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (job sent to the server, fields for GenerationRecord: prompt/inputs/extra)."""
        raise NotImplementedError

    def execute(self, job: dict[str, Any], endpoint: str) -> dict[str, Any]:
        return self.client.post(endpoint.rstrip("/") + "/v1/generate", {"job": job})

    def reference_image(self, source: SourceRecord, request: EditRequest) -> tuple[str, str]:
        """Resolve cfg['reference_image'] -> (path, provenance)."""
        mode = self.cfg.get("reference_image") or self.cfg.get("conditioning_image")
        if mode == "request":
            if not request.reference_images:
                raise Unsupported(f"{self.cfg['model']} has no text input; request {request.request_id} has no reference image")
            return request.reference_images[0], "request"
        if mode == "edited_first_frame":
            if self.eff is None:
                raise MissingInput("edited_first_frame provider not configured")
            return self.eff.get(source, request), "edited_first_frame(qwen_image_edit_2511)"
        raise ValueError(f"{self.run}: unknown reference_image mode {mode!r}")

    def generate(self, source: SourceRecord, request: EditRequest, track: str, out_dir: str | Path,
                 endpoint: str | None = None) -> GenerationRecord:
        if track != self.track:
            raise ValueError(f"{self.run} serves {self.track}, got {track}")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        output = out_dir / "output.mp4"
        base = dict(model=self.run, track=track, source_id=source.source_id, request_id=request.request_id,
                    output_path=str(output), seed=self.cfg.get("seed"), prompt="")
        extra: dict[str, Any] = {"backbone": self.cfg["model"], "config_version": self.config_version,
                                 "adapter": type(self).__name__}
        t0 = time.time()
        request = with_references(source, request)
        try:
            self.check(source, request)
            job, fields = self.prepare(source, request, out_dir)
        except Unsupported as exc:
            rec = GenerationRecord(**base, status="unsupported", extra={**extra, "reason": str(exc)})
            rec.output_path = ""
            write_json(rec, out_dir / "generation.json")
            return rec
        except MissingInput as exc:
            rec = GenerationRecord(**base, status="failed", extra={**extra, "error": f"MissingInput: {exc}"})
            write_json(rec, out_dir / "generation.json")
            return rec
        base["prompt"] = fields.get("prompt", "")
        inputs = fields.get("inputs", {})
        extra.update(fields.get("extra", {}))
        (out_dir / "job.json").write_text(json.dumps(job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            if endpoint is None:
                raise RuntimeError(f"no endpoint for backend {self.backend}")
            result = self.execute(job, endpoint)
            if not output.exists():
                raise RuntimeError(f"server finished but {output} is missing")
            status = "ok"
            extra.update(server=self._server_meta(result), endpoint=endpoint)
            for key in ("frames", "fps", "height", "width", "peak_mem_gb", "elapsed_sec", "checkpoint"):
                if key in result and result[key] is not None:
                    extra.setdefault(key, result[key])
        except Exception as exc:
            status = "failed"
            extra.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:], endpoint=endpoint)
        rec = GenerationRecord(**base, inputs=inputs, status=status, seconds=round(time.time() - t0, 1), extra=extra)
        write_json(rec, out_dir / "generation.json")
        return rec

    @staticmethod
    def _server_meta(result: dict[str, Any]) -> dict[str, Any]:
        keep = ("host", "cuda_visible_devices", "gpu_name", "elapsed_sec", "peak_mem_gb", "checkpoint", "error",
                "resolution", "frames", "steps", "seed", "lora")
        return {k: result[k] for k in keep if k in result}


def record_ok(path: Path) -> bool:
    """True when a finished unit can be skipped on resume."""
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if rec.get("status") == "unsupported":
        return True
    return rec.get("status") == "ok" and Path(rec.get("output_path", "")).exists()


def endpoint_payload(backend: str, port: int, **extra: Any) -> dict[str, Any]:
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        ip = probe.getsockname()[0]
        probe.close()
    except OSError:
        ip = socket.gethostname()
    return {"backend": backend, "url": f"http://{ip}:{port}", "host": socket.gethostname(), "pid": os.getpid(),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), **extra}


__all__ = [
    "EditedFirstFrame", "EndpointPool", "Generator", "HttpClient", "MissingInput", "Unsupported",
    "asdict", "discover", "find_control", "find_robot_only", "fit_resolution", "h3_frame_count",
    "linspace_indices", "load_models_config", "record_ok", "text_prompt", "unit_dir", "wan_frame_count",
]
