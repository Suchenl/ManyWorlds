#!/usr/bin/env python3
"""Tiny blinded labeling server for the human audit (stdlib only; one page, one JSONL per annotator).

    python scripts/audit/label_server.py [--audit-dir outputs/tmp/audit] [--port 8771]
    python scripts/audit/label_server.py --set f2=outputs/tmp/human_calib_f2 --set dev400=outputs/tmp/human_calib400
    # exposed through the dev-machine web gateway (port 8890) as the proxy mount /human_audit/

Several sets can be served at once (--set NAME=DIR, repeatable; the first is the default, the others are reached with
?set=NAME on the page URL). The page only ever sees items_public.json (anonymous item id, task sentence, requested
edit, clip) and the practice items; the key (sample.jsonl: gate decisions, scores, strata) is never read here, and the
A2 membership (assignments.json double_items, or the legacy per-item "double" flag) is applied server-side and never
sent. <set>/page.json lists the questions shown (legacy sets without it use the original default set). Practice items are shown when their
clip exists in <set>/media. Each annotator gets the items in a fixed random order seeded by their id. Every answer
change is appended to <set>/labels/<annotator>.jsonl (last line per item wins), so a reload or a new browser resumes
where the annotator stopped. Annotator ids starting with TEST_ write to <set>/labels_test/ instead (smoke tests; the
analysis never reads that directory).

Endpoints (relative, so the gateway prefix can be stripped; all take ?set=): GET / | api/items?a= | api/labels?a= |
api/progress | media/<item>.mp4 (Range); POST api/label {a, item, answers, note, complete, elapsed_s, practice}.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")
ITEM_RE = re.compile(r"^[A-Za-z0-9]{1,24}$")
SET_RE = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")
TEST_PREFIX = "TEST_"
DEFAULT_QUESTIONS = ["robot", "camera", "object", "ghost", "edit", "usable"]
F2_PROTOCOL_VERSION = "f2_fourq_20261022"
F2_ANSWERS = {
    "action_compatible": {"yes", "no", "unsure"},
    "start_state": {"no", "yes", "unsure"},
    "edit_completion": {"complete", "partial", "no", "unsure"},
    "overall_usability": {"yes", "no", "unsure"},
}
F2_ISSUE_REASONS = {"robot_motion", "object_behavior", "camera", "ghost_robot", "visibility", "other"}
PROMPT_ZH = json.loads((HERE / "human_audit_prompts_zh.json").read_text())
LOCK = threading.Lock()


def f2_needs_issue_reasons(answers: dict) -> bool:
    return answers.get("action_compatible") == "no" or (
        answers.get("overall_usability") == "no"
        and answers.get("start_state") != "yes"
        and answers.get("edit_completion") not in {"partial", "no"}
    )


class App:
    def __init__(self, audit: Path, seed: int, name: str = "default"):
        self.audit, self.name = audit, name
        self.labels = audit / "labels"
        self.labels.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        meta = json.loads((audit / "media_meta.json").read_text()) if (audit / "media_meta.json").exists() else {}
        self.items = [dict(x, seconds=(meta.get(x["item"]) or {}).get("seconds"),
                           fps=(meta.get(x["item"]) or {}).get("fps"))
                      for x in json.loads((audit / "items_public.json").read_text())]
        self.ids = {x["item"] for x in self.items}
        ap = audit / "assignments.json"
        self.assign = json.loads(ap.read_text()) if ap.exists() else {}
        self.double = set(self.assign.get("double_items") or [x["item"] for x in self.items if x.get("double")])
        pg = audit / "page.json"
        self.page = json.loads(pg.read_text()) if pg.exists() else {}
        self.protocol_version = self.page.get("protocol_version")
        self.questions = self.page.get("questions") or DEFAULT_QUESTIONS
        if name == "f2" and (self.protocol_version != F2_PROTOCOL_VERSION or self.questions != list(F2_ANSWERS)):
            raise RuntimeError(f"{audit}/page.json is outdated; rebuild frozen final f2 sample before starting server")
        code_file = audit / "access_codes.json"
        if self.protocol_version == F2_PROTOCOL_VERSION and not code_file.exists():
            raise RuntimeError(f"{code_file} missing: run scripts/audit/issue_review_codes.py BEFORE serving final audit")
        self.access_codes = json.loads(code_file.read_text()) if code_file.exists() else {}
        pr = [p for p in json.loads((HERE / "practice_items.json").read_text())["items"]
              if (audit / "media" / f"{p['item']}.mp4").is_file()]
        missing_practice_translations = sorted(p["item"] for p in pr if p["item"] not in PROMPT_ZH["practice"])
        if missing_practice_translations:
            raise RuntimeError("练习样本缺少中文任务或编辑译文：" + ", ".join(missing_practice_translations))
        self.practice = [{"item": p["item"], "media": f"media/{p['item']}.mp4", "type": p["type"],
                          "ref": {**{k: v for k, v in p["ref"].items() if k in self.questions},
                                 **({"issue_reasons": p["ref"]["issue_reasons"]} if "issue_reasons" in p["ref"] else {})},
                          "explain": p["explain_zh"], "task": p.get("task", ""), "edit": p.get("edit", ""),
                          "task_zh": PROMPT_ZH["practice"][p["item"]]["task"],
                          "edit_zh": PROMPT_ZH["practice"][p["item"]]["edit"],
                          "seconds": (meta.get(p["item"]) or {}).get("seconds"),
                          "fps": (meta.get(p["item"]) or {}).get("fps")}
                         for p in pr]
        self.pids = {p["item"] for p in self.practice}
        self._fill_practice_text(pr)

    def _fill_practice_text(self, pr):
        if all(p["task"] and p["edit"] for p in self.practice):
            return
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("bas", HERE / "build_audit_sample.py")
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            texts = m.edit_texts()
            for p, raw in zip(self.practice, pr):
                p["edit"] = p["edit"] or (texts.get(raw["unit"]) or {}).get("edit", "")
                sid = raw["unit"].split("__")[0]
                for d in (REPO / "outputs/dataset/sources", m.W / "sources"):
                    f = d / sid / "source.json"
                    if f.exists() and not p["task"]:
                        p["task"] = json.loads(f.read_text()).get("task_sentence") or ""
                        break
        except Exception as e:  # noqa: BLE001
            print("practice text:", e, flush=True)

    def authorized(self, a: str, code: str) -> bool:
        expected = self.access_codes.get("TEST" if a.startswith(TEST_PREFIX) else a)
        if not self.access_codes:
            return True  # legacy dev400 set; final f2 requires access_codes.json
        return bool(expected and secrets.compare_digest(str(code), str(expected)))

    def subset(self, a: str) -> list:
        """assignments.json: annotator -> "all" | "double" (only the double-labelled items); unlisted ids get "default"."""
        mode = "all" if a.startswith(TEST_PREFIX) else self.assign.get(a, self.assign.get("default", "none"))
        if mode == "none":
            return []
        return [x for x in self.items if mode == "all" or x["item"] in self.double]

    def order(self, a: str) -> list:
        items = sorted(({k: v for k, v in x.items() if k != "double"} for x in self.subset(a)), key=lambda x: x["item"])
        random.Random(f"{self.seed}:{a}").shuffle(items)
        return items

    def path(self, a: str, practice: bool) -> Path:
        d = self.audit / "labels_test" if a.startswith(TEST_PREFIX) else self.labels
        return d / f"{a}{'.practice' if practice else ''}.jsonl"

    def read(self, a: str, practice: bool) -> dict:
        p, out = self.path(a, practice), {}
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    d = json.loads(line)
                    out[d["item"]] = d
                except (ValueError, KeyError):
                    continue
        return out

    def progress(self) -> dict:
        out = {}
        for p in sorted(self.labels.glob("*.jsonl")):
            if p.name.endswith(".practice.jsonl"):
                continue
            lab = self.read(p.stem, False)
            done = [d for d in lab.values() if d.get("complete")]
            out[p.stem] = {"complete": len(done), "touched": len(lab), "total": len(self.subset(p.stem)),
                           "median_s": sorted(d.get("elapsed_s") or 0 for d in done)[len(done) // 2] if done else None}
        return out


class Handler(BaseHTTPRequestHandler):
    apps: dict
    default: str
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if "/media/" not in (args[0] if args else ""):
            super().log_message(fmt, *args)

    def _send(self, code, body=b"", ctype="application/json; charset=utf-8", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if not ctype.startswith("video") else "max-age=86400")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode())

    def _app(self, q: dict):
        name = q.get("set") or self.default
        return self.apps.get(name) if SET_RE.match(name) else None

    def _media(self, app, name: str):
        f = app.audit / "media" / name
        if not re.fullmatch(r"[A-Za-z0-9]{1,24}\.mp4", name) or not f.is_file():
            return self._send(404, "找不到视频".encode(), "text/plain; charset=utf-8")
        size = f.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
        n = end - start + 1
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(n))
        self.send_header("Cache-Control", "max-age=86400")
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(f, "rb") as fh:
            fh.seek(start)
            left = n
            while left > 0:
                chunk = fh.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        path = u.path.lstrip("/")
        if path in ("", "index.html"):
            return self._send(200, (HERE / "label_page.html").read_bytes(), "text/html; charset=utf-8")
        app = self._app(q)
        if app is None:
            return self._json({"error": f"找不到审核样本集；可用样本集：{sorted(self.apps)}"}, 404)
        if path.startswith("media/"):
            return self._media(app, path[len("media/"):])
        if path == "api/progress":
            return self._json(app.progress())
        a = q.get("a", "")
        if path in ("api/items", "api/labels") and not NAME_RE.match(a):
            return self._json({"error": "审核员编号格式不正确；请使用字母、数字、下划线或短横线"}, 400)
        if path == "api/items":
            if not app.authorized(a, self.headers.get("X-Audit-Code", "")):
                return self._json({"error": "审核口令不正确"}, 403)
            if not app.subset(a) and not a.startswith(TEST_PREFIX):
                return self._json({"error": "找不到此审核员编号，请联系研究负责人"}, 403)
            return self._json({"set": app.name, "title": app.page.get("title", ""), "questions": app.questions,
                               "items": app.order(a), "practice": app.practice})
        if path == "api/labels":
            if not app.authorized(a, self.headers.get("X-Audit-Code", "")):
                return self._json({"error": "审核口令不正确"}, 403)
            return self._json({"labels": app.read(a, False), "practice": app.read(a, True)})
        return self._send(404, "找不到页面".encode(), "text/plain; charset=utf-8")

    def do_POST(self):
        u = urlsplit(self.path)
        if u.path.lstrip("/") != "api/label":
            return self._send(404, "找不到页面".encode(), "text/plain; charset=utf-8")
        app = self._app({k: v[0] for k, v in parse_qs(u.query).items()})
        if app is None:
            return self._json({"error": "找不到审核样本集"}, 404)
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self._json({"error": "提交内容格式错误"}, 400)
        a, item, practice = d.get("a", ""), d.get("item", ""), bool(d.get("practice"))
        if not NAME_RE.match(a) or not ITEM_RE.match(item) or item not in (app.pids if practice else {x["item"] for x in app.subset(a)}):
            return self._json({"error": "审核员编号或样本编号无效，或该样本不在分配范围内"}, 400)
        if not app.authorized(a, self.headers.get("X-Audit-Code", "")):
            return self._json({"error": "审核口令不正确"}, 403)
        answers = d.get("answers") or {}
        if app.protocol_version == F2_PROTOCOL_VERSION:
            if not isinstance(answers, dict):
                return self._json({"error": "答案格式无效"}, 400)
            if set(answers) - set(F2_ANSWERS) - {"issue_reasons"}:
                return self._json({"error": "答案包含当前审核协议不支持的项目"}, 400)
            if any(k in answers and (not isinstance(answers[k], str) or answers[k] not in values)
                   for k, values in F2_ANSWERS.items()):
                return self._json({"error": "答案选项无效"}, 400)
            reasons = answers.get("issue_reasons", [])
            bad_reasons = (not isinstance(reasons, list) or any(not isinstance(x, str) for x in reasons)
                           or (isinstance(reasons, list) and (len(reasons) != len(set(reasons))
                               or set(reasons) - F2_ISSUE_REASONS)))
            if bad_reasons:
                return self._json({"error": "异常原因选项无效"}, 400)
            if d.get("complete"):
                missing = set(F2_ANSWERS) - set(answers)
                if missing:
                    return self._json({"error": "四个必答问题尚未全部回答"}, 400)
                if f2_needs_issue_reasons(answers) and not reasons:
                    return self._json({"error": "请至少选择一项异常原因"}, 400)
                if not f2_needs_issue_reasons(answers) and reasons:
                    return self._json({"error": "当前答案不需要填写异常原因"}, 400)
        rec = {"item": item, "annotator": a, "answers": answers, "note": str(d.get("note") or "")[:2000],
               "complete": bool(d.get("complete")), "elapsed_s": d.get("elapsed_s"), "plays": d.get("plays"),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "client_ts": d.get("client_ts"), "set": app.name}
        app.path(a, practice).parent.mkdir(exist_ok=True)
        with LOCK, open(app.path(a, practice), "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return self._json({"ok": True})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", default=str(REPO / "outputs/tmp/human_calib"),
                    help="single set, served as set 'default' (ignored when --set is given)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=DIR",
                    help="serve several sets; the first is the default, others via ?set=NAME")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--seed", type=int, default=20261011)
    args = ap.parse_args()
    sets = [s.split("=", 1) for s in args.set] or [("default", args.audit_dir)]
    Handler.apps = {n: App(Path(d), args.seed, n) for n, d in sets}
    Handler.default = sets[0][0]
    for n, app in Handler.apps.items():
        print(f"set {n}{' (default)' if n == Handler.default else ''}: {len(app.items)} items, {len(app.practice)} practice, "
              f"questions {app.questions}; labels -> {app.labels}", flush=True)
    print(f"http://{args.host}:{args.port}/", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
