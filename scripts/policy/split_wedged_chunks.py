#!/usr/bin/env python3
"""Split wedge-frozen eval chunks into sub-chunks that skip the frozen episode.

Root cause (confirmed 2026-10-16): SAPIEN take_picture -> svulkan2 RT render hits
Vulkan ErrorDeviceLost on specific seed-determined scene configs (A800, driver
570.124.06). The OIDN denoiser masks the loss as an infinite spin, so evals hang
until the watchdog kills them. The wedge is deterministic per seed: retrying the
same chunk always re-freezes at the same episode and eventually exhausts retries.

Fix strategy (user-approved 2026-10-16, "resume_split"): keep OIDN; detect wedges
fast (watchdog v4); re-queue the surviving episodes of a wedged chunk as smaller
sub-chunks with the SAME LOG_SUFFIX (distinct .c<a>-<b> log names, so no
"exists" skip and the aggregator pools them at episode level). The frozen
episode itself is skipped and must be documented as renderer-loss excluded.

Usage:  python3 split_wedged_chunks.py [--once] [--loop 600]
"""
import argparse
import glob
import hashlib
import os
import re
import sys
import time

JOBS = os.path.expandvars("${MANYWORLDS_OUTPUT}/policy_rt_fm/jobs")
CLAIMS = os.path.expandvars("${MANYWORLDS_OUTPUT}/policy_rt_fm/_claims")
LOGS = os.path.expandvars("${MANYWORLDS_OUTPUT}/policy_rt/eval_logs")
SUFFIX = "_ddim10_r3"
LISTS = ["p3_eval_main_cb.txt", "p4_eval_main_lc.txt", "p5_eval_aux_cb.txt"]
APPEND_LIST = "p3_eval_main_cb.txt"  # sub-chunks go to the highest-priority eval list
STALE_MIN = 240  # latest attempt log must be this stale (s) before splitting
                 # (was 900; watchdog v5b kills wedges faster now, requeue ASAP)
MAX_RETRY = 2    # prio_worker.sh default; fail_log topped up to MAX_RETRY+1 lines
# Settings cut from the re-run by user decision (2026-10-16): clutter is a no-op
# setting (clean_background_rate=1 defeats cluttered_table) statistically equal to
# clean; its historical completed data still pools into the aggregate.
SET_CUT = {"mw_eval_clutter"}


def parse_line(line):
    m = re.search(r"CHUNK=(\d+):(\d+)", line)
    a = re.search(r"eval_dp\.sh\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", line)
    if not m or not a or SUFFIX not in line:
        return None
    return dict(line=line.rstrip("\n"), a=int(m.group(1)), b=int(m.group(2)),
                task=a.group(1), arm=a.group(2), seed=a.group(3),
                setting=a.group(4), n=a.group(5))


def claim_dir(lst, line):
    key = hashlib.md5(line.rstrip("\n").encode()).hexdigest()[:16]
    return os.path.join(CLAIMS, lst[:-4], key)


def latest_log(d):
    """Newest attempt log for this chunk; None if absent. (task,arm,seed,setting)"""
    pat = os.path.join(LOGS, d["task"], f"{d['arm']}-s{d['seed']}",
                       f"{d['setting']}.c{d['a']}-{d['b']}{SUFFIX}*.log")
    logs = sorted(glob.glob(pat), key=os.path.getmtime)
    return logs[-1] if logs else None


def completed_episodes(log):
    """Episodes fully evaluated so far in this attempt = number of per-episode
    'Success rate: ... current seed:' lines (episodes run in chunk order)."""
    try:
        txt = open(log, errors="ignore").read()
    except OSError:
        return 0
    return len(re.findall(r"Success rate:.*current seed:", txt))


def sub_line(d, x, y):
    return re.sub(r"CHUNK=\d+:\d+", f"CHUNK={x}:{y}", d["line"], count=1)


def retire_parent(cd, note):
    """Top the wedged parent's fail_log up to MAX_RETRY+1 lines so prio_worker's
    nfail() > MAX_RETRY check permanently skips it (its episodes are re-queued
    as sub-chunks; retrying the parent can only re-freeze deterministically)."""
    fl = os.path.join(cd, "fail_log")
    try:
        have = sum(1 for _ in open(fl, errors="ignore"))
    except OSError:
        have = 0
    with open(fl, "a") as f:
        while have < MAX_RETRY + 1:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} rc=wedge_renderer_device_lost {note}\n")
            have += 1


def scan(all_lines):
    appended, skipped, excluded = [], [], []
    for lst in LISTS:
        path = os.path.join(JOBS, lst)
        for raw in open(path, errors="ignore"):
            d = parse_line(raw.strip())
            if not d or d["setting"] in SET_CUT:
                continue
            cd = claim_dir(lst, d["line"])
            if os.path.exists(os.path.join(cd, "done")):
                continue
            if not os.path.exists(os.path.join(cd, "failed")):
                continue  # not attempted / in flight
            log = latest_log(d)
            if not log:
                continue
            if time.time() - os.path.getmtime(log) < STALE_MIN:
                continue  # attempt may still be settling; wait
            k = completed_episodes(log)
            n = d["b"] - d["a"]
            if k >= n:
                continue  # log complete; claim failed on exit code only
            pieces = []
            if k > 0:
                pieces.append((d["a"], d["a"] + k))
            if d["a"] + k + 1 < d["b"]:
                pieces.append((d["a"] + k + 1, d["b"]))
            if not pieces:
                excluded.append((lst, d, k))
                retire_parent(cd, f"all_episodes_wedged c{d['a']}-{d['b']}")
                continue
            for (x, y) in pieces:
                cand = sub_line(d, x, y)
                if cand in all_lines:
                    skipped.append((lst, x, y))
                    continue
                with open(os.path.join(JOBS, APPEND_LIST), "a") as f:
                    f.write(cand + "\n")
                all_lines.add(cand)
                appended.append((APPEND_LIST, d["task"], d["arm"], d["seed"], d["setting"],
                                 f"c{d['a']}-{d['b']}", k, f"c{x}-{y}"))
            retire_parent(cd, f"split c{d['a']}-{d['b']} at ep{k}")
    return appended, skipped, excluded


def load_all_lines():
    lines = set()
    for lst in LISTS:
        p = os.path.join(JOBS, lst)
        if os.path.exists(p):
            lines.update(l.rstrip("\n") for l in open(p, errors="ignore"))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=600, help="rescan interval s (0 = run once)")
    args = ap.parse_args()
    while True:
        t0 = time.time()
        appended, skipped, excluded = scan(load_all_lines())
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        for a in appended:
            print(f"{stamp} SPLIT {a}", flush=True)
        for e in excluded:
            print(f"{stamp} EXCLUDE {e[0]} {e[1]['task']} {e[1]['arm']}-s{e[1]['seed']} "
                  f"{e[1]['setting']}.c{e[1]['a']}-{e[1]['b']} frozen_ep={e[2]}", flush=True)
        if not appended and not excluded:
            print(f"{stamp} nothing to do", flush=True)
        if not args.loop:
            break
        time.sleep(max(30, args.loop - (time.time() - t0)))


if __name__ == "__main__":
    main()