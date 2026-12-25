#!/usr/bin/env python3
"""RoboTwin script/eval_policy.py with the expert check done ONCE per (task, setting) instead of once per checkpoint.

Upstream eval_policy() plans every candidate env seed with the expert (1-2 min each) and evaluates the policy only on
seeds the expert solves. That list does not depend on the policy, so:

  MW_SEEDS_MODE=build   run the upstream expert check from seed 100000 * (1 + --seed) until --test_num seeds pass and
                        write them (with the episode info used for the instruction) to $MW_SEEDS; no policy is loaded;
                        an existing shorter list is extended (continues after its last tried seed)
  default               read $MW_SEEDS and roll the policy out on its first --test_num seeds (same seeds, same order
                        for every arm and training seed: paired episodes); output lines match upstream
                        ("Success rate: k/n ..., current seed: s"), so aggregate_results.py parses either

Same CLI as script/eval_policy.py (run with cwd = RoboTwin root); upstream code is imported, not copied.
"""

import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "script"))   # test_render, like running script/eval_policy.py
spec = importlib.util.spec_from_file_location("rt_eval_policy", os.path.join(os.getcwd(), "script", "eval_policy.py"))
EP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EP)   # its sys.path setup / imports; __main__ block not run
UnStableError = EP.UnStableError

# upstream main() writes eval_result/<...>/_result.txt relative to cwd (the shared RoboTwin checkout); keep those
# per-run files in the policy workspace instead (MW_EVAL_RESULT_ROOT, default <MW_POL>/eval_result)
_RESULT_ROOT = os.environ.get("MW_EVAL_RESULT_ROOT") or os.path.join(
    os.environ.get("MW_POL", os.path.expandvars("${MANYWORLDS_OUTPUT}/policy_rt")), "eval_result")


_Path = EP.Path


def _result_path(*parts):
    p = _Path(*parts)
    return _Path(_RESULT_ROOT, *p.parts[1:]) if p.parts[:1] == ("eval_result",) else p


EP.Path = _result_path

SEEDS = os.environ.get("MW_SEEDS")
BUILD = os.environ.get("MW_SEEDS_MODE") == "build"
TRACE = os.environ.get("MW_TRACE")   # test only: <prefix>_ep<i>.npy joint states after every policy chunk


def build_seeds(task_name, TASK_ENV, args, st_seed, test_num):
    out, now_seed, t0, tried = [], st_seed, time.time(), 0
    if os.path.exists(SEEDS):
        with open(SEEDS) as f:
            old = json.load(f)
        out, now_seed, tried = old["seeds"], old["next_seed"], old["tried"]
    args["render_freq"], args["eval_mode"] = 0, True
    while len(out) < test_num:
        tried += 1
        try:
            TASK_ENV.setup_demo(now_ep_num=len(out), seed=now_seed, is_test=True, **args)
            info = TASK_ENV.play_once()
            ok = bool(TASK_ENV.plan_success and TASK_ENV.check_success())
            TASK_ENV.close_env()
        except UnStableError:
            TASK_ENV.close_env()
            ok = False
        except Exception:   # noqa: BLE001 - upstream treats any expert failure as an unusable seed
            TASK_ENV.close_env()
            ok = False
        if ok:
            out.append({"seed": now_seed, "info": info["info"]})
            print(f"expert ok {len(out)}/{test_num} seed {now_seed} ({time.time() - t0:.0f} s, {tried} tried)", flush=True)
        now_seed += 1
    tmp = SEEDS + f".{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump({"task": task_name, "task_config": args["task_config"], "st_seed": st_seed, "tried": tried,
                   "next_seed": now_seed, "seconds": round(time.time() - t0, 1), "seeds": out}, f)
    os.replace(tmp, SEEDS)
    return now_seed, 0


def eval_policy(task_name, TASK_ENV, args, model, st_seed, test_num=100, video_size=None, instruction_type=None):
    if BUILD:
        return build_seeds(task_name, TASK_ENV, args, st_seed, test_num)
    with open(SEEDS) as f:
        seeds = json.load(f)["seeds"]
    # MW_EP_RANGE=a:b evaluates episodes a..b-1 of the list (eval_dp.sh CHUNK; chunks of one run are merged later)
    lo, hi = map(int, os.environ.get("MW_EP_RANGE", f"0:{test_num}").split(":"))
    if len(seeds) < hi:
        raise SystemExit(f"{SEEDS} has {len(seeds)} seeds < {hi}")
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0
    eval_func = EP.eval_function_decorator(args["policy_name"], "eval")
    reset_func = EP.eval_function_decorator(args["policy_name"], "reset_model")
    args["eval_mode"] = True
    for now_id, rec in enumerate(seeds[lo:hi], start=lo):
        now_seed = rec["seed"]
        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        _e5_intervention(TASK_ENV, task_name, now_id, now_seed)
        results = EP.generate_episode_descriptions(args["task_name"], [rec["info"]], test_num)
        TASK_ENV.set_instruction(instruction=np.random.choice(results[0][instruction_type]))
        # eval_video_log: true in the task config (mw_vid_* configs) records the head camera per episode; the rewritten
        # loop has to open the ffmpeg pipe that upstream eval_policy.py opens (envs/_base_task.py writes to it)
        vid = None
        if getattr(TASK_ENV, "eval_video_path", None) is not None:
            import subprocess
            vid = f"{TASK_ENV.eval_video_path}/ep{now_id:02d}_seed{now_seed}"
            TASK_ENV._set_eval_video_ffmpeg(subprocess.Popen(
                [os.environ.get("MW_FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                 "-video_size", video_size, "-framerate", "16", "-i", "-", "-r", "16", "-pix_fmt", "yuv420p",
                 "-vcodec", "libx264", "-crf", "18", vid + ".mp4"], stdin=subprocess.PIPE))
        succ = False
        reset_func(model)
        torch.manual_seed(now_seed)   # diffusion sampling noise: reproducible per episode (upstream leaves it unseeded)
        trace, t_ep = [], time.time()
        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            observation = TASK_ENV.get_obs()
            eval_func(TASK_ENV, model, observation)
            if TRACE:
                trace.append(TASK_ENV.robot.get_left_arm_jointState() + TASK_ENV.robot.get_right_arm_jointState())
            if TASK_ENV.eval_success:
                succ = True
                break
        if TRACE:
            np.save(f"{TRACE}_ep{now_id}.npy", np.array(trace))
        if vid is not None:
            TASK_ENV._del_eval_video_ffmpeg()
            os.replace(vid + ".mp4", vid + ("_success" if succ else "_fail") + ".mp4")
        print(f"episode {now_id} seed {now_seed}: {TASK_ENV.take_action_cnt} actions, {time.time() - t_ep:.0f} s", flush=True)
        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")
        TASK_ENV.close_env(clear_cache=((now_id + 1) % args["clear_cache_freq"] == 0))
        TASK_ENV.test_num += 1
        print(f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | "
              f"\033[91m{args['ckpt_setting']}\033[0m\nSuccess rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => "
              f"\033[95m{round(TASK_ENV.suc / TASK_ENV.test_num * 100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n",
              flush=True)
    return now_seed + 1, TASK_ENV.suc


def _e5_intervention(TASK_ENV, task_name, now_id, now_seed):
    """E5 (pending_results.md) verified visual-only interventions.

    MW_E5_VARIANT in {background, lighting, appearance}. Applies the variant
    AFTER setup_demo, records the applied state, saves a head-camera proof
    frame, and returns a one-line description. Visual only: task geometry,
    object state, dynamics and control are untouched, so episodes stay paired
    with the Clean seed list (MW_SEEDS override in eval_dp.sh lines)."""
    variant = os.environ.get("MW_E5_VARIANT")
    if not variant:
        return None
    # _result_path only reroutes "eval_result/..."-relative paths into MW_EVAL_RESULT_ROOT;
    # a bare task name would land under the RoboTwin cwd, so pass the "eval_result" prefix.
    proof_dir = os.path.join(str(_result_path("eval_result", task_name)), "e5_proof", variant)
    details = {}
    try:
        os.makedirs(proof_dir, exist_ok=True)
        if variant == "appearance":
            sys.path.insert(0, os.path.expandvars("${MANYWORLDS_HOME}/MODELS/Robotics/projects/UniRobo-joint/src"))
            # build_partwise_stack lives in unirobo.collection.cam10_appear10 (samples the
            # on-disk appearance catalog); apply_robot_appearance is in appearance_observer
            from unirobo.data_pipeline.appearance_observer import apply_robot_appearance
            from unirobo.collection.cam10_appear10 import build_partwise_stack
            stack = build_partwise_stack(TASK_ENV, "aloha-agilex", 10,
                                         task_name=task_name, episode=now_id, seed=now_seed)
            appearance = stack[now_id % len(stack)]
            rep = apply_robot_appearance(TASK_ENV, appearance)
            details["appearance_id"] = appearance["appearance_id"]
            details["runtime_material_sha256"] = rep["runtime_material_sha256"]
        elif variant in ("background", "lighting", "clean"):
            info = getattr(TASK_ENV, "info", {}) or {}
            details["texture_info"] = info.get("texture_info")
        else:
            return None
    except Exception as exc:   # the intervention itself is also best-effort; record and continue
        details["apply_error"] = repr(exc)
    try:
        import numpy as _np
        # RoboTwin 2.0 keeps cameras in TASK_ENV.cameras (envs/camera/camera.py): the head
        # camera is static_camera_list[head_camera_id]; there is no TASK_ENV.head_camera attr.
        cams = getattr(TASK_ENV, "cameras", None)
        cid = getattr(cams, "head_camera_id", None)
        cam = cams.static_camera_list[cid] if cams is not None and cid is not None else None
        if cam is not None:
            scene = getattr(TASK_ENV, "scene", None)
            if scene is not None:
                scene.update_render()   # take_picture needs a current render, like get_obs
            cam.take_picture()
            rgb = (_np.asarray(cam.get_picture("Color"))[..., :3] * 255).clip(0, 255).astype("uint8")
            proof = os.path.join(proof_dir, f"ep{now_id}_seed{now_seed}.png")
            from PIL import Image
            Image.fromarray(rgb).save(proof)
            details["proof"] = proof
        else:
            details["proof_error"] = f"no head camera: cameras={type(cams).__name__} head_camera_id={cid}"
    except Exception as exc:   # proof is best-effort; never break the eval
        details["proof_error"] = repr(exc)
    line = f"E5 intervention: variant={variant} ep={now_id} seed={now_seed} " + json.dumps(details, default=str)
    print(line, flush=True)
    try:   # the jsonl record must land even if the proof/apply path failed above
        with open(os.path.join(proof_dir, "interventions.jsonl"), "a") as f:
            f.write(line + "\n")
    except Exception as exc:
        print(f"E5 jsonl write failed: {exc!r}", flush=True)
    return details


def render_once_per_action():
    """take_action() steps physics ~50-200 times per action and syncs the renderer after every substep, although the
    policy only observes after the action (get_obs syncs again). Skip the intermediate syncs: physics, success checks and
    observations are unchanged (checked bit-exact on joint trajectories, docs/policy_experiment_plan.md). Episodes with
    crazy random light keep upstream behaviour (their sync also draws random light colours)."""
    from envs._base_task import Base_Task

    take, upd = Base_Task.take_action, Base_Task._update_render

    def _take(self, action, action_type="qpos"):
        self._mw_skip = not self.crazy_random_light
        try:
            return take(self, action, action_type)
        finally:
            self._mw_skip = False
            upd(self)

    def _upd(self):
        if not getattr(self, "_mw_skip", False):
            upd(self)

    Base_Task.take_action, Base_Task._update_render = _take, _upd


if os.environ.get("MW_RENDER_ONCE", "1") == "1":
    render_once_per_action()
EP.eval_policy = eval_policy
if BUILD:   # no checkpoint needed to list seeds
    _dec = EP.eval_function_decorator
    EP.eval_function_decorator = lambda name, fn: (lambda usr_args: None) if fn == "get_model" else _dec(name, fn)

if __name__ == "__main__":
    from test_render import Sapien_TEST

    Sapien_TEST()
    EP.main(EP.parse_args_and_config())
    # main() writes the final "Success rate"/"Data has been saved" summary; interpreter
    # teardown (SAPIEN renderer / cuRobo threads) then hangs indefinitely and the eval
    # worker never sees completion. Force-exit once results are on disk/log.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
