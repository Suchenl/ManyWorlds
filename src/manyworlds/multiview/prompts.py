"""Frozen edits and H3 prompts for the multi-view study (structure follows the UniRobo-Bench h3_sv prompt)."""
from __future__ import annotations

EDITS = {
    "scene": {
        "robotwin": ("Replace everything behind the table with a bright modern robotics laboratory: white walls, "
                     "grey metal shelves and equipment racks, as in real-world footage.",
                     "Is the background a bright laboratory with white walls and grey metal shelves?"),
        "rh20t": ("Replace everything around and behind the table with a cozy home living room: cream walls, "
                  "wooden bookshelves and green potted plants, as in real-world footage.",
                  "Is the background a home living room with cream walls, wooden shelves and plants?"),
        "robocasa": ("Restyle the kitchen as a rustic farmhouse kitchen: beige stone-tile backsplash and walls, "
                     "white-painted wooden cabinet fronts, as in real-world footage.",
                     "Does the kitchen have white-painted wooden cabinets and a beige stone-tile backsplash?"),
    },
    "material": {
        "robotwin": ("Change the tabletop surface to dark walnut wood with clearly visible wood grain, "
                     "as in real-world footage.",
                     "Is the table surface made of dark wood with visible grain?"),
        "rh20t": ("Replace the patterned tablecloth with a plain dark walnut wood tabletop with clearly visible "
                  "wood grain, as in real-world footage.",
                  "Is the table surface plain dark wood with visible grain?"),
        "robocasa": ("Change all countertops to polished white marble with grey veins, as in real-world footage.",
                     "Are the countertops polished white marble with grey veins?"),
    },
    # RoboCasa "material": several layouts already have white marble counters, so the frozen edit is wood.
    "wood": {
        "robocasa": ("Change all countertops to light oak butcher-block wood with clearly visible wood grain, "
                     "as in real-world footage.",
                     "Are the countertops made of light-colored wood with visible grain?"),
    },
    "lighting": {
        "robotwin": ("Change the lighting to warm golden late-afternoon sunlight from one side, with a strong "
                     "orange tint and soft long shadows, as in real-world footage.",
                     "Is the scene lit by warm, golden, orange-tinted light?"),
        "rh20t": ("Change the lighting to warm golden late-afternoon sunlight from one side, with a strong "
                  "orange tint and soft long shadows, as in real-world footage.",
                  "Is the scene lit by warm, golden, orange-tinted light?"),
        "robocasa": ("Change the lighting to warm golden late-afternoon sunlight from one side, with a strong "
                     "orange tint and soft long shadows, as in real-world footage.",
                     "Is the scene lit by warm, golden, orange-tinted light?"),
    },
}

CAMERA_WORDS = {
    "head": "the head camera looking down at the table", "left": "the left wrist camera", "right": "the right wrist camera",
    "wrist": "the wrist camera on the gripper",
}
ROBOCASA_CAMERA_WORDS = {"left": "the left third-person camera", "right": "the right third-person camera",
                         "wrist": "the wrist camera on the gripper"}
RH20T_CAMERA_WORDS = {"front": "the front third-person camera looking down at the table",
                      "left": "the left third-person camera", "right": "the right third-person camera"}


def camera_words(domain: str, view: str) -> str:
    words = {"robocasa": ROBOCASA_CAMERA_WORDS, "rh20t": RH20T_CAMERA_WORDS}.get(domain, CAMERA_WORDS)
    return words.get(view, f"the {view} camera")


def edit_key(edit: str, domain: str) -> str:
    """Frozen edit name for a domain (the RoboCasa material edit is ``wood``)."""
    return "wood" if (edit == "material" and domain == "robocasa") else edit


def edit_text(edit: str, domain: str) -> str:
    return EDITS[edit][domain][0]


def fidelity_question(edit: str, domain: str) -> str:
    return EDITS[edit][domain][1]


TEMPLATE = """subject_definitions:
{defs}- The robot ({robot}) is performing this task: {task}.
- The requested visual variation is: {edit}
- The executable source behavior is fixed. Do not invent, retarget, speed up, slow down, or replace the robot action.

summary:
The robot performs the task "{task}" with the complete source behavior and task-relevant geometry preserved, while only the requested visual factor changes. The result is photorealistic real-world footage.{summary_extra}

retention_analysis:
Keep the same robot embodiment and link geometry, source camera, arm and wrist trajectory, gripper timing, task-object continuity, contact ordering, and temporal phase. No extra robot, arm, or gripper may appear. Do not spawn or teleport task-relevant objects.{retention_extra}

detailed_description:
Apply this visual change faithfully: {edit}{detail_extra}

overall_soundscape:
None.

non_diegetic_music:
None.
"""

VIDEO1 = ("- <Video 1> is the original source robot video from {cam}. Preserve its robot identity, camera viewpoint, "
          "articulation, trajectory, action timing, and task-relevant geometry. Change only the requested visual factor.\n")


def prompt_single(meta: dict, view: str, edit: str, *, n_pictures: int = 0, n_videos: int = 0,
                  anchor_view: str | None = None) -> str:
    dom = meta["domain"]
    cam = camera_words(dom, view)
    defs = ""
    for k in range(1, n_pictures + 1):
        defs += (f"- <Picture {k}> is a frame of the SAME scene at the same moment, recorded by a different camera "
                 f"({camera_words(dom, anchor_view)}) and already edited. It is the appearance reference only.\n")
    defs += VIDEO1.format(cam=cam)
    for k in range(2, 2 + n_videos):
        defs += (f"- <Video {k}> is the SAME scene at the same moments recorded by a different camera "
                 f"({camera_words(dom, anchor_view)}), already edited. It is the appearance reference only.\n")
    refs = [f"<Picture {k}>" for k in range(1, n_pictures + 1)] + [f"<Video {k}>" for k in range(2, 2 + n_videos)]
    summary_extra = retention_extra = detail_extra = ""
    if refs:
        r = " and ".join(refs)
        summary_extra = f" The edited scene must look exactly like {r}: same materials, colors, textures, background and lighting."
        retention_extra = f" Keep the camera viewpoint of <Video 1>; never copy the viewpoint, framing or layout of {r}."
        detail_extra = (f" Match {r} exactly for every surface both cameras can see (table, walls, fixtures, objects) "
                        "and for the light color and direction.")
    return TEMPLATE.format(defs=defs, robot=meta["robot_description"], task=meta["instruction"],
                           edit=edit_text(edit, dom), summary_extra=summary_extra,
                           retention_extra=retention_extra, detail_extra=detail_extra)


def prompt_joint(meta: dict, views: list[str], edit: str) -> str:
    """Multi-view as multi-shot: <Video k> = source of camera k, target [Shot k] = edited <Video k>."""
    dom = meta["domain"]
    n = len(views)
    defs = "".join(
        f"- <Video {k}> is the original source robot video from {camera_words(dom, v)}. [Shot {k}] of the target "
        f"video is the edited version of <Video {k}> and keeps its camera viewpoint, robot articulation, trajectory, "
        "action timing, and task-relevant geometry.\n" for k, v in enumerate(views, 1))
    defs += (f"- All {n} source videos are synchronized cameras filming the SAME robot scene at the same moments; "
             "the target video shows them one after another as separate shots.\n")
    shots = " ".join(f"[Shot {k}] is the edited <Video {k}> ({camera_words(dom, v)})." for k, v in enumerate(views, 1))
    return TEMPLATE.format(
        defs=defs, robot=meta["robot_description"], task=meta["instruction"], edit=edit_text(edit, dom),
        summary_extra=(f" The target video has {n} shots of one physical scene, and the edit must be identical "
                       "in every shot."),
        retention_extra=(" Each shot keeps the camera viewpoint and timing of its own source video; never copy the "
                         "viewpoint or framing of another shot."),
        detail_extra=(" Apply exactly the same materials, colors, textures, background and lighting in every shot, "
                      f"as one consistent physical scene seen from several cameras. {shots}"),
    )


def prompt_canvas(meta: dict, layout: list[list[str | None]], edit: str) -> str:
    dom = meta["domain"]
    names = {(0, 0): "top-left", (0, 1): "top-right", (1, 0): "bottom-left", (1, 1): "bottom-right"}
    if len(layout) == 1:
        names = {(0, 0): "left", (0, 1): "right"}
    panels = []
    for r, row in enumerate(layout):
        for c, v in enumerate(row):
            panels.append(f"the {names[(r, c)]} panel is {camera_words(dom, v)}" if v else
                          f"the {names[(r, c)]} panel is empty flat grey and must stay empty flat grey")
    defs = ("- <Video 1> is a split-screen of synchronized cameras filming the SAME robot scene at the same moments: "
            + "; ".join(panels) + ". Preserve the split-screen layout, every panel's viewpoint, the robot identity, "
            "articulation, trajectory, action timing, and task-relevant geometry. Change only the requested visual factor.\n")
    return TEMPLATE.format(
        defs=defs, robot=meta["robot_description"], task=meta["instruction"], edit=edit_text(edit, dom),
        summary_extra=" All panels show one physical scene, so the edit must be identical in every panel.",
        retention_extra=" Keep the panel borders and layout fixed; each panel keeps its own camera.",
        detail_extra=(" Apply exactly the same materials, colors, textures, background and lighting in every panel, "
                      "as one consistent physical scene seen from several cameras."),
    )
