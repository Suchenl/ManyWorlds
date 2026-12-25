"""Kinematics-rendered Visual Action for RoboCasa episodes.

The episode's own MJCF (``model_file``) is reduced to the robot subtree, the
recorded robot joint states are replayed (``mj_forward`` only), and the robot is
rendered from the episode's calibrated camera on a black background. No scene
asset, perception model or source RGB pixel enters the render.

RoboCasa places the robot (``robot0_base`` incl. mobile base) as the first
worldbody body, so its joints occupy the leading qpos slots and
``states[t] = [time, qpos, qvel]`` gives ``qpos_robot = states[t, 1:1+nq]``.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROBOT_ROOT = "robot0_base"
DROP_SECTIONS = ("actuator", "sensor", "contact", "equality", "tendon", "keyframe")
FILE_ASSETS = ("mesh", "texture", "hfield", "skin")
VISUAL_GEOM_GROUP = 1


def default_robosuite_assets() -> Path:
    import robosuite

    return Path(robosuite.__file__).parent / "models" / "assets"


def _remap(path: str, assets: Path) -> str:
    key = "robosuite/models/assets/"
    if key not in path:
        raise FileNotFoundError(f"robot asset outside robosuite: {path}")
    local = assets / path.split(key, 1)[1]
    if not local.exists():
        raise FileNotFoundError(local)
    return str(local)


def apply_cam_configs(root: ET.Element, cam_configs: dict) -> None:
    """RoboCasa randcams datasets store the per-episode camera pose in
    ep_meta["cam_configs"]; model_file keeps the default camera."""
    bodies = {b.get("name"): b for b in root.iter("body")}
    for cam in list(root.iter("camera")):
        cfg = cam_configs.get(cam.get("name"))
        if not cfg:
            continue
        parent = cfg.get("parent_body")
        if parent and parent in bodies and cam not in list(bodies[parent]):
            raise ValueError(f"camera {cam.get('name')} is not a child of {parent}")
        cam.set("pos", " ".join(repr(float(x)) for x in cfg["pos"]))
        cam.set("quat", " ".join(repr(float(x)) for x in cfg["quat"]))
        for k, v in (cfg.get("camera_attribs") or {}).items():
            cam.set(k, str(v))


def robot_only_xml(
    model_file: str,
    *,
    cam_configs: dict | None = None,
    assets: Path | None = None,
    offscreen: int = 1024,
) -> str:
    assets = assets or default_robosuite_assets()
    root = ET.fromstring(model_file)
    if cam_configs:
        apply_cam_configs(root, cam_configs)
    world = root.find("worldbody")
    if world is None:
        raise ValueError("model_file has no worldbody")
    first_body = next((c for c in world if c.tag == "body"), None)
    if first_body is None or first_body.get("name") != ROBOT_ROOT:
        raise ValueError(f"expected {ROBOT_ROOT} as first worldbody body, got {first_body and first_body.get('name')}")
    for child in list(world):
        if child.tag not in ("light",) and child is not first_body:
            world.remove(child)
    for tag in DROP_SECTIONS:
        for sec in root.findall(tag):
            root.remove(sec)

    meshes = {g.get("mesh") for g in first_body.iter("geom") if g.get("mesh")}
    materials = {g.get("material") for g in first_body.iter("geom") if g.get("material")}
    for default in root.iter("default"):
        materials |= {g.get("material") for g in default.findall("geom") if g.get("material")}
    asset = root.find("asset")
    if asset is not None:
        textures = {m.get("texture") for m in asset.findall("material") if m.get("name") in materials}
        keep = {"mesh": meshes, "material": materials, "texture": textures}
        for el in list(asset):
            names = keep.get(el.tag)
            if names is None or el.get("name") not in names:
                asset.remove(el)
            elif el.tag in FILE_ASSETS and el.get("file"):
                el.set("file", _remap(el.get("file"), assets))

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(offscreen))
    glob.set("offheight", str(offscreen))
    return ET.tostring(root, encoding="unicode")


@dataclass
class RobotOnlyRenderer:
    model_file: str
    cam_configs: dict | None = None
    camera: str = "robot0_agentview_left"
    height: int = 128
    width: int = 128

    def __post_init__(self) -> None:
        import mujoco

        self._mj = mujoco
        xml = robot_only_xml(
            self.model_file, cam_configs=self.cam_configs, offscreen=max(self.height, self.width, 1024)
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        # Saved RoboCasa MJCFs carry robosuite's translucent "robot visualization"
        # rgba on material geoms; the default rgba lets the material color apply.
        has_mat = self.model.geom_matid >= 0
        self.model.geom_rgba[has_mat] = (0.5, 0.5, 0.5, 1.0)
        self.data = mujoco.MjData(self.model)
        self.nq = self.model.nq
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[VISUAL_GEOM_GROUP] = 1
        self.opt.sitegroup[:] = 0
        self.renderer = mujoco.Renderer(self.model, self.height, self.width)

    def set_state(self, state: np.ndarray) -> None:
        self.data.qpos[:] = np.asarray(state[1 : 1 + self.nq], dtype=np.float64)
        self._mj.mj_forward(self.model, self.data)

    def render(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (RGB uint8 HxWx3 on black, robot mask HxW bool)."""
        self.set_state(state)
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.opt)
        rgb = self.renderer.render().copy()
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.opt)
        seg = self.renderer.render()[..., 0].copy()
        self.renderer.disable_segmentation_rendering()
        mask = seg >= 0
        rgb[~mask] = 0
        return rgb, mask

    def close(self) -> None:
        self.renderer.close()


def stored_robot_mask(segmentation_class: np.ndarray) -> np.ndarray:
    """Robot pixels from RoboCasa's stored class segmentation (AnchorDream convention:
    robot classes are the top three ids; the stored map is vertically flipped)."""
    seg = np.asarray(segmentation_class)[..., 0] if segmentation_class.ndim == 4 else np.asarray(segmentation_class)
    return np.flip(seg >= seg.max() - 2, axis=1)


def ensure_headless_gl() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
