#!/usr/bin/env python
"""Minimal headless MuJoCo render check (backend from MUJOCO_GL)."""
import os
import time

import mujoco
import numpy as np

XML = """
<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="1 1 .1" rgba=".8 .2 .2 1"/>
<body pos="0 0 .3"><geom type="box" size=".1 .1 .1" rgba=".2 .8 .2 1"/></body></worldbody></mujoco>
"""

m = mujoco.MjModel.from_xml_string(XML)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
t0 = time.time()
r = mujoco.Renderer(m, 480, 640)
r.update_scene(d)
img = r.render()
print(
    f"MUJOCO_GL={os.environ.get('MUJOCO_GL')} PYOPENGL_PLATFORM={os.environ.get('PYOPENGL_PLATFORM')} "
    f"EGL_DEVICE_ID={os.environ.get('MUJOCO_EGL_DEVICE_ID')} ok shape={img.shape} mean={img.mean():.2f} "
    f"t={time.time() - t0:.2f}s mujoco={mujoco.__version__}"
)
