"""Record the speed-scaling demo to an MP4 (handy for MCR reports and team updates).

Run: python 04_record_video.py            -> rp08_speed_scaling.mp4
Needs: pip install imageio imageio-ffmpeg pillow
"""
import mujoco
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from rp08_utils import load
from speed_scaling import SpeedScalingDemo, SLOW_AT, STOP_AT

W, H, FPS, SECONDS = 960, 640, 30, 16
OUT = "rp08_speed_scaling.mp4"

m, d = load()
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
demo = SpeedScalingDemo(m, d)
renderer = mujoco.Renderer(m, H, W)

cam = mujoco.MjvCamera()
cam.lookat[:] = [0.15, 0.15, 0.08]
cam.distance, cam.azimuth, cam.elevation = 1.05, 125, -28

try:
    font = ImageFont.load_default(size=24)
    small = ImageFont.load_default(size=18)
except TypeError:  # older Pillow
    font = small = ImageFont.load_default()

ZONE_COLOURS = {"NORMAL": (60, 150, 255), "SLOWING": (255, 200, 30), "STOPPED": (255, 50, 50)}
steps_per_frame = int(round(1 / (FPS * m.opt.timestep)))

with imageio.get_writer(OUT, fps=FPS, codec="libx264", quality=8, macro_block_size=8) as video:
    for _ in range(SECONDS * FPS):
        for _ in range(steps_per_frame):
            demo.step()
        renderer.update_scene(d, camera=cam)
        # draw the closest-point segment between arm and hand
        scn = renderer.scene
        if scn.ngeom < scn.maxgeom:
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array(ZONE_COLOURS[demo.zone] + (255,), dtype=np.float32) / 255)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.003, demo.fromto[:3], demo.fromto[3:])
            scn.ngeom += 1
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        colour = ZONE_COLOURS[demo.zone]
        draw.rectangle([16, 16, 330, 124], fill=(20, 20, 28))
        draw.text((30, 24), f"Robot: {demo.zone}", fill=colour, font=font)
        draw.text((30, 58), f"Arm-to-hand: {demo.dist*100:5.1f} cm", fill=(235, 235, 235), font=small)
        draw.text((30, 84), f"Speed: {demo.scale*100:3.0f}%   t = {d.time:4.1f} s", fill=(235, 235, 235), font=small)
        draw.rectangle([10, H - 40, 520, H - 8], fill=(20, 20, 28))
        draw.text((18, H - 34), f"Placeholder zones: slow < {SLOW_AT*100:.0f} cm, stop < {STOP_AT*100:.0f} cm",
                  fill=(240, 240, 240), font=small)
        video.append_data(np.asarray(img))

print(f"Saved {OUT}")
