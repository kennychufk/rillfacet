"""What cameras see: color, depth and segmentation for a batch of environments.

Eight environments, each with its own colors, materials and object poses, are
rendered in one call. Needs torch and pillow. Writes cameras.png: a row of
color images, a row of depth, a row of labels.
"""

import numpy as np
from PIL import Image

from rillfacet import solid_texture
from rillfacet.assets import merge_bodies
from rillfacet.primitives import box, cylinder, sphere
from rillfacet.render.camera import look_at
from rillfacet.render.raster import RasterRenderer
from rillfacet.scene_api import Material, Scene, segment_palette

E, W, H = 8, 240, 180
rng = np.random.default_rng(1)

scene = Scene()
renderer = RasterRenderer()                             # or MitsubaRenderer, CyclesRenderer: same calls
scene.add_backend(renderer)

table = Material("table", roughness=0.4, solid_texture=True)
paint = [Material(name, roughness=0.35) for name in ("box", "can", "ball")]
world = scene.rigid_mesh("world", **merge_bodies([
    box((1.6, 1.6, 0.05), material=table),
    box((0.22, 0.16, 0.14), material=paint[0]),
    cylinder(0.08, 0.2, material=paint[1]),
    sphere(0.09, material=paint[2])]), instances=E, body_names=["table", "box", "can", "ball"])

# Domain randomization is an array write: one row per environment.
M = len(world.materials)
world.set_materials(base_color=rng.uniform(0.1, 0.95, (E, M, 3)), roughness=rng.uniform(0.15, 0.7, (E, M)),
                    solid_texture=solid_texture.sample_params(rng, (E, M)))

poses = np.zeros((E, 4, 7), np.float32)
poses[..., 6] = 1
poses[:, 0, 2] = -0.025
poses[:, 1:, :2] = [[-0.24, 0], [0.05, 0.12], [0.24, -0.08]] + rng.uniform(-0.06, 0.06, (E, 3, 2))
poses[:, 1:, 2] = [0.07, 0.1, 0.09]
yaw = rng.uniform(-1.5, 1.5, E)
poses[:, 1, 5], poses[:, 1, 6] = np.sin(yaw / 2), np.cos(yaw / 2)
world.set_poses(poses)

scene.light("sun", "directional", direction=(0.5, 0.35, -1.0), intensity=2.5)
scene.light("sky", "ambient", intensity=0.45)
K = [[230, 0, W / 2], [0, 230, H / 2], [0, 0, 1]]       # OpenCV intrinsics [pixels]
scene.camera_sensor("cam", W, H, K, instances=E, local_pose=look_at((0.55, -0.75, 0.62), (0, 0, 0.05)))

out = renderer.render("cam", outputs=("rgb", "depth", "segmentation"))
rgb = out["rgb"].cpu().numpy()                          # [E, H, W, 3] sRGB 0..1
depth = out["depth"].cpu().numpy()                      # [E, H, W] meters, 0 where nothing is hit
labels = out["segmentation"].cpu().numpy()              # [E, H, W], -1 = nothing

near = np.where(depth > 0, np.clip((2.0 - depth) / 1.5, 0, 1), 0)[..., None].repeat(3, -1)
palette = np.concatenate([segment_palette(labels.max() + 1), [[0, 0, 0]]])
sheet = np.concatenate([np.concatenate(list(images), 1) for images in (rgb, near, palette[labels])], 0)
Image.fromarray((255 * sheet).round().astype(np.uint8)).save("cameras.png")
