---
description: Procedural solid (wood, marble, granite) and surface (tiles, fabric, labels) textures for camera images, randomized per environment.
order: 27
---

# Procedural textures

Camera renderers can compute textures instead of reading images. Each environment
has its own parameters, so a batch shows a thousand different tables at no cost in
memory. The tables in [`cameras.py`](../examples/native.md#cameras) are made this
way.

| | Solid textures | UV textures |
|---|---|---|
| module | `rillfacet.solid_texture` | `rillfacet.uv_texture` |
| defined in | 3D, at the position in the body | 2D, at the mesh's UVs in meters |
| needs UVs | no | yes |
| patterns | plain, wood, marble, granite, stone, checker | stripes, tiles, dots, hexagons; weave, brushed, perforated, twill; decals, glyphs, stickers |
| good for | anything, also convex hulls | printed, woven and tiled surfaces |

```python
from rillfacet import solid_texture
from rillfacet.scene_api import Material

table = Material("table", solid_texture=True, bump=True)
...
M = len(mesh.materials)
mesh.set_materials(solid_texture=solid_texture.sample_params(rng, (E, M)))      # new ones, any time
```

- One material can be both: rows of the family `none`, the default of a UV texture,
  leave an environment to its solid texture or its plain color.
- `bump=True` also tilts the surface by the height of the pattern.
- `make_params` builds one row by hand. A row has 32 numbers: the family, scale,
  offset, rotation, three colors, the family's own parameters, roughness, and bump.
- UVs in meters (`metric_uvs`) make the scale of a pattern the same on every mesh.
  `rillfacet.primitives` and `load_mesh` provide them.

All renderers draw the same patterns. The raster renderer smooths detail finer than
a pixel. Measured on an RTX 5070 Ti at 224 x 224 with every material solid: 4,096
environments take 55 ms instead of 35 with the raster renderer (96 ms with bump),
and Mitsuba takes about 1.35 times as long as with plain materials (2.6 times with
bump). The first Cycles render on a GPU compiles its texture kernels once, which
takes about 90 seconds.
