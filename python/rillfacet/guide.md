# rillfacet for coding agents

rillfacet draws arrays: meshes, moving bodies, cloth, ropes, points, labels. You
give it numpy arrays (or lists, or torch tensors, CUDA too) and get an interactive
page, a picture, a video or a window.

## Which output

| Someone wants to | Give them | Made with |
|---|---|---|
| look around a shape or a result | one `.html` file, opens with a double-click | `write_html(path, scene)` |
| watch something move, scrub, look around | one `.html` file | `Recorder` + `write_html(path, record, tick_seconds=dt)` |
| see it in a chat, a report or a pull request | `.png` or `.mp4` | `Viewer(headless=True)` |
| watch a program while it runs | a web address | `VizServer` + `StreamBackend` |
| play with parameters | a window with sliders | `Viewer()` + `imgui` |
| get training images from cameras | color, depth, labels as tensors | `rillfacet.render` |

When in doubt, make the `.html`: it holds every point of view, so nobody has to
ask you for another angle. And make a `.png` for yourself, to check your work.

## Recipes

**A still scene as a page.** No GPU, no window, no server needed.

```python
from rillfacet.scene_api import Quantity, Scene
from rillfacet.web.clip import write_html

scene = Scene()
part = scene.deformable_mesh("part", verts, tris,            # [V, 3], [T, 3]
                             quantity=Quantity("error", unit="mm", range=(0, 2)))
part.set_values(error)                                       # [V]
scene.look_at(eye=(3, -4, 3), target=(0, 0, 1))              # z is up
write_html("part.html", scene, title="Fit error", caption="Largest at the rim: 1.8 mm.")
```

**Something that moves.** Attach the recorder, then change the scene as you go.

```python
from rillfacet.web.record import Recorder

recorder = Recorder()
scene.add_backend(recorder)          # without this nothing is recorded
recorder.start(scene)                # after every object was added
for k in range(1, steps + 1):
    simulate(dt)
    recorder.tick(k)
    part.set_vertices(verts, error)
write_html("run.html", recorder.finish(), tick_seconds=dt, title="...", caption="...")
```

**A picture, to look at it yourself.** The same scene, drawn offscreen.

```python
import rillfacet as viz
from rillfacet.scene_api import NativeBackend

viewer = viz.Viewer(headless=True, width=1280, height=720)
viewer.set_ui_visible(False)                                 # no panels in the picture
scene.add_backend(NativeBackend(viewer))
viewer.set_callback(scene.draw_overlay)                      # for the labels
viewer.frame()
viewer.screenshot("part.png")
```

**A video.** One `frame()` is one video frame. Needs `ffmpeg`.

```python
viewer.start_recording("run.mp4", fps=30)
for k in range(frames):
    simulate(1 / 30)
    part.set_vertices(verts, error)
    viewer.frame()
viewer.stop_recording()
```

## What to put in a scene

| Data | Call | Every frame |
|---|---|---|
| rigid bodies, robots | `scene.rigid_mesh(name, **merge_bodies([mesh, ...]))` | `set_poses(poses)`, `[instances, bodies, 7]` |
| cloth, any changing mesh | `scene.deformable_mesh(name, verts, tris)` | `set_vertices(verts, values)` |
| tetrahedra | `scene.soft_body(name, verts, tets)` | `set_vertices(verts, values)` |
| ropes, line segments | `scene.curves(name, nodes, edges, radius=r)` | `set_vertices(nodes, values)` |
| a path or a trail | `scene.polyline(name, points, color, radius)` | `set_points(points)` |
| particles, contacts | `scene.points(name, points, color, radius)` | `set_points(points, values=values)` |
| boxes, bounds | `scene.boxes(name, lo, hi)` | `set_boxes(lo, hi)` |
| numbers and names in 3D | `scene.labels(name, anchors, fmt="{:.2f} N")` | `set_values(values)` |

- Meshes from files: `rillfacet.assets.load_mesh("x.glb")` (glTF, OBJ). Shapes:
  `rillfacet.primitives.box`, `sphere`, `cylinder`. `merge_bodies` makes the
  arguments of `rigid_mesh` from one mesh per body.
- Many copies of one system: `rigid_mesh(..., instances=E, offsets=grid)`, with
  poses `[E, B, 7]` and `offsets` `[E, 3]`.
- A see-through reference: `obj.set_display(opacity=0.35)`.
- A web page that reacts to its bodies (a parts list beside a 3D view): `write_clip`
  and `<rillfacet-clip pickable>`, with `setBodyColors`, `setHiddenBodies` and the
  event `bodyclick`. See "Share results" in the docs.
- Arrows in a page: `scene.curves` with nodes `[start, end, start, end, ...]` and
  edges `[[0, 1], [2, 3], ...]`. Arrowheads (`add_vectors`), filled cuts through
  solids (`add_volume` + `settings.slice`) and textures on meshes need the native
  viewer: use them for pictures, videos and windows.

## Conventions

- **z is up**, and the grid lies at z = 0. Labels on the grid say meters.
- Poses are 7 numbers: position, then quaternion **x y z w**.
- Colors are sRGB in 0..1.
- One segment is one body of one instance: `segment = instance * bodies + body`.

## Make it worth looking at

1. **Look at the picture before you hand anything over.** Is the subject large and
   in the middle? Is anything black, missing or cut off?
2. Say what it shows: `title`, and a `caption` with what to notice and the number
   behind it.
3. Color by the quantity in question, with a `unit` and a fixed `range`. Use
   `coolwarm` for values around zero, `viridis` for the rest.
4. Comparing two results? Put both in one scene, one of them see-through, and draw
   the difference (example `compare`).
5. Show the frame of reference: the goal, the path, the box it must stay in.
6. Keep it short: 3 to 10 seconds, recorded at 25 to 50 frames a second.

## When something is wrong

| You see | Because | Do |
|---|---|---|
| nothing moves in the page | the recorder is not attached | `scene.add_backend(recorder)` before `start` |
| `scene objects added mid-record` | the recorder keeps the objects of `start` | add everything before `start`, with NaN points for what appears later |
| `shape changed ... during a recording` | contacts come and go, a trail grows | a fixed count: unused points are NaN, a trail repeats its last point |
| motion too fast or slow | `tick_seconds` is the time of one `tick`, not of one simulation step | multiply by the steps per tick |
| lines are black | tubes with a radius below 2 pixels are all outline | a larger `radius` |
| everything has one color | `add_scalar` only stores the values | also set `color_quantity` and `color_source = ColorSource.Quantity`; the scene API does it for you |
| colors change meaning over time | without a `range` they span the current values | `Quantity(..., range=(lo, hi))` |
| the subject is tiny or out of view | no camera was set | `look_at`, or `viewer.frame_all(animate=False)` |
| panels in the picture | the interface is drawn too | `viewer.set_ui_visible(False)` |
| no labels in the picture | they are drawn every frame | `viewer.set_callback(scene.draw_overlay)` |
| a strange pose error, or bodies in a heap | poses need the instance axis | `poses[None]` for one instance |
| `vertex count changed` | `set_positions` keeps the triangles | `set_geometry` |
| WebGPU errors about a `Dear ImGui Texture` | two viewers with panels in one process | one `Viewer` at a time; `del` the first |
| a page of many megabytes | every vertex of every sample is stored | `rigid_mesh` for what is rigid; fewer vertices; `rate=15` or `bits=12` in `write_html` |
| `could not create the viewer` | no Vulkan driver, or no display | `headless=True`; on a machine without a GPU install `mesa-vulkan-drivers`. `write_html` needs neither |

Two warnings about `maxDynamic...BuffersPerPipelineLayout` at startup are harmless.

## Examples

Complete scripts that run in seconds. Copy the nearest one and put your data in.

```bash
python -m rillfacet.examples               # the list
python -m rillfacet.examples show compare  # print one
python -m rillfacet.examples.compare       # run one; it writes to the current directory
```

`mesh` a shape colored by a value · `robot` rigid bodies · `envs` 25 environments ·
`cloth` · `soft_body` · `ropes` · `particles` · `compare` expected against actual ·
`arrows` vectors · `slice` inside a solid · `looks` styles · `turntable` a video ·
`cameras` color, depth, labels · `live` in the browser · `panel` sliders and dragging ·
`hello` the smallest window

Every call is documented: `help(rillfacet.scene_api.Scene)`,
`help(rillfacet.Viewer)`, `help(rillfacet.web.clip)`. The docs with 3D views are at
<https://kennychufk.github.io/rillfacet/>, as one text file at
<https://kennychufk.github.io/rillfacet/llms-full.txt>.
