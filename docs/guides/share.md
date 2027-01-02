---
description: Turn a scene into one HTML file, a clip for a web page, a picture or a video, and keep files small.
order: 22
---

# Share results

```{clip} compare
:alt: A solid orange brick and a see-through green one fly along two parabolas that drift apart. A red line and a label show the distance between them.

A page like this answers "how far is it off, and when?" better than a plot. It is
one file of 240 KB. [The script](../examples/scenes.md#compare).
```

| Format | Good for | Made with |
|---|---|---|
| `.html` | sending to a person: they look from any side, offline | `write_html` |
| `.rfclip` | 3D views in a web page of yours, such as these docs | `write_clip` |
| `.png` | reports, chats, a quick check | `Viewer.screenshot` |
| `.mp4` | slides, and places that only play videos | `Viewer.start_recording` |

## One HTML file

```python
from rillfacet.web.clip import write_html

write_html("result.html", scene, title="Fit error", caption="Largest at the rim: 1.8 mm.")
```

This needs no GPU and no server. The file has the viewer inside (about 240 KB) and
opens in any browser with WebGL2, without a network.

## Something that moves

```python
from rillfacet.web.record import Recorder

recorder = Recorder()
scene.add_backend(recorder)
recorder.start(scene)                    # the objects are fixed from here on
for k in range(1, steps + 1):
    simulate(dt)
    recorder.tick(k)                     # the time of the updates that follow
    robot.set_poses(poses)
write_html("run.html", recorder.finish(), tick_seconds=dt)
```

`tick_seconds` is the time between two ticks. Record 25 to 50 ticks a second;
faster ones cost space and cannot be seen.

## In a page of yours

```python
from rillfacet.web.clip import embed_dir, write_clip

write_clip("run.rfclip", recorder.finish(), tick_seconds=dt)
print(embed_dir())                       # copy this folder next to your page, as rillfacet/
```

```html
<rillfacet-clip src="run.rfclip" label="Boxes sliding to a stop">
  <img src="run.webp" alt="Boxes sliding to a stop">     <!-- shown without WebGL2 -->
</rillfacet-clip>
<script type="module" src="rillfacet/rillfacet-embed.js"></script>
```

| Attribute | |
|---|---|
| `label` | what it shows, for screen readers |
| `theme` | `light` or `dark`; by default that of the page behind it |
| `speed` | 1 is real time |
| `paused` | do not start by itself |
| `hide` | any of `grid`, `shadow` (on the ground) and `bar` (play, time, fullscreen), separated by spaces |
| `pickable` | send the events `bodyclick` and `bodyhover`, see [below](#bodies-and-your-page) |

A page can hold many. Each loads when it comes near the screen, plays while it is
visible, and frees its memory when it is far away.

Readers drag to orbit, drag with the right button or Shift to pan, and
double-click to reset. The plain wheel scrolls the page; Ctrl or Cmd + wheel
zooms. On a phone one finger orbits, two pan and zoom.

### Bodies and your page

A page can color, hide and pick the bodies of a `rigid_mesh`, for example to link
a parts list to a 3D view:

```html
<rillfacet-clip src="parts.rfclip" paused pickable hide="grid bar"></rillfacet-clip>
<p id="name"></p>
<script>
  const clip = document.querySelector("rillfacet-clip");
  clip.addEventListener("bodyclick", ({ detail }) => {
    document.getElementById("name").textContent = detail?.name ?? "";
    clip.setBodyColors("parts", clip.bodies("parts").map((_, i) => i === detail?.body ? [0.9, 0.35, 0.05] : null));
  });
</script>
```

`"parts"` is the name given to `scene.rigid_mesh`. A body is its index there; with
several instances it is `instance * bodies + body`.

| Method | |
|---|---|
| `bodies(object)` | the names of the bodies, by index; empty until the clip is loaded |
| `setBodyColors(object, colors)` | one `[r, g, b]` (sRGB, 0 to 1) per body; `null` for a body, or for all, is the recorded color |
| `setHiddenBodies(object, bodies)` | hides these bodies and shows all others |
| `await pick(clientX, clientY)` | what is drawn at a point of the window, or `null` |

`pick` gives `{object, body, name}`, and so does the `detail` of the events.
`body` and `name` are `null` for objects that are not a `rigid_mesh`. All of it is
`null` for the ground, for nothing and for see-through objects.

| Event | When |
|---|---|
| `ready` | the clip is loaded; again each time it comes back near the screen |
| `bodyclick` | a click or tap; not a drag, nor the second click of a double-click |
| `bodyhover` | the pointer moved to another body, or off them; not for touch |

The methods exist once the script has run: call them from `ready` or later. Colors
and hidden bodies stay until `src` changes, also while the clip is unloaded.

## How big is it?

| What moves | Size |
|---|---|
| rigid bodies | tens of KB |
| cloth or rope of 1,000 vertices, with a color | about 90 KB per second |
| points and polylines | 12 bytes per point and sample, before compression |

To make a page smaller, in this order: use `rigid_mesh` for what is rigid, use a
coarser mesh, and pass `rate=15` (samples a second, 25 by default) or `bits=12`
(per coordinate, 14 by default; saves about 15 %).

## Pictures and videos

```python
import rillfacet as viz
from rillfacet.scene_api import NativeBackend

viewer = viz.Viewer(headless=True, width=1280, height=720)
viewer.set_ui_visible(False)
scene.add_backend(NativeBackend(viewer))
viewer.set_callback(scene.draw_overlay)              # draws the labels

viewer.frame()
viewer.screenshot("result.png")

viewer.start_recording("run.mp4", fps=30)            # one frame() is one video frame
for k in range(300):
    simulate(1 / 30)
    robot.set_poses(poses)
    viewer.frame()
viewer.stop_recording()
```

Without `ffmpeg`, `start_recording` writes numbered PNGs. For smoother edges, draw
at twice the size and scale the picture down.
