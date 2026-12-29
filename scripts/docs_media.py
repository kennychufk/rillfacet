"""Record the 3D clips, pictures and videos of docs/ and README.md.

    PYTHONPATH=python python scripts/docs_media.py OUT_DIR [NAME ...]

Runs the examples of rillfacet.examples as they are. One that writes a web page
gives NAME.rfclip, which `<rillfacet-clip>` plays, and NAME.webp, its first
sight and its fallback without WebGL2. The others give the pictures and videos
they write. `hero` is the README's animation, `live` the web client on
examples/live.py (needs Chromium and a display).

Needs pillow, torch and ffmpeg. Nothing here is committed: the files go to
rillfacet/docs/ in github.com/kennychufk/public-assets, which the pages link to.
"""

import argparse
import concurrent.futures
import contextlib
import json
import multiprocessing
import os
import pathlib
import runpy
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

import rillfacet as viz
from rillfacet.scene_api import NativeBackend, Scene
from rillfacet.web import clip
from rillfacet.web.record import Record, Recorder
from rillfacet.web.replay import build_scene, set_state

REPO = pathlib.Path(__file__).resolve().parent.parent
#: Examples that write a page -> the time [s] of their picture.
CLIPS = {"mesh": 0, "robot": 3.0, "envs": 0.6, "cloth": 0.55, "soft_body": 1.2, "ropes": 1.5, "particles": 1.0,
         "compare": 1.8}
#: Examples that write pictures and videos -> their arguments.
NATIVE = {"arrows": [], "slice": [], "looks": [], "turntable": [], "cameras": [], "panel": ["--headless"]}
HERO = ("robot", "cloth", "envs", "soft_body", "ropes", "particles")


def run_example(name, args=()):
    """Run an example in the current directory. Returns what it gave to write_html: (source, tick_seconds)."""
    pages, write_html, argv = [], clip.write_html, sys.argv
    clip.write_html = lambda path, source, *, tick_seconds=None, **kw: pages.append((source, tick_seconds))
    sys.argv = [name, *args]
    try:
        runpy.run_module(f"rillfacet.examples.{name}", run_name="__main__")
    finally:
        clip.write_html, sys.argv = write_html, argv
    return pages[0] if pages else None


def record_of(source):
    """`source` as a Record: a Scene is recorded as it is."""
    if isinstance(source, Record):
        return source
    recorder = Recorder()
    recorder.start(source)
    return recorder.finish()


class Player:
    """Draws a record with the native renderer."""

    def __init__(self, record, tick_seconds, size, theme=viz.Theme.Dark):
        self.viewer = viz.Viewer(headless=True, width=2 * size[0], height=2 * size[1])
        self.viewer.set_ui_visible(False)
        self.viewer.settings.theme = theme
        self.record, self.tick, self.size = record, tick_seconds or 1.0, size
        self.scene = Scene(NativeBackend(self.viewer))
        build_scene(self.scene, record.snapshot)
        self.viewer.set_callback(self.scene.draw_overlay)

    def picture(self, seconds):
        """The scene at a time, drawn at twice the size and reduced."""
        set_state(self.scene, self.record, round(seconds / self.tick))
        self.viewer.frame()
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/frame.png"
            self.viewer.screenshot(path)
            return Image.open(path).convert("RGB").resize(self.size, Image.LANCZOS)


def save(image, path, **kw):
    image.save(path, quality=88, method=6, **kw)


def make_clip(name, out):
    source, tick_seconds = run_example(name)
    record = record_of(source)
    clip.write_clip(out / f"{name}.rfclip", record, tick_seconds=tick_seconds, name=name)
    save(Player(record, tick_seconds, (960, 540)).picture(CLIPS[name]), out / f"{name}.webp")


def make_native(name, out):
    run_example(name, NATIVE[name])
    for f in pathlib.Path().glob("*.png"):
        save(Image.open(f).convert("RGB"), out / f"{f.stem}.webp")
    for f in pathlib.Path().glob("*.mp4"):
        (out / f.name).write_bytes(f.read_bytes())
        if not f.with_suffix(".png").exists():                      # its first frame, for the gallery
            subprocess.run(["ffmpeg", "-loglevel", "error", "-i", f, "-frames:v", "1", "first.png"], check=True)
            save(Image.open("first.png").convert("RGB"), out / f"{f.stem}.webp")


def make_hello(out):
    """hello.py without its window: the picture after two seconds."""
    window = viz.Viewer

    class Offscreen(window):
        def __init__(self, title):
            super().__init__(title=title, headless=True, width=1920, height=1080)
            self.set_ui_visible(False)

        frame_seconds = 1 / 60

        def run(self):
            for _ in range(120):
                self.frame()
            self.screenshot("hello.png")

    viz.Viewer = Offscreen
    try:
        run_example("hello")
    finally:
        viz.Viewer = window
    save(Image.open("hello.png").convert("RGB").resize((960, 540), Image.LANCZOS), out / "hello.webp")


def hero_tile(name, tile, times):
    """One example of the hero, as [T, H, W, 3] uint8."""
    with tempfile.TemporaryDirectory() as d, contextlib.chdir(d):
        source, tick_seconds = run_example(name)
    player = Player(record_of(source), tick_seconds, tile)
    return np.stack([np.asarray(player.picture(t)) for t in times])


def make_hero(out, tile=(320, 200), seconds=4.0, fps=20):
    """Six examples side by side, moving. Each is drawn in its own process."""
    times = np.arange(0, seconds, 1 / fps)
    with concurrent.futures.ProcessPoolExecutor(len(HERO), multiprocessing.get_context("spawn")) as pool:
        tiles = list(pool.map(hero_tile, HERO, [tile] * len(HERO), [times] * len(HERO)))
    gap = 4
    sheet = np.full((len(times), 2 * tile[1] + gap, 3 * tile[0] + 2 * gap, 3), (13, 17, 23), np.uint8)
    for k, frames in enumerate(tiles):
        y, x = k // 3 * (tile[1] + gap), k % 3 * (tile[0] + gap)
        sheet[:, y:y + tile[1], x:x + tile[0]] = frames
    images = [Image.fromarray(f) for f in sheet]
    images[0].save(out / "hero.webp", save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0,
                   quality=72, method=2)


def make_live(out):
    """The web client, watching live.py."""
    server = subprocess.Popen([sys.executable, "-u", "-m", "rillfacet.examples.live"], stdout=subprocess.PIPE,
                              text=True, env=dict(os.environ, PYTHONPATH=str(REPO / "python")))
    try:
        url = server.stdout.readline().split()[-1]
        # Snap Chromium can write only under $HOME.
        with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="rillfacet_live_") as d:
            jobs = [dict(url=url, width=1280, height=720, out=f"{d}/live.png",
                         expr="new Promise(r => setTimeout(() => r(document.title), 4000))")]
            pathlib.Path(d, "jobs.json").write_text(json.dumps(jobs))
            subprocess.run(["node", REPO / "web/tools/shots.mjs", f"{d}/jobs.json"], check=True, timeout=60,
                           env=dict(os.environ, DISPLAY=os.environ.get("DISPLAY", ":0")))
            save(Image.open(f"{d}/live.png").convert("RGB"), out / "live.webp")
    finally:
        server.terminate()
        server.wait()


def main():
    makers = {**{n: lambda out, n=n: make_clip(n, out) for n in CLIPS},
              **{n: lambda out, n=n: make_native(n, out) for n in NATIVE},
              "hello": make_hello, "hero": make_hero, "live": make_live}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=pathlib.Path)
    ap.add_argument("names", nargs="*", metavar="NAME", help=", ".join(makers))
    args = ap.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in args.names or makers:
        start = time.time()
        with tempfile.TemporaryDirectory() as d, contextlib.chdir(d):
            makers[name](out)
        print(f"{name}  {time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
