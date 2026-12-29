"""Golden-image check of the WebGL2 renderer against the WebGPU one, its
reference: frames of a saved record drawn by both, same size and camera, in
one Chromium window.

    PYTHONPATH=python python web/tools/golden_gl.py EVALS_DIR RECORD_ID OUT_DIR \\
        [--ticks T ...] [--display JSON ...] [--embed] [--size 960 540] \\
        [--eye X Y Z --target X Y Z] [--client BUILT_CLIENT_DIR] [--reference DIR]

Compares the web client on both backends (``?renderer=webgl``), or with
``--embed`` the embedded viewer (``<rillfacet-clip>``) with the client. Every
tick is drawn with every ``--display`` (golden.py's options; the embed takes
only ``{"theme": ...}``). ``--reference`` draws the WebGPU side with another
client build and compares WebGPU with WebGPU, to check a refactoring.

Writes per picture ref_N.png, new_N.png and diff_N.png (|difference|, x4), and
prints the mean and 99.9th-percentile difference (0-255) and the share of
pixels further than 16 apart. Edges differ a little: the two APIs place their
MSAA samples differently.
"""
import argparse
import http.server
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).parent


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve(directory):
    """An HTTP server of ``directory`` on a free port."""
    srv = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), lambda *a: _Quiet(*a, directory=str(directory)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def run_jobs(jobs):
    """shots.mjs over ``jobs``; the values of their expressions."""
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(jobs, f)
        f.flush()
        r = subprocess.run(["node", str(HERE / "shots.mjs"), f.name],
                           capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, DISPLAY=os.environ.get("DISPLAY", ":0")))
    if r.returncode:
        sys.exit(f"shots failed:\n{r.stdout}{r.stderr}")
    return [json.loads(x)["value"] for x in r.stdout.splitlines()]


def embed_page(directory, client, record, tick_seconds):
    """A page with the record as a clip."""
    from rillfacet.web.clip import write_clip
    write_clip(directory / "a.rfclip", record, tick_seconds=tick_seconds)
    (directory / "embed").symlink_to((client / "embed").resolve())
    (directory / "index.html").write_text(
        "<!doctype html><style>body{margin:0}rillfacet-clip{width:100vw;height:100vh;"
        "aspect-ratio:auto;border-radius:0}</style>"
        '<rillfacet-clip src="a.rfclip" theme="dark" paused></rillfacet-clip>'
        '<script type="module" src="embed/rillfacet-embed.js"></script>')


def embed_expr(seconds, theme):
    # The label font is the last thing to arrive; bar and legend are not part of the picture.
    return f"""(async () => {{
      const e = document.querySelector("rillfacet-clip");
      if (e.shadowRoot.querySelector(".failed")) return "failed: " + e.textContent;
      if (!e.renderer.text) throw new Error("not ready");
      e.setAttribute("theme", {json.dumps(theme)});
      e.currentTime = {seconds};
      for (const q of [".bar", ".legend"]) e.shadowRoot.querySelector(q).style.display = "none";
      for (let k = 0; k < 3; k++) await new Promise((r) => requestAnimationFrame(r));
      return "ok";
    }})()"""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evals")
    ap.add_argument("rid")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--ticks", type=int, nargs="+", default=[0])
    ap.add_argument("--display", type=json.loads, nargs="+", default=[{}])
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--size", type=int, nargs=2, default=(960, 540))
    ap.add_argument("--eye", type=float, nargs=3)
    ap.add_argument("--target", type=float, nargs=3)
    ap.add_argument("--client", type=pathlib.Path, help="default: the package's static/")
    ap.add_argument("--reference", type=pathlib.Path)
    ap.add_argument("--port", type=int, default=18990)
    args = ap.parse_args()

    from rillfacet.web import server
    from rillfacet.web.record import read_record
    client = args.client or pathlib.Path(server.STATIC_DIR)
    meta, rec, _ = read_record(os.path.join(args.evals, args.rid))
    cam = rec.snapshot.get("camera") or (args.eye, args.target)
    eye, target = args.eye or cam[0], args.target or cam[1]
    if eye is None or target is None:
        sys.exit("record has no camera: pass --eye and --target")
    eye, target = [float(x) for x in eye], [float(x) for x in target]
    rec.snapshot["camera"] = [eye, target]
    args.out.mkdir(parents=True, exist_ok=True)
    dt = float(meta.get("dt") or 1.0)
    if meta.get("clock", "physics_step") != "physics_step":
        dt *= float(meta.get("decimation") or 1)

    shots = [(t, d) for d in args.display for t in args.ticks]
    size = dict(width=args.size[0], height=args.size[1])

    def viz(static):
        return server.VizServer("127.0.0.1", args.port, evals=args.evals, verbose=False,
                                static_dir=str(static))

    def client_jobs(srv, backend, name):
        return [dict(size, url=f"http://127.0.0.1:{srv.port}/?renderer={backend}",
                     out=str(args.out / f"{name}_{i}.png"),
                     expr=f"window.__golden({json.dumps(args.rid)}, {t}, {json.dumps(eye)}, "
                          f"{json.dumps(target)}, {json.dumps(d)})")
                for i, (t, d) in enumerate(shots)]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        servers = [viz(args.reference or client)]
        jobs = client_jobs(servers[0], "webgpu", "ref")
        if args.embed:
            embed_page(tmp, client, rec, dt)
            page, port = serve(tmp)
            jobs += [dict(size, url=f"http://127.0.0.1:{port}/", out=str(args.out / f"new_{i}.png"),
                          expr=embed_expr(t * dt, d.get("theme", "dark")))
                     for i, (t, d) in enumerate(shots)]
        else:
            if args.reference:
                servers.append(viz(client))
            jobs += client_jobs(servers[-1], "webgpu" if args.reference else "webgl", "new")
        try:
            for j, v in zip(jobs, run_jobs(jobs)):
                if v != "ok":
                    sys.exit(f"{j['url']}: {v}")
        finally:
            for s in servers:
                s.close()
            if args.embed:
                page.shutdown()
    for i, (t, d) in enumerate(shots):
        a, b = (np.asarray(Image.open(args.out / f"{n}_{i}.png").convert("RGB"), np.int16)
                for n in ("ref", "new"))
        e = np.abs(a - b)
        Image.fromarray(np.clip(4 * e, 0, 255).astype(np.uint8)).save(args.out / f"diff_{i}.png")
        print(f"{i:2d}  mean {e.mean():.3f}  p99.9 {np.percentile(e, 99.9):3.0f}  max {e.max():3d}  "
              f">16: {(e.max(-1) > 16).mean():.4%}  tick {t} {json.dumps(d) if d else ''}")


if __name__ == "__main__":
    main()
