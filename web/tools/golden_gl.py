"""Golden-image check of the WebGL2 renderer against the WebGPU one, its
reference: frames of a saved record in the web client and in the embedded
viewer (``<rillfacet-clip>``), same size and camera, in one Chromium window.

    PYTHONPATH=python python web/tools/golden_gl.py EVALS_DIR RECORD_ID OUT_DIR \\
        [--ticks T ...] [--size 960 540] [--eye X Y Z --target X Y Z] \\
        [--theme dark|light] [--client BUILT_CLIENT_DIR]

Writes per tick webgpu_T.png, webgl_T.png and diff_T.png (|difference|, x4),
and prints the mean and 99.9th-percentile difference (0-255) and the share of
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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evals")
    ap.add_argument("rid")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--ticks", type=int, nargs="+", default=[0])
    ap.add_argument("--size", type=int, nargs=2, default=(960, 540))
    ap.add_argument("--eye", type=float, nargs=3)
    ap.add_argument("--target", type=float, nargs=3)
    ap.add_argument("--theme", choices=("dark", "light"), default="dark")
    ap.add_argument("--client", type=pathlib.Path, help="default: the package's static/")
    args = ap.parse_args()

    from rillfacet.web import server
    from rillfacet.web.clip import write_clip
    from rillfacet.web.record import read_record
    client = args.client or pathlib.Path(server.STATIC_DIR)
    meta, rec, _ = read_record(os.path.join(args.evals, args.rid))
    cam = rec.snapshot.get("camera") or (args.eye, args.target)
    eye, target = args.eye or cam[0], args.target or cam[1]
    if eye is None or target is None:
        sys.exit("record has no camera: pass --eye and --target")
    rec.snapshot["camera"] = [list(map(float, eye)), list(map(float, target))]
    args.out.mkdir(parents=True, exist_ok=True)

    dt = float(meta.get("dt") or 1.0)
    if meta.get("clock", "physics_step") != "physics_step":
        dt *= float(meta.get("decimation") or 1)
    w, h = args.size
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        write_clip(tmp / "a.rfclip", rec, tick_seconds=dt)
        (tmp / "embed").symlink_to((client / "embed").resolve())
        (tmp / "index.html").write_text(
            "<!doctype html><style>body{margin:0}rillfacet-clip{width:100vw;height:100vh;"
            "aspect-ratio:auto;border-radius:0}</style>"
            f'<rillfacet-clip src="a.rfclip" theme="{args.theme}" paused></rillfacet-clip>'
            '<script type="module" src="embed/rillfacet-embed.js"></script>')
        gpu = server.VizServer("127.0.0.1", 18990, evals=args.evals, verbose=False,
                               static_dir=str(client))
        srv, port = serve(tmp)
        jobs = []
        for t in args.ticks:
            jobs.append(dict(
                url=f"http://127.0.0.1:{gpu.port}/", width=w, height=h,
                out=str(args.out / f"webgpu_{t}.png"),
                expr=f"window.__golden({json.dumps(args.rid)}, {t}, {json.dumps(list(eye))}, "
                     f"{json.dumps(list(target))}, {{theme: {json.dumps(args.theme)}}})"))
            jobs.append(dict(
                url=f"http://127.0.0.1:{port}/", width=w, height=h,
                out=str(args.out / f"webgl_{t}.png"),
                # setFont is the last thing to arrive; the bar is not part of the picture.
                expr=f"""(async () => {{
                  const e = document.querySelector("rillfacet-clip");
                  if (e.shadowRoot.querySelector(".failed")) return "failed: " + e.textContent;
                  if (!e.renderer.text) throw new Error("not ready");
                  e.currentTime = {t * dt};
                  e.shadowRoot.querySelector(".bar").hidden = true;
                  e.shadowRoot.querySelector(".bar").style.display = "none";
                  for (let k = 0; k < 3; k++) await new Promise((r) => requestAnimationFrame(r));
                  return "ok";
                }})()"""))
        try:
            for j, v in zip(jobs, run_jobs(jobs)):
                if v != "ok":
                    sys.exit(f"{j['url']}: {v}")
        finally:
            srv.shutdown()
            gpu.close()
    for t in args.ticks:
        a, b = (np.asarray(Image.open(args.out / f"{n}_{t}.png").convert("RGB"), np.int16)
                for n in ("webgpu", "webgl"))
        d = np.abs(a - b)
        Image.fromarray(np.clip(4 * d, 0, 255).astype(np.uint8)).save(args.out / f"diff_{t}.png")
        print(f"tick {t}: mean {d.mean():.3f}  p99.9 {np.percentile(d, 99.9):.0f}  "
              f">16: {(d.max(-1) > 16).mean():.4%}")


if __name__ == "__main__":
    main()
