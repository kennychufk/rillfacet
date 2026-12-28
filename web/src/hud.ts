// Viewport overlays drawn with the page, not the renderer: the navigation
// gizmo (ui.cpp nav_gizmo: click an axis ball to align the view, drag to
// orbit; zoom and pan drag buttons, all hiding the pointer while dragged, Persp/Ortho and Solid/Wire toggles under
// it) and the HUD (ui.cpp
// hud: view name, grid spacing, frame rate, measure hint, scale bar).
import { type Interaction } from "./interaction";
import { type Camera, type Vec3, type ViewPreset } from "./math";
import { gridPlane } from "./frame";
import { type SceneRenderer } from "./scene";
import { MeasureTool } from "./selection";
import { formatLength, niceStep } from "./text";

const R = 46, PAD = 10; // gizmo radius and padding (CSS px), as native
// Blender's navigation buttons: hold one and drag. Up zooms in (as Ctrl+MMB);
// pan follows the pointer (as Shift+MMB).
const ICON_ZOOM = `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="5.5" fill="none"
  stroke="currentColor" stroke-width="2"/><path d="M14.5 14.5L19 19" stroke="currentColor" stroke-width="2.6"
  stroke-linecap="round"/></svg>`;
const ICON_PAN = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4.5v15M4.5 12h15" stroke="currentColor"
  stroke-width="1.8"/><path d="M12 3l3 3.5H9zM12 21l3-3.5H9zM3 12l3.5-3v6zM21 12l-3.5-3v6z" fill="currentColor"/></svg>`;

// A drag on the gizmo or its buttons hides the mouse pointer and frees it
// from the window edges (Pointer Lock), as Blender does; releasing shows it
// again where the drag began. Deltas in CSS px: client positions until the
// lock lands (it is asynchronous), movement while locked. Touch and pens
// have no lock and keep the client deltas.
class DragTracker {
  private x = 0;
  private y = 0;
  constructor(private el: Element, e: PointerEvent) {
    this.x = e.clientX;
    this.y = e.clientY;
    el.setPointerCapture(e.pointerId);
  }

  get locked() {
    return document.pointerLockElement === this.el;
  }

  lock(e: PointerEvent) {
    if (e.pointerType !== "mouse" || this.locked || !this.el.requestPointerLock) return;
    try {
      // A promise in current browsers; an unlockable page (an iframe without
      // allow-pointer-lock, a recent Esc) refuses it: the drag goes on, bounded.
      Promise.resolve(this.el.requestPointerLock() as unknown).catch(() => {});
    } catch { /* older browsers throw nothing; never mind */ }
  }

  delta(e: PointerEvent): [number, number] {
    const d: [number, number] = this.locked ? [e.movementX, e.movementY] : [e.clientX - this.x, e.clientY - this.y];
    this.x = e.clientX; // frozen while locked: an Esc unlock resumes from here
    this.y = e.clientY;
    return d;
  }

  end() {
    if (this.locked) document.exitPointerLock();
  }
}

const BALLS: { axis: Vec3; color: string; label: string | null; preset: ViewPreset }[] = [
  { axis: [1, 0, 0], color: "237,74,92", label: "X", preset: "right" },
  { axis: [0, 1, 0], color: "138,210,52", label: "Y", preset: "back" },
  { axis: [0, 0, 1], color: "69,140,243", label: "Z", preset: "top" },
  { axis: [-1, 0, 0], color: "237,74,92", label: null, preset: "left" },
  { axis: [0, -1, 0], color: "138,210,52", label: null, preset: "front" },
  { axis: [0, 0, -1], color: "69,140,243", label: null, preset: "bottom" },
];

export function viewName(cam: Camera): string {
  const eps = 1e-3, pi = Math.PI;
  let name = "";
  if (Math.abs(cam.pitch - 0.5 * pi) < eps) name = "Top";
  else if (Math.abs(cam.pitch + 0.5 * pi) < eps) name = "Bottom";
  else if (Math.abs(cam.pitch) < eps) {
    const y = cam.yaw - 2 * pi * Math.round(cam.yaw / (2 * pi));
    if (Math.abs(y + 0.5 * pi) < eps) name = "Front";
    else if (Math.abs(y - 0.5 * pi) < eps) name = "Back";
    else if (Math.abs(y) < eps) name = "Right";
    else if (Math.abs(Math.abs(y) - pi) < eps) name = "Left";
  }
  return (name || "User") + (cam.ortho ? " Orthographic" : " Perspective");
}

export class Hud {
  private gizmo: HTMLCanvasElement;
  private projBtn: HTMLButtonElement;
  private shadeBtn: HTMLButtonElement;
  private hot = -1;
  private drag: { t: DragTracker; moved: boolean; dx: number; dy: number } | null = null;
  private text: HTMLElement;
  private bar: HTMLElement;
  private renders: number[] = []; // times (ms) of the frames rendered in the last second
  private last = "";

  constructor(root: HTMLElement, hudEl: HTMLElement, barEl: HTMLElement, private renderer: SceneRenderer,
    private ix: Interaction, private onChange: () => void) {
    this.text = hudEl;
    this.bar = barEl;
    const d = 2 * (R + PAD);
    this.gizmo = Object.assign(document.createElement("canvas"), { className: "gizmo" });
    this.gizmo.style.width = this.gizmo.style.height = `${d}px`;
    this.gizmo.setAttribute("role", "img");
    this.gizmo.setAttribute("aria-label", "View axes: click an axis to look along it, drag to orbit");
    this.projBtn = Object.assign(document.createElement("button"), { title: "Perspective / orthographic (Numpad 5)" });
    this.shadeBtn = Object.assign(document.createElement("button"), { title: "Shading: Solid / Wireframe (Shift+Z)" });
    this.projBtn.addEventListener("click", () => {
      renderer.camera.toggleOrtho();
      this.changed();
    });
    this.shadeBtn.addEventListener("click", () => {
      const s = renderer.settings;
      s.shading = s.shading === "wireframe" ? "solid" : "wireframe";
      this.changed();
    });
    const btns = document.createElement("div");
    btns.className = "gizmo-btns";
    btns.append(this.projBtn, this.shadeBtn);
    const nav = document.createElement("div");
    nav.className = "gizmo-nav";
    nav.append(
      this.dragButton(ICON_ZOOM, "Zoom: drag up / down (wheel, Ctrl+MMB)", (_dx, dy) => renderer.camera.dolly(-dy * 0.05)),
      this.dragButton(ICON_PAN, "Pan: drag (Shift+MMB)", (dx, dy) => {
        const dpr = window.devicePixelRatio || 1;
        renderer.camera.pan(dx, dy, renderer.viewport[1] / dpr);
      }));
    root.append(this.gizmo, nav, btns);
    this.attach();
  }

  // A round button that navigates while held and dragged (CSS px deltas).
  private dragButton(icon: string, title: string, move: (dx: number, dy: number) => void) {
    const b = Object.assign(document.createElement("button"), { title, innerHTML: icon });
    b.setAttribute("aria-label", title);
    let drag: DragTracker | null = null;
    b.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      drag = new DragTracker(b, e);
      drag.lock(e);
      b.classList.add("held");
    });
    b.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const [dx, dy] = drag.delta(e);
      if (!dx && !dy) return;
      move(dx, dy);
      this.changed();
    });
    const end = () => {
      drag?.end();
      drag = null;
      b.classList.remove("held");
    };
    b.addEventListener("pointerup", end);
    b.addEventListener("pointercancel", end);
    // Pointer Lock releases the capture: that is not the end of the drag.
    b.addEventListener("lostpointercapture", () => {
      if (drag && !drag.locked) end();
    });
    return b;
  }

  private changed() {
    this.ix.version++;
    this.onChange();
  }

  private balls() {
    const cam = this.renderer.camera;
    const r = cam.right(), u = cam.up(), f = cam.forward(), c = R + PAD;
    const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return BALLS.map((b) => ({ ...b, x: c + dot(b.axis, r) * R * 0.78, y: c - dot(b.axis, u) * R * 0.78, depth: -dot(b.axis, f) }))
      .sort((a, b) => a.depth - b.depth);
  }

  private hit(e: PointerEvent) {
    const rc = this.gizmo.getBoundingClientRect();
    const x = e.clientX - rc.left, y = e.clientY - rc.top;
    let best = 11, hot = -1;
    this.balls().forEach((b, i) => {
      const d = Math.hypot(x - b.x, y - b.y);
      if (d < best) {
        best = d;
        hot = i;
      }
    });
    return hot;
  }

  private attach() {
    const g = this.gizmo;
    g.addEventListener("pointermove", (e) => {
      const d = this.drag;
      if (d && e.buttons & 1) {
        const [dx, dy] = d.t.delta(e);
        d.dx += dx;
        d.dy += dy;
        if (d.moved || Math.hypot(d.dx, d.dy) > 2) {
          if (!d.moved) d.t.lock(e); // a click on a ball keeps the pointer
          d.moved = true;
          this.renderer.camera.orbit(d.dx, d.dy);
          d.dx = d.dy = 0;
          this.changed();
        }
        return;
      }
      const hot = this.hit(e);
      if (hot !== this.hot) {
        this.hot = hot;
        this.draw(true);
      }
    });
    g.addEventListener("pointerleave", () => {
      if (!this.drag) {
        this.hot = -1;
        this.draw(true);
      }
    });
    g.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      this.drag = { t: new DragTracker(g, e), moved: false, dx: 0, dy: 0 };
    });
    g.addEventListener("pointercancel", () => {
      this.drag?.t.end();
      this.drag = null;
    });
    g.addEventListener("pointerup", (e) => {
      const d = this.drag;
      this.drag = null;
      d?.t.end();
      if (!d || d.moved || e.button !== 0) return;
      const hot = this.hit(e);
      if (hot >= 0) {
        this.renderer.camera.setView(this.balls()[hot].preset);
        this.changed();
      }
    });
  }

  // A frame was rendered (the page renders only when something changed).
  rendered(now: number) {
    this.renders.push(now);
  }

  // Per animation frame: the gizmo when the view changed, the HUD text.
  update(now: number) {
    while (this.renders.length && this.renders[0] < now - 1000) this.renders.shift();
    const n = this.renders.length;
    const rate = n && now - this.renders[n - 1] < 500 ? `${n} fps` : "idle";
    this.draw(false);
    const cam = this.renderer.camera, s = this.renderer.settings;
    const [, H] = this.renderer.viewport;
    const dpr = window.devicePixelRatio || 1;
    // Finest grid spacing drawn at the view target: shaders/grid.wgsl fades a
    // line family out once its lines are closer than ~7 px.
    const gp = gridPlane(cam);
    const g: Vec3 = [cam.target[0], cam.target[1], cam.target[2]];
    g[gp.normal] = gp.offset;
    const px = cam.pixelSizeAt(g, H); // world per device pixel
    const spacing = Math.pow(10, Math.ceil(Math.log10(px * 7)));
    const hint = this.ix.measureTool === MeasureTool.Distance ? "Measure distance: click two points (snaps to vertices)"
      : this.ix.measureTool === MeasureTool.Angle ? "Measure angle: click three points, the middle is the apex" : "";
    const lines = [viewName(cam) + (s.shading === "wireframe" ? "  ·  Wireframe" : ""),
      `Grid ${formatLength(spacing, spacing)}   ${rate}`];
    const key = lines.join("|") + hint;
    if (key !== this.last) {
      this.last = key;
      this.text.innerHTML = `<div>${lines[0]}</div><div class="muted">${lines[1]}</div>` +
        (hint ? `<div class="hint">${hint}</div>` : "");
    }
    // Scale bar at the target depth (CSS px).
    const cssPx = px * dpr;
    const len = niceStep(cssPx * 110);
    this.bar.style.width = `${len / cssPx}px`;
    this.bar.dataset.label = formatLength(len, len);
    this.projBtn.textContent = cam.ortho ? "Ortho" : "Persp";
    this.shadeBtn.textContent = s.shading === "wireframe" ? "Wire" : "Solid";
  }

  private drawn = "";

  private draw(force: boolean) {
    const cam = this.renderer.camera;
    const key = `${cam.yaw},${cam.pitch},${this.hot}`;
    if (!force && key === this.drawn) return;
    this.drawn = key;
    const dpr = window.devicePixelRatio || 1, d = 2 * (R + PAD);
    const g = this.gizmo;
    if (g.width !== Math.round(d * dpr)) g.width = g.height = Math.round(d * dpr);
    const ctx = g.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, d, d);
    const c = R + PAD;
    if (this.hot >= 0 || this.drag) {
      ctx.fillStyle = "rgba(255,255,255,0.11)";
      ctx.beginPath();
      ctx.arc(c, c, R + PAD * 0.6, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.font = "600 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    this.balls().forEach((b, i) => {
      if (b.label) {
        ctx.strokeStyle = `rgb(${b.color})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(c, c);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
        ctx.fillStyle = `rgb(${b.color})`;
        ctx.beginPath();
        ctx.arc(b.x, b.y, 9, 0, 2 * Math.PI);
        ctx.fill();
        ctx.fillStyle = "rgb(20,20,20)";
        ctx.fillText(b.label, b.x, b.y + 0.5);
      } else {
        ctx.fillStyle = `rgba(${b.color},0.27)`;
        ctx.strokeStyle = `rgb(${b.color})`;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(b.x, b.y, 7.5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      }
      if (i === this.hot) {
        ctx.strokeStyle = "rgba(255,255,255,0.9)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(b.x, b.y, 10.5, 0, 2 * Math.PI);
        ctx.stroke();
      }
    });
  }
}
