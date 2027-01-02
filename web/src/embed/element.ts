// <rillfacet-clip src="clip.rfclip">: a recorded clip as a small 3D viewer in
// any page. Drag to orbit (orbit.ts); a bar plays, scrubs and goes fullscreen.
//
//   src     the clip file (python/rillfacet/web/clip.py)
//   label   what it shows, for screen readers
//   theme   "light" | "dark"; default: follows the page's background
//   speed   playback speed (default 1)
//   paused  do not start playing by itself
//   hide    any of "grid", "shadow" (on the ground) and "bar", separated by spaces
//   pickable  send `bodyclick` and `bodyhover`
//
// The page can color, hide and pick the bodies of a rigid mesh: bodies(),
// setBodyColors(), setHiddenBodies(), pick().
//
// The element's children are its fallback (a video, a picture): shown when
// WebGL2 is missing or the clip fails to load. It loads when it comes near the
// screen, plays only while visible, loops, and frees its GPU memory when it is
// far away, so a page can hold many.
import css from "./embed.css?inline";
import legendCss from "../legend.css?inline";
import { GLRenderer } from "../gl/renderer";
import { LegendView } from "../legend";
import { Camera } from "../math";
import { type Replay } from "../replay";
import { type FontInfo, type FontUrls, loadFont } from "../text";
import { loadClip } from "./clip";
import { Orbit } from "./orbit";

const NEAR = "600px"; // loaded within this distance of the screen
const END_HOLD = 0.7; // seconds on the last frame before looping
const FOV = (40 * Math.PI) / 180;
const FIT_ASPECT = 4 / 3; // narrower views widen the angle to keep the scene in

const icon = (d: string) => `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${d}"/></svg>`;
const PLAY = icon("M4 2.5v11l9-5.5z"), PAUSE = icon("M4 3h3v10H4zM9 3h3v10H9z");
const FULL = icon("M2 2h5v2H4v3H2zM9 2h5v5h-2V4H9zM2 9h2v3h3v2H2zM12 9h2v5H9v-2h3z");
const EXIT = icon("M5 2h2v5H2V5h3zM9 2h2v3h3v2H9zM2 9h5v5H5v-3H2zM9 9h5v2h-3v3H9z");

// The label font is next to this script, unless the page says where: a single-file
// page (write_html in python/rillfacet/web/clip.py) has it as data URLs.
let font: Promise<{ info: FontInfo; image: ImageBitmap }> | null = null;
const sharedFont = () => (font ??= loadFont(import.meta.url.replace(/[^/]*$/, ""), (globalThis as { rillfacetFont?: FontUrls }).rillfacetFont));

// Is the page dark behind `el`? The first opaque background decides.
function pageIsDark(el: Element): boolean {
  for (let e: Element | null = el.parentElement; e; e = e.parentElement) {
    const m = getComputedStyle(e).backgroundColor.match(/[\d.]+/g)?.map(Number);
    if (m && (m[3] ?? 1) > 0.5) return 0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2] < 128;
  }
  return getComputedStyle(document.documentElement).colorScheme === "dark";
}

// What is at a point of the picture. `body` is the index of a body of a rigid
// mesh (instance * bodies per instance + body), `name` its name; both are null
// for other objects.
export interface Picked { object: string; body: number | null; name: string | null }

type BodyColors = readonly (ArrayLike<number> | null)[];

export class ClipElement extends HTMLElement {
  static observedAttributes = ["src", "theme", "hide"];
  renderer: GLRenderer | null = null;
  replay: Replay | null = null;
  private wrap: HTMLElement;
  private stage: HTMLElement;
  private canvas!: HTMLCanvasElement;
  private playButton: HTMLButtonElement;
  private fullButton: HTMLButtonElement;
  private filling = false; // the window, for want of real fullscreen
  private scrub: HTMLInputElement;
  private time: HTMLElement;
  private hint: HTMLElement;
  private legend: LegendView;
  private hintTimer = 0;
  private orbit!: Orbit;
  private camera = new Camera();
  private t = 0; // seconds
  private hold = 0;
  private playing = false;
  private userPaused = false;
  private near = false;
  private visible = false;
  private loading: Promise<Replay> | null = null;
  private generation = 0; // of the renderer
  private lost = 0;
  private stale = true; // the scene state on the GPU is not that of `t`
  private raf = 0;
  private last = 0;
  private cleanup: (() => void)[] = [];
  // What the page set, by object: kept here because renderers come and go.
  private colors = new Map<string, BodyColors>();
  private hiddenBodies = new Map<string, number[]>();
  private hovered: Picked | null = null;
  private hoverAt: [number, number] | null = null; // where to look next
  private hovering = false; // a look is under way

  constructor() {
    super();
    const root = this.attachShadow({ mode: "open" });
    root.innerHTML = `<style>${legendCss}${css}</style><div class="wrap"><div class="stage"><div class="legend"></div><div class="hint"></div>
      <div class="bar"><button class="play"></button><input type="range" min="0" step="any" value="0" aria-label="Time">
      <span class="time"></span><button class="full"></button></div></div>
      <slot></slot></div>`;
    const $ = <T extends HTMLElement>(q: string) => root.querySelector(q) as T;
    this.wrap = $(".wrap");
    this.stage = $(".stage");
    this.hint = $(".hint");
    this.legend = new LegendView($(".legend"));
    this.playButton = $(".play");
    this.scrub = $("input");
    this.time = $(".time");
    this.newCanvas();
    this.playButton.onclick = () => (this.playing ? this.pause() : this.play());
    this.scrub.oninput = () => this.seek(Number(this.scrub.value));
    this.fullButton = $(".full");
    this.fullButton.onclick = () => void this.toggleFullscreen();
    this.updateFullscreen();
    this.updateBar();
  }

  // -- like a media element -------------------------------------------------

  play() {
    this.userPaused = false;
    if (this.t >= this.duration) this.t = 0;
    this.setPlaying(true);
  }

  pause() {
    this.userPaused = true;
    this.setPlaying(false);
  }

  get paused() { return !this.playing; }
  get duration() { return this.replay ? this.replay.duration * this.replay.msg.tick_seconds : 0; }
  get currentTime() { return this.t; }
  set currentTime(t: number) { this.seek(t); }

  // -- bodies -----------------------------------------------------------------

  // Names of a rigid mesh's bodies, by index; empty until the clip is loaded.
  bodies(object: string): string[] {
    const o = this.replay?.msg.scene.objects.find((x) => x.name === object && x.kind === "rigid_mesh");
    if (!o) return [];
    const { instances, body_names, instance_names } = o.attrs as { instances: number; body_names: string[]; instance_names: string[] };
    return instances === 1 ? [...body_names] : instance_names.flatMap((k) => body_names.map((b) => `${k}/${b}`));
  }

  // Colors of a rigid mesh's bodies, [r, g, b] each (sRGB, 0..1), in place of
  // the recorded ones; null for a body, or for all: as recorded. Replaces the
  // colors set before. Kept until `src` changes.
  setBodyColors(object: string, colors: BodyColors | null) {
    this.colors.set(object, [...(colors ?? [])]);
    this.applyColors(object);
    this.redraw();
  }

  // Hides these bodies of a rigid mesh and shows its others. Kept until `src`
  // changes.
  setHiddenBodies(object: string, bodies: Iterable<number>) {
    this.hiddenBodies.set(object, [...bodies]);
    this.applyHidden(object);
    this.redraw();
  }

  // What the last drawn frame shows at a point of the window (clientX and
  // clientY of a pointer event). Null: nothing, the ground or a see-through
  // object, or the clip is not loaded.
  async pick(clientX: number, clientY: number): Promise<Picked | null> {
    const c = this.canvas, box = c.getBoundingClientRect();
    const x = (clientX - box.left) / box.width, y = (clientY - box.top) / box.height;
    if (!this.renderer || !(x >= 0 && x < 1 && y >= 0 && y < 1)) return null;
    const hit = await this.renderer.bodyAt(Math.floor(x * c.width), Math.floor(y * c.height));
    return hit && { object: hit.object, body: hit.segment, name: hit.segment === null ? null : this.bodies(hit.object)[hit.segment] };
  }

  private applyColors(object: string) {
    if (this.renderer && !this.renderer.setBodyColors(object, this.colors.get(object)!)) this.notRigid(object);
  }

  private applyHidden(object: string) {
    if (this.renderer && !this.renderer.setHiddenBodies(object, this.hiddenBodies.get(object)!)) this.notRigid(object);
  }

  private notRigid(object: string) {
    console.warn(`rillfacet-clip: no rigid mesh "${object}" in this clip`);
  }

  private async tapped(e: PointerEvent) {
    if (!this.hasAttribute("pickable")) return;
    this.dispatchEvent(new CustomEvent("bodyclick", { detail: await this.pick(e.clientX, e.clientY) }));
  }

  // One look at a time, then at the newest place: each waits for the GPU.
  private async hover(e: PointerEvent) {
    if (!this.hasAttribute("pickable") || e.pointerType === "touch" || e.buttons) return;
    this.hoverAt = [e.clientX, e.clientY];
    if (this.hovering) return;
    this.hovering = true;
    try {
      while (this.hoverAt) {
        const at: [number, number] = this.hoverAt;
        const p = await this.pick(...at);
        if (!this.hoverAt) break; // left meanwhile
        if (this.hoverAt === at) this.hoverAt = null;
        this.setHovered(p);
      }
    } finally {
      this.hovering = false;
    }
  }

  private endHover() {
    this.hoverAt = null;
    this.setHovered(null);
  }

  private setHovered(p: Picked | null) {
    if (p?.object === this.hovered?.object && p?.body === this.hovered?.body) return;
    this.hovered = p;
    this.dispatchEvent(new CustomEvent("bodyhover", { detail: p }));
  }

  // -- lifecycle ------------------------------------------------------------

  connectedCallback() {
    this.userPaused = this.hasAttribute("paused") || matchMedia("(prefers-reduced-motion: reduce)").matches;
    const watch = (rootMargin: string, f: (on: boolean) => void) => {
      const o = new IntersectionObserver((es) => f(es[es.length - 1].isIntersecting), { rootMargin });
      o.observe(this.stage); // fullscreen moves it away from this element
      this.cleanup.push(() => o.disconnect());
    };
    watch(NEAR, (on) => this.setNear(on));
    watch("0px", (on) => {
      this.visible = on;
      this.wake();
    });
    const resize = new ResizeObserver(() => this.redraw());
    resize.observe(this.stage);
    // The page's theme: its root elements' attributes, or the system's.
    const theme = () => this.updateTheme();
    const attrs = new MutationObserver(theme);
    for (const e of [document.documentElement, document.body]) attrs.observe(e, { attributes: true });
    const system = matchMedia("(prefers-color-scheme: dark)");
    system.addEventListener("change", theme);
    const fullscreen = () => this.updateFullscreen();
    document.addEventListener("fullscreenchange", fullscreen);
    const escape = (e: KeyboardEvent) => e.key === "Escape" && this.filling && this.fillWindow(false);
    document.addEventListener("keydown", escape);
    this.cleanup.push(() => resize.disconnect(), () => attrs.disconnect(), () => system.removeEventListener("change", theme),
      () => document.removeEventListener("fullscreenchange", fullscreen),
      () => document.removeEventListener("keydown", escape));
    theme();
  }

  disconnectedCallback() {
    for (const f of this.cleanup.splice(0)) f();
    if (this.filling) this.fillWindow(false);
    this.setNear(false);
  }

  attributeChangedCallback(name: string) {
    if (name === "theme") return this.updateTheme();
    if (name === "hide") return this.updateHide();
    this.free();
    this.colors.clear();
    this.hiddenBodies.clear();
    this.replay = this.loading = null;
    this.t = 0;
    this.wrap.classList.remove("failed");
    if (this.near) void this.start();
  }

  private setNear(on: boolean) {
    this.near = on;
    if (on) void this.start();
    else this.free();
  }

  private newCanvas() {
    const c = document.createElement("canvas");
    c.tabIndex = 0;
    c.setAttribute("role", "img");
    this.canvas?.remove();
    this.canvas = c;
    this.stage.prepend(c);
    this.orbit = new Orbit(c, () => (this.replay ? this.camera : null));
    this.orbit.exclusive = this.isFullscreen;
    this.orbit.onChange = () => this.redraw();
    this.orbit.onReset = () => this.resetView(true);
    this.orbit.onBlockedWheel = () => this.showHint(`${/Mac|iP/.test(navigator.platform) ? "\u2318" : "Ctrl"} + scroll to zoom`);
    this.orbit.onTap = (e) => void this.tapped(e);
    c.addEventListener("pointermove", (e) => void this.hover(e));
    for (const t of ["pointerdown", "pointerleave"]) c.addEventListener(t, () => this.endHover());
    c.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      if (c !== this.canvas || !this.renderer) return; // freed by us
      this.free();
      if (this.near && this.lost++ < 3) setTimeout(() => this.near && void this.start(), 500);
    });
  }

  private free() {
    this.generation++;
    if (!this.renderer) return;
    const r = this.renderer;
    this.renderer = null;
    this.endHover();
    r.destroy();
    this.newCanvas(); // a canvas has one context for life
  }

  private async start() {
    const src = this.getAttribute("src");
    if (!src || this.renderer) return;
    const g = ++this.generation;
    try {
      this.loading ??= loadClip(new URL(src, document.baseURI).href);
      const [renderer, replay] = await Promise.all([GLRenderer.create(this.canvas), this.loading]);
      if (g !== this.generation) return renderer.destroy();
      const first = !this.replay;
      this.replay = replay;
      this.renderer = renderer;
      renderer.maxPixelRatio = 2;
      renderer.camera = this.camera;
      renderer.setScene(replay.msg.scene.objects);
      for (const o of this.colors.keys()) this.applyColors(o);
      for (const o of this.hiddenBodies.keys()) this.applyHidden(o);
      replay.resetCache();
      this.stale = true;
      this.updateTheme();
      this.updateHide();
      this.canvas.setAttribute("aria-label", this.getAttribute("label") ?? "3D view of a simulation");
      this.scrub.max = String(this.duration);
      if (first) {
        this.applyState();
        this.resetView(false);
      }
      this.stage.classList.toggle("still", this.duration === 0); // nothing to play
      if (!this.userPaused && this.duration > 0) this.setPlaying(true);
      this.redraw();
      this.dispatchEvent(new Event("ready"));
      void sharedFont().then(({ info, image }) => {
        if (this.renderer !== renderer) return;
        renderer.setFont(info, image);
        this.redraw();
      }).catch((e) => console.warn("rillfacet-clip: no label font:", e));
    } catch (e) {
      if (g !== this.generation) return;
      console.error("rillfacet-clip:", e);
      this.wrap.classList.add("failed");
      if (!this.childElementCount) this.append(Object.assign(document.createElement("p"), { textContent: `3D view unavailable: ${(e as Error).message}` }));
    }
  }

  // -- state ------------------------------------------------------------------

  private get isFullscreen() { return this.filling || !!this.shadowRoot!.fullscreenElement; }

  private async toggleFullscreen() {
    if (this.filling) return this.fillWindow(false);
    if (this.isFullscreen) return document.exitFullscreen();
    try {
      await this.stage.requestFullscreen();
    } catch { // iPhones have it only for videos; frames may forbid it
      this.fillWindow(true);
    }
  }

  // As a popover the stage is above the whole page, whatever contains it.
  private fillWindow(on: boolean) {
    this.filling = on;
    this.stage.classList.toggle("filling", on);
    this.stage.popover = on ? "manual" : null;
    if (on) this.stage.showPopover?.();
    this.updateFullscreen();
  }

  private updateFullscreen() {
    const on = this.isFullscreen;
    this.orbit.exclusive = on;
    this.fullButton.innerHTML = on ? EXIT : FULL;
    this.fullButton.title = on ? "Exit fullscreen" : "Fullscreen";
    this.fullButton.setAttribute("aria-label", this.fullButton.title);
  }

  private updateTheme() {
    const attr = this.getAttribute("theme");
    const dark = attr === "dark" || (attr !== "light" && pageIsDark(this));
    this.stage.classList.toggle("light", !dark);
    if (this.renderer) this.renderer.settings.theme = dark ? "dark" : "light";
    this.redraw();
  }

  private updateHide() {
    const hide = new Set((this.getAttribute("hide") ?? "").split(/\s+/));
    this.stage.classList.toggle("nobar", hide.has("bar"));
    if (this.renderer) Object.assign(this.renderer.settings, { grid: !hide.has("grid"), groundShadow: !hide.has("shadow") });
    this.redraw();
  }

  private resetView(animate: boolean) {
    const view = this.replay?.msg.scene.camera;
    const to = new Camera();
    if (view) to.lookAt(...view);
    else {
      const b = this.renderer?.bounds();
      if (b) to.frameBounds(...b, false);
    }
    this.camera.animateTo(to.target, to.distance, to.yaw, to.pitch, animate ? 0.3 : 0);
    this.redraw();
  }

  private seek(t: number) {
    this.t = Math.max(0, Math.min(t, this.duration));
    this.hold = 0;
    this.stale = true;
    this.redraw();
  }

  private setPlaying(on: boolean) {
    this.playing = on;
    this.updateBar();
    this.wake();
  }

  private showHint(text: string) {
    this.hint.textContent = text;
    this.hint.classList.add("on");
    clearTimeout(this.hintTimer);
    this.hintTimer = window.setTimeout(() => this.hint.classList.remove("on"), 1200);
  }

  private updateBar() {
    this.stage.classList.toggle("playing", this.playing);
    const label = this.playing ? "Pause" : "Play";
    if (this.playButton.title !== label) {
      this.playButton.innerHTML = this.playing ? PAUSE : PLAY;
      this.playButton.title = label;
      this.playButton.setAttribute("aria-label", label);
    }
    this.scrub.value = String(this.t);
    this.time.textContent = `${this.t.toFixed(1)} / ${this.duration.toFixed(1)} s`;
  }

  // -- drawing ----------------------------------------------------------------

  private redraw() {
    this.dirty = true;
    this.wake();
  }
  private dirty = true;

  private wake() {
    if (this.raf || !this.renderer || !this.visible) return;
    this.last = 0;
    this.raf = requestAnimationFrame((now) => this.tick(now));
  }

  private applyState() {
    this.renderer!.applyFrame(this.replay!.sample(this.t / this.replay!.msg.tick_seconds).objects);
    this.stale = false;
  }

  private tick(now: number) {
    this.raf = 0;
    const r = this.renderer;
    if (!r || !this.visible) return;
    const dt = this.last ? Math.min((now - this.last) / 1000, 0.1) : 0;
    this.last = now;
    if (this.playing) this.advance(dt * (Number(this.getAttribute("speed")) || 1));
    if (this.camera.update(dt)) this.dirty = true;
    if (this.stale) {
      this.applyState();
      this.updateBar();
      this.dirty = true;
    }
    if (this.dirty) {
      this.dirty = false;
      const aspect = this.canvas.clientWidth / Math.max(this.canvas.clientHeight, 1);
      this.camera.fovy = 2 * Math.atan(Math.tan(FOV / 2) * Math.max(1, Math.min(FIT_ASPECT / aspect, 3)));
      r.render();
      this.legend.update(r.legends());
    }
    if (this.playing || this.camera.animating || this.dirty) this.raf = requestAnimationFrame((t) => this.tick(t));
  }

  private advance(dt: number) {
    if (this.t < this.duration) this.t = Math.min(this.t + dt, this.duration);
    else if ((this.hold += dt) >= END_HOLD) this.t = this.hold = 0;
    else return;
    this.stale = true;
  }
}

if (!customElements.get("rillfacet-clip")) customElements.define("rillfacet-clip", ClipElement);
