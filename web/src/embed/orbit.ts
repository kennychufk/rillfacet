// Navigation of embedded viewers: the conventions of three.js OrbitControls.
//
//   mouse   left drag orbit | right drag, or Shift / Ctrl / Cmd + left drag pan
//           middle drag zoom | wheel zoom | double-click reset
//   touch   one finger orbit | two fingers pan and pinch zoom | double-tap reset
//   keys    (focused by keyboard) arrows orbit | + - zoom | 0 reset
//
// In a page the plain wheel and vertical swipes belong to the page: zooming
// takes Ctrl / Cmd + wheel (also what a trackpad pinch sends) and onBlockedWheel
// says so. With `exclusive` (fullscreen) the viewer takes them all.
import { type Camera, ORBIT_SPEED } from "../math";

const ZOOM_PER_PIXEL = 0.002; // wheel: a notch of 100 px is about 20 %
const PINCH_GAIN = 5; // trackpad pinches send small ctrl + wheel deltas
const TAP_MS = 300, TAP_PX = 12;
const CLICK_PX = 4; // a mouse is steadier than a finger

export class Orbit {
  onChange: () => void = () => {};
  onReset: () => void = () => {};
  onTap: (e: PointerEvent) => void = () => {}; // a click or tap that is not the second of a double one
  onBlockedWheel: () => void = () => {};
  private pointers = new Map<number, { x: number; y: number }>();
  private mode: "orbit" | "pan" | "zoom" = "orbit";
  private down = { x: 0, y: 0, moved: false, yaw: 0, pitch: 0 };
  private lastTap = { t: -Infinity, x: 0, y: 0 };
  private isExclusive = false;

  constructor(private el: HTMLElement, private camera: () => Camera | null) {
    el.style.touchAction = "pan-y";
    el.addEventListener("pointerdown", (e) => this.press(e));
    el.addEventListener("pointermove", (e) => this.move(e));
    for (const t of ["pointerup", "pointercancel"] as const) el.addEventListener(t, (e) => this.release(e));
    el.addEventListener("contextmenu", (e) => e.preventDefault());
    el.addEventListener("wheel", (e) => this.wheel(e), { passive: false });
    el.addEventListener("keydown", (e) => this.key(e));
  }

  set exclusive(on: boolean) {
    this.isExclusive = on;
    this.el.style.touchAction = on ? "none" : "pan-y";
  }

  // Radians per pixel: a drag over the view's height is one turn.
  private turn(dx: number, dy: number) {
    const k = (2 * Math.PI) / this.el.clientHeight / ORBIT_SPEED;
    this.camera()?.orbit(dx * k, dy * k);
  }

  private zoom(factor: number) { // > 1 is closer
    const c = this.camera();
    if (c) c.dolly(Math.log(factor) / Math.log(1.15));
  }

  private press(e: PointerEvent) {
    if (e.button === 1) e.preventDefault(); // autoscroll
    this.el.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.pointers.size === 1) {
      const c = this.camera();
      this.down = { x: e.clientX, y: e.clientY, moved: false, yaw: c?.yaw ?? 0, pitch: c?.pitch ?? 0 };
      this.mode = e.button === 1 ? "zoom" : e.button === 2 || e.shiftKey || e.ctrlKey || e.metaKey ? "pan" : "orbit";
    } else this.down.moved = true;
  }

  private move(e: PointerEvent) {
    const p = this.pointers.get(e.pointerId), cam = this.camera();
    if (!p || !cam) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    if (Math.hypot(e.clientX - this.down.x, e.clientY - this.down.y) > (e.pointerType === "touch" ? TAP_PX : CLICK_PX)) this.down.moved = true;
    // A finger may be about to scroll the page: wait until it has moved.
    if (this.pointers.size === 1 && (this.down.moved || e.pointerType !== "touch")) {
      if (this.mode === "orbit") this.turn(dx, dy);
      else if (this.mode === "pan") cam.pan(dx, dy, this.el.clientHeight);
      else this.zoom(Math.exp(-dy * 0.01));
    } else if (this.pointers.size === 2) {
      // This finger moves by d: the midpoint by d / 2.
      const o = [...this.pointers].find(([id]) => id !== e.pointerId)![1];
      cam.pan(dx / 2, dy / 2, this.el.clientHeight);
      const before = Math.hypot(p.x - o.x, p.y - o.y), after = Math.hypot(e.clientX - o.x, e.clientY - o.y);
      if (before > 1 && after > 1) this.zoom(after / before);
    }
    p.x = e.clientX;
    p.y = e.clientY;
    this.onChange();
  }

  private release(e: PointerEvent) {
    if (!this.pointers.delete(e.pointerId) || this.pointers.size) return;
    const cam = this.camera();
    if (e.type === "pointercancel" && this.mode === "orbit" && cam) {
      // The swipe became a page scroll: take back what it turned.
      cam.yaw = this.down.yaw;
      cam.pitch = this.down.pitch;
      this.onChange();
    }
    if (e.type === "pointercancel" || this.down.moved || e.button !== 0) return;
    const l = this.lastTap;
    if (e.timeStamp - l.t < TAP_MS && Math.hypot(e.clientX - l.x, e.clientY - l.y) < TAP_PX) {
      this.lastTap = { t: -Infinity, x: 0, y: 0 };
      this.onReset();
    } else {
      this.lastTap = { t: e.timeStamp, x: e.clientX, y: e.clientY };
      this.onTap(e);
    }
  }

  private wheel(e: WheelEvent) {
    const wanted = e.ctrlKey || e.metaKey;
    if (!wanted && !this.isExclusive) return this.onBlockedWheel();
    e.preventDefault();
    const px = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
    const gain = e.ctrlKey && Math.abs(px) < 20 ? PINCH_GAIN : 1;
    this.zoom(Math.exp(-px * gain * ZOOM_PER_PIXEL));
    this.onChange();
  }

  private key(e: KeyboardEvent) {
    // A click focuses the view too; the page then keeps its arrow keys.
    if (e.ctrlKey || e.metaKey || e.altKey || !(this.isExclusive || this.el.matches(":focus-visible"))) return;
    const step = this.el.clientHeight / 24; // 15 degrees
    const turns: Record<string, [number, number]> = {
      ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step],
    };
    if (turns[e.key]) this.turn(...turns[e.key]);
    else if (e.key === "+" || e.key === "=") this.zoom(1.2);
    else if (e.key === "-") this.zoom(1 / 1.2);
    else if (e.key === "0") this.onReset();
    else return;
    e.preventDefault();
    this.onChange();
  }
}
