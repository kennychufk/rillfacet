// What the web renderers share, whatever GPU API draws: display settings,
// the frame constants of a view (the Frame uniform, theme colors, sun shadow
// matrix) and the grid rulers. A port of the parts of src/rillfacet/renderer.cpp
// and viewer.cpp named below.
import { type Arr } from "./protocol";
import { type Camera, invert, lookAt, mul, type Vec3 } from "./math";
import { formatLength, type Label, niceStep, pyFormat } from "./text";

// Float offsets into the Frame uniform (shaders/common/frame.wgsl).
export const F = {
  view: 0, proj: 16, viewProj: 32, invViewProj: 48, invProj: 64, invView: 80, lightViewProj: 96,
  cameraPos: 112, viewport: 116, sunDir: 120, bgTop: 124, bgBottom: 128, gridMinor: 132,
  gridMajor: 136, gridParams: 140, gridPlane: 144, axisU: 148, axisV: 152, wire: 156,
  wireMode: 160, select: 164, active: 168, outline: 172, style: 176, style2: 180, env: 184,
  ao: 188, post: 192, slice: 196, sh: 200, size: 236,
};

export type StyleName = "studio" | "matcap" | "pbr" | "technical";
export const STYLES: [StyleName, string][] = [
  ["studio", "Studio"], ["matcap", "MatCap"], ["pbr", "Environment PBR"], ["technical", "Technical"],
];

// RenderSettings (renderer.h), the parts the web viewer uses.
export interface DisplaySettings {
  theme: "dark" | "light";
  shading: "solid" | "wireframe";
  style: StyleName; // solid shading look
  wireframe: boolean; // edge overlay on solid shading
  wireWidth: number; // px
  flatEdgeAngle: number; // hide edges between faces closer than this (deg); 0 = all edges
  wireObjectColors: boolean; // wireframe shading: wires take the object's colors
  faceOpacity: number; // wireframe shading: faint face fill (Blender's X-ray alpha)
  shadows: boolean; shadowStrength: number;
  ssao: boolean; aoStrength: number; aoRadius: number;
  outline: number; outlineWidth: number; // 0 off, 1 silhouettes, 2 + creases
  exposure: number;
  grid: boolean; groundShadow: boolean;
  studioSpecular: number; studioWrap: number; studioAmbient: number;
  matcap: number; matcapTint: number;
  environment: number; envIntensity: number; envRotation: number; // degrees
  goochShift: number; goochContrast: number;
  slice: { enabled: boolean; axis: number; offset: number; flip: boolean; show: boolean };
}

export function defaultSettings(): DisplaySettings {
  return {
    theme: "dark", shading: "solid", style: "studio", wireframe: false, wireWidth: 1, flatEdgeAngle: 0,
    wireObjectColors: false, faceOpacity: 0, shadows: true, shadowStrength: 0.6, ssao: true, aoStrength: 0.8, aoRadius: 0.35,
    outline: 1, outlineWidth: 1, exposure: 1, grid: true, groundShadow: true,
    studioSpecular: 0.35, studioWrap: 0.35, studioAmbient: 0.38, matcap: 0, matcapTint: 1,
    environment: 0, envIntensity: 1, envRotation: 0, goochShift: 1, goochContrast: 0.8,
    slice: { enabled: false, axis: 0, offset: 0, flip: false, show: true },
  };
}

// RenderSettings::apply_style_defaults: the toggles each style looks best with.
export function applyStyleDefaults(s: DisplaySettings, style: StyleName) {
  s.style = style;
  const d = { studio: [0.8, 1], matcap: [0.6, 0], pbr: [0.7, 0], technical: [0.45, 2] }[style];
  s.ssao = true;
  s.aoStrength = d[0];
  s.shadows = true;
  s.outline = d[1];
}

const SUN_DIR: Vec3 = [0.25, -0.35, 1.0];
export const GROUND = 0;

export const srgbToLinear = (c: number) =>
  c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
const lin = (r: number, g: number, b: number, a = 1) => [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), a];

export function packColor(r: number, g: number, b: number, a = 1): number {
  const q = (x: number) => Math.max(0, Math.min(255, Math.round(x * 255)));
  return (q(r) | (q(g) << 8) | (q(b) << 16) | (q(a) << 24)) >>> 0;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type SceneObject = { kind: string; name: string; attrs: any; arrays: Record<string, Arr> };

// Where the grid is drawn (renderer.cpp grid_plane): normally the ground; in
// an axis-aligned orthographic side view, the view plane through the origin,
// behind everything (Blender behavior): YZ looking along X, XZ along Y.
export interface GridPlane { normal: number; u: number; v: number; offset: number; background: boolean }

export function gridPlane(cam: Camera): GridPlane {
  const axis = cam.alignedAxis();
  if (cam.ortho && (axis === 0 || axis === 1)) return { normal: axis, u: axis === 0 ? 1 : 0, v: 2, offset: 0, background: true };
  return { normal: 2, u: 0, v: 1, offset: GROUND, background: false };
}

// Extra overlay items drawn this frame (Overlay in overlay.h): line items
// (OverlayLine, 16 floats each) and labels.
export interface Overlay { lines: number[]; labels: Label[] }

// SlicePlane::equation: (n, d), points with dot(n, x) > d are cut away.
function sliceEquation(S: DisplaySettings): number[] {
  const sl = S.slice;
  const n = [0, 0, 0];
  n[sl.axis] = sl.flip ? -1 : 1;
  return [...n, sl.flip ? -sl.offset : sl.offset];
}

// What fills the Frame uniform besides the settings: the environment only in
// the PBR style; `bounds` = everything drawn (null: nothing).
export interface FrameInput {
  camera: Camera;
  settings: DisplaySettings;
  size: [number, number]; // device pixels
  bounds: [Vec3, Vec3] | null;
  env: { sunDir: Vec3; mips: number; sh: Float32Array } | null;
}

// Renderer::fill_frame.
export function fillFrame(f: Float32Array, { camera: cam, settings: S, size: [w, h], bounds, env }: FrameInput) {
  const view = cam.view();
  const proj = cam.proj(w / h);
  const vp = mul(proj, view);
  f.set(view, F.view);
  f.set(proj, F.proj);
  f.set(vp, F.viewProj);
  f.set(invert(vp), F.invViewProj);
  f.set(invert(proj), F.invProj);
  f.set(invert(view), F.invView);
  const eye = cam.eye();
  f.set([eye[0], eye[1], eye[2], cam.ortho ? 1 : 0], F.cameraPos);
  f.set([w, h, 1 / w, 1 / h], F.viewport);

  // Sun shadow: orthographic box around everything visible and the ground below.
  const pbr = S.style === "pbr" && env;
  const sd = pbr ? env!.sunDir : SUN_DIR;
  const l = Math.hypot(...sd);
  const sun: Vec3 = [sd[0] / l, sd[1] / l, sd[2] / l];
  const b = bounds ?? [[...cam.target] as Vec3, [...cam.target] as Vec3];
  const lo = b[0], hi = b[1];
  lo[2] = Math.min(lo[2], GROUND);
  const c: Vec3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const r = 0.5 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) * 1.05 + 0.05;
  const up: Vec3 = Math.abs(sun[2]) > 0.99 ? [0, 1, 0] : [0, 0, 1];
  const lv = lookAt([c[0] + sun[0] * 2 * r, c[1] + sun[1] * 2 * r, c[2] + sun[2] * 2 * r], c, up);
  f.set(mul(orthoZO(-r, r, -r, r, 0, 4 * r), lv), F.lightViewProj);
  f.set([sun[0], sun[1], sun[2], S.shadowStrength], F.sunDir);

  // Theme (Renderer::fill_frame).
  const dark = S.theme === "dark";
  const wire = S.shading === "wireframe";
  const gp = gridPlane(cam);
  f.set(dark ? lin(0.235, 0.243, 0.259) : lin(0.965, 0.969, 0.976), F.bgTop);
  f.set(dark ? lin(0.114, 0.118, 0.129) : lin(0.82, 0.835, 0.859), F.bgBottom);
  f.set(dark ? lin(0.62, 0.64, 0.68, 0.2) : lin(0.3, 0.32, 0.36, 0.16), F.gridMinor);
  f.set(dark ? lin(0.74, 0.76, 0.8, 0.42) : lin(0.2, 0.22, 0.26, 0.36), F.gridMajor);
  f.set([gp.offset, Math.max(cam.distance * 12, 8), S.grid ? 1 : 0, S.groundShadow && !wire ? 1 : 0], F.gridParams);
  f.set([gp.normal, gp.background ? 1 : 0, gp.u, gp.v], F.gridPlane);
  const axisColors = [lin(0.92, 0.26, 0.34, 0.85), lin(0.52, 0.8, 0.2, 0.85), lin(0.24, 0.52, 0.96, 0.85)];
  f.set(axisColors[gp.u], F.axisU);
  f.set(axisColors[gp.v], F.axisV);
  // Wires: dark over shaded surfaces; in wireframe shading they contrast with
  // the background instead.
  if (wire) f.set([...(dark ? lin(0.7, 0.72, 0.76) : lin(0.1, 0.11, 0.13)).slice(0, 3), Math.max(S.wireWidth, 1)], F.wire);
  else f.set([...(dark ? lin(0.05, 0.05, 0.06) : lin(0.06, 0.06, 0.07)).slice(0, 3), S.wireframe ? S.wireWidth : 0], F.wire);
  f.set([wire ? 1 : 0, S.faceOpacity, S.wireObjectColors ? 1 : 0, 0], F.wireMode);
  f.set(dark ? lin(1, 0.63, 0.2) : lin(1, 0.55, 0.1), F.select);
  f.set(dark ? lin(1, 0.88, 0.62) : lin(0.85, 0.3, 0), F.active);
  f.set(dark ? lin(0.02, 0.02, 0.025, 0.85) : lin(0.1, 0.1, 0.12, 0.8), F.outline);
  // Wireframe shading has no surfaces to shadow, occlude or outline.
  f.set([S.ssao && !wire ? S.aoStrength : 0, S.exposure, S.shadows && !wire ? 1 : 0, wire ? 0 : S.outline], F.style);
  const style2 = { studio: [S.studioSpecular, S.studioWrap, S.studioAmbient, 0], matcap: [S.matcapTint, 0, 0, 0],
    pbr: [0, 0, 0, 0], technical: [S.goochShift, S.goochContrast, 0, 0] }[S.style];
  f.set(style2, F.style2);
  f.set([(S.envRotation * Math.PI) / 180, S.envIntensity, (env?.mips ?? 1) - 1, 0], F.env);
  f.set([S.aoRadius, 0.02, 1, 0], F.ao);
  f.set([S.style === "pbr" ? 1 : 0, S.outlineWidth, 0, 0], F.post);
  f.set(sliceEquation(S), F.slice);
  f.set(env ? env.sh : new Float32Array(36), F.sh);
}

// The labels of a scene's `labels` object: fixed texts, or `values` formatted.
export function sceneLabels(o: SceneObject, values: ArrayLike<number> | null): Label[] {
  const a = o.attrs, p = o.arrays.anchors.data;
  const out: Label[] = [];
  for (let i = 0; i < p.length / 3; i++) {
    const text = a.texts ? String(a.texts[i]) : values ? pyFormat(a.fmt, values[i]) : "";
    if (text) out.push({ text, anchor: [p[3 * i], p[3 * i + 1], p[3 * i + 2]], color: a.color, align: a.align,
      worldHeight: a.world_height, sizePx: a.size_px });
  }
  return out;
}

// Grid rulers: labelled ticks along the grid plane's two axes, or along
// grid lines through the view target when an axis is off screen
// (Viewer::build_overlays).
export function rulers(cam: Camera, [W, H]: [number, number], dark: boolean): Label[] {
  const gp = gridPlane(cam);
  const at = (a: number, b: number): Vec3 => {
    const p: Vec3 = [0, 0, 0];
    p[gp.normal] = gp.offset;
    p[gp.u] = a;
    p[gp.v] = b;
    return p;
  };
  const project = cam.projector(W, H);
  const onScreen = (p: Vec3): [number, number] | null => {
    const q = project(p);
    return (cam.ortho || q[2] < 0) && q[0] > 8 && q[1] > 8 && q[0] < W - 8 && q[1] < H - 8 ? [q[0], q[1]] : null;
  };
  const tu = cam.target[gp.u], tv = cam.target[gp.v];
  const step = niceStep(cam.pixelSizeAt(at(tu, tv), H) * 90);
  const halo = dark ? [0.05, 0.05, 0.06, 0.75] : [1, 1, 1, 0.85];
  const colors = dark ? [[0.98, 0.66, 0.7, 1], [0.74, 0.9, 0.56, 1], [0.62, 0.78, 1, 1]]
    : [[0.7, 0.14, 0.2, 1], [0.28, 0.5, 0.08, 1], [0.12, 0.33, 0.75, 1]];
  const out: Label[] = [];
  for (let axis = 0; axis < 2; axis++) { // 0: along the u axis, 1: along the v axis
    const visible = onScreen(axis === 0 ? at(tu, 0) : at(0, tv)) !== null;
    const line = visible ? 0 : Math.round((axis === 0 ? tv : tu) / step) * step;
    const center = axis === 0 ? tu : tv;
    const color = colors[axis === 0 ? gp.u : gp.v];
    // A vertical axis in a side view gets its labels to the right.
    const beside = gp.background && axis === 1;
    let first: [number, number] = [-1e9, -1e9];
    for (const dir of [1, -1]) {
      let last = first;
      for (let k = dir > 0 ? 0 : -1; Math.abs(k) <= 12; k += dir) {
        const v = (Math.round(center / step) + k) * step;
        const p = axis === 0 ? at(v, line) : at(line, v);
        const s = onScreen(p);
        if (!s) continue;
        if (Math.hypot(s[0] - last[0], s[1] - last[1]) < 44) break;
        last = s;
        if (k === 0) first = s;
        if (Math.abs(v) < 1e-9 * step && axis === 1) continue; // origin labelled once
        out.push({
          text: formatLength(v, step), anchor: p, color, align: beside ? [0, 0.5] : [0.5, 0],
          offset: beside ? [8, 0] : [0, 6], worldHeight: 0, sizePx: 12, halo, hiddenAlpha: 0,
        });
      }
    }
  }
  return out;
}

// glm::orthoRH_ZO (column-major).
function orthoZO(l: number, r: number, b: number, t: number, n: number, f: number): Float32Array {
  const m = new Float32Array(16);
  m[0] = 2 / (r - l);
  m[5] = 2 / (t - b);
  m[10] = -1 / (f - n);
  m[12] = -(r + l) / (r - l);
  m[13] = -(t + b) / (t - b);
  m[14] = -n / (f - n);
  m[15] = 1;
  return m;
}
