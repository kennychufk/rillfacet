// What the web renderers share besides the constants of frame.ts: the scene
// as the client sees it. SceneRenderer keeps every object's CPU state
// (geometry, poses, colors, display options, selection and visibility flags),
// answers what the UI asks (bounds, geometry by id, envs) and lays out the
// overlays. A renderer (renderer.ts: WebGPU, gl/renderer.ts: WebGL2) puts that
// on the GPU through the abstract methods, and draws. Element numbering is the
// native viewer's (geometry.ts); flags are those of shaders/mesh.wgsl.
import { type Arr } from "./protocol";
import { defaultSettings, type Overlay, packColor, rulers, type SceneObject, sceneLabels } from "./frame";
import { BoxGeo, type Geo, PointsGeoImpl, RigidGeo } from "./geometry";
import { Camera, type Vec3 } from "./math";
import { type ElementRef, GROUND_ID, type IdPixel, PickMode } from "./selection";
import { formatLength, type Label, type TextLayout } from "./text";

// Per-object display (Structure::visible / opacity / sliced, QuantityStructure::metallic / roughness).
export interface ObjectDisplay { visible: boolean; opacity: number; sliced: boolean; metallic: number; roughness: number }
const defaultDisplay = (): ObjectDisplay => ({ visible: true, opacity: 1, sliced: true, metallic: 0, roughness: 0.45 });

// Selection flags of one object (Renderer::sync's MeshSelection).
interface ObjectSelection { faces: number[]; segments: number[]; activeFace: number; activeSegment: number }

interface Drawn<G> {
  name: string;
  id: number; // in the prepass id buffer
  gpu: G;
  segmentKey: string; // what the flags on the GPU were made from
  faceKey: string;
}

export interface RigidObject<G = unknown> extends Drawn<G> {
  kind: "rigid";
  geo: RigidGeo;
  poseData: Float32Array; // 8 per segment: position, 0, rotation (xyzw)
  poseVersion: number;
  colors: Uint32Array; // packed, per segment
  colorVersion: number;
}

// Boxes, or a point cloud (drawn as a box per point).
export interface BoxObject<G = unknown> extends Drawn<G> {
  kind: "boxes";
  obj: SceneObject;
  geo: BoxGeo; // what is drawn
  points: PointsGeoImpl | null; // what is picked for a point cloud
  colors: Uint32Array; // packed, per box
  version: number;
}

export interface LabelSet { kind: "labels"; name: string; obj: SceneObject; values: Float32Array | null }

export abstract class SceneRenderer<R = unknown, B = unknown> {
  abstract readonly backend: "WebGPU" | "WebGL2";
  camera = new Camera();
  settings = defaultSettings();
  maxPixelRatio = Infinity;
  // Per scene object, by name (kept across scenes, like a viewer's settings).
  display = new Map<string, ObjectDisplay>();
  overlay: Overlay = { lines: [], labels: [] };
  protected objects = new Map<string, RigidObject<R> | BoxObject<B> | LabelSet>();
  protected size: [number, number] = [0, 0];
  protected layout: TextLayout | null = null; // null: no labels
  // The scene's display defaults per object (attrs.display: visible,
  // opacity), what a new or reset ObjectDisplay starts from.
  private displayDefaults = new Map<string, Partial<ObjectDisplay>>();
  private nextId = 1;
  private isolated = -1;
  private selection = new Map<number, ObjectSelection>();
  private selectionVersion = 0;
  private hiddenVersion = 0;

  protected constructor(readonly canvas: HTMLCanvasElement) {}

  // -- what a renderer implements -------------------------------------------

  protected abstract newRigid(geo: RigidGeo): R;
  protected abstract newBoxes(): B;
  protected abstract uploadPoses(o: RigidObject<R>): void;
  protected abstract uploadBoxes(o: BoxObject<B>): void; // may change the number of boxes
  // Per segment: packed color, flags (bit 0 hidden, bit 1 selected, bit 2 active).
  protected abstract uploadSegments(o: RigidObject<R> | BoxObject<B>, segments: Uint32Array): void;
  // Per face: bit 0 selected, bit 1 active, bits 2..4 = edge k is flat and
  // hidden in wireframes, bit 5 hidden (a box of an env not shown).
  protected abstract uploadFaces(o: RigidObject<R> | BoxObject<B>, faces: Uint32Array): void;
  protected abstract free(o: RigidObject<R> | BoxObject<B>): void;
  abstract render(): void;
  // Prepass id pixels of the last frame in a rectangle (device pixels from
  // the top left, clipped to the canvas), row-major; pixels outside are empty.
  abstract readIds(x0: number, y0: number, w: number, h: number): Promise<IdPixel[]>;

  // -- scene ----------------------------------------------------------------

  setScene(objects: SceneObject[]) {
    for (const o of this.objects.values()) if (o.kind !== "labels") this.free(o);
    this.objects.clear();
    this.nextId = 1;
    this.isolated = -1;
    this.selection.clear();
    this.selectionVersion++;
    for (const o of objects) {
      if (o.attrs?.display) this.displayDefaults.set(o.name, o.attrs.display);
      else this.displayDefaults.delete(o.name);
      if (o.kind === "rigid_mesh") this.addRigid(o);
      else if (o.kind === "boxes" || o.kind === "points") this.addBoxes(o);
      else if (o.kind === "labels") {
        const v = o.arrays.values?.data;
        this.objects.set(o.name, { kind: "labels", name: o.name, obj: o, values: v ? Float32Array.from(v) : null });
      }
    }
  }

  private addRigid(o: SceneObject) {
    const id = this.nextId++;
    const geo = new RigidGeo(o.name, id, o);
    const S = geo.numSegments;
    const r: RigidObject<R> = {
      kind: "rigid", name: o.name, id, geo, gpu: this.newRigid(geo), poseData: new Float32Array(8 * S), poseVersion: 0,
      colors: new Uint32Array(S), colorVersion: 0, segmentKey: "", faceKey: "",
    };
    for (let s = 0; s < S; s++) r.poseData[8 * s + 7] = 1; // identity rotations
    this.setColors(r, o.arrays.segment_colors);
    if (o.arrays.poses) this.setPoses(r, o.arrays.poses);
    else this.uploadPoses(r);
    this.objects.set(o.name, r);
  }

  private addBoxes(o: SceneObject) {
    const id = this.nextId++;
    const b: BoxObject<B> = {
      kind: "boxes", name: o.name, id, obj: { ...o, arrays: { ...o.arrays } }, gpu: this.newBoxes(), geo: new BoxGeo(o.name, id),
      points: o.kind === "points" ? new PointsGeoImpl(o.name, id) : null,
      colors: new Uint32Array(0), version: 0, segmentKey: "", faceKey: "",
    };
    this.objects.set(o.name, b);
    this.fillBoxes(b);
  }

  // Dynamic state of one frame: {object: {field: array}}.
  applyFrame(objects: Record<string, Record<string, Arr>>) {
    for (const [name, fields] of Object.entries(objects)) {
      const o = this.objects.get(name);
      if (!o) continue;
      if (o.kind === "rigid") {
        if (fields.poses) this.setPoses(o, fields.poses);
        if (fields.segment_colors) this.setColors(o, fields.segment_colors);
      } else if (o.kind === "labels") {
        if (fields.values) o.values = Float32Array.from(fields.values.data as ArrayLike<number>);
      } else {
        Object.assign(o.obj.arrays, fields);
        this.fillBoxes(o);
      }
    }
  }

  private setPoses(r: RigidObject<R>, p: Arr) {
    const d = r.poseData, S = r.geo.numSegments;
    for (let s = 0; s < S; s++) {
      for (let k = 0; k < 3; k++) d[8 * s + k] = p.data[7 * s + k];
      for (let k = 0; k < 4; k++) d[8 * s + 4 + k] = p.data[7 * s + 3 + k];
    }
    r.geo.poses = new Float32Array(p.data as ArrayLike<number>);
    r.poseVersion++;
    this.uploadPoses(r);
  }

  private setColors(r: RigidObject<R>, colors: Arr) {
    const c = colors.data;
    for (let s = 0; s < r.colors.length; s++) r.colors[s] = packColor(c[3 * s], c[3 * s + 1], c[3 * s + 2]);
    r.colorVersion++;
  }

  // Boxes (or a box per point) from the object's arrays; boxes of envs not
  // shown stay (numbering as native) but are flagged hidden.
  private fillBoxes(b: BoxObject<B>) {
    const { attrs, arrays } = b.obj;
    let lo: ArrayLike<number>, hi: ArrayLike<number>;
    if (b.points) {
      const p = arrays.points.data, r = arrays.radii?.data;
      const l = new Float32Array(p.length), h = new Float32Array(p.length);
      for (let i = 0; i < p.length; i++) {
        const rad = r ? r[Math.floor(i / 3)] : attrs.radius;
        l[i] = p[i] - rad;
        h[i] = p[i] + rad;
      }
      lo = l;
      hi = h;
      b.points.points = Float32Array.from(p as ArrayLike<number>);
      b.points.radii = r ? Float32Array.from(r as ArrayLike<number>) : null;
      b.points.defaultRadius = attrs.radius;
    } else {
      lo = arrays.lo.data;
      hi = arrays.hi.data;
    }
    const n = lo.length / 3;
    const hidden = new Uint8Array(n);
    if (this.isolated >= 0)
      for (let i = 0; i < n; i++)
        hidden[i] = this.envOf(0.5 * (lo[3 * i] + hi[3 * i]), 0.5 * (lo[3 * i + 1] + hi[3 * i + 1])) !== this.isolated ? 1 : 0;
    b.geo.set(lo, hi, hidden);
    if (b.points) b.points.hidden = hidden;
    const c = arrays.colors?.data, base = attrs.color as number[];
    b.colors = new Uint32Array(n);
    for (let i = 0; i < n; i++)
      b.colors[i] = c ? packColor(c[3 * i], c[3 * i + 1], c[3 * i + 2]) : packColor(base[0], base[1], base[2]);
    b.version++;
    this.uploadBoxes(b);
  }

  // Env shown alone (-1: all).
  setIsolated(env: number) {
    if (env === this.isolated) return;
    this.isolated = env;
    for (const o of this.objects.values()) {
      if (o.kind === "rigid") o.geo.isolated = env;
      else if (o.kind === "boxes") this.fillBoxes(o);
    }
  }

  // Selected / active faces and bodies per object for the shaders (vertices
  // and edges are drawn as overlays).
  setSelection(mode: PickMode, items: readonly ElementRef[], active: ElementRef | null) {
    this.selection.clear();
    const of = (id: number) => {
      let s = this.selection.get(id);
      if (!s) this.selection.set(id, (s = { faces: [], segments: [], activeFace: -1, activeSegment: -1 }));
      return s;
    };
    for (const e of items) {
      if (mode === PickMode.Face) of(e.object).faces.push(e.index);
      if (mode === PickMode.Body) of(e.object).segments.push(e.index);
    }
    if (active && mode === PickMode.Face) of(active.object).activeFace = active.index;
    if (active && mode === PickMode.Body) of(active.object).activeSegment = active.index;
    this.selectionVersion++;
  }

  // Bodies hidden by the user (H) changed.
  hiddenChanged() {
    this.hiddenVersion++;
  }

  // Segment and face flags where they changed (Renderer::sync); every frame.
  protected syncFlags() {
    const angle = Math.max(this.settings.flatEdgeAngle, 0);
    for (const o of this.objects.values()) {
      if (o.kind === "labels") continue;
      const sel = this.selection.get(o.id);
      const segmentKey = `${this.selectionVersion}/${this.hiddenVersion}/${this.isolated}/${o.kind === "rigid" ? o.colorVersion : 0}`;
      if (segmentKey !== o.segmentKey) {
        o.segmentKey = segmentKey;
        const S = o.geo.numSegments, segs = new Uint32Array(2 * S);
        for (let s = 0; s < S; s++) {
          if (o.kind === "rigid") segs[2 * s] = o.colors[s];
          segs[2 * s + 1] = o.geo.segmentVisible(s) ? 0 : 1;
        }
        for (const s of sel?.segments ?? []) if (s < S) segs[2 * s + 1] |= 2;
        if (sel && sel.activeSegment >= 0 && sel.activeSegment < S) segs[2 * sel.activeSegment + 1] |= 4;
        this.uploadSegments(o, segs);
      }
      const faceKey = `${this.selectionVersion}/${angle}/${o.kind === "boxes" ? o.version : 0}`;
      if (faceKey !== o.faceKey) {
        o.faceKey = faceKey;
        const n = o.geo.numFaces, info = new Uint32Array(n);
        const pickable = o.kind === "rigid" || !o.points; // a point cloud has no faces to select
        if (angle > 0 && pickable) {
          const flat = o.geo.flatMask(angle);
          for (let f = 0; f < n; f++) info[f] = flat[f % flat.length] << 2; // rigid: one instance's
        }
        if (o.kind === "boxes") for (let f = 0; f < n; f++) if (o.geo.hidden[Math.floor(f / 12)]) info[f] |= 32;
        if (pickable) {
          for (const f of sel?.faces ?? []) if (f < n) info[f] |= 1;
          if (sel && sel.activeFace >= 0 && sel.activeFace < n) info[sel.activeFace] |= 2;
        }
        this.uploadFaces(o, info);
      }
    }
  }

  // -- what the UI asks -------------------------------------------------------

  // Names of the drawn (display-able) objects, in scene order.
  objectNames(): string[] {
    return [...this.objects.values()].filter((o) => o.kind !== "labels").map((o) => o.name);
  }

  // Pickable geometry, in scene order (ids as in the prepass).
  geometries(): Geo[] {
    const out: Geo[] = [];
    for (const o of this.objects.values())
      if (o.kind === "rigid") out.push(o.geo);
      else if (o.kind === "boxes") out.push(o.points ?? o.geo);
    return out;
  }

  // Geometry by prepass object id (GROUND_ID: none).
  geoById(id: number): Geo | undefined {
    return id === 0 || id === GROUND_ID ? undefined : this.geometries().find((g) => g.id === id);
  }

  displayOf(name: string): ObjectDisplay {
    let d = this.display.get(name);
    if (!d) this.display.set(name, (d = { ...defaultDisplay(), ...this.displayDefaults.get(name) }));
    return d;
  }

  // Shown at all (the object's Visible box in the Display panel).
  shown(name: string) {
    return this.displayOf(name).visible !== false;
  }

  protected transparent(name: string) {
    return this.displayOf(name).opacity < 0.999;
  }

  // The first rigid mesh's segment layout: instances (envs) and bodies each.
  rigidInfo(): { name: string; id: number; instances: number; bodies: number; offsets: Float32Array; geo: RigidGeo } | null {
    for (const o of this.objects.values())
      if (o.kind === "rigid")
        return { name: o.name, id: o.id, instances: o.geo.instances, bodies: o.geo.B, offsets: o.geo.offsets, geo: o.geo };
    return null;
  }

  // Env (display grid cell) a world point belongs to: the nearest instance offset.
  envOf(x: number, y: number): number {
    const r = this.rigidInfo();
    if (!r) return -1;
    let best = -1, bd = Infinity;
    for (let k = 0; k < r.instances; k++) {
      const d = (x - r.offsets[4 * k]) ** 2 + (y - r.offsets[4 * k + 1]) ** 2;
      if (d < bd) { bd = d; best = k; }
    }
    return best;
  }

  // Exact bounds of a rigid mesh's shown bodies (its vertices, posed), cached
  // until its poses or the shown bodies change.
  private rigidBounds = new WeakMap<object, { key: string; box: [Vec3, Vec3] | null }>();

  private boundsOf(o: RigidObject<R>): [Vec3, Vec3] | null {
    const key = `${o.poseVersion}/${this.isolated}/${this.hiddenVersion}`;
    let c = this.rigidBounds.get(o);
    if (c?.key !== key) this.rigidBounds.set(o, (c = { key, box: o.geo.poses ? o.geo.bounds() : null }));
    return c!.box;
  }

  // World bounds of everything drawn (Scene::bounds).
  bounds(): [Vec3, Vec3] | null {
    const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity];
    const add = (p: ArrayLike<number>, i = 0) => {
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], p[i + k]);
        hi[k] = Math.max(hi[k], p[i + k]);
      }
    };
    for (const o of this.objects.values()) {
      if (o.kind === "labels" || !this.shown(o.name)) continue;
      if (o.kind === "rigid") for (const p of this.boundsOf(o) ?? []) add(p);
      else if (!o.geo.userHidden)
        for (let v = 0; v < o.geo.numVertices; v++) if (!o.geo.hidden[Math.floor(v / 8)]) add(o.geo.pos, 3 * v);
    }
    return Number.isFinite(lo[0]) ? [lo, hi] : null;
  }

  // Canvas size in device pixels (the last frame's).
  get viewport(): [number, number] {
    return [this.size[0] || 1, this.size[1] || 1];
  }

  // Fits the canvas to its place in the page; true when its size changed.
  protected resize(): boolean {
    const dpr = Math.min(window.devicePixelRatio || 1, this.maxPixelRatio);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (w === this.size[0] && h === this.size[1]) return false;
    this.canvas.width = w;
    this.canvas.height = h;
    this.size = [w, h];
    return true;
  }

  // -- overlays ---------------------------------------------------------------

  protected get wireMode() {
    return this.settings.shading === "wireframe";
  }

  // This frame's overlay lines (OverlayLine, 16 floats each) and label glyphs
  // (GlyphInstance): the slice plane's outline, scene labels, grid rulers and
  // the viewer's own (`overlay`).
  protected overlays(): { lines: Float32Array; glyphs: Float32Array } {
    const slice = this.sliceOverlay();
    const glyphs: number[] = [];
    if (this.layout) {
      const labels: Label[] = [];
      for (const o of this.objects.values()) {
        if (o.kind !== "labels") continue;
        for (const l of sceneLabels(o.obj, o.values))
          if (this.isolated < 0 || this.envOf(l.anchor[0], l.anchor[1]) === this.isolated) labels.push(l);
      }
      if (this.settings.grid) labels.push(...rulers(this.camera, this.size, this.settings.theme === "dark"));
      if (slice.label) labels.push(slice.label);
      labels.push(...this.overlay.labels);
      const cam = this.camera;
      this.layout.layout(labels, {
        eye: cam.eye(), forward: cam.forward(), near: cam.nearPlane(), fovy: cam.fovy, height: this.size[1],
        ortho: cam.ortho, viewHeight: cam.viewHeight(),
      }, glyphs);
    }
    return { lines: new Float32Array([...slice.lines, ...this.overlay.lines]), glyphs: new Float32Array(glyphs) };
  }

  // Slice plane outline across the scene bounds, and its "x = ..." label
  // (Viewer::build_overlays).
  private sliceOverlay(): { lines: number[]; label: Label | null } {
    const sl = this.settings.slice;
    const b = sl.enabled && sl.show ? this.bounds() : null;
    if (!b) return { lines: [], label: null };
    const [lo, hi] = b;
    const a = sl.axis, u = (a + 1) % 3, v = (a + 2) % 3;
    for (let k = 0; k < 3; k++) {
      const pad = 0.05 * (hi[k] - lo[k]) + 0.01;
      lo[k] -= pad;
      hi[k] += pad;
    }
    const p: Vec3[] = [0, 1, 2, 3].map((k) => {
      const q: Vec3 = [0, 0, 0];
      q[a] = sl.offset;
      q[u] = k === 1 || k === 2 ? hi[u] : lo[u];
      q[v] = k >= 2 ? hi[v] : lo[v];
      return q;
    });
    const color = [0.4, 0.82, 1.0, 0.9];
    const lines: number[] = [];
    for (let k = 0; k < 4; k++) lines.push(...p[k], 1.5, ...p[(k + 1) % 4], 0.3, ...color, 0, 0, 0, 0);
    const label: Label = {
      text: `${"xyz"[a]} = ${formatLength(sl.offset, 0.001)}`, anchor: p[2], color, align: [0, 0],
      offset: [6, -16], worldHeight: 0, sizePx: 12, halo: [0.05, 0.05, 0.06, 0.75], hiddenAlpha: 0.5,
    };
    return { lines, label };
  }
}
