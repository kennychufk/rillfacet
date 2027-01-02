// What the web renderers share besides the constants of frame.ts: the scene
// as the client sees it. SceneRenderer keeps every object's CPU state
// (geometry, poses, colors, display options, selection and visibility flags),
// answers what the UI asks (bounds, geometry by id, envs) and lays out the
// overlays. A renderer (renderer.ts: WebGPU, gl/renderer.ts: WebGL2) puts that
// on the GPU through the abstract methods, and draws. Element numbering is the
// native viewer's (geometry.ts); flags are those of shaders/mesh.wgsl.
import { type Arr } from "./protocol";
import { defaultSettings, type Overlay, packColor, rulers, type SceneObject, sceneLabels } from "./frame";
import { COLORMAPS, colormapIndex } from "./colormaps";
import { BoxGeo, CurveGeo, type Geo, PointsGeoImpl, quantityLabel, RigidGeo, SurfaceGeo, type Values } from "./geometry";
import { Camera, type Vec3 } from "./math";
import { type ElementRef, GROUND_ID, type IdPixel, PickMode } from "./selection";
import { formatLength, type Label, type TextLayout } from "./text";

// Per-object display (Structure::visible / opacity / sliced, QuantityStructure::metallic / roughness).
// Objects with a quantity: colored by it, and by which colormap ("": its own).
export interface ObjectDisplay {
  visible: boolean; opacity: number; sliced: boolean; metallic: number; roughness: number; colored: boolean; colormap: string;
}
const defaultDisplay = (): ObjectDisplay =>
  ({ visible: true, opacity: 1, sliced: true, metallic: 0, roughness: 0.45, colored: true, colormap: "" });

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
  painted: (number | null)[]; // over `colors`, where given (setBodyColors)
  colorVersion: number;
}

export interface BoxObject<G = unknown> extends Drawn<G> {
  kind: "boxes";
  obj: SceneObject;
  geo: BoxGeo;
  colors: Uint32Array; // packed, per box
  version: number;
}

// Objects of one color (sRGB), or colored by geo.values.
interface Colored { color: [number, number, number] }

export interface MeshObject<G = unknown> extends Drawn<G>, Colored { kind: "mesh"; geo: SurfaceGeo; version: number }

// Point clouds and curve networks: opaque, without shadows or wires, as native.
export interface PointsObject<G = unknown> extends Drawn<G>, Colored { kind: "points"; geo: PointsGeoImpl; obj: SceneObject }
export interface CurvesObject<G = unknown> extends Drawn<G>, Colored { kind: "curves"; geo: CurveGeo }

export interface LabelSet { kind: "labels"; name: string; obj: SceneObject; values: Float32Array | null }

// What a renderer keeps on the GPU per kind of object.
export interface GpuKinds { rigid: unknown; boxes: unknown; mesh: unknown; points: unknown; curves: unknown }
export type Surface<G extends GpuKinds> = RigidObject<G["rigid"]> | BoxObject<G["boxes"]> | MeshObject<G["mesh"]>;
export type Items<G extends GpuKinds> = PointsObject<G["points"]> | CurvesObject<G["curves"]>;
export type DrawnObject<G extends GpuKinds> = Surface<G> | Items<G>;

export const isItems = <G extends GpuKinds>(o: DrawnObject<G>): o is Items<G> => o.kind === "points" || o.kind === "curves";

// How the shaders color an object (color_mode in mesh, points and curves.wgsl):
// 0 its color, 2 the values per vertex, 3 per face or edge, through colormap
// `row` over `range`.
export interface Coloring { mode: 0 | 2 | 3; row: number; range: [number, number] }

export interface Legend { title: string; colormap: string; range: [number, number] }

export abstract class SceneRenderer<G extends GpuKinds = GpuKinds> {
  abstract readonly backend: "WebGPU" | "WebGL2";
  camera = new Camera();
  settings = defaultSettings();
  maxPixelRatio = Infinity;
  // Per scene object, by name (kept across scenes, like a viewer's settings).
  display = new Map<string, ObjectDisplay>();
  overlay: Overlay = { lines: [], labels: [] };
  protected objects = new Map<string, DrawnObject<G> | LabelSet>();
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

  protected abstract newRigid(geo: RigidGeo): G["rigid"];
  protected abstract newBoxes(): G["boxes"];
  protected abstract newMesh(geo: SurfaceGeo): G["mesh"];
  protected abstract newPoints(): G["points"];
  protected abstract newCurves(): G["curves"];
  protected abstract uploadPoses(o: RigidObject<G["rigid"]>): void;
  protected abstract uploadBoxes(o: BoxObject<G["boxes"]>): void; // may change the number of boxes
  protected abstract uploadMesh(o: MeshObject<G["mesh"]>, vertices: boolean, values: boolean): void; // what changed
  protected abstract uploadItems(o: Items<G>): void; // all of it; may change their number
  // Per segment: packed color, flags (bit 0 hidden, bit 1 selected, bit 2 active).
  protected abstract uploadSegments(o: Surface<G>, segments: Uint32Array): void;
  // Per face: bit 0 selected, bit 1 active, bits 2..4 = edge k is flat and
  // hidden in wireframes, bit 5 hidden (a box of an env not shown).
  protected abstract uploadFaces(o: Surface<G>, faces: Uint32Array): void;
  protected abstract free(o: DrawnObject<G>): void;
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
      else if (o.kind === "boxes") this.addBoxes(o);
      else if (o.kind === "mesh") this.addMesh(o);
      else if (o.kind === "points" || o.kind === "curves" || o.kind === "polyline") this.addItems(o);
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
    const r: RigidObject<G["rigid"]> = {
      kind: "rigid", name: o.name, id, geo, gpu: this.newRigid(geo), poseData: new Float32Array(8 * S), poseVersion: 0,
      colors: new Uint32Array(S), painted: [], colorVersion: 0, segmentKey: "", faceKey: "",
    };
    for (let s = 0; s < S; s++) r.poseData[8 * s + 7] = 1; // identity rotations
    this.setColors(r, o.arrays.segment_colors);
    if (o.arrays.poses) this.setPoses(r, o.arrays.poses);
    else this.uploadPoses(r);
    this.objects.set(o.name, r);
  }

  private addBoxes(o: SceneObject) {
    const id = this.nextId++;
    const b: BoxObject<G["boxes"]> = {
      kind: "boxes", name: o.name, id, obj: { ...o, arrays: { ...o.arrays } }, gpu: this.newBoxes(), geo: new BoxGeo(o.name, id),
      colors: new Uint32Array(0), version: 0, segmentKey: "", faceKey: "",
    };
    this.objects.set(o.name, b);
    this.fillBoxes(b);
  }

  private addMesh(o: SceneObject) {
    const id = this.nextId++;
    const geo = new SurfaceGeo(o.name, id, o);
    geo.values = o.attrs.quantity && { info: o.attrs.quantity, data: null };
    const m: MeshObject<G["mesh"]> = {
      kind: "mesh", name: o.name, id, geo, gpu: this.newMesh(geo), color: o.attrs.color, version: 0,
      segmentKey: "", faceKey: "",
    };
    this.objects.set(o.name, m);
    this.setMesh(m, o.arrays);
  }

  private setMesh(m: MeshObject<G["mesh"]>, { vertices, values }: Record<string, Arr>) {
    if (vertices) {
      m.geo.setVertices(vertices.data);
      m.version++;
    }
    const valued = !!values && this.setValues(m, values);
    if (vertices || valued) this.uploadMesh(m, !!vertices, valued);
  }

  private setValues({ geo }: { geo: { values: Values | null } }, values: Arr): boolean {
    if (!geo.values) return false;
    geo.values.data = Float32Array.from(values.data as ArrayLike<number>);
    return true;
  }

  private addItems(o: SceneObject) {
    const id = this.nextId++;
    const rest = { name: o.name, id, color: o.attrs.color, segmentKey: "", faceKey: "" };
    const items: Items<G> = o.kind === "points"
      ? { kind: "points", geo: new PointsGeoImpl(o.name, id), obj: { ...o, arrays: { ...o.arrays } }, gpu: this.newPoints(), ...rest }
      : { kind: "curves", geo: new CurveGeo(o.name, id, o), gpu: this.newCurves(), ...rest };
    if (items.kind === "points") items.geo.defaultRadius = o.attrs.radius;
    items.geo.values = o.attrs.quantity && { info: o.attrs.quantity, data: null };
    this.objects.set(o.name, items);
    this.setItems(items, o.arrays);
  }

  // New state of points or curves (none: only which are shown changed).
  private setItems(o: Items<G>, fields: Record<string, Arr>) {
    const { points, vertices, radii, values } = fields;
    if (o.kind === "points") {
      const g = o.geo;
      if (points) {
        g.points = Float32Array.from(points.data as ArrayLike<number>);
        g.radii = radii ? Float32Array.from(radii.data as ArrayLike<number>) : null;
      }
      g.hidden = new Uint8Array(g.count);
      if (this.isolated >= 0)
        for (let i = 0; i < g.count; i++) g.hidden[i] = this.envOf(g.points[3 * i], g.points[3 * i + 1]) === this.isolated ? 0 : 1;
    } else {
      const g = o.geo, v = vertices ?? points;
      if (v) g.setNodes(v.data);
      g.isolated = this.isolatedInstance(g.instances, g.nodes);
    }
    if (values) this.setValues(o, values);
    this.uploadItems(o);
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
      } else if (o.kind === "mesh") {
        this.setMesh(o, fields);
      } else if (isItems(o)) {
        this.setItems(o, fields);
      } else {
        Object.assign(o.obj.arrays, fields);
        this.fillBoxes(o);
      }
    }
  }

  private setPoses(r: RigidObject<G["rigid"]>, p: Arr) {
    const d = r.poseData, S = r.geo.numSegments;
    for (let s = 0; s < S; s++) {
      for (let k = 0; k < 3; k++) d[8 * s + k] = p.data[7 * s + k];
      for (let k = 0; k < 4; k++) d[8 * s + 4 + k] = p.data[7 * s + 3 + k];
    }
    r.geo.poses = new Float32Array(p.data as ArrayLike<number>);
    r.poseVersion++;
    this.uploadPoses(r);
  }

  private setColors(r: RigidObject<G["rigid"]>, colors: Arr) {
    const c = colors.data;
    for (let s = 0; s < r.colors.length; s++) r.colors[s] = packColor(c[3 * s], c[3 * s + 1], c[3 * s + 2]);
    r.colorVersion++;
  }

  // Boxes from the object's arrays; boxes of envs not shown stay (numbering
  // as native) but are flagged hidden.
  private fillBoxes(b: BoxObject<G["boxes"]>) {
    const { attrs, arrays } = b.obj;
    const lo = arrays.lo.data, hi = arrays.hi.data;
    const n = lo.length / 3;
    const hidden = new Uint8Array(n);
    if (this.isolated >= 0)
      for (let i = 0; i < n; i++)
        hidden[i] = this.envOf(0.5 * (lo[3 * i] + hi[3 * i]), 0.5 * (lo[3 * i + 1] + hi[3 * i + 1])) !== this.isolated ? 1 : 0;
    b.geo.set(lo, hi, hidden);
    const c = arrays.colors?.data, base = attrs.color as number[];
    b.colors = new Uint32Array(n);
    for (let i = 0; i < n; i++)
      b.colors[i] = c ? packColor(c[3 * i], c[3 * i + 1], c[3 * i + 2]) : packColor(base[0], base[1], base[2]);
    b.version++;
    this.uploadBoxes(b);
  }

  // Which instance of an object is shown alone (-1: all, -2: none). One that
  // is not made per env belongs to the env it starts in, as do points.
  private isolatedInstance(instances: number, pos: Float32Array) {
    if (this.isolated < 0 || instances > 1 || !pos.length) return this.isolated;
    return this.envOf(pos[0], pos[1]) === this.isolated ? 0 : -2;
  }

  // Env shown alone (-1: all).
  setIsolated(env: number) {
    if (env === this.isolated) return;
    this.isolated = env;
    for (const o of this.objects.values()) {
      if (o.kind === "rigid") o.geo.isolated = env;
      else if (o.kind === "mesh") o.geo.isolated = this.isolatedInstance(o.geo.instances, o.geo.pos);
      else if (o.kind === "boxes") this.fillBoxes(o);
      else if (o.kind !== "labels") this.setItems(o, {});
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

  // Colors (sRGB, 0..1) of a rigid mesh's segments over those of the scene and
  // its frames; null or missing: the scene's. False: no such rigid mesh.
  setBodyColors(name: string, colors: readonly (ArrayLike<number> | null)[]): boolean {
    const o = this.objects.get(name);
    if (o?.kind !== "rigid") return false;
    o.painted = colors.map((c) => c && packColor(c[0], c[1], c[2]));
    o.colorVersion++;
    return true;
  }

  // Hides these segments of a rigid mesh and shows its others. False: no such
  // rigid mesh.
  setHiddenBodies(name: string, segments: Iterable<number>): boolean {
    const o = this.objects.get(name);
    if (o?.kind !== "rigid") return false;
    o.geo.userHidden.fill(0);
    for (const s of segments) o.geo.userHidden[s] = 1;
    this.hiddenChanged();
    return true;
  }

  // The object drawn at a device pixel of the last frame, and its segment if
  // it is a rigid mesh. See-through objects are not in the id buffer.
  async bodyAt(x: number, y: number): Promise<{ object: string; segment: number | null } | null> {
    const [p] = await this.readIds(x, y, 1, 1);
    const g = this.geoById(p.object);
    return g ? { object: g.name, segment: this.kindOf(g.name) === "rigid" ? p.segment : null } : null;
  }

  // Segment and face flags where they changed (Renderer::sync); every frame.
  protected syncFlags() {
    const angle = Math.max(this.settings.flatEdgeAngle, 0);
    for (const o of this.objects.values()) {
      if (o.kind === "labels" || isItems(o)) continue;
      const sel = this.selection.get(o.id);
      const segmentKey = `${this.selectionVersion}/${this.hiddenVersion}/${this.isolated}/${o.kind === "rigid" ? o.colorVersion : 0}`;
      if (segmentKey !== o.segmentKey) {
        o.segmentKey = segmentKey;
        const S = o.geo.numSegments, segs = new Uint32Array(2 * S);
        for (let s = 0; s < S; s++) {
          if (o.kind === "rigid") segs[2 * s] = o.painted[s] ?? o.colors[s];
          segs[2 * s + 1] = o.geo.segmentVisible(s) ? 0 : 1;
        }
        for (const s of sel?.segments ?? []) if (s < S) segs[2 * s + 1] |= 2;
        if (sel && sel.activeSegment >= 0 && sel.activeSegment < S) segs[2 * sel.activeSegment + 1] |= 4;
        this.uploadSegments(o, segs);
      }
      // The flat edges of a deforming mesh change as it moves.
      const faceKey = `${this.selectionVersion}/${angle}/${o.kind === "boxes" || (o.kind === "mesh" && angle > 0) ? o.version : 0}`;
      if (faceKey !== o.faceKey) {
        o.faceKey = faceKey;
        const n = o.geo.numFaces, info = new Uint32Array(n);
        if (angle > 0) {
          const flat = o.geo.flatMask(angle);
          for (let f = 0; f < n; f++) info[f] = flat[f % flat.length] << 2; // rigid: one instance's
        }
        if (o.kind === "boxes") for (let f = 0; f < n; f++) if (o.geo.hidden[Math.floor(f / 12)]) info[f] |= 32;
        for (const f of sel?.faces ?? []) if (f < n) info[f] |= 1;
        if (sel && sel.activeFace >= 0 && sel.activeFace < n) info[sel.activeFace] |= 2;
        this.uploadFaces(o, info);
      }
    }
  }

  // Points and curves are selected as a whole in Body mode.
  protected wholeSelected(o: Items<G>): boolean {
    return !!this.selection.get(o.id)?.segments.length;
  }

  protected coloring(o: MeshObject | PointsObject | CurvesObject): Coloring {
    const v = o.geo.values, d = this.displayOf(o.name);
    if (!v?.data || !d.colored) return { mode: 0, row: 0, range: [0, 1] };
    let range = v.info.range;
    if (!range) { // QuantityStructure::quantity_range
      let lo = Infinity, hi = -Infinity;
      for (const x of v.data)
        if (Number.isFinite(x)) {
          if (x < lo) lo = x;
          if (x > hi) hi = x;
        }
      range = lo > hi ? [0, 1] : [lo, Math.max(hi, lo + 1e-6)];
    }
    return { mode: v.info.on === "vertex" ? 2 : 3, row: colormapIndex(d.colormap || v.info.colormap), range };
  }

  // -- what the UI asks -------------------------------------------------------

  // The color scales of the objects shown (alike ones once).
  legends(): Legend[] {
    const out = new Map<string, Legend>();
    for (const o of this.objects.values()) {
      if (o.kind !== "mesh" && o.kind !== "points" && o.kind !== "curves") continue;
      const c = this.shown(o.name) ? this.coloring(o) : null;
      if (!c?.mode) continue;
      const label = quantityLabel(o.geo.values!.info), key = `${label}/${c.row}/${c.range}`;
      out.set(key, { title: out.has(key) ? label : `${o.name}: ${label}`, colormap: COLORMAPS[c.row], range: c.range });
    }
    return [...out.values()];
  }

  kindOf(name: string) {
    return this.objects.get(name)?.kind;
  }

  // What an object is colored by, if anything.
  quantityOf(name: string) {
    const o = this.objects.get(name);
    return o && "color" in o ? o.geo.values?.info ?? null : null;
  }

  // Names of the drawn (display-able) objects, in scene order.
  objectNames(): string[] {
    return [...this.objects.values()].filter((o) => o.kind !== "labels").map((o) => o.name);
  }

  // Pickable geometry, in scene order (ids as in the prepass).
  geometries(): Geo[] {
    const out: Geo[] = [];
    for (const o of this.objects.values())
      if (o.kind !== "labels") out.push(o.geo);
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

  protected transparent(o: DrawnObject<G>) {
    return !isItems(o) && this.displayOf(o.name).opacity < 0.999;
  }

  // The envs: instances of the first rigid mesh, or else the first other
  // object that has some, their display offsets (`stride` floats each) and
  // the bodies (segments) of one.
  envInfo(): { id: number; instances: number; bodies: number; offsets: Float32Array; stride: number } | null {
    const all = [...this.objects.values()];
    const o = all.find((x) => x.kind === "rigid") ?? all.find((x) => x.kind === "mesh" || (x.kind === "curves" && x.geo.instances > 1));
    if (o?.kind === "rigid") return { id: o.id, instances: o.geo.instances, bodies: o.geo.B, offsets: o.geo.offsets, stride: 4 };
    if (o?.kind === "mesh" || o?.kind === "curves")
      return { id: o.id, instances: o.geo.instances, bodies: o.kind === "mesh" ? 1 : 0, offsets: o.geo.offsets, stride: 3 };
    return null;
  }

  // Env (display grid cell) a world point belongs to: the nearest instance offset.
  envOf(x: number, y: number): number {
    const r = this.envInfo();
    if (!r) return -1;
    let best = -1, bd = Infinity;
    for (let k = 0; k < r.instances; k++) {
      const d = (x - r.offsets[r.stride * k]) ** 2 + (y - r.offsets[r.stride * k + 1]) ** 2;
      if (d < bd) { bd = d; best = k; }
    }
    return best;
  }

  // Exact bounds of a mesh's shown bodies (rigid: its vertices, posed),
  // cached until it moves or the shown bodies change.
  private meshBounds = new WeakMap<object, { key: string; box: [Vec3, Vec3] | null }>();

  private boundsOf(o: RigidObject<G["rigid"]> | MeshObject<G["mesh"]>): [Vec3, Vec3] | null {
    const key = `${o.kind === "rigid" ? o.poseVersion : o.version}/${this.isolated}/${this.hiddenVersion}`;
    let c = this.meshBounds.get(o);
    if (c?.key !== key) this.meshBounds.set(o, (c = { key, box: o.kind === "mesh" || o.geo.poses ? o.geo.bounds() : null }));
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
      if (o.kind === "rigid" || o.kind === "mesh") for (const p of this.boundsOf(o) ?? []) add(p);
      else if (o.kind === "curves") for (const p of o.geo.bounds() ?? []) add(p);
      else if (o.kind === "points") {
        for (let i = 0; i < o.geo.count; i++) if (!o.geo.hidden[i]) add(o.geo.points, 3 * i); // the centers, as native
      } else if (!o.geo.userHidden)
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
