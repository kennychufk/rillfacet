// CPU-side geometry of the drawn scene objects, numbered exactly as the
// native viewer numbers the structures the NativeBackend (scene_api.py)
// builds from the same objects, so a selection means the same element in
// both viewers:
//
//   rigid mesh  one surface mesh of all instances: vertex = k * V + v,
//               face = k * T + t, edge = k * E + e (per-instance edges in
//               first-seen order, SurfaceMesh::build_edges), segment
//               ("body") = k * B + b, named "<instance>/<body>"
//   mesh        (deformable) numbered likewise, a segment per instance
//   curves      a curve network: node = k * V + v, edge = k * E + e
//   polyline    a curve network of one chain
//   boxes       box_mesh(): vertex = 8 * box + corner, face = 12 * box + t,
//               one segment
//   points      a point cloud: point i
//
// Positions are world space with the display grid offsets applied.
import { type Vec3 } from "./math";
import { type SceneObject } from "./frame";

export interface MeshGeo {
  kind: "mesh";
  name: string;
  id: number;
  numVertices: number;
  numFaces: number;
  numEdges: number;
  numSegments: number;
  vertex(i: number): Vec3;
  face(f: number): [number, number, number];
  faceEdge(f: number, k: number): number; // edge k joins corners k and k+1
  edge(e: number): [number, number];
  segmentOfFace(f: number): number;
  segmentOfVertex(v: number): number;
  segmentFaces(s: number): [number, number]; // [first, end)
  segmentName(s: number): string;
  segmentVisible(s: number): boolean;
  faceVisible(f: number): boolean;
  instanceOf?(s: number): number; // env of a segment
}

// The numbers an object is colored by (scene_api.Quantity), one per element.
export interface QuantityInfo {
  name: string; unit: string; on: "vertex" | "face" | "edge"; colormap: string; range: [number, number] | null;
}
export interface Values { info: QuantityInfo; data: Float32Array | null }

export const quantityLabel = (q: QuantityInfo) => (q.unit ? `${q.name} (${q.unit})` : q.name);

export interface PointsGeo {
  kind: "points";
  name: string;
  id: number;
  count: number;
  point(i: number): Vec3;
  radius(i: number): number;
  visible(i: number): boolean;
}

export interface CurvesGeo {
  kind: "curves";
  name: string;
  id: number;
  numNodes: number;
  numEdges: number;
  radius: number;
  node(i: number): Vec3;
  edge(e: number): [number, number];
  edgeVisible(e: number): boolean;
}

export type Geo = (MeshGeo | PointsGeo | CurvesGeo) & { values?: Values | null };

// Unique edges of a triangle list in first-seen order (SurfaceMesh::build_edges).
export function buildEdges(tris: ArrayLike<number>, nf: number) {
  const edges: number[] = [];
  const edgeFaces: number[] = [];
  const faceEdges = new Uint32Array(3 * nf);
  const index = new Map<number, number>();
  for (let f = 0; f < nf; f++)
    for (let k = 0; k < 3; k++) {
      const a = tris[3 * f + k], b = tris[3 * f + ((k + 1) % 3)];
      const lo = Math.min(a, b), hi = Math.max(a, b);
      const key = lo * 4294967296 + hi;
      let e = index.get(key);
      if (e === undefined) {
        e = edges.length / 2;
        index.set(key, e);
        edges.push(lo, hi);
        edgeFaces.push(f, -1);
      } else if (edgeFaces[2 * e + 1] === -1) {
        edgeFaces[2 * e + 1] = f;
      }
      faceEdges[3 * f + k] = e;
    }
  return { edges: Uint32Array.from(edges), edgeFaces: Int32Array.from(edgeFaces), faceEdges };
}

// Per face, bit k = edge k lies between faces whose normals differ by less
// than `angleDeg` (SurfaceMesh::flat_edge_mask).
export function flatEdgeMask(tris: ArrayLike<number>, nf: number, pos: (i: number) => Vec3,
  e: ReturnType<typeof buildEdges>, angleDeg: number): Uint8Array {
  const mask = new Uint8Array(nf);
  if (angleDeg <= 0) return mask;
  const n = new Float64Array(3 * nf);
  for (let f = 0; f < nf; f++) {
    const a = pos(tris[3 * f]), b = pos(tris[3 * f + 1]), c = pos(tris[3 * f + 2]);
    const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const x = u[1] * w[2] - u[2] * w[1], y = u[2] * w[0] - u[0] * w[2], z = u[0] * w[1] - u[1] * w[0];
    const l = Math.hypot(x, y, z);
    if (l > 0) n.set([x / l, y / l, z / l], 3 * f);
  }
  const lim = Math.cos((angleDeg * Math.PI) / 180);
  for (let f = 0; f < nf; f++)
    for (let k = 0; k < 3; k++) {
      const ed = e.faceEdges[3 * f + k];
      const o = e.edgeFaces[2 * ed] === f ? e.edgeFaces[2 * ed + 1] : e.edgeFaces[2 * ed];
      if (o >= 0 && n[3 * f] * n[3 * o] + n[3 * f + 1] * n[3 * o + 1] + n[3 * f + 2] * n[3 * o + 2] >= lim)
        mask[f] |= 1 << k;
    }
  return mask;
}

// Rigid bodies of `instances` envs: body-local template + one pose per segment.
export class RigidGeo implements MeshGeo {
  readonly smooth: boolean;
  readonly kind = "mesh";
  readonly V: number; // vertices per instance
  readonly T: number; // faces per instance
  readonly B: number;
  readonly instances: number;
  readonly local: Float32Array;
  readonly vertexBody: Uint32Array;
  readonly tris: Uint32Array;
  readonly faceBody: Uint32Array;
  readonly bodyOffsets: Int32Array;
  readonly offsets: Float32Array; // [instances, 4]
  private edgeTable: ReturnType<typeof buildEdges> | null = null;
  poses: Float32Array | null = null; // [instances, B, 7]
  appVisible: Uint8Array; // per segment, as sent
  userHidden: Uint8Array; // per segment (H)
  isolated = -1; // env shown alone (-1: all)
  private bodyNames: string[];
  private instanceNames: string[];
  private flat: { angle: number; mask: Uint8Array } | null = null;

  constructor(readonly name: string, readonly id: number, o: SceneObject) {
    const a = o.arrays;
    this.instances = o.attrs.instances;
    this.local = Float32Array.from(a.local_vertices.data as ArrayLike<number>);
    this.vertexBody = Uint32Array.from(a.vertex_body.data as ArrayLike<number>);
    this.tris = Uint32Array.from(a.triangles.data as ArrayLike<number>);
    this.bodyOffsets = Int32Array.from(a.body_triangle_offsets.data as ArrayLike<number>);
    this.V = this.vertexBody.length;
    this.smooth = !!o.attrs.smooth;
    this.T = this.tris.length / 3;
    this.B = this.bodyOffsets.length - 1;
    this.faceBody = new Uint32Array(this.T);
    for (let b = 0; b < this.B; b++) this.faceBody.fill(b, this.bodyOffsets[b], this.bodyOffsets[b + 1]);
    this.offsets = new Float32Array(this.instances * 4);
    for (let k = 0; k < this.instances; k++)
      for (let i = 0; i < 3; i++) this.offsets[k * 4 + i] = a.offsets.data[k * 3 + i];
    const S = this.instances * this.B;
    const vis = a.segment_visible?.data;
    this.appVisible = new Uint8Array(S).map((_, s) => (vis && !vis[s] ? 0 : 1));
    this.userHidden = new Uint8Array(S);
    this.bodyNames = o.attrs.body_names ?? Array.from({ length: this.B }, (_, b) => `body${b}`);
    this.instanceNames = o.attrs.instance_names ?? Array.from({ length: this.instances }, (_, k) => `env${k}`);
  }

  // Body-local vertex normals (if smooth): poses only rotate them.
  normals() { return vertexNormals(this.local, this.tris, this.V, 1); }

  // Built on first use: only picking and wires need them.
  get edges() { return (this.edgeTable ??= buildEdges(this.tris, this.T)); }
  get numVertices() { return this.instances * this.V; }
  get numFaces() { return this.instances * this.T; }
  get numEdges() { return this.instances * (this.edges.edges.length / 2); }
  get numSegments() { return this.instances * this.B; }

  vertex(i: number): Vec3 {
    const k = Math.floor(i / this.V), v = i - k * this.V;
    const L = this.local, x = L[3 * v], y = L[3 * v + 1], z = L[3 * v + 2];
    const ox = this.offsets[4 * k], oy = this.offsets[4 * k + 1], oz = this.offsets[4 * k + 2];
    const p = this.poses;
    if (!p) return [x + ox, y + oy, z + oz];
    const j = (k * this.B + this.vertexBody[v]) * 7;
    const qx = p[j + 3], qy = p[j + 4], qz = p[j + 5], qw = p[j + 6];
    // v + 2 qw (q x v) + 2 q x (q x v)
    const ux = 2 * (qy * z - qz * y), uy = 2 * (qz * x - qx * z), uz = 2 * (qx * y - qy * x);
    return [p[j] + ox + x + qw * ux + (qy * uz - qz * uy),
      p[j + 1] + oy + y + qw * uy + (qz * ux - qx * uz),
      p[j + 2] + oz + z + qw * uz + (qx * uy - qy * ux)];
  }

  face(f: number): [number, number, number] {
    const k = Math.floor(f / this.T), t = f - k * this.T, o = k * this.V;
    return [this.tris[3 * t] + o, this.tris[3 * t + 1] + o, this.tris[3 * t + 2] + o];
  }

  faceEdge(f: number, c: number): number {
    const k = Math.floor(f / this.T), t = f - k * this.T;
    return this.edges.faceEdges[3 * t + c] + k * (this.edges.edges.length / 2);
  }

  edge(e: number): [number, number] {
    const E = this.edges.edges.length / 2, k = Math.floor(e / E), i = e - k * E;
    return [this.edges.edges[2 * i] + k * this.V, this.edges.edges[2 * i + 1] + k * this.V];
  }

  segmentOfFace(f: number) {
    const k = Math.floor(f / this.T);
    return k * this.B + this.faceBody[f - k * this.T];
  }

  segmentOfVertex(v: number) {
    const k = Math.floor(v / this.V);
    return k * this.B + this.vertexBody[v - k * this.V];
  }

  segmentFaces(s: number): [number, number] {
    const k = Math.floor(s / this.B), b = s - k * this.B;
    return [k * this.T + this.bodyOffsets[b], k * this.T + this.bodyOffsets[b + 1]];
  }

  segmentName(s: number) {
    const k = Math.floor(s / this.B), b = s - k * this.B;
    return this.instances === 1 ? this.bodyNames[b] : `${this.instanceNames[k]}/${this.bodyNames[b]}`;
  }

  instanceOf(s: number) {
    return Math.floor(s / this.B);
  }

  segmentVisible(s: number) {
    return !!this.appVisible[s] && !this.userHidden[s] &&
      (this.isolated < 0 || Math.floor(s / this.B) === this.isolated);
  }

  faceVisible(f: number) {
    return this.segmentVisible(this.segmentOfFace(f));
  }

  // Exact world bounds of the shown bodies' vertices, posed (null: none shown).
  bounds(): [Vec3, Vec3] | null {
    const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity];
    const shown = Array.from({ length: this.numSegments }, (_, s) => this.segmentVisible(s));
    const V = this.V, B = this.B, L = this.local, p = this.poses, body = this.vertexBody;
    for (let k = 0; k < this.instances; k++) {
      const ox = this.offsets[4 * k], oy = this.offsets[4 * k + 1], oz = this.offsets[4 * k + 2];
      for (let v = 0; v < V; v++) {
        const s = k * B + body[v];
        if (!shown[s]) continue;
        let x = L[3 * v], y = L[3 * v + 1], z = L[3 * v + 2];
        if (p) { // as vertex()
          const j = 7 * s, qx = p[j + 3], qy = p[j + 4], qz = p[j + 5], qw = p[j + 6];
          const ux = 2 * (qy * z - qz * y), uy = 2 * (qz * x - qx * z), uz = 2 * (qx * y - qy * x);
          x += p[j] + qw * ux + (qy * uz - qz * uy);
          y += p[j + 1] + qw * uy + (qz * ux - qx * uz);
          z += p[j + 2] + qw * uz + (qx * uy - qy * ux);
        }
        x += ox; y += oy; z += oz;
        if (x < lo[0]) lo[0] = x;
        if (y < lo[1]) lo[1] = y;
        if (z < lo[2]) lo[2] = z;
        if (x > hi[0]) hi[0] = x;
        if (y > hi[1]) hi[1] = y;
        if (z > hi[2]) hi[2] = z;
      }
    }
    return lo[0] <= hi[0] ? [lo, hi] : null;
  }

  // Flat-edge bits of the template faces (rigid: computed once per angle).
  flatMask(angle: number): Uint8Array {
    if (this.flat?.angle !== angle) {
      const L = this.local;
      this.flat = {
        angle, mask: flatEdgeMask(this.tris, this.T, (i) => [L[3 * i], L[3 * i + 1], L[3 * i + 2]], this.edges, angle),
      };
    }
    return this.flat.mask;
  }
}

// Vertices [instances * V, 3] shifted by their instance's display offset.
function shifted(v: ArrayLike<number>, offsets: Float32Array, V: number, out: Float32Array) {
  for (let i = 0; i < out.length; i++) out[i] = v[i] + offsets[3 * Math.floor(i / (3 * V)) + (i % 3)];
}

// Area-weighted normals per vertex, not normalized (as mesh.wgsl's
// vertex_normal), of `copies` of a mesh with V vertices each.
function vertexNormals(p: Float32Array, t: Uint32Array, V: number, copies: number): Float32Array {
  const n = new Float32Array(p.length);
  for (let k = 0; k < copies; k++) {
    const o = k * V;
    for (let f = 0; f < t.length; f += 3) {
      const a = 3 * (t[f] + o), b = 3 * (t[f + 1] + o), c = 3 * (t[f + 2] + o);
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const wx = p[c] - p[a], wy = p[c + 1] - p[a + 1], wz = p[c + 2] - p[a + 2];
      const x = uy * wz - uz * wy, y = uz * wx - ux * wz, z = ux * wy - uy * wx;
      for (const v of [a, b, c]) {
        n[v] += x;
        n[v + 1] += y;
        n[v + 2] += z;
      }
    }
  }
  return n;
}

// A deformable mesh: cloth, or the surface of a soft body.
export class SurfaceGeo implements MeshGeo {
  readonly kind = "mesh";
  readonly V: number; // vertices per instance
  readonly T: number; // faces per instance
  readonly instances: number;
  readonly smooth: boolean;
  readonly tris: Uint32Array; // of one instance
  readonly offsets: Float32Array; // [instances, 3]
  readonly pos: Float32Array; // world
  userHidden: Uint8Array; // per segment (H)
  isolated = -1; // instance shown alone (-1: all; -2: none)
  ready = false; // has vertices
  values: Values | null = null;
  private edgeTable: ReturnType<typeof buildEdges> | null = null;
  private instanceNames: string[];

  constructor(readonly name: string, readonly id: number, o: SceneObject) {
    this.instances = o.attrs.instances;
    this.V = o.attrs.num_vertices;
    this.smooth = o.attrs.smooth;
    this.instanceNames = o.attrs.instance_names;
    this.tris = Uint32Array.from(o.arrays.triangles.data as ArrayLike<number>);
    this.T = this.tris.length / 3;
    this.offsets = Float32Array.from(o.arrays.offsets.data as ArrayLike<number>);
    this.pos = new Float32Array(3 * this.V * this.instances);
    this.userHidden = new Uint8Array(this.instances);
  }

  setVertices(v: ArrayLike<number>) {
    shifted(v, this.offsets, this.V, this.pos);
    this.ready = true;
  }

  get edges() { return (this.edgeTable ??= buildEdges(this.tris, this.T)); }
  private get E() { return this.edges.edges.length / 2; }
  get numVertices() { return this.instances * this.V; }
  get numFaces() { return this.instances * this.T; }
  get numEdges() { return this.instances * this.E; }
  get numSegments() { return this.instances; }
  vertex(i: number): Vec3 { return [this.pos[3 * i], this.pos[3 * i + 1], this.pos[3 * i + 2]]; }

  face(f: number): [number, number, number] {
    const k = Math.floor(f / this.T), t = 3 * (f - k * this.T), o = k * this.V;
    return [this.tris[t] + o, this.tris[t + 1] + o, this.tris[t + 2] + o];
  }

  faceEdge(f: number, c: number) {
    const k = Math.floor(f / this.T);
    return this.edges.faceEdges[3 * (f - k * this.T) + c] + k * this.E;
  }

  edge(e: number): [number, number] {
    const k = Math.floor(e / this.E), i = 2 * (e - k * this.E), o = k * this.V;
    return [this.edges.edges[i] + o, this.edges.edges[i + 1] + o];
  }

  segmentOfFace(f: number) { return Math.floor(f / this.T); }
  segmentOfVertex(v: number) { return Math.floor(v / this.V); }
  segmentFaces(s: number): [number, number] { return [s * this.T, (s + 1) * this.T]; }
  segmentName(s: number) { return this.instances === 1 ? this.name : this.instanceNames[s]; }
  instanceOf(s: number) { return s; }
  segmentVisible(s: number) { return !this.userHidden[s] && (this.isolated === -1 || s === this.isolated); }
  faceVisible(f: number) { return this.segmentVisible(this.segmentOfFace(f)); }

  bounds(): [Vec3, Vec3] | null {
    const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity];
    for (let k = 0; this.ready && k < this.instances; k++) {
      if (!this.segmentVisible(k)) continue;
      for (let i = 3 * k * this.V; i < 3 * (k + 1) * this.V; i++) {
        const x = this.pos[i], c = i % 3;
        if (x < lo[c]) lo[c] = x;
        if (x > hi[c]) hi[c] = x;
      }
    }
    return lo[0] <= hi[0] ? [lo, hi] : null;
  }

  normals() { return vertexNormals(this.pos, this.tris, this.V, this.instances); }

  // Flat-edge bits of every face at the current vertices.
  flatMask(angle: number): Uint8Array {
    const mask = new Uint8Array(this.numFaces);
    for (let k = 0; k < this.instances; k++)
      mask.set(flatEdgeMask(this.tris, this.T, (i) => this.vertex(k * this.V + i), this.edges, angle), k * this.T);
    return mask;
  }
}

// Ropes and rods, or a polyline.
export class CurveGeo implements CurvesGeo {
  readonly kind = "curves";
  instances = 1;
  nodes = new Float32Array(0); // world
  edges = new Uint32Array(0); // pairs, of all instances
  offsets = new Float32Array(3); // [instances, 3]
  radius: number;
  isolated = -1; // instance shown alone (-1: all; -2: none)
  ready = false;
  values: Values | null = null;
  private closed: boolean | null = null; // a polyline

  constructor(readonly name: string, readonly id: number, o: SceneObject) {
    this.radius = o.attrs.radius;
    if (o.kind === "polyline") {
      this.closed = o.attrs.closed;
      return;
    }
    const e = o.arrays.edges.data, V = o.attrs.num_vertices;
    this.instances = o.attrs.instances;
    this.offsets = Float32Array.from(o.arrays.offsets.data as ArrayLike<number>);
    this.nodes = new Float32Array(3 * V * this.instances);
    this.edges = new Uint32Array(e.length * this.instances).map((_, i) => e[i % e.length] + V * Math.floor(i / e.length));
  }

  setNodes(v: ArrayLike<number>) {
    if (this.closed !== null && v.length !== this.nodes.length) {
      const n = v.length / 3, e: number[] = [];
      for (let i = 0; i + 1 < n; i++) e.push(i, i + 1);
      if (this.closed && n > 2) e.push(n - 1, 0);
      this.nodes = new Float32Array(v.length);
      this.edges = Uint32Array.from(e);
    }
    shifted(v, this.offsets, this.nodes.length / 3 / this.instances, this.nodes);
    this.ready = true;
  }

  get numNodes() { return this.nodes.length / 3; }
  get numEdges() { return this.edges.length / 2; }
  node(i: number): Vec3 { return [this.nodes[3 * i], this.nodes[3 * i + 1], this.nodes[3 * i + 2]]; }
  edge(e: number): [number, number] { return [this.edges[2 * e], this.edges[2 * e + 1]]; }

  // The edges shown: [first, count].
  shown(): [number, number] {
    const n = this.numEdges / this.instances;
    if (!this.ready || this.isolated < -1) return [0, 0];
    return this.isolated < 0 ? [0, this.numEdges] : [this.isolated * n, n];
  }

  edgeVisible(e: number) {
    const [first, n] = this.shown();
    return e >= first && e < first + n;
  }

  bounds(): [Vec3, Vec3] | null {
    const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity];
    const [first, n] = this.shown();
    if (!n) return null;
    const V = this.numNodes / this.instances, all = n === this.numEdges, k = all ? 0 : first / n;
    for (let i = 3 * k * V; i < 3 * (all ? this.numNodes : (k + 1) * V); i++) {
      lo[i % 3] = Math.min(lo[i % 3], this.nodes[i] - this.radius);
      hi[i % 3] = Math.max(hi[i % 3], this.nodes[i] + this.radius);
    }
    return [lo, hi];
  }
}

export const BOX_CORNERS = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1];
export const BOX_TRIS = [0, 3, 2, 0, 2, 1, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
  2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7];

// Axis-aligned boxes as one mesh (scene_api.box_mesh). `hidden` boxes belong
// to envs not shown.
export class BoxGeo implements MeshGeo {
  readonly kind = "mesh";
  pos = new Float32Array(0); // [8n, 3]
  tris = new Uint32Array(0); // [12n, 3]
  hidden: Uint8Array = new Uint8Array(0); // per box
  userHidden = false; // the one segment, hidden by the user (H)
  edges: ReturnType<typeof buildEdges> = buildEdges([], 0);
  private flat: { angle: number; mask: Uint8Array } | null = null;
  private n = -1;

  constructor(readonly name: string, readonly id: number) {}

  set(lo: ArrayLike<number>, hi: ArrayLike<number>, hidden: Uint8Array) {
    const n = lo.length / 3;
    this.pos = new Float32Array(24 * n);
    for (let b = 0; b < n; b++)
      for (let v = 0; v < 8; v++)
        for (let k = 0; k < 3; k++)
          this.pos[b * 24 + v * 3 + k] = lo[3 * b + k] + BOX_CORNERS[v * 3 + k] * (hi[3 * b + k] - lo[3 * b + k]);
    if (n !== this.n) {
      this.tris = new Uint32Array(36 * n);
      for (let b = 0; b < n; b++) for (let t = 0; t < 36; t++) this.tris[b * 36 + t] = BOX_TRIS[t] + 8 * b;
      this.edges = buildEdges(this.tris, 12 * n);
      this.n = n;
    }
    this.hidden = hidden;
    this.flat = null;
  }

  get boxes() { return this.n; }
  get numVertices() { return 8 * this.n; }
  get numFaces() { return 12 * this.n; }
  get numEdges() { return this.edges.edges.length / 2; }
  get numSegments() { return 1; }
  vertex(i: number): Vec3 { return [this.pos[3 * i], this.pos[3 * i + 1], this.pos[3 * i + 2]]; }
  face(f: number): [number, number, number] { return [this.tris[3 * f], this.tris[3 * f + 1], this.tris[3 * f + 2]]; }
  faceEdge(f: number, k: number) { return this.edges.faceEdges[3 * f + k]; }
  edge(e: number): [number, number] { return [this.edges.edges[2 * e], this.edges.edges[2 * e + 1]]; }
  segmentOfFace() { return 0; }
  segmentOfVertex() { return 0; }
  segmentFaces(): [number, number] { return [0, this.numFaces]; }
  segmentName() { return "segment 0"; }
  segmentVisible() { return !this.userHidden; }
  faceVisible(f: number) { return !this.userHidden && !this.hidden[Math.floor(f / 12)]; }

  flatMask(angle: number): Uint8Array {
    if (this.flat?.angle !== angle)
      this.flat = { angle, mask: flatEdgeMask(this.tris, this.numFaces, (i) => this.vertex(i), this.edges, angle) };
    return this.flat.mask;
  }
}

// A point cloud.
export class PointsGeoImpl implements PointsGeo {
  readonly kind = "points";
  points = new Float32Array(0);
  radii: Float32Array | null = null;
  defaultRadius = 0.01;
  hidden: Uint8Array = new Uint8Array(0);
  values: Values | null = null;

  constructor(readonly name: string, readonly id: number) {}

  get count() { return this.points.length / 3; }
  point(i: number): Vec3 { return [this.points[3 * i], this.points[3 * i + 1], this.points[3 * i + 2]]; }
  radius(i: number) { return this.radii ? this.radii[i] : this.defaultRadius; }
  visible(i: number) { return !this.hidden[i]; }
}
