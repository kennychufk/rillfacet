// A replay held in the browser: the `replay` message's tracks plus the pose
// chunks as they arrive (see python/rillfacet/web/replay.py). sample(t)
// rebuilds the scene state at tick t — each track's latest sample at or
// before t, poses (lerp + slerp), vertices and their values (lerp)
// interpolated between samples — in the same
// {object: {field: Arr}} shape as a live frame, so the renderer and panel
// take it as is. Image tracks come apart from that, as JPEG sheets, only when
// asked for (ImageTrack).
import { type Arr, type TypedArray } from "./protocol";
import type { Series, SeriesSource } from "./panel";
import { type SceneObject } from "./frame";
import { type Vec3 } from "./math";

interface PoseInfo {
  samples: number; envs: number; bodies: number;
  static_mask: Arr; static_poses: Arr; pos_lo: Arr; pos_span: Arr;
  chunk: number; chunks: number;
}

// Vertices and values (record.py encode_samples).
interface QuantInfo { samples: number; shape: [number, number, number]; bits: number; lo: Arr; span: number; chunks: number }

interface ImagesTrackInfo { samples: number; shape: number[] }

interface TrackMsg { object: string; field: string; t: Arr; values?: Arr; pose?: PoseInfo; quant?: QuantInfo; images?: ImagesTrackInfo }

export interface EnvSummary { env: number; end_step: number; [k: string]: unknown }

export interface ReplayMsg {
  id: number;
  source: "eval" | "ring";
  name: string;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  meta: Record<string, any>;
  summary: { envs: EnvSummary[]; batch: Record<string, number> };
  tick_seconds: number;
  duration: number;
  scene: { objects: SceneObject[]; camera: [Vec3, Vec3] | null };
  tracks: TrackMsg[];
}

export interface ChunkMsg { id: number; track: number; start: number; count: number; shape: number[]; data: Arr }

export interface ImagesMsg { id: number; track: number; start: number; sizes: Arr; data: Arr }

const inflate = async (c: ChunkMsg) =>
  new Response(new Blob([c.data.data as BlobPart]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer();

// Everything moves: samples [n, M, C], played by linear interpolation.
class SampleTrack {
  loaded = 0; // samples available (a prefix)
  private q: Uint16Array; // [K, n, M, C]
  private out: Float32Array;
  private row: number;

  constructor(readonly info: QuantInfo) {
    this.row = info.shape.reduce((a, b) => a * b, 1);
    this.q = new Uint16Array(info.samples * this.row);
    this.out = new Float32Array(this.row);
    if (info.chunks === 0) this.loaded = info.samples;
  }

  async addChunk(c: ChunkMsg) {
    const bytes = new Uint8Array(await inflate(c)); // all low bytes, then all high ones
    const { q, row } = this, C = this.info.shape[2], M = row / C, half = bytes.length / 2;
    let at = 0;
    for (let k = c.start; k < c.start + c.count; k++)
      for (let d = 0; d < C; d++) {
        let delta = 0; // in time, itself coded as differences along the elements
        for (let i = 0; i < M; i++, at++) {
          const z = bytes[at] | (bytes[half + at] << 8);
          delta += (z >> 1) ^ -(z & 1);
          const j = k * row + C * i + d;
          q[j] = (k > c.start ? q[j - row] : 0) + delta; // wraps, like the encoder's
        }
      }
    this.loaded = Math.max(this.loaded, c.start + c.count);
  }

  sample(i: number, alpha: number): Float32Array {
    const { q, out, row } = this, { lo, span, bits, shape } = this.info, C = shape[2];
    const s = span / (2 ** bits - 1), a = i * row, b = Math.min(i + 1, this.loaded - 1) * row;
    for (let j = 0; j < row; j++) out[j] = (q[a + j] + (q[b + j] - q[a + j]) * alpha) * s + lo.data[j % C];
    return out;
  }

  get shape() { return this.info.shape[2] === 1 ? this.info.shape.slice(0, 2) : this.info.shape; }
}

class PoseTrack {
  readonly n: number;
  readonly B: number;
  readonly dyn: number[] = []; // moving body indices
  private q: Int16Array; // absolute quantized samples [K, n, Bd, 7]
  loaded = 0; // samples available (a prefix)
  private out: Float32Array;
  private a = new Float32Array(7);
  private b = new Float32Array(7);

  constructor(readonly info: PoseInfo) {
    this.n = info.envs;
    this.B = info.bodies;
    for (let b = 0; b < this.B; b++) if (!info.static_mask.data[b]) this.dyn.push(b);
    this.q = new Int16Array(info.samples * this.n * this.dyn.length * 7);
    this.out = new Float32Array(this.n * this.B * 7);
    // Static bodies once, [n, Bs, 7] in body order.
    const sp = info.static_poses.data;
    for (let e = 0; e < this.n; e++) {
      let s = 0;
      for (let b = 0; b < this.B; b++) {
        if (!info.static_mask.data[b]) continue;
        const Bs = info.static_poses.shape[1];
        for (let k = 0; k < 7; k++) this.out[(e * this.B + b) * 7 + k] = sp[(e * Bs + s) * 7 + k];
        s++;
      }
    }
    if (info.chunks === 0) this.loaded = info.samples; // nothing moves
  }

  get shape() { return [this.n, this.B, 7]; }

  async addChunk(c: ChunkMsg) {
    const d = new Int16Array(await inflate(c));
    const row = this.n * this.dyn.length * 7;
    const dst = this.q.subarray(c.start * row, (c.start + c.count) * row);
    // Undo the delta coding along time (int16 wraps, like the encoder's).
    dst.set(d.subarray(0, row));
    for (let k = 1; k < c.count; k++)
      for (let i = 0; i < row; i++) dst[k * row + i] = dst[(k - 1) * row + i] + d[k * row + i];
    this.loaded = Math.max(this.loaded, c.start + c.count);
  }

  private dequant(sample: number, e: number, j: number, o: Float32Array) {
    const Bd = this.dyn.length;
    const base = ((sample * this.n + e) * Bd + j) * 7;
    const lo = this.info.pos_lo.data, span = this.info.pos_span.data;
    for (let k = 0; k < 3; k++) o[k] = ((this.q[base + k] + 32768) / 65535) * span[k] + lo[k];
    for (let k = 3; k < 7; k++) o[k] = this.q[base + k] / 32767;
  }

  // Poses [n, B, 7] between samples i and i + 1 (alpha in [0, 1]).
  sample(i: number, alpha: number): Float32Array {
    const i1 = Math.min(i + 1, this.loaded - 1);
    if (i1 <= i) alpha = 0;
    const o = this.out, a = this.a, b = this.b;
    for (let e = 0; e < this.n; e++) {
      for (let j = 0; j < this.dyn.length; j++) {
        this.dequant(i, e, j, a);
        const at = (e * this.B + this.dyn[j]) * 7;
        if (alpha > 0) {
          this.dequant(i1, e, j, b);
          for (let k = 0; k < 3; k++) o[at + k] = a[k] + (b[k] - a[k]) * alpha;
          slerp(a, b, alpha, o, at + 3);
        } else {
          for (let k = 0; k < 3; k++) o[at + k] = a[k];
          normalizeInto(a, o, at + 3);
        }
      }
    }
    return o;
  }
}

function normalizeInto(q: Float32Array, o: Float32Array, at: number) {
  const l = Math.hypot(q[3], q[4], q[5], q[6]) || 1;
  for (let k = 0; k < 4; k++) o[at + k] = q[3 + k] / l;
}

// Quaternions at a[3..7], b[3..7] (xyzw) -> o[at..at+4].
function slerp(a: Float32Array, b: Float32Array, t: number, o: Float32Array, at: number) {
  let dot = a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6];
  const sign = dot < 0 ? -1 : 1;
  dot *= sign;
  let wa: number, wb: number;
  if (dot > 0.9995) {
    wa = 1 - t; wb = t;
  } else {
    const th = Math.acos(Math.min(1, dot));
    const s = Math.sin(th);
    wa = Math.sin((1 - t) * th) / s;
    wb = Math.sin(t * th) / s;
  }
  let l = 0;
  for (let k = 0; k < 4; k++) {
    const v = wa * a[3 + k] + wb * sign * b[3 + k];
    o[at + k] = v;
    l += v * v;
  }
  l = Math.sqrt(l) || 1;
  for (let k = 0; k < 4; k++) o[at + k] /= l;
}

// Index of the last t[i] <= x (0 if none).
function lastAtOrBefore(t: TypedArray, x: number, n = t.length): number {
  let lo = 0, hi = n - 1;
  if (n === 0 || x < t[0]) return 0;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (t[mid] <= x) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// Outcome categories, in precedence order, with their colors (CSS vars).
export const OUTCOMES: [string, string][] = [
  ["success", "var(--ok)"], ["forbidden", "var(--bad)"], ["overload", "var(--warn)"],
  ["unstable", "var(--purple)"], ["timeout", "var(--muted)"],
];

export function envOutcome(s: EnvSummary | undefined): string {
  if (!s) return "";
  for (const [k] of OUTCOMES) if (s[k] === true) return k;
  if (s.complete === false || s.unfinished) return "running";
  return "ended";
}

// The JPEG sheets received so far (a prefix of the samples).
class ImageTrack {
  sheets: Uint8Array[] = [];

  constructor(readonly t: TypedArray) {}

  get samples() { return this.t.length; }

  add(m: ImagesMsg) {
    const bytes = m.data.data as Uint8Array;
    let at = 0;
    for (let i = 0; i < m.sizes.data.length; i++) {
      const n = m.sizes.data[i];
      this.sheets[m.start + i] = bytes.subarray(at, at + n);
      at += n;
    }
  }
}

export class Replay {
  readonly msg: ReplayMsg;
  readonly numEnvs: number;
  readonly endStep: number[];
  private moving = new Map<number, PoseTrack | SampleTrack>(); // in chunks, by track
  private cache = new Map<number, number>(); // track -> last sample index sent
  private chain: Promise<void> = Promise.resolve();
  images: ImageTrack | null = null;
  chunksDone = 0;
  readonly chunksTotal: number;
  onChunk: () => void = () => {};

  constructor(msg: ReplayMsg) {
    this.msg = msg;
    // As SceneRenderer.envInfo().
    const find = (f: (o: SceneObject) => boolean) => msg.scene.objects.find(f);
    const envs = find((o) => o.kind === "rigid_mesh") ?? find((o) => o.kind === "mesh" || (o.kind === "curves" && o.attrs.instances > 1));
    this.numEnvs = envs ? envs.attrs.instances : 0;
    this.endStep = Array.from({ length: this.numEnvs }, (_, e) =>
      msg.summary.envs?.[e]?.end_step ?? msg.duration);
    let total = 0;
    msg.tracks.forEach((tr, i) => {
      if (tr.pose) {
        this.moving.set(i, new PoseTrack(tr.pose));
        total += tr.pose.chunks;
      }
      if (tr.quant) {
        this.moving.set(i, new SampleTrack(tr.quant));
        total += tr.quant.chunks;
      }
      if (tr.images) this.images = new ImageTrack(tr.t.data);
    });
    this.chunksTotal = total;
  }

  get id() { return this.msg.id; }
  get duration() { return this.msg.duration; }

  // Seconds of one physics / control step, in ticks.
  get physTicks() {
    const dt = this.msg.meta.dt, ts = this.msg.tick_seconds;
    return dt && ts ? dt / ts : 1;
  }
  get ctrlTicks() { return this.physTicks * (this.msg.meta.decimation ?? 1); }

  // Ticks with poses and vertices available (the loaded prefix).
  get loadedUntil(): number {
    let t = this.duration;
    for (const [i, p] of this.moving) {
      const tt = this.msg.tracks[i].t.data;
      t = Math.min(t, p.loaded ? tt[p.loaded - 1] : 0);
    }
    return t;
  }

  addChunk(c: ChunkMsg): Promise<void> {
    // Serialized: chunks complete in arrival order.
    this.chain = this.chain.then(async () => {
      await this.moving.get(c.track)?.addChunk(c);
      this.chunksDone++;
      this.onChunk();
    });
    return this.chain;
  }

  // The sheet to show at tick t, or null while it has not arrived.
  imageAt(t: number): { index: number; bytes: Uint8Array } | null {
    const im = this.images;
    if (!im) return null;
    const index = lastAtOrBefore(im.t, t);
    const bytes = im.sheets[index];
    return bytes ? { index, bytes } : null;
  }

  // Per-env channel [K, n] -> its values over time for plotting.
  channel(name: string): Arr | null {
    const tr = this.msg.tracks.find((t) => t.object === "channels" && t.field === name);
    return tr?.values ?? null;
  }

  channelTimes(name: string): TypedArray | null {
    const tr = this.msg.tracks.find((t) => t.object === "channels" && t.field === name);
    return tr ? tr.t.data : null;
  }

  // Names of per-env scalar channels (plottable).
  perEnvChannels(): string[] {
    return this.msg.tracks
      .filter((t) => t.object === "channels" && t.values && t.values.shape.length === 2 && t.values.shape[1] === this.numEnvs)
      .map((t) => t.field);
  }

  // The state at tick t: objects (only fields whose sample changed since the
  // last call, unless `all`) and every channel (per-env arrays held at each
  // env's end_step).
  sample(t: number, all = false): { objects: Record<string, Record<string, Arr>>; channels: Record<string, number | Arr> } {
    const objects: Record<string, Record<string, Arr>> = {};
    const channels: Record<string, number | Arr> = {};
    const n = this.numEnvs;
    this.msg.tracks.forEach((tr, i) => {
      if (tr.images) return;
      const tt = tr.t.data;
      const m = this.moving.get(i);
      if (m) {
        if (!m.loaded) return;
        const k = lastAtOrBefore(tt, t, m.loaded);
        const span = k + 1 < m.loaded ? tt[k + 1] - tt[k] : 0;
        const alpha = span > 0 ? Math.max(0, Math.min(1, (t - tt[k]) / span)) : 0;
        (objects[tr.object] ??= {})[tr.field] = { data: m.sample(k, alpha), shape: m.shape };
        return;
      }
      const v = tr.values!;
      const inner = v.shape.slice(1);
      const size = inner.reduce((a, b) => a * b, 1);
      if (tr.object === "channels") {
        if (inner.length === 0) {
          channels[tr.field] = v.data[lastAtOrBefore(tt, t)];
        } else if (inner.length === 1 && inner[0] === n) {
          const out = new Float32Array(n);
          for (let e = 0; e < n; e++) {
            const k = lastAtOrBefore(tt, Math.min(t, this.endStep[e]));
            out[e] = v.data[k * n + e];
          }
          channels[tr.field] = { data: out, shape: [n] };
        } else {
          const k = lastAtOrBefore(tt, t);
          channels[tr.field] = { data: v.data.subarray(k * size, (k + 1) * size), shape: inner };
        }
        return;
      }
      const k = lastAtOrBefore(tt, t);
      if (!all && this.cache.get(i) === k) return;
      this.cache.set(i, k);
      (objects[tr.object] ??= {})[tr.field] = { data: v.data.subarray(k * size, (k + 1) * size), shape: inner };
    });
    return { objects, channels };
  }

  resetCache() { this.cache.clear(); }

  // Sparklines: each channel over the episode (per env: up to its end),
  // the cursor at tick t.
  series(t: number): SeriesSource {
    const find = (name: string) =>
      this.msg.tracks.find((tr) => tr.object === "channels" && tr.field === name && tr.values);
    return {
      scalar: (name) => {
        const tr = find(name);
        if (!tr || tr.values!.shape.length !== 1) return null;
        return { data: tr.values!.data, cursor: lastAtOrBefore(tr.t.data, t) };
      },
      perEnv: (name, env) => {
        const tr = find(name);
        const n = this.numEnvs;
        if (!tr || tr.values!.shape.length !== 2 || tr.values!.shape[1] !== n) return null;
        const key = `${name}/${env}`;
        let s = this.columns.get(key);
        if (!s) {
          const K = lastAtOrBefore(tr.t.data, this.endStep[env]) + 1;
          const d = new Float32Array(K);
          for (let k = 0; k < K; k++) d[k] = tr.values!.data[k * n + env];
          this.columns.set(key, (s = { data: d, cursor: null }));
        }
        return { data: s.data, cursor: lastAtOrBefore(tr.t.data, Math.min(t, this.endStep[env])) };
      },
    };
  }

  private columns = new Map<string, Series>();
}
