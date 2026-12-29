// WebGL2 renderer of the browser viewer, for browsers without WebGPU and for
// clips embedded in pages (src/embed). It draws the passes of the WebGPU
// renderer (../renderer.ts), the reference for how everything looks:
//
//   1. sun shadow map                    5. see-through meshes: weighted
//   2. prepass: depth, normals, ids         blended OIT against the opaque depth
//      (+ ground)                        6. composite: background, tone map,
//   3. SSAO + blur                          outlines, sRGB -> canvas
//   4. main color pass (MSAA, HDR):      7. overlay lines, text
//      opaque meshes, points and curves,
//      then the grid; or the grid, then
//      wires
//
// The scene's CPU side is shared (../scene.ts), as are the frame constants
// (../frame.ts) and the text layout (../text.ts); shaders/*.glsl are ports of
// the WGSL. WebGL2 has no storage buffers: rigid bodies are a static vertex
// buffer of body-local corners with poses and flags in textures, deformable
// meshes are pulled from textures, boxes, points and the edges of curves are
// instances. Compare the two with tools/golden_gl.py.
import geometryVert from "./shaders/geometry.vert.glsl";
import surfaceFrag from "./shaders/surface.frag.glsl";
import prepassFrag from "./shaders/prepass.frag.glsl";
import shadowFrag from "./shaders/shadow.frag.glsl";
import itemsVert from "./shaders/items.vert.glsl";
import itemsFrag from "./shaders/items.frag.glsl";
import fullscreenVert from "./shaders/fullscreen.vert.glsl";
import gridFrag from "./shaders/grid.frag.glsl";
import ssaoFrag from "./shaders/ssao.frag.glsl";
import compositeFrag from "./shaders/composite.frag.glsl";
import linesVert from "./shaders/lines.vert.glsl";
import linesFrag from "./shaders/lines.frag.glsl";
import textVert from "./shaders/text.vert.glsl";
import textFrag from "./shaders/text.frag.glsl";
import { colormapTexture } from "../colormaps";
import { F, fillFrame, srgbToLinear } from "../frame";
import { BOX_CORNERS, BOX_TRIS, type RigidGeo, type SurfaceGeo } from "../geometry";
import {
  type BoxObject, type CurvesObject, type DrawnObject, isItems, type Items, type MeshObject, type PointsObject, type RigidObject,
  SceneRenderer, type Surface,
} from "../scene";
import { type IdPixel } from "../selection";
import { type FontInfo, GLYPH_FLOATS, TextLayout } from "../text";
import {
  compiled, type Context, createContext, finishProgram, framebuffer, type Program, type ProgramJob, type ProgramSource,
  renderbuffer, startProgram, texture,
} from "./context";
import { type Looks } from "./looks";

const SHADOW_SIZE = 2048;
const DATA_WIDTH = 1024; // texels per row of the pose and segment textures (geometry.vert.glsl)
const FACE_WIDTH = 2048; // and of the face flags
const BOX_WORDS = 7; // per box: lo, hi, packed color
const LINE_FLOATS = 16;
const POINT_FLOATS = 5; // center, radius, value
const EDGE_FLOATS = 8; // two nodes, a value at each

type Pass = "Main" | "Transparent" | "Wire" | "Pre" | "Shadow";
type Textures = Record<string, WebGLTexture>;

// Programs by name; the color passes of geometry also by style, "rigidMain:pbr".
const SCREEN: Record<string, ProgramSource> = {
  gridMain: { vert: fullscreenVert, frag: gridFrag },
  gridPre: { vert: fullscreenVert, frag: gridFrag, defines: ["PREPASS"] },
  ssao: { vert: fullscreenVert, frag: ssaoFrag },
  blur: { vert: fullscreenVert, frag: ssaoFrag, defines: ["BLUR"] },
  composite: { vert: fullscreenVert, frag: compositeFrag },
  compositeOit: { vert: fullscreenVert, frag: compositeFrag, defines: ["OIT"] },
  lines: { vert: linesVert, frag: linesFrag },
  text: { vert: textVert, frag: textFrag },
};
const MESH: Record<Pass, [string, string[]]> = {
  Main: [surfaceFrag, []], Transparent: [surfaceFrag, ["OIT"]], Wire: [surfaceFrag, ["WIRE"]],
  Pre: [prepassFrag, []], Shadow: [shadowFrag, ["SHADOW"]],
};
const CORE = ["rigidMain", "rigidPre", "rigidShadow", "boxesMain", "boxesPre", "boxesShadow",
  "gridMain", "gridPre", "ssao", "blur", "composite", "text"];
const EXTRA = ["rigidTransparent", "boxesTransparent", "compositeOit", "rigidWire", "boxesWire", "lines"];
// Of the kinds only some scenes have, compiled when one appears.
const KIND = { mesh: ["meshMain", "meshPre", "meshShadow"], points: ["pointsMain", "pointsPre"], curves: ["curvesMain", "curvesPre"] };

function programSource(key: string): ProgramSource {
  if (SCREEN[key]) return SCREEN[key];
  const [, shape, pass, style] = key.match(/^([a-z]+)([A-Z]\w+)(?::(\w+))?$/)!;
  const look = style ? [`STYLE_${style.toUpperCase()}`] : [];
  if (shape === "points" || shape === "curves")
    return { vert: itemsVert, frag: itemsFrag, defines: [shape.toUpperCase(), ...(pass === "Pre" ? ["PREPASS"] : []), ...look] };
  const [frag, defines] = MESH[pass as Pass];
  return { vert: geometryVert, frag, defines: [...defines, shape.toUpperCase(), ...look] };
}

interface Mesh { vao: WebGLVertexArrayObject; buffers: WebGLBuffer[]; faces: WebGLTexture | null; faceRows: number }
interface RigidGpu extends Mesh { poses: WebGLTexture; segments: WebGLTexture; rows: number }
interface BoxesGpu extends Mesh { flags: number } // of the one segment
interface SurfaceGpu extends Mesh { tex: Textures; data: Float32Array } // data: the positions texture
interface ItemsGpu { vao: WebGLVertexArrayObject; items: WebGLBuffer }
interface Gpu { rigid: RigidGpu; boxes: BoxesGpu; mesh: SurfaceGpu; points: ItemsGpu; curves: ItemsGpu }

const rowsOf = (texels: number) => Math.max(1, Math.ceil(texels / DATA_WIDTH));

export class GLRenderer extends SceneRenderer<Gpu> {
  readonly backend = "WebGL2";
  // Set to draw the MatCap and Environment PBR styles (else: Studio).
  looks: Looks | null = null;
  private programs = new Map<string, Program>();
  private jobs = new Map<string, ProgramJob>();
  private frame = new Float32Array(F.size);
  private frameBuf: WebGLBuffer;
  private emptyVao: WebGLVertexArrayObject;
  private shadow: { tex: WebGLTexture; fb: WebGLFramebuffer };
  private tex: Textures = {};
  private buf: WebGLRenderbuffer[] = [];
  private fb: Record<string, WebGLFramebuffer> = {};
  private oit = false; // the targets of see-through meshes exist
  private boxTemplate: WebGLBuffer;
  private colormaps: WebGLTexture;
  private lines: { vao: WebGLVertexArrayObject; items: WebGLBuffer };
  private text: { atlas: WebGLTexture; vao: WebGLVertexArrayObject; items: WebGLBuffer } | null = null;

  private constructor(readonly ctx: Context, canvas: HTMLCanvasElement) {
    super(canvas);
    const { gl } = ctx;
    this.frameBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.frameBuf);
    gl.bufferData(gl.UNIFORM_BUFFER, F.size * 4, gl.DYNAMIC_DRAW);
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, this.frameBuf);
    this.emptyVao = gl.createVertexArray()!;
    const tex = texture(gl, gl.DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
    this.shadow = { tex, fb: framebuffer(gl, [], { attachment: gl.DEPTH_ATTACHMENT, target: tex }) };
    // Per box corner: its triangle's three points in the unit box.
    const t: number[] = [];
    for (let k = 0; k < 36; k++)
      for (let c = 0; c < 3; c++) t.push(...BOX_CORNERS.slice(3 * BOX_TRIS[k - (k % 3) + c], 3 * BOX_TRIS[k - (k % 3) + c] + 3));
    this.boxTemplate = this.buffer(new Float32Array(t));
    this.lines = this.instances(LINE_FLOATS);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DITHER);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const maps = colormapTexture();
    this.colormaps = texture(gl, gl.SRGB8_ALPHA8, maps.width, maps.height, gl.LINEAR);
    this.upload(this.colormaps, maps.data, maps.width, 4, gl.RGBA, gl.UNSIGNED_BYTE);
  }

  static async create(canvas: HTMLCanvasElement): Promise<GLRenderer> {
    const r = new GLRenderer(createContext(canvas), canvas);
    r.warm(CORE);
    for (const j of r.jobs.values()) await compiled(r.ctx, j);
    for (const key of CORE) r.program(key);
    return r;
  }

  // Starts compiling programs in the background, by default those of the
  // features a session may turn on; any other compiles at its first use.
  warm(keys = EXTRA) {
    for (const k of keys) if (!this.programs.has(k) && !this.jobs.has(k)) this.jobs.set(k, startProgram(this.ctx, programSource(k)));
  }

  private program(key: string): Program {
    let p = this.programs.get(key);
    if (!p) {
      this.warm([key]);
      this.programs.set(key, (p = finishProgram(this.ctx, this.jobs.get(key)!, key)));
      this.jobs.delete(key);
    }
    return p;
  }

  // Frees the GPU memory now (pages may hold many viewers, browsers about 16
  // contexts). The canvas cannot be drawn to again.
  destroy() {
    this.ctx.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }

  // Labels and rulers show once the font atlas is there.
  setFont(info: FontInfo, image: ImageBitmap) {
    const { gl } = this.ctx;
    const atlas = texture(gl, gl.RGBA8, info.width, info.height, gl.LINEAR);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, info.width, info.height, gl.RGBA, gl.UNSIGNED_BYTE, image);
    this.text = { atlas, ...this.instances(GLYPH_FLOATS) };
    this.layout = new TextLayout(info);
  }

  private buffer(data: ArrayBufferView): WebGLBuffer {
    const { gl } = this.ctx;
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    return b;
  }

  // Instances of `floats` each, as attributes of these sizes (default: vec4s).
  private instances(floats: number, sizes: number[] = Array(floats / 4).fill(4)): ItemsGpu {
    const { gl } = this.ctx;
    const vao = gl.createVertexArray()!, items = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, items);
    let at = 0;
    sizes.forEach((n, i) => {
      this.attribute(i, n, floats * 4, at, 1);
      at += 4 * n;
    });
    return { vao, items };
  }

  // A float attribute of the bound buffer, for the bound vertex array.
  private attribute(at: number, n: number, stride: number, offset: number, divisor = 0) {
    const { gl } = this.ctx;
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, n, gl.FLOAT, false, stride, offset);
    gl.vertexAttribDivisor(at, divisor);
  }

  private intAttribute(at: number, n: number, stride: number, offset: number, divisor = 0) {
    const { gl } = this.ctx;
    gl.enableVertexAttribArray(at);
    gl.vertexAttribIPointer(at, n, gl.UNSIGNED_INT, stride, offset);
    gl.vertexAttribDivisor(at, divisor);
  }

  // -- scene --------------------------------------------------------------

  protected newRigid(geo: RigidGeo): RigidGpu {
    const { gl } = this.ctx;
    // Corners in triangle order: position, normal, (body, face).
    const data = new Float32Array(geo.T * 3 * 8), ints = new Uint32Array(data.buffer);
    const L = geo.local, smooth = geo.smooth ? geo.normals() : null;
    for (let t = 0; t < geo.T; t++) {
      const [a, b, c] = [0, 1, 2].map((k) => 3 * geo.tris[3 * t + k]);
      const u = [0, 1, 2].map((k) => L[b + k] - L[a + k]), w = [0, 1, 2].map((k) => L[c + k] - L[a + k]);
      let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      const l = Math.hypot(...n);
      n = l > 1e-15 ? n.map((x) => x / l) : [0, 0, 1];
      [a, b, c].forEach((v, k) => {
        const at = (3 * t + k) * 8;
        const m = smooth?.subarray(v, v + 3), len = m ? Math.hypot(...m) : 0;
        data.set([L[v], L[v + 1], L[v + 2], ...(m && len > 1e-15 ? m.map((x) => x / len) : n)], at);
        ints[at + 6] = geo.vertexBody[v / 3];
        ints[at + 7] = t;
      });
    }
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    const corners = this.buffer(data);
    this.attribute(0, 3, 32, 0);
    this.attribute(1, 3, 32, 12);
    this.intAttribute(2, 2, 32, 24);
    const offsets = this.buffer(geo.offsets);
    this.attribute(3, 3, 16, 0, 1);
    const S = geo.numSegments, rows = Math.max(1, Math.ceil((2 * S) / DATA_WIDTH));
    return {
      vao, buffers: [corners, offsets], faces: null, faceRows: 0, rows,
      poses: texture(gl, gl.RGBA32F, DATA_WIDTH, rows),
      segments: texture(gl, gl.RG32UI, DATA_WIDTH, Math.max(1, Math.ceil(S / DATA_WIDTH))),
    };
  }

  protected newBoxes(): BoxesGpu {
    const { gl } = this.ctx;
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.boxTemplate);
    for (let k = 0; k < 3; k++) this.attribute(k, 3, 36, 12 * k);
    const inst = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, inst);
    this.attribute(3, 3, BOX_WORDS * 4, 0, 1);
    this.attribute(4, 3, BOX_WORDS * 4, 12, 1);
    this.intAttribute(5, 1, BOX_WORDS * 4, 24, 1);
    return { vao, buffers: [inst], faces: null, faceRows: 0, flags: 0 };
  }

  protected uploadPoses(o: RigidObject<RigidGpu>) {
    this.upload(o.gpu.poses, o.poseData, DATA_WIDTH, 4, this.ctx.gl.RGBA, this.ctx.gl.FLOAT);
  }

  protected uploadBoxes(o: BoxObject<BoxesGpu>) {
    const { gl } = this.ctx;
    const n = o.geo.boxes, pos = o.geo.pos;
    const data = new Float32Array(n * BOX_WORDS), ints = new Uint32Array(data.buffer);
    for (let i = 0; i < n; i++) {
      const at = i * BOX_WORDS;
      for (let k = 0; k < 3; k++) {
        data[at + k] = pos[24 * i + k]; // corner 0
        data[at + 3 + k] = pos[24 * i + 18 + k]; // corner 6, the opposite one
      }
      ints[at + 6] = o.colors[i];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, o.gpu.buffers[0]);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
  }

  protected newMesh(geo: SurfaceGeo): SurfaceGpu {
    this.warm(KIND.mesh);
    const { gl } = this.ctx;
    const make = (format: number, texels: number) => texture(gl, format, DATA_WIDTH, rowsOf(texels));
    const tex: Textures = {
      positions: make(gl.RGBA32F, geo.numVertices), triangles: make(gl.RGB32UI, geo.T), segments: make(gl.RG32UI, geo.instances),
    };
    if (geo.smooth) tex.normals = make(gl.RGB32F, geo.numVertices);
    if (geo.values?.info.on === "face") tex.face_values = make(gl.R32F, geo.numFaces);
    this.upload(tex.triangles, geo.tris, DATA_WIDTH, 3, gl.RGB_INTEGER, gl.UNSIGNED_INT);
    // No attributes: the shader pulls everything by vertex index.
    return { vao: this.emptyVao, buffers: [], faces: null, faceRows: 0, tex, data: new Float32Array(4 * geo.numVertices) };
  }

  protected uploadMesh(o: MeshObject<SurfaceGpu>, vertices: boolean, values: boolean) {
    const { gl } = this.ctx, { tex, data } = o.gpu, p = o.geo.pos, v = o.geo.values;
    const perVertex = v?.info.on === "vertex" ? v.data : null;
    if (vertices || (values && perVertex)) {
      for (let i = 0; i < o.geo.numVertices; i++) {
        data[4 * i] = p[3 * i];
        data[4 * i + 1] = p[3 * i + 1];
        data[4 * i + 2] = p[3 * i + 2];
        data[4 * i + 3] = perVertex ? perVertex[i] : 0;
      }
      this.upload(tex.positions, data, DATA_WIDTH, 4, gl.RGBA, gl.FLOAT);
    }
    if (vertices && tex.normals) this.upload(tex.normals, o.geo.normals(), DATA_WIDTH, 3, gl.RGB, gl.FLOAT);
    if (values && tex.face_values) this.upload(tex.face_values, v!.data!, DATA_WIDTH, 1, gl.RED, gl.FLOAT);
  }

  protected newPoints(): ItemsGpu {
    this.warm(KIND.points);
    return this.instances(POINT_FLOATS, [4, 1]);
  }

  protected newCurves(): ItemsGpu {
    this.warm(KIND.curves);
    return this.instances(EDGE_FLOATS, [3, 3, 2]);
  }

  protected uploadItems(o: PointsObject<ItemsGpu> | CurvesObject<ItemsGpu>) {
    const { gl } = this.ctx, values = o.geo.values?.data;
    let data: Float32Array;
    if (o.kind === "points") {
      const g = o.geo;
      data = new Float32Array(POINT_FLOATS * g.count);
      for (let i = 0; i < g.count; i++) data.set([...g.point(i), g.hidden[i] ? 1e-30 : g.radius(i), values?.[i] ?? 0], POINT_FLOATS * i);
    } else {
      const g = o.geo, [first, n] = g.shown(), onNodes = g.values?.info.on === "vertex";
      data = new Float32Array(EDGE_FLOATS * n);
      for (let i = 0; i < n; i++) {
        const e = first + i, [a, b] = g.edge(e);
        data.set([...g.node(a), ...g.node(b), values?.[onNodes ? a : e] ?? 0, values?.[onNodes ? b : e] ?? 0], EDGE_FLOATS * i);
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, o.gpu.items);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
  }

  protected uploadSegments(o: Surface<Gpu>, segments: Uint32Array) {
    const { gl } = this.ctx;
    if (o.kind === "boxes") o.gpu.flags = segments[1];
    else this.upload(o.kind === "mesh" ? o.gpu.tex.segments : o.gpu.segments, segments, DATA_WIDTH, 2, gl.RG_INTEGER, gl.UNSIGNED_INT);
  }

  protected uploadFaces(o: Surface<Gpu>, faces: Uint32Array) {
    const { gl } = this.ctx, g = o.gpu;
    const rows = Math.max(1, Math.ceil(faces.length / FACE_WIDTH));
    if (rows > g.faceRows) {
      gl.deleteTexture(g.faces);
      g.faces = texture(gl, gl.R8UI, FACE_WIDTH, rows);
      g.faceRows = rows;
    }
    this.upload(g.faces!, Uint8Array.from(faces), FACE_WIDTH, 1, gl.RED_INTEGER, gl.UNSIGNED_BYTE);
  }

  // Texels in reading order: the full rows, then the last one's part.
  private upload(t: WebGLTexture, data: Float32Array | Uint32Array | Uint8Array, width: number, channels: number, format: number, type: number) {
    const { gl } = this.ctx;
    const texels = data.length / channels, rows = Math.floor(texels / width), rest = texels - rows * width;
    gl.bindTexture(gl.TEXTURE_2D, t);
    if (rows) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, rows, format, type, data);
    if (rest) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, rows, rest, 1, format, type, data, rows * width * channels);
  }

  protected free(o: DrawnObject<Gpu>) {
    const { gl } = this.ctx, g = o.gpu;
    if (g.vao !== this.emptyVao) gl.deleteVertexArray(g.vao);
    if ("items" in g) return gl.deleteBuffer(g.items);
    for (const b of g.buffers) gl.deleteBuffer(b);
    gl.deleteTexture(g.faces);
    for (const t of "tex" in g ? Object.values(g.tex) : "poses" in g ? [g.poses, g.segments] : []) gl.deleteTexture(t);
  }

  // -- drawing ------------------------------------------------------------

  private ensureTargets(oit: boolean) {
    const { gl, samples } = this.ctx;
    const resized = this.resize();
    const [w, h] = this.size;
    if (resized || !this.fb.main) {
      for (const t of Object.values(this.tex)) gl.deleteTexture(t);
      for (const b of this.buf) gl.deleteRenderbuffer(b);
      for (const f of Object.values(this.fb)) gl.deleteFramebuffer(f);
      const T = (this.tex = {
        color: texture(gl, gl.RGBA16F, w, h), normal: texture(gl, gl.RGBA16F, w, h), ids: texture(gl, gl.RGBA32UI, w, h),
        depth: texture(gl, gl.DEPTH32F_STENCIL8, w, h), aoRaw: texture(gl, gl.R8, w, h), ao: texture(gl, gl.R8, w, h),
      });
      this.buf = [renderbuffer(gl, samples, gl.DEPTH_COMPONENT32F, w, h), renderbuffer(gl, samples, gl.RGBA16F, w, h)];
      this.fb = {
        main: framebuffer(gl, [this.buf[1]], { attachment: gl.DEPTH_ATTACHMENT, target: this.buf[0] }),
        color: framebuffer(gl, [T.color]),
        pre: framebuffer(gl, [T.normal, T.ids], { attachment: gl.DEPTH_STENCIL_ATTACHMENT, target: T.depth }),
        aoRaw: framebuffer(gl, [T.aoRaw]),
        ao: framebuffer(gl, [T.ao]),
      };
      this.oit = false;
    }
    if (oit && !this.oit) {
      this.oit = true;
      this.tex.accum = texture(gl, gl.RGBA16F, w, h);
      this.tex.weight = texture(gl, gl.R16F, w, h);
      this.buf.push(renderbuffer(gl, samples, gl.RGBA16F, w, h), renderbuffer(gl, samples, gl.R16F, w, h));
      this.fb.oit = framebuffer(gl, this.buf.slice(2), { attachment: gl.DEPTH_ATTACHMENT, target: this.buf[0] });
      this.fb.accum = framebuffer(gl, [this.tex.accum]);
      this.fb.weight = framebuffer(gl, [this.tex.weight]);
    }
  }

  // Makes a program current, with its textures by sampler name.
  private use(key: string, textures: Textures = {}): Program {
    const { gl } = this.ctx;
    const p = this.program(key);
    gl.useProgram(p.program);
    for (const [name, unit] of Object.entries(p.units)) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, textures[name] ?? null);
    }
    gl.activeTexture(gl.TEXTURE0);
    return p;
  }

  private fullscreen(key: string, textures: Textures = {}) {
    const { gl } = this.ctx;
    this.use(key, textures);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private drawInstances(key: string, { vao, items }: { vao: WebGLVertexArrayObject; items: WebGLBuffer }, data: Float32Array,
    floats: number, textures: Textures) {
    if (!data.length) return;
    const { gl } = this.ctx;
    gl.bindBuffer(gl.ARRAY_BUFFER, items);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STREAM_DRAW);
    this.use(key, textures);
    gl.bindVertexArray(vao);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, data.length / floats);
  }

  // `lit`: what the color passes sample.
  private drawGeometry(pass: Pass, lit: Textures = {}, style = "") {
    const { gl } = this.ctx;
    // In wireframe shading every mesh is drawn (and pickable) as wires.
    const all = pass === "Wire" || (pass === "Pre" && this.wireMode);
    const cut = this.settings.slice.enabled;
    for (const o of this.objects.values()) {
      if (o.kind === "labels" || isItems(o) || !this.shown(o.name) || !o.geo.numFaces) continue;
      if (!all && this.transparent(o) !== (pass === "Transparent")) continue;
      if (o.kind === "mesh" && !o.geo.ready) continue;
      const d = this.displayOf(o.name);
      const { uniforms: u } = this.use(`${o.kind}${pass}${style}`, { ...lit, faces: o.gpu.faces!, ...(o.kind === "mesh" ? o.gpu.tex
        : o.kind === "rigid" ? { poses: o.gpu.poses, segments: o.gpu.segments } : {}) });
      // Absent in passes that do not use them: setting null does nothing.
      gl.uniform1ui(u.object_id ?? null, o.id);
      gl.uniform1i(u.sliced ?? null, cut && d.sliced ? 1 : 0);
      gl.uniform4f(u.material ?? null, d.metallic, d.roughness, Math.min(Math.max(d.opacity, 0), 1), 0);
      gl.bindVertexArray(o.gpu.vao);
      if (o.kind === "rigid") {
        gl.uniform2ui(u.counts, o.geo.B, o.geo.T);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 3 * o.geo.T, o.geo.instances);
      } else if (o.kind === "mesh") {
        gl.uniform2ui(u.counts, o.geo.V, o.geo.T);
        gl.uniform1i(u.smooth_normals ?? null, o.geo.smooth ? 1 : 0);
        this.setColoring(u, o);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 3 * o.geo.T, o.geo.instances);
      } else {
        gl.uniform1ui(u.box_flags, o.gpu.flags);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, o.geo.boxes);
      }
    }
  }

  private setColoring(u: Program["uniforms"], o: MeshObject | Items<Gpu>) {
    const { gl } = this.ctx, c = this.coloring(o), [r, g, b] = o.color.map(srgbToLinear);
    gl.uniform1ui(u.color_mode ?? null, c.mode);
    gl.uniform3f(u.base_color ?? null, r, g, b);
    gl.uniform2f(u.scalar_range ?? null, ...c.range);
    gl.uniform1f(u.cmap_row ?? null, c.row);
  }

  // Points and curves (renderer.cpp draw_items).
  private drawItems(pass: "Main" | "Pre", lit: Textures = {}, style = "") {
    const { gl } = this.ctx;
    for (const o of this.objects.values()) {
      if (o.kind === "labels" || !isItems(o) || !this.shown(o.name)) continue;
      const [first, n] = o.kind === "points" ? [0, o.geo.count] : o.geo.shown();
      if (!n) continue;
      const d = this.displayOf(o.name);
      const { uniforms: u } = this.use(`${o.kind}${pass}${style}`, lit);
      gl.uniform1ui(u.object_id ?? null, o.id);
      gl.uniform1ui(u.first ?? null, first);
      gl.uniform1i(u.sliced ?? null, this.settings.slice.enabled && d.sliced ? 1 : 0);
      gl.uniform1i(u.selected ?? null, this.wholeSelected(o) ? 1 : 0);
      gl.uniform4f(u.material ?? null, d.metallic, d.roughness, 1, 0);
      if (o.kind === "curves") gl.uniform1f(u.radius ?? null, o.geo.radius);
      this.setColoring(u, o);
      gl.bindVertexArray(o.gpu.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, o.kind === "points" ? 6 : 36, n);
    }
  }

  private target(fb: WebGLFramebuffer | null, [w, h] = this.size) {
    const { gl } = this.ctx;
    // Nothing sampled may stay bound while it is drawn to.
    for (let i = 0; i < 16; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.viewport(0, 0, w, h);
  }

  // Resolves one MSAA attachment into a texture's framebuffer.
  private resolve(from: WebGLFramebuffer, attachment: number, to: WebGLFramebuffer) {
    const { gl } = this.ctx, [w, h] = this.size;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, from);
    gl.readBuffer(gl.COLOR_ATTACHMENT0 + attachment);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, to);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, [gl.COLOR_ATTACHMENT0 + attachment]);
  }

  render() {
    const { gl } = this.ctx;
    const S = this.settings, wire = this.wireMode;
    const seeThrough = !wire && [...this.objects.values()].some((o) => o.kind !== "labels" && this.shown(o.name) && this.transparent(o));
    this.ensureTargets(seeThrough);
    this.syncFlags();
    const T = this.tex;
    const ground = S.grid || S.groundShadow;
    // The style's inputs; without them the settings' style is drawn as Studio.
    const look = this.looks || S.style === "technical" ? S.style : "studio";
    const style = look === "studio" ? "" : `:${look}`;
    const env = look === "pbr" ? this.looks!.environment(S.environment) : null;
    const lit: Textures = { shadow_map: this.shadow.tex, ao_tex: T.ao, colormaps: this.colormaps };
    if (look === "matcap") lit.matcap_tex = this.looks!.matcap(S.matcap);
    if (env) lit.env_tex = env.tex;
    fillFrame(this.frame, { camera: this.camera, settings: look === S.style ? S : { ...S, style: look }, size: this.size, bounds: this.bounds(), env });
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.frameBuf);
    gl.bufferSubData(gl.UNIFORM_BUFFER, 0, this.frame);
    const { lines, glyphs } = this.overlays();
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    // 1. Sun shadow map (opaque meshes).
    this.target(this.shadow.fb, [SHADOW_SIZE, SHADOW_SIZE]);
    gl.clearBufferfv(gl.DEPTH, 0, [1]);
    gl.depthFunc(gl.LESS);
    if (S.shadows && !wire) this.drawGeometry("Shadow");
    // 2. Prepass (reversed-Z). Geometry marks its pixels in the stencil and
    //    the ground fills only the others (see the WebGPU prepassDepth);
    //    see-through meshes take no part (in wireframe shading, all do).
    this.target(this.fb.pre);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferuiv(gl.COLOR, 1, [0, 0, 0, 0]);
    gl.clearBufferfi(gl.DEPTH_STENCIL, 0, 0, 0);
    gl.depthFunc(gl.GREATER);
    gl.enable(gl.STENCIL_TEST);
    gl.stencilFunc(gl.ALWAYS, 1, 0xff);
    gl.stencilOp(gl.KEEP, gl.REPLACE, gl.REPLACE);
    this.drawGeometry("Pre");
    this.drawItems("Pre");
    if (ground) {
      gl.stencilFunc(gl.NOTEQUAL, 1, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
      this.fullscreen("gridPre");
    }
    gl.disable(gl.STENCIL_TEST);
    // 3. Ambient occlusion.
    gl.disable(gl.DEPTH_TEST);
    if (S.ssao && S.aoStrength > 0 && !wire) {
      this.target(this.fb.aoRaw);
      this.fullscreen("ssao", { depth_tex: T.depth, normal_tex: T.normal });
      this.target(this.fb.ao);
      this.fullscreen("blur", { depth_tex: T.depth, ao_raw: T.aoRaw });
    } else {
      this.target(this.fb.ao);
      gl.clearBufferfv(gl.COLOR, 0, [1, 1, 1, 1]);
    }
    // 4. Main color pass: opaque meshes, points and curves, then the grid over
    //    the ground; in wireframe shading (X-ray) the grid first, then points
    //    and curves, then wires over everything.
    gl.enable(gl.DEPTH_TEST);
    this.target(this.fb.main);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferfv(gl.DEPTH, 0, [0]);
    if (!wire) {
      this.drawGeometry("Main", lit, style);
      this.drawItems("Main", lit, style);
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    if (ground) this.fullscreen("gridMain", lit);
    if (wire) {
      gl.disable(gl.BLEND);
      gl.depthMask(true);
      this.drawItems("Main", lit, style);
      gl.enable(gl.BLEND);
      gl.depthMask(false);
      gl.disable(gl.DEPTH_TEST);
      this.drawGeometry("Wire", lit);
    }
    this.resolve(this.fb.main, 0, this.fb.color);
    // 5. See-through meshes: weighted blended OIT against the opaque depth.
    if (seeThrough) {
      this.target(this.fb.oit);
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 1]);
      gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]);
      gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ZERO, gl.ONE_MINUS_SRC_ALPHA);
      this.drawGeometry("Transparent", lit, style);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      this.resolve(this.fb.oit, 0, this.fb.accum);
      this.resolve(this.fb.oit, 1, this.fb.weight);
    }
    gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, [gl.DEPTH_ATTACHMENT]);
    // 6. Composite, then overlay lines and text labels.
    this.target(null);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    this.fullscreen(seeThrough ? "compositeOit" : "composite", {
      color_tex: T.color, id_tex: T.ids, depth_tex: T.depth, normal_tex: T.normal, accum_tex: T.accum, weight_tex: T.weight,
    });
    gl.enable(gl.BLEND);
    this.drawInstances("lines", this.lines, lines, LINE_FLOATS, { depth_tex: T.depth });
    if (this.text) this.drawInstances("text", this.text, glyphs, GLYPH_FLOATS, { depth_tex: T.depth, font_atlas: this.text.atlas });
  }

  async readIds(x0: number, y0: number, w: number, h: number): Promise<IdPixel[]> {
    const { gl } = this.ctx;
    const out: IdPixel[] = Array.from({ length: w * h }, () => ({ object: 0, element: 0, segment: 0, flags: 0 }));
    const [W, H] = this.size;
    const cx0 = Math.max(x0, 0), cy0 = Math.max(y0, 0);
    const cw = Math.min(x0 + w, W) - cx0, ch = Math.min(y0 + h, H) - cy0;
    if (cw <= 0 || ch <= 0 || !this.fb.pre) return out;
    // Into a buffer first: reading the framebuffer directly would stall.
    const ids = new Uint32Array(4 * cw * ch);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buf);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, ids.byteLength, gl.STREAM_READ);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.fb.pre);
    gl.readBuffer(gl.COLOR_ATTACHMENT1);
    gl.readPixels(cx0, H - cy0 - ch, cw, ch, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    while (sync && !gl.isContextLost() && gl.clientWaitSync(sync, 0, 0) === gl.TIMEOUT_EXPIRED) await new Promise((r) => setTimeout(r, 1));
    gl.deleteSync(sync);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buf);
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, ids);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.deleteBuffer(buf);
    for (let y = 0; y < ch; y++)
      for (let x = 0; x < cw; x++) {
        const i = 4 * ((ch - 1 - y) * cw + x); // bottom-up
        out[(y + cy0 - y0) * w + (x + cx0 - x0)] = { object: ids[i], element: ids[i + 1], segment: ids[i + 2], flags: ids[i + 3] };
      }
    return out;
  }
}
