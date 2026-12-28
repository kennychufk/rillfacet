// WebGL2 renderer of the browser viewer, for browsers without WebGPU and for
// clips embedded in pages (src/embed). It draws the passes of the WebGPU
// renderer (../renderer.ts), the reference for how everything looks:
//
//   1. sun shadow map                    4. main color pass (MSAA, HDR):
//   2. prepass: depth, normals, ids         opaque meshes, then the grid
//      (+ ground)                        5. composite: background, outlines,
//   3. SSAO + blur                          sRGB -> canvas; then text
//
// WebGL2 has no storage buffers: rigid bodies are a static vertex buffer of
// body-local corners with the poses in a texture, boxes are instances.
// The frame constants, rulers and text layout are shared (../frame.ts,
// ../text.ts); shaders/*.glsl are ports of the WGSL. Compare the two with
// tools/golden_gl.py. So far: Studio style, solid shading, opaque objects.
import geometryVert from "./shaders/geometry.vert.glsl";
import surfaceStudio from "./shaders/surface.frag.glsl?style=studio";
import prepassFrag from "./shaders/prepass.frag.glsl";
import emptyFrag from "./shaders/empty.frag.glsl";
import fullscreenVert from "./shaders/fullscreen.vert.glsl";
import gridFrag from "./shaders/grid.frag.glsl";
import ssaoFrag from "./shaders/ssao.frag.glsl";
import compositeFrag from "./shaders/composite.frag.glsl";
import textVert from "./shaders/text.vert.glsl";
import textFrag from "./shaders/text.frag.glsl";
import { type Arr } from "../protocol";
import { defaultSettings, F, fillFrame, packColor, rulers, type SceneObject, sceneLabels } from "../frame";
import { BOX_CORNERS, BOX_TRIS, RigidGeo } from "../geometry";
import { Camera, type Vec3 } from "../math";
import { type FontInfo, GLYPH_FLOATS, type Label, TextLayout } from "../text";
import { buildPrograms, type Context, createContext, framebuffer, type Program, type ProgramSource, renderbuffer, texture } from "./context";

const SHADOW_SIZE = 2048;
const DATA_WIDTH = 1024; // texels per row of the data textures (geometry.vert.glsl)
const BOX_WORDS = 7; // per box: lo, hi, packed color

const MESH = ["object_id", "counts"];
const SOURCES = {
  rigidMain: { vert: geometryVert, frag: surfaceStudio, defines: ["RIGID"], samplers: ["poses", "segments", "shadow_map", "ao_tex"], uniforms: MESH },
  rigidPre: { vert: geometryVert, frag: prepassFrag, defines: ["RIGID"], samplers: ["poses", "segments"], uniforms: MESH },
  rigidShadow: { vert: geometryVert, frag: emptyFrag, defines: ["RIGID", "SHADOW"], samplers: ["poses", "segments"], uniforms: MESH },
  boxesMain: { vert: geometryVert, frag: surfaceStudio, samplers: ["poses", "segments", "shadow_map", "ao_tex"], uniforms: MESH },
  boxesPre: { vert: geometryVert, frag: prepassFrag, uniforms: MESH },
  boxesShadow: { vert: geometryVert, frag: emptyFrag, defines: ["SHADOW"], uniforms: MESH },
  gridMain: { vert: fullscreenVert, frag: gridFrag, samplers: ["poses", "segments", "shadow_map", "ao_tex"] },
  gridPre: { vert: fullscreenVert, frag: gridFrag, defines: ["PREPASS"] },
  ssao: { vert: fullscreenVert, frag: ssaoFrag, samplers: ["depth_tex", "normal_tex"] },
  blur: { vert: fullscreenVert, frag: ssaoFrag, defines: ["BLUR"], samplers: ["depth_tex", "ao_raw"] },
  composite: { vert: fullscreenVert, frag: compositeFrag, samplers: ["color_tex", "id_tex", "depth_tex", "normal_tex"] },
  text: { vert: textVert, frag: textFrag, samplers: ["depth_tex", "font_atlas"] },
} satisfies Record<string, ProgramSource>;
type Pass = "Main" | "Pre" | "Shadow";

interface Rigid {
  kind: "rigid"; id: number; geo: RigidGeo; vao: WebGLVertexArrayObject; buffers: WebGLBuffer[];
  poses: WebGLTexture; segments: WebGLTexture;
  poseData: Float32Array; // whole texture rows
  bounds: [Vec3, Vec3] | null;
}

interface Boxes { // also points, as boxes of their size
  kind: "boxes"; id: number; obj: SceneObject; vao: WebGLVertexArrayObject; buffers: WebGLBuffer[];
  count: number; bounds: [Vec3, Vec3] | null;
}

interface Labels { kind: "labels"; obj: SceneObject; values: ArrayLike<number> | null }

type Drawn = Rigid | Boxes;

export class GLRenderer {
  camera = new Camera();
  settings = defaultSettings();
  maxPixelRatio = Infinity;
  private objects = new Map<string, Drawn | Labels>();
  private nextId = 1;
  private size: [number, number] = [0, 0];
  private frame = new Float32Array(F.size);
  private frameBuf: WebGLBuffer;
  private emptyVao: WebGLVertexArrayObject;
  private shadow: { tex: WebGLTexture; fb: WebGLFramebuffer };
  private tex: Record<string, WebGLTexture> = {};
  private buf: WebGLRenderbuffer[] = [];
  private fb: Record<string, WebGLFramebuffer> = {};
  private boxTemplate: WebGLBuffer;
  private text: { layout: TextLayout; atlas: WebGLTexture; vao: WebGLVertexArrayObject; glyphs: WebGLBuffer } | null = null;

  private constructor(private ctx: Context, private programs: Record<keyof typeof SOURCES, Program>, readonly canvas: HTMLCanvasElement) {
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
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DITHER);
    gl.stencilFunc(gl.ALWAYS, 1, 0xff);
  }

  static async create(canvas: HTMLCanvasElement): Promise<GLRenderer> {
    const ctx = createContext(canvas);
    return new GLRenderer(ctx, await buildPrograms(ctx, SOURCES), canvas);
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
    const vao = gl.createVertexArray()!;
    const glyphs = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, glyphs);
    for (let i = 0; i < GLYPH_FLOATS / 4; i++) this.attribute(i, 4, GLYPH_FLOATS * 4, i * 16, 1);
    this.text = { layout: new TextLayout(info), atlas, vao, glyphs };
  }

  private buffer(data: ArrayBufferView): WebGLBuffer {
    const { gl } = this.ctx;
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    return b;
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

  setScene(objects: SceneObject[]) {
    const { gl } = this.ctx;
    for (const o of this.objects.values()) {
      if (o.kind === "labels") continue;
      gl.deleteVertexArray(o.vao);
      for (const b of o.buffers) gl.deleteBuffer(b);
      if (o.kind === "rigid") for (const t of [o.poses, o.segments]) gl.deleteTexture(t);
    }
    this.objects.clear();
    this.nextId = 1;
    for (const o of objects) {
      if (o.attrs?.display?.visible === false) continue;
      if (o.kind === "rigid_mesh") this.objects.set(o.name, this.makeRigid(o));
      else if (o.kind === "boxes" || o.kind === "points") this.objects.set(o.name, this.makeBoxes(o));
      else if (o.kind === "labels") this.objects.set(o.name, { kind: "labels", obj: o, values: o.arrays.values?.data ?? null });
    }
  }

  private makeRigid(o: SceneObject): Rigid {
    const { gl } = this.ctx;
    const id = this.nextId++;
    const geo = new RigidGeo(o.name, id, o);
    // Corners in triangle order: position, flat normal, (body, face).
    const data = new Float32Array(geo.T * 3 * 8), ints = new Uint32Array(data.buffer);
    const L = geo.local;
    for (let t = 0; t < geo.T; t++) {
      const [a, b, c] = [0, 1, 2].map((k) => 3 * geo.tris[3 * t + k]);
      const u = [0, 1, 2].map((k) => L[b + k] - L[a + k]), w = [0, 1, 2].map((k) => L[c + k] - L[a + k]);
      let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      const l = Math.hypot(...n);
      n = l > 1e-15 ? n.map((x) => x / l) : [0, 0, 1];
      [a, b, c].forEach((v, k) => {
        const at = (3 * t + k) * 8;
        data.set([L[v], L[v + 1], L[v + 2], ...n], at);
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

    const S = geo.numSegments;
    const rows = Math.max(1, Math.ceil((2 * S) / DATA_WIDTH));
    const poseData = new Float32Array(rows * DATA_WIDTH * 4);
    const r: Rigid = {
      kind: "rigid", id, geo, vao, buffers: [corners, offsets], poseData, bounds: null,
      poses: texture(gl, gl.RGBA32F, DATA_WIDTH, rows),
      segments: texture(gl, gl.RG32UI, DATA_WIDTH, Math.max(1, Math.ceil(S / DATA_WIDTH))),
    };
    this.setColors(r, o.arrays.segment_colors);
    if (o.arrays.poses) this.setPoses(r, o.arrays.poses);
    else {
      for (let s = 0; s < S; s++) poseData[8 * s + 7] = 1; // identity rotations
      this.uploadPoses(r);
    }
    return r;
  }

  private setColors(r: Rigid, colors: Arr) {
    const { gl } = this.ctx;
    const S = r.geo.numSegments, c = colors.data;
    const rows = Math.max(1, Math.ceil(S / DATA_WIDTH));
    const data = new Uint32Array(rows * DATA_WIDTH * 2);
    for (let s = 0; s < S; s++) {
      data[2 * s] = packColor(c[3 * s], c[3 * s + 1], c[3 * s + 2]);
      data[2 * s + 1] = r.geo.segmentVisible(s) ? 0 : 1;
    }
    gl.bindTexture(gl.TEXTURE_2D, r.segments);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, DATA_WIDTH, rows, gl.RG_INTEGER, gl.UNSIGNED_INT, data);
  }

  private setPoses(r: Rigid, p: Arr) {
    const d = r.poseData, S = r.geo.numSegments;
    for (let s = 0; s < S; s++) {
      for (let k = 0; k < 3; k++) d[8 * s + k] = p.data[7 * s + k];
      for (let k = 0; k < 4; k++) d[8 * s + 4 + k] = p.data[7 * s + 3 + k];
    }
    r.geo.poses = p.data as Float32Array;
    this.uploadPoses(r);
  }

  private uploadPoses(r: Rigid) {
    const { gl } = this.ctx;
    gl.bindTexture(gl.TEXTURE_2D, r.poses);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, DATA_WIDTH, r.poseData.length / (4 * DATA_WIDTH), gl.RGBA, gl.FLOAT, r.poseData);
    r.bounds = r.geo.bounds();
  }

  private makeBoxes(o: SceneObject): Boxes {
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
    const b: Boxes = { kind: "boxes", id: this.nextId++, obj: { ...o, arrays: { ...o.arrays } }, vao, buffers: [inst], count: 0, bounds: null };
    this.fillBoxes(b);
    return b;
  }

  private fillBoxes(b: Boxes) {
    const { gl } = this.ctx;
    const { attrs, arrays } = b.obj;
    const points = b.obj.kind === "points" ? arrays.points.data : null;
    const n = (points ?? arrays.lo.data).length / 3;
    const data = new Float32Array(n * BOX_WORDS), ints = new Uint32Array(data.buffer);
    const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity];
    const colors = arrays.colors?.data;
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 3; k++) {
        const r = points ? (arrays.radii?.data[i] ?? attrs.radius) : 0;
        const x = points ? points[3 * i + k] - r : arrays.lo.data[3 * i + k];
        const y = points ? points[3 * i + k] + r : arrays.hi.data[3 * i + k];
        data[i * BOX_WORDS + k] = x;
        data[i * BOX_WORDS + 3 + k] = y;
        lo[k] = Math.min(lo[k], x, y);
        hi[k] = Math.max(hi[k], x, y);
      }
      ints[i * BOX_WORDS + 6] = colors ? packColor(colors[3 * i], colors[3 * i + 1], colors[3 * i + 2])
        : packColor(attrs.color[0], attrs.color[1], attrs.color[2]);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, b.buffers[0]);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    b.count = n;
    b.bounds = n ? [lo, hi] : null;
  }

  // Dynamic state of one frame: {object: {field: array}}.
  applyFrame(objects: Record<string, Record<string, Arr>>) {
    for (const [name, fields] of Object.entries(objects)) {
      const o = this.objects.get(name);
      if (!o) continue;
      if (o.kind === "rigid") {
        if (fields.segment_colors) this.setColors(o, fields.segment_colors);
        if (fields.poses) this.setPoses(o, fields.poses);
      } else if (o.kind === "labels") {
        if (fields.values) o.values = fields.values.data;
      } else {
        Object.assign(o.obj.arrays, fields);
        this.fillBoxes(o);
      }
    }
  }

  // World bounds of everything drawn.
  bounds(): [Vec3, Vec3] | null {
    const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity];
    for (const o of this.objects.values()) {
      if (o.kind === "labels" || !o.bounds) continue;
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], o.bounds[0][k]);
        hi[k] = Math.max(hi[k], o.bounds[1][k]);
      }
    }
    return lo[0] <= hi[0] ? [lo, hi] : null;
  }

  // -- drawing ------------------------------------------------------------

  private ensureTargets() {
    const { gl, samples } = this.ctx;
    const dpr = Math.min(window.devicePixelRatio || 1, this.maxPixelRatio);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (w === this.size[0] && h === this.size[1]) return;
    this.canvas.width = w;
    this.canvas.height = h;
    this.size = [w, h];
    for (const t of Object.values(this.tex)) gl.deleteTexture(t);
    for (const b of this.buf) gl.deleteRenderbuffer(b);
    for (const f of Object.values(this.fb)) gl.deleteFramebuffer(f);
    const T = (this.tex = {
      color: texture(gl, gl.RGBA16F, w, h), normal: texture(gl, gl.RGBA16F, w, h), ids: texture(gl, gl.RGBA32UI, w, h),
      depth: texture(gl, gl.DEPTH32F_STENCIL8, w, h), aoRaw: texture(gl, gl.R8, w, h), ao: texture(gl, gl.R8, w, h),
    });
    this.buf = [renderbuffer(gl, samples, gl.RGBA16F, w, h), renderbuffer(gl, samples, gl.DEPTH_COMPONENT32F, w, h)];
    this.fb = {
      main: framebuffer(gl, [this.buf[0]], { attachment: gl.DEPTH_ATTACHMENT, target: this.buf[1] }),
      resolved: framebuffer(gl, [T.color]),
      pre: framebuffer(gl, [T.normal, T.ids], { attachment: gl.DEPTH_STENCIL_ATTACHMENT, target: T.depth }),
      aoRaw: framebuffer(gl, [T.aoRaw]),
      ao: framebuffer(gl, [T.ao]),
    };
  }

  private use(name: keyof typeof SOURCES, textures: (WebGLTexture | null)[] = []): Program {
    const { gl } = this.ctx;
    const p = this.programs[name];
    gl.useProgram(p.program);
    textures.forEach((t, i) => {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, t);
    });
    gl.activeTexture(gl.TEXTURE0);
    return p;
  }

  private fullscreen(name: keyof typeof SOURCES, textures: (WebGLTexture | null)[] = []) {
    const { gl } = this.ctx;
    this.use(name, textures);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private drawGeometry(pass: Pass) {
    const { gl } = this.ctx;
    // The main pass also samples the shadow map and the ambient occlusion.
    const lit = pass === "Main" ? [this.shadow.tex, this.tex.ao] : [];
    for (const o of this.objects.values()) {
      if (o.kind === "labels") continue;
      const p = this.use(`${o.kind}${pass}`, o.kind === "rigid" ? [o.poses, o.segments, ...lit] : [null, null, ...lit]);
      gl.uniform1ui(p.uniforms.object_id, o.id);
      gl.bindVertexArray(o.vao);
      if (o.kind === "rigid") {
        gl.uniform2ui(p.uniforms.counts, o.geo.B, o.geo.T);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 3 * o.geo.T, o.geo.instances);
      } else gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, o.count);
    }
  }

  private glyphs(): Float32Array {
    const labels: Label[] = [];
    for (const o of this.objects.values()) if (o.kind === "labels") labels.push(...sceneLabels(o.obj, o.values));
    if (this.settings.grid) labels.push(...rulers(this.camera, this.size, this.settings.theme === "dark"));
    const cam = this.camera, out: number[] = [];
    this.text!.layout.layout(labels, {
      eye: cam.eye(), forward: cam.forward(), near: cam.nearPlane(), fovy: cam.fovy, height: this.size[1],
      ortho: cam.ortho, viewHeight: cam.viewHeight(),
    }, out);
    return new Float32Array(out);
  }

  render() {
    this.ensureTargets();
    const { gl } = this.ctx;
    const S = this.settings, [w, h] = this.size, T = this.tex;
    const ground = S.grid || S.groundShadow;
    fillFrame(this.frame, { camera: this.camera, settings: S, size: this.size, bounds: this.bounds(), env: null });
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.frameBuf);
    gl.bufferSubData(gl.UNIFORM_BUFFER, 0, this.frame);
    const target = (fb: WebGLFramebuffer | null, tw = w, th = h) => {
      // Nothing sampled may stay bound while it is drawn to.
      for (let i = 0; i < 4; i++) {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_2D, null);
      }
      gl.activeTexture(gl.TEXTURE0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.viewport(0, 0, tw, th);
    };
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    // 1. Sun shadow map.
    target(this.shadow.fb, SHADOW_SIZE, SHADOW_SIZE);
    gl.clearBufferfv(gl.DEPTH, 0, [1]);
    gl.depthFunc(gl.LESS);
    if (S.shadows) this.drawGeometry("Shadow");
    // 2. Prepass (reversed-Z). Geometry marks its pixels in the stencil and
    //    the ground fills only the others (see the WebGPU prepassDepth).
    target(this.fb.pre);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferuiv(gl.COLOR, 1, [0, 0, 0, 0]);
    gl.clearBufferfi(gl.DEPTH_STENCIL, 0, 0, 0);
    gl.depthFunc(gl.GREATER);
    gl.enable(gl.STENCIL_TEST);
    gl.stencilFunc(gl.ALWAYS, 1, 0xff);
    gl.stencilOp(gl.KEEP, gl.REPLACE, gl.REPLACE);
    this.drawGeometry("Pre");
    if (ground) {
      gl.stencilFunc(gl.NOTEQUAL, 1, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
      this.fullscreen("gridPre");
    }
    gl.disable(gl.STENCIL_TEST);
    // 3. Ambient occlusion.
    gl.disable(gl.DEPTH_TEST);
    if (S.ssao && S.aoStrength > 0) {
      target(this.fb.aoRaw);
      this.fullscreen("ssao", [T.depth, T.normal]);
      target(this.fb.ao);
      this.fullscreen("blur", [T.depth, T.aoRaw]);
    } else {
      target(this.fb.ao);
      gl.clearBufferfv(gl.COLOR, 0, [1, 1, 1, 1]);
    }
    // 4. Main color pass: opaque meshes, then the grid over the ground.
    gl.enable(gl.DEPTH_TEST);
    target(this.fb.main);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferfv(gl.DEPTH, 0, [0]);
    this.drawGeometry("Main");
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    if (ground) {
      gl.depthMask(false);
      this.fullscreen("gridMain", [null, null, this.shadow.tex, T.ao]);
      gl.depthMask(true);
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.fb.main);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.fb.resolved);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.fb.main);
    gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, [gl.COLOR_ATTACHMENT0, gl.DEPTH_ATTACHMENT]);
    // 5. Composite, then text labels.
    target(null);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    this.fullscreen("composite", [T.color, T.ids, T.depth, T.normal]);
    if (this.text) {
      const glyphs = this.glyphs();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.text.glyphs);
      gl.bufferData(gl.ARRAY_BUFFER, glyphs, gl.STREAM_DRAW);
      gl.enable(gl.BLEND);
      this.use("text", [T.depth, this.text.atlas]);
      gl.bindVertexArray(this.text.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, glyphs.length / GLYPH_FLOATS);
    }
  }
}
