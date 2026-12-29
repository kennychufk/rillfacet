// WebGPU renderer of the web client, a port of the native viewer's
// src/rillfacet/renderer.cpp for the scenes the web streams, dark theme, solid
// shading in any of its four styles or wireframe shading (see-through wires,
// X-ray):
//
//   1. sun shadow map                      5. see-through meshes: weighted
//   2. prepass: depth, normals, ids (+ ground)  blended OIT against the opaque depth
//   3. SSAO + blur                         6. composite: background, tone map,
//   4. main color pass (4x MSAA, HDR):        outlines, sRGB -> canvas
//      opaque meshes, points and curves,   7. overlay lines (slice outline), text
//      then the grid
//
// The bind-group layouts mirror renderer.cpp's (frame, scene, ssao, blur,
// composite, lines, text), so the native ssao / grid / composite /
// overlay_lines / overlay_text / env_prefilter shaders and the style files
// run unchanged, as do mesh / points / curves for deformable meshes, point
// clouds and curves. Web-specific are only the shaders of rigid meshes
// (shaders/rigid.wgsl: body-local vertices + per-segment poses) and boxes
// (dynamic.wgsl: built on the CPU); both pull triangles like the native
// mesh.wgsl and share fragment stages (surface.wgsl). The scene's CPU side (objects, flags,
// overlays) is in scene.ts, shared with the WebGL2 renderer (gl/renderer.ts).
import rigidSrc from "./shaders/rigid.wgsl";
import boxesSrc from "./shaders/dynamic.wgsl";
import meshSrc from "../../shaders/mesh.wgsl";
import pointsSrc from "../../shaders/points.wgsl";
import curvesSrc from "../../shaders/curves.wgsl";
import studio from "../../shaders/styles/studio.wgsl";
import matcap from "../../shaders/styles/matcap.wgsl";
import pbr from "../../shaders/styles/pbr.wgsl";
import technical from "../../shaders/styles/technical.wgsl";
import ssaoSrc from "./shaders/native_ssao.wgsl";
import gridSrc from "./shaders/native_grid.wgsl";
import compositeSrc from "./shaders/native_composite.wgsl";
import linesSrc from "./shaders/native_lines.wgsl";
import textSrc from "./shaders/native_text.wgsl";
import { colormapTexture } from "./colormaps";
import { F, fillFrame, srgbToLinear, type StyleName } from "./frame";
import { type RigidGeo, type SurfaceGeo } from "./geometry";
import { type BoxObject, type DrawnObject, isItems, type Items, type MeshObject, type RigidObject, SceneRenderer, type Surface } from "./scene";
import { type IdPixel } from "./selection";
import { type FontInfo, GLYPH_FLOATS, loadFont, TextLayout } from "./text";
import { makeEnvironment, makeMatcap } from "./environment";
import { buildEnvironment, type GpuEnvironment } from "./prefilter";

const SAMPLES = 4;
const SHADOW_SIZE = 2048;
const HDR: GPUTextureFormat = "rgba16float";
const DEPTH: GPUTextureFormat = "depth32float";

const STYLES: Record<StyleName, string> = { studio, matcap, pbr, technical };
const SOURCES = { rigid: rigidSrc, boxes: boxesSrc, mesh: meshSrc, points: pointsSrc, curves: curvesSrc };
type Shape = keyof typeof SOURCES;
const styled = (shape: Shape, style: StyleName) => SOURCES[shape].replace(/^#include STYLE$/m, () => STYLES[style]);

// Buffers and bind group of an object. Boxes: made for `capacity` boxes.
interface RigidGpu { params: GPUBuffer; poses: GPUBuffer; segments: GPUBuffer; faces: GPUBuffer; buffers: GPUBuffer[]; bind: GPUBindGroup }
interface BoxesGpu {
  params: GPUBuffer; segments: GPUBuffer; bind: GPUBindGroup | null; capacity: number;
  pos?: GPUBuffer; colors?: GPUBuffer; tris?: GPUBuffer; faces?: GPUBuffer;
}
interface MeshGpu {
  params: GPUBuffer; positions: GPUBuffer; segments: GPUBuffer; values: GPUBuffer; faces: GPUBuffer; buffers: GPUBuffer[];
  bind: GPUBindGroup; faceInfo: Uint32Array<ArrayBuffer>; // face_info in mesh.wgsl
}
// Points: [points, values]; curves: [nodes, edges, node values, edge values].
interface ItemsGpu { params: GPUBuffer; buffers: GPUBuffer[]; bind: GPUBindGroup | null }
interface Gpu { rigid: RigidGpu; boxes: BoxesGpu; mesh: MeshGpu; points: ItemsGpu; curves: ItemsGpu }

const PARAMS_SIZE = 32; // Params in rigid.wgsl / dynamic.wgsl
const MESH_SIZE = 128, ITEMS_SIZE = 64; // MeshObject in mesh.wgsl; PointObject, CurveObject

export class Renderer extends SceneRenderer<Gpu> {
  readonly backend = "WebGPU";
  private frame = new Float32Array(F.size);
  private frameBuf: GPUBuffer;
  private layouts: Record<string, GPUBindGroupLayout> = {};
  private pipes: Record<string, GPURenderPipeline> = {}; // of geometry: "rigidMain:pbr"
  private samplers: Record<string, GPUSampler> = {};
  private t: Record<string, GPUTexture> = {};
  private groups: Record<string, GPUBindGroup> = {};
  private dummy: GPUTextureView; // the environment until built, a mesh's image
  private colormaps: GPUTextureView;
  private shadowView: GPUTextureView;
  private fontView: GPUTextureView;
  private matcapTex: GPUTexture;
  private matcapBuilt = -1;
  private env: GpuEnvironment | null = null;
  private envBuilt = -1;
  private glyphBuf!: GPUBuffer;
  private glyphCap = 0;
  private glyphGroup!: GPUBindGroup;
  private lineBuf!: GPUBuffer;
  private lineCap = 0;
  private lineGroup!: GPUBindGroup;
  private constructor(
    private device: GPUDevice,
    private context: GPUCanvasContext,
    format: GPUTextureFormat,
    canvas: HTMLCanvasElement,
    font: { info: FontInfo; image: ImageBitmap },
  ) {
    super(canvas);
    const dev = device;
    this.frameBuf = dev.createBuffer({ size: F.size * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    // -- bind-group layouts (renderer.cpp's make_layout calls) --
    const L = (entries: GPUBindGroupLayoutEntry[]) => dev.createBindGroupLayout({ entries });
    // Not module-level: GPUShaderStage is undefined outside a secure context,
    // and reading it at load would crash before create() can say why.
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const ubo = (b: number): GPUBindGroupLayoutEntry => ({ binding: b, visibility: VF, buffer: { type: "uniform" } });
    const ro = (b: number, visibility = VF): GPUBindGroupLayoutEntry => ({ binding: b, visibility, buffer: { type: "read-only-storage" } });
    const vro = (b: number) => ro(b, GPUShaderStage.VERTEX);
    const tex = (b: number, sampleType: GPUTextureSampleType = "float"): GPUBindGroupLayoutEntry =>
      ({ binding: b, visibility: VF, texture: { sampleType } });
    const smp = (b: number, type: GPUSamplerBindingType = "filtering"): GPUBindGroupLayoutEntry =>
      ({ binding: b, visibility: VF, sampler: { type } });
    this.layouts = {
      frame: L([ubo(0)]),
      scene: L([ubo(0), smp(1), tex(2), tex(3), tex(4), tex(5, "depth"), smp(6, "comparison"), tex(7), smp(8)]),
      rigid: L([ubo(0), vro(1), vro(2), vro(3), vro(4), vro(5), vro(6), vro(7)]),
      boxes: L([ubo(0), vro(1), vro(2), vro(3), vro(4), vro(5)]),
      mesh: L([ubo(0), vro(1), vro(2), ro(3), ro(4), ro(5), ro(6), vro(7), tex(8), smp(9), vro(10), tex(11)]),
      points: L([ubo(0), ro(1), ro(2)]),
      curves: L([ubo(0), ro(1), ro(2), ro(3), ro(4)]),
      ssao: L([ubo(0), tex(1, "depth"), tex(2, "unfilterable-float")]),
      blur: L([ubo(0), tex(1, "depth"), tex(3, "unfilterable-float")]),
      composite: L([ubo(0), tex(1, "unfilterable-float"), tex(2, "uint"), tex(3, "depth"),
        tex(4, "unfilterable-float"), tex(5, "unfilterable-float"), tex(6, "unfilterable-float")]),
      lines: L([ubo(0), tex(1, "depth")]),
      text: L([ubo(0), tex(1, "depth"), tex(2), smp(3)]),
      storage: L([ro(0)]),
    };

    // -- samplers, fixed textures --
    this.samplers.clamp = dev.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear" });
    this.samplers.repeat = dev.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", addressModeU: "repeat" });
    this.samplers.shadow = dev.createSampler({ magFilter: "linear", minFilter: "linear", compare: "less-equal" });
    const white = dev.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    dev.queue.writeTexture({ texture: white }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1]);
    this.dummy = white.createView();
    const maps = colormapTexture(), mapSize = [maps.width, maps.height];
    const mapTex = dev.createTexture({ size: mapSize, format: "rgba8unorm-srgb", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    dev.queue.writeTexture({ texture: mapTex }, maps.data, { bytesPerRow: 4 * maps.width }, mapSize);
    this.colormaps = mapTex.createView();
    this.matcapTex = dev.createTexture({
      size: [256, 256], format: "rgba8unorm-srgb", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const shadow = dev.createTexture({
      size: [SHADOW_SIZE, SHADOW_SIZE], format: DEPTH,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.t.shadow = shadow;
    this.shadowView = shadow.createView();
    const fontTex = dev.createTexture({
      size: [font.info.width, font.info.height], format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    dev.queue.copyExternalImageToTexture({ source: font.image }, { texture: fontTex }, [font.info.width, font.info.height]);
    this.fontView = fontTex.createView();
    this.layout = new TextLayout(font.info);
    this.glyphBuf = this.storageBuffer("glyph", 256);
    this.lineBuf = this.storageBuffer("line", 16);

    // -- style-independent pipelines --
    const mod = (code: string) => dev.createShaderModule({ code });
    const grid = mod(gridSrc), ssao = mod(ssaoSrc), comp = mod(compositeSrc), lines = mod(linesSrc), text = mod(textSrc);
    const premult = this.premult;
    const full = (m: GPUShaderModule, entry: string, l: GPUBindGroupLayout[], targets: GPUColorTargetState[],
      extra: Partial<GPURenderPipelineDescriptor> = {}) => dev.createRenderPipeline({
      layout: this.pipelineLayout(...l), primitive: { topology: "triangle-list" },
      vertex: { module: m, entryPoint: "vs_fullscreen" },
      fragment: { module: m, entryPoint: entry, targets }, ...extra,
    });
    const overlay = (m: GPUShaderModule, l: GPUBindGroupLayout) => dev.createRenderPipeline({
      layout: this.pipelineLayout(l, this.layouts.storage), primitive: { topology: "triangle-list" },
      vertex: { module: m, entryPoint: "vs_main" },
      fragment: { module: m, entryPoint: "fs_main", targets: [{ format, blend: premult }] },
    });
    Object.assign(this.pipes, {
      gridMain: full(grid, "fs_main", [this.layouts.scene], [{ format: HDR, blend: premult }],
        { depthStencil: this.depthGreater(false), multisample: { count: SAMPLES } }),
      gridPre: full(grid, "fs_prepass", [this.layouts.scene], this.prepassTargets,
        { depthStencil: this.prepassDepth("unmarked") }),
      ssao: full(ssao, "fs_ssao", [this.layouts.ssao], [{ format: "r8unorm" }]),
      blur: full(ssao, "fs_blur", [this.layouts.blur], [{ format: "r8unorm" }]),
      composite: full(comp, "fs_composite", [this.layouts.composite], [{ format }]),
      lines: overlay(lines, this.layouts.lines),
      text: overlay(text, this.layouts.text),
    });
    this.ensurePipelines("rigid", "studio");
    this.ensurePipelines("boxes", "studio");
    this.groups.frame = dev.createBindGroup({
      layout: this.layouts.frame, entries: [{ binding: 0, resource: { buffer: this.frameBuf } }],
    });
  }

  private premult: GPUBlendState = {
    color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  };
  private prepassTargets: GPUColorTargetState[] = [{ format: HDR }, { format: "rgba32uint" }];
  private depthGreater = (write = true): GPUDepthStencilState => ({ format: DEPTH, depthWriteEnabled: write, depthCompare: "greater" });
  // Prepass depth carries a stencil (reference 1): geometry marks its pixels,
  // and the ground fills only unmarked ones. The ground is drawn see-through,
  // so it must not hide anything behind it from outlines, SSAO or picking.
  // 32-bit float depth like the other passes when the device has it.
  private get preDepthFormat(): GPUTextureFormat {
    return this.device.features.has("depth32float-stencil8") ? "depth32float-stencil8" : "depth24plus-stencil8";
  }
  private prepassDepth(stencil: "mark" | "unmarked"): GPUDepthStencilState {
    const face: GPUStencilFaceState = stencil === "mark"
      ? { compare: "always", failOp: "keep", depthFailOp: "replace", passOp: "replace" }
      : { compare: "not-equal", failOp: "keep", depthFailOp: "keep", passOp: "keep" };
    return { format: this.preDepthFormat, depthWriteEnabled: true, depthCompare: "greater", stencilFront: face, stencilBack: face };
  }
  private pipelineLayout = (...ls: GPUBindGroupLayout[]) => this.device.createPipelineLayout({ bindGroupLayouts: ls });

  // The pipelines of one kind of geometry in one style (compiled in), made at
  // their first use.
  private ensurePipelines(shape: Shape, style: StyleName) {
    if (this.pipes[`${shape}Main:${style}`]) return;
    const dev = this.device;
    const tri: GPUPrimitiveState = { topology: "triangle-list", cullMode: "none" };
    const oit: GPUColorTargetState[] = [
      { format: HDR, blend: { color: { srcFactor: "one", dstFactor: "one" }, alpha: { srcFactor: "one", dstFactor: "one" } } },
      { format: "r16float", blend: { color: { srcFactor: "zero", dstFactor: "one-minus-src" }, alpha: { srcFactor: "zero", dstFactor: "one-minus-src" } } },
    ];
    const m = dev.createShaderModule({ code: styled(shape, style) });
    const vertex = { module: m, entryPoint: "vs_main" };
    const layout = this.pipelineLayout(this.layouts.scene, this.layouts[shape]);
    const pipe = (pass: string, d: Omit<GPURenderPipelineDescriptor, "layout" | "primitive" | "vertex">, over: Partial<GPURenderPipelineDescriptor> = {}) =>
      (this.pipes[`${shape}${pass}:${style}`] = dev.createRenderPipeline({ layout, primitive: tri, vertex, ...d, ...over }));
    pipe("Main", {
      fragment: { module: m, entryPoint: "fs_main", targets: [{ format: HDR }] },
      depthStencil: this.depthGreater(), multisample: { count: SAMPLES },
    });
    pipe("Pre", {
      fragment: { module: m, entryPoint: "fs_prepass", targets: this.prepassTargets }, depthStencil: this.prepassDepth("mark"),
    });
    if (shape === "points" || shape === "curves") return;
    pipe("Transparent", {
      fragment: { module: m, entryPoint: "fs_transparent", targets: oit },
      depthStencil: this.depthGreater(false), multisample: { count: SAMPLES },
    });
    // Wireframe shading: premultiplied wires over everything, no depth test.
    pipe("Wire", {
      fragment: { module: m, entryPoint: "fs_wire", targets: [{ format: HDR, blend: this.premult }] },
      depthStencil: { format: DEPTH, depthWriteEnabled: false, depthCompare: "always" }, multisample: { count: SAMPLES },
    });
    pipe("Shadow", {
      fragment: { module: m, entryPoint: "fs_shadow", targets: [] },
      depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: "less" },
    }, { layout: this.pipelineLayout(this.layouts.frame, this.layouts[shape]), vertex: { module: m, entryPoint: "vs_shadow" } });
  }

  static async create(canvas: HTMLCanvasElement): Promise<Renderer> {
    if (!window.isSecureContext) {
      throw new Error(`WebGPU needs a secure context, and ${location.origin} is not one. ` +
        "Open the viewer through http://localhost (an SSH tunnel from another machine: " +
        "ssh -L <port>:localhost:<port> <host>), serve it over HTTPS, or allowlist this origin " +
        "in the browser (Firefox: dom.securecontext.allowlist in about:config; Chrome: " +
        "chrome://flags/#unsafely-treat-insecure-origin-as-secure).");
    }
    if (!navigator.gpu) throw new Error("this browser has no WebGPU.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("no WebGPU adapter (is hardware acceleration on?).");
    // Optional: prepass depth + stencil at 32-bit float (else depth24plus-stencil8).
    const requiredFeatures: GPUFeatureName[] = adapter.features.has("depth32float-stencil8") ? ["depth32float-stencil8"] : [];
    const device = await adapter.requestDevice({ requiredFeatures });
    device.lost.then((i) => console.error("WebGPU device lost:", i.message));
    device.addEventListener("uncapturederror", (e) => console.error("WebGPU:", (e as GPUUncapturedErrorEvent).error.message));
    const context = canvas.getContext("webgpu");
    if (!context) throw new Error("could not get a WebGPU canvas context");
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: "opaque" });
    const font = await loadFont(new URL(".", location.href).href);
    return new Renderer(device, context, format, canvas, font);
  }

  private storageBuffer(which: "glyph" | "line", count: number) {
    const floats = which === "glyph" ? GLYPH_FLOATS : 16;
    const b = this.device.createBuffer({ size: count * floats * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const group = this.device.createBindGroup({ layout: this.layouts.storage, entries: [{ binding: 0, resource: { buffer: b } }] });
    if (which === "glyph") {
      this.glyphBuf?.destroy();
      this.glyphCap = count;
      this.glyphGroup = group;
    } else {
      this.lineBuf?.destroy();
      this.lineCap = count;
      this.lineGroup = group;
    }
    return b;
  }

  private buffer(data: ArrayBufferView, usage = GPUBufferUsage.STORAGE) {
    const b = this.device.createBuffer({ size: Math.max(16, align4(data.byteLength)), usage: usage | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
    return b;
  }

  // -- scene --------------------------------------------------------------

  protected newRigid(geo: RigidGeo): RigidGpu {
    const mk = (bytes: number, usage = GPUBufferUsage.STORAGE) =>
      this.device.createBuffer({ size: Math.max(16, bytes), usage: usage | GPUBufferUsage.COPY_DST });
    const S = geo.numSegments;
    const params = mk(PARAMS_SIZE, GPUBufferUsage.UNIFORM), poses = mk(32 * Math.max(S, 1)), segments = mk(8 * S), faces = mk(4 * geo.numFaces);
    const local = new Float32Array((geo.smooth ? 6 : 3) * geo.V); // positions, then normals
    local.set(geo.local);
    if (geo.smooth) local.set(geo.normals(), 3 * geo.V);
    const buffers = [params, poses, segments, this.buffer(geo.offsets), this.buffer(local), this.buffer(geo.vertexBody),
      this.buffer(geo.tris), faces];
    const bind = this.group("rigid", buffers.map((buffer, i) => [i, { buffer }]));
    return { params, poses, segments, faces, buffers, bind };
  }

  protected newBoxes(): BoxesGpu {
    return {
      params: this.device.createBuffer({ size: PARAMS_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      segments: this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
      bind: null, capacity: 0,
    };
  }

  protected uploadPoses(o: RigidObject<RigidGpu>) {
    this.device.queue.writeBuffer(o.gpu.poses, 0, o.poseData as Float32Array<ArrayBuffer>);
  }

  protected uploadBoxes(o: BoxObject<BoxesGpu>) {
    const g = o.gpu, n = o.geo.boxes, dev = this.device;
    if (g.capacity < n || !g.pos) {
      for (const b of [g.pos, g.colors, g.tris, g.faces]) b?.destroy();
      const cap = Math.max(4, n);
      const mk = (bytes: number) => dev.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      g.pos = mk(cap * 96);
      g.colors = mk(cap * 32);
      g.tris = mk(cap * 144);
      g.faces = mk(cap * 48);
      g.capacity = cap;
      g.bind = this.group("boxes", [g.params, g.pos, g.colors, g.tris, g.faces, g.segments].map((buffer, i) => [i, { buffer }]));
    }
    if (!n) return;
    const colors = new Uint32Array(8 * n); // per vertex
    for (let b = 0; b < n; b++) colors.fill(o.colors[b], 8 * b, 8 * b + 8);
    dev.queue.writeBuffer(g.pos!, 0, o.geo.pos);
    dev.queue.writeBuffer(g.colors!, 0, colors);
    dev.queue.writeBuffer(g.tris!, 0, o.geo.tris);
  }

  protected newMesh(geo: SurfaceGeo): MeshGpu {
    const { V, T, instances: I, tris } = geo;
    // As the native viewer's merged mesh of all instances.
    const triangles = new Uint32Array(3 * T * I).map((_, i) => tris[i % (3 * T)] + V * Math.floor(i / (3 * T)));
    const faceSegment = new Uint32Array(T * I).map((_, f) => Math.floor(f / T));
    const N = V * I, around = new Uint32Array(N + 1 + 3 * T * I); // faces around each vertex (CSR)
    if (geo.smooth) {
      for (const v of triangles) around[v + 1]++;
      around[0] = N + 1;
      for (let v = 0; v < N; v++) around[v + 1] += around[v];
      const at = around.slice(0, N);
      triangles.forEach((v, i) => (around[at[v]++] = Math.floor(i / 3)));
    }
    const mk = (bytes: number, usage = GPUBufferUsage.STORAGE) =>
      this.device.createBuffer({ size: Math.max(16, bytes), usage: usage | GPUBufferUsage.COPY_DST });
    const params = mk(MESH_SIZE, GPUBufferUsage.UNIFORM), positions = mk(12 * N), segments = mk(16 * I);
    const values = mk(geo.values?.info.on === "vertex" ? 4 * N : 0), faces = mk(8 * T * I);
    const uvs = this.buffer(new Uint32Array(1));
    const buffers = [params, positions, this.buffer(triangles), this.buffer(faceSegment), segments, values, faces,
      this.buffer(geo.smooth ? around : new Uint32Array(1)), uvs];
    const bind = this.group("mesh", [...buffers.slice(0, 8).map((buffer, i): [number, GPUBindingResource] => [i, { buffer }]),
      [8, this.dummy], [9, this.samplers.clamp], [10, { buffer: uvs }], [11, this.dummy]]);
    return { params, positions, segments, values, faces, buffers, bind, faceInfo: new Uint32Array(2 * T * I) };
  }

  protected uploadMesh(o: MeshObject<MeshGpu>, vertices: boolean, values: boolean) {
    const { queue } = this.device, g = o.gpu, v = o.geo.values;
    if (vertices) queue.writeBuffer(g.positions, 0, o.geo.pos as Float32Array<ArrayBuffer>);
    if (!values || !v?.data) return;
    if (v.info.on === "vertex") return queue.writeBuffer(g.values, 0, v.data as Float32Array<ArrayBuffer>);
    const bits = new Uint32Array(v.data.buffer, v.data.byteOffset, v.data.length);
    for (let f = 0; f < bits.length; f++) g.faceInfo[2 * f] = bits[f];
    queue.writeBuffer(g.faces, 0, g.faceInfo);
  }

  protected newPoints(): ItemsGpu {
    return {
      params: this.device.createBuffer({ size: ITEMS_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      buffers: [], bind: null,
    };
  }

  protected newCurves(): ItemsGpu {
    return this.newPoints();
  }

  protected uploadItems(o: Items<Gpu>) {
    const g = o.gpu, values = o.geo.values?.data, none = new Float32Array(1);
    let data: (Float32Array | Uint32Array)[];
    if (o.kind === "points") {
      const p = new Float32Array(4 * o.geo.count);
      for (let i = 0; i < o.geo.count; i++) p.set([...o.geo.point(i), o.geo.hidden[i] ? 1e-30 : o.geo.radius(i)], 4 * i);
      data = [p, values ?? none];
    } else {
      const onNodes = o.geo.values?.info.on === "vertex";
      data = [o.geo.nodes, o.geo.edges, (onNodes && values) || none, (!onNodes && values) || none];
    }
    if (g.bind && data.every((d, i) => g.buffers[i].size >= d.byteLength))
      return data.forEach((d, i) => this.device.queue.writeBuffer(g.buffers[i], 0, d as Float32Array<ArrayBuffer>));
    for (const b of g.buffers) b.destroy();
    g.buffers = data.map((d) => this.buffer(d));
    g.bind = this.group(o.kind, [g.params, ...g.buffers].map((buffer, i) => [i, { buffer }]));
  }

  protected uploadSegments(o: Surface<Gpu>, segments: Uint32Array) {
    let data = segments;
    if (o.kind === "mesh") { // SegmentInfo
      data = new Uint32Array(2 * segments.length);
      for (let s = 0; s < segments.length / 2; s++) data.set(segments.subarray(2 * s, 2 * s + 2), 4 * s);
    }
    this.device.queue.writeBuffer(o.gpu.segments, 0, data as Uint32Array<ArrayBuffer>);
  }

  protected uploadFaces(o: Surface<Gpu>, faces: Uint32Array) {
    let data = faces;
    if (o.kind === "mesh") {
      data = o.gpu.faceInfo;
      for (let f = 0; f < faces.length; f++) data[2 * f + 1] = faces[f];
    }
    if (faces.length) this.device.queue.writeBuffer(o.gpu.faces!, 0, data as Uint32Array<ArrayBuffer>);
  }

  protected free(o: DrawnObject<Gpu>) {
    const g = o.gpu;
    g.params.destroy();
    for (const b of "buffers" in g ? g.buffers : [g.segments, g.pos, g.colors, g.tris, g.faces]) b?.destroy();
  }

  // -- targets and style resources ------------------------------------------

  private ensureTargets() {
    if (!this.resize() && this.t.resolved) return;
    const [w, h] = this.size;
    for (const k of Object.keys(this.t)) if (k !== "shadow") this.t[k].destroy();
    const RA = GPUTextureUsage.RENDER_ATTACHMENT, TB = GPUTextureUsage.TEXTURE_BINDING;
    const make = (name: string, format: GPUTextureFormat, usage: number, sampleCount = 1) =>
      (this.t[name] = this.device.createTexture({ size: [w, h], format, usage, sampleCount }));
    make("msaaColor", HDR, RA, SAMPLES);
    make("msaaDepth", DEPTH, RA, SAMPLES);
    make("resolved", HDR, RA | TB);
    make("oitAccumMsaa", HDR, RA, SAMPLES);
    make("oitRevealMsaa", "r16float", RA, SAMPLES);
    make("accum", HDR, RA | TB);
    make("reveal", "r16float", RA | TB);
    make("preDepth", this.preDepthFormat, RA | TB);
    make("preNormal", HDR, RA | TB);
    make("preIds", "rgba32uint", RA | TB | GPUTextureUsage.COPY_SRC);
    make("aoRaw", "r8unorm", RA | TB);
    make("ao", "r8unorm", RA | TB);
    // Shaders sample only the prepass depth; its stencil is pass-local.
    const v = (n: string) => this.t[n].createView(n === "preDepth" ? { aspect: "depth-only" } : {});
    const fb = { buffer: this.frameBuf };
    this.groups.ssao = this.group("ssao", [[0, fb], [1, v("preDepth")], [2, v("preNormal")]]);
    this.groups.blur = this.group("blur", [[0, fb], [1, v("preDepth")], [3, v("aoRaw")]]);
    this.groups.composite = this.group("composite", [[0, fb], [1, v("resolved")], [2, v("preIds")], [3, v("preDepth")],
      [4, v("preNormal")], [5, v("accum")], [6, v("reveal")]]);
    this.groups.lines = this.group("lines", [[0, fb], [1, v("preDepth")]]);
    this.groups.text = this.group("text", [[0, fb], [1, v("preDepth")], [2, this.fontView], [3, this.samplers.clamp]]);
    this.rebuildSceneGroup();
  }

  private group(layout: string, entries: [number, GPUBindingResource][]) {
    return this.device.createBindGroup({
      layout: this.layouts[layout], entries: entries.map(([binding, resource]) => ({ binding, resource })),
    });
  }

  private rebuildSceneGroup() {
    if (!this.t.ao) return;
    this.groups.scene = this.group("scene", [[0, { buffer: this.frameBuf }], [1, this.samplers.clamp], [2, this.colormaps],
      [3, this.matcapTex.createView()], [4, this.env?.view ?? this.dummy], [5, this.shadowView],
      [6, this.samplers.shadow], [7, this.t.ao.createView()], [8, this.samplers.repeat]]);
  }

  // Style pipelines, matcap picture and environment for the current settings.
  private ensureStyle() {
    const s = this.settings;
    let rebind = false;
    for (const o of this.objects.values()) if (o.kind !== "labels") this.ensurePipelines(o.kind, s.style);
    if (s.style === "matcap" && this.matcapBuilt !== s.matcap) {
      this.device.queue.writeTexture({ texture: this.matcapTex }, makeMatcap(s.matcap, 256), { bytesPerRow: 1024 }, [256, 256]);
      this.matcapBuilt = s.matcap;
    }
    if (s.style === "pbr" && this.envBuilt !== s.environment) {
      this.env?.texture.destroy();
      this.env = buildEnvironment(this.device, makeEnvironment(s.environment));
      this.envBuilt = s.environment;
      rebind = true;
    }
    if (rebind) this.rebuildSceneGroup();
  }

  // -- frame uniforms -----------------------------------------------------

  private writeFrame() {
    fillFrame(this.frame, {
      camera: this.camera, settings: this.settings, size: this.size, bounds: this.bounds(), env: this.env,
    });
    this.device.queue.writeBuffer(this.frameBuf, 0, this.frame);
  }

  // Per-object uniforms (flags: cut by the slice plane, smooth normals, points
  // or curves selected as a whole; material).
  private writeObjectParams() {
    const cut = this.settings.slice.enabled;
    for (const o of this.objects.values()) {
      if (o.kind === "labels") continue;
      const d = this.displayOf(o.name);
      const flags = cut && d.sliced ? 2 : 0, opacity = Math.min(Math.max(d.opacity, 0), 1);
      const data = new ArrayBuffer(o.kind === "mesh" ? MESH_SIZE : isItems(o) ? ITEMS_SIZE : PARAMS_SIZE);
      const u = new Uint32Array(data), fl = new Float32Array(data);
      if (o.kind === "mesh") {
        const c = this.coloring(o);
        for (let k = 0; k < 4; k++) fl[5 * k] = 1; // model
        fl.set([...o.color.map(srgbToLinear), opacity], 16);
        u.set([c.mode, c.row, flags | (o.geo.smooth ? 4 : 0), o.id], 20);
        fl.set([...c.range, 0, 0, d.metallic, d.roughness, 1, 0], 24);
      } else if (isItems(o)) {
        const c = this.coloring(o);
        fl.set([...o.color.map(srgbToLinear), 1, d.metallic, d.roughness, 0, 0, o.kind === "points" ? o.geo.defaultRadius : o.geo.radius]);
        u.set([c.mode, o.id, flags | (this.wholeSelected(o) ? 8 : 0)], 9);
        fl.set(c.range, 12);
        u[14] = c.row;
      } else {
        u.set(o.kind === "rigid" ? [o.geo.B, o.id, flags | (o.geo.smooth ? 4 : 0), o.geo.T] : [o.id, flags, 0, 0]);
        fl.set([d.metallic, d.roughness, opacity, 0], 4);
      }
      this.device.queue.writeBuffer(o.gpu.params, 0, data);
    }
  }

  // -- drawing ------------------------------------------------------------

  private drawGeometry(pass: GPURenderPassEncoder, which: "Main" | "Pre" | "Shadow" | "Transparent" | "Wire") {
    // In wireframe shading every mesh is drawn (and pickable) as wires.
    const all = which === "Wire" || (which === "Pre" && this.wireMode);
    const wantSeeThrough = which === "Transparent";
    for (const o of this.objects.values()) {
      if (o.kind === "labels" || isItems(o) || !this.shown(o.name)) continue;
      if ((!all && this.transparent(o) !== wantSeeThrough) || !o.gpu.bind || !o.geo.numFaces) continue;
      if (o.kind === "mesh" && !o.geo.ready) continue;
      pass.setPipeline(this.pipes[`${o.kind}${which}:${this.settings.style}`]);
      pass.setBindGroup(1, o.gpu.bind);
      if (o.kind === "rigid") pass.draw(3 * o.geo.T, o.geo.instances);
      else pass.draw(3 * o.geo.numFaces);
    }
  }

  // Points and curves (renderer.cpp draw_items).
  private drawItems(pass: GPURenderPassEncoder, which: "Main" | "Pre") {
    for (const o of this.objects.values()) {
      if (o.kind === "labels" || !isItems(o) || !this.shown(o.name) || !o.gpu.bind) continue;
      const [first, n] = o.kind === "points" ? [0, o.geo.count] : o.geo.shown();
      if (!n) continue;
      pass.setPipeline(this.pipes[`${o.kind}${which}:${this.settings.style}`]);
      pass.setBindGroup(1, o.gpu.bind);
      pass.draw(o.kind === "points" ? 6 : 36, n, 0, first);
    }
  }

  render() {
    this.ensureTargets();
    this.ensureStyle();
    this.writeFrame();
    this.writeObjectParams();
    this.syncFlags();
    const S = this.settings;
    const wire = this.wireMode;
    const { lines, glyphs } = this.overlays();
    const nGlyphs = glyphs.length / GLYPH_FLOATS, nLines = lines.length / 16;
    if (nGlyphs > this.glyphCap) this.glyphBuf = this.storageBuffer("glyph", Math.max(nGlyphs, 2 * this.glyphCap));
    if (nGlyphs) this.device.queue.writeBuffer(this.glyphBuf, 0, glyphs as Float32Array<ArrayBuffer>);
    if (nLines > this.lineCap) this.lineBuf = this.storageBuffer("line", Math.max(nLines, 2 * this.lineCap));
    if (nLines) this.device.queue.writeBuffer(this.lineBuf, 0, lines as Float32Array<ArrayBuffer>);
    const seeThrough = !wire && [...this.objects.values()].some((o) => o.kind !== "labels" && this.shown(o.name) && this.transparent(o));
    const ground = S.grid || S.groundShadow;

    const dev = this.device;
    const enc = dev.createCommandEncoder();
    const view = (n: string) => this.t[n].createView();
    const color = (v: GPUTextureView, clear: number[], resolveTarget?: GPUTextureView): GPURenderPassColorAttachment => ({
      view: v, resolveTarget, loadOp: "clear", storeOp: resolveTarget ? "discard" : "store",
      clearValue: { r: clear[0], g: clear[1], b: clear[2], a: clear[3] },
    });
    const clearOnly = (target: string, value: number) =>
      enc.beginRenderPass({ colorAttachments: [color(view(target), [value, value, value, 1])] }).end();
    // 1. Sun shadow map (opaque meshes).
    let pass = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: this.shadowView, depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 1 },
    });
    if (S.shadows && !wire) {
      pass.setBindGroup(0, this.groups.frame);
      this.drawGeometry(pass, "Shadow");
    }
    pass.end();
    // 2. Prepass: depth, normals, ids (+ the ground); see-through meshes take
    //    no part (in wireframe shading, every mesh does).
    pass = enc.beginRenderPass({
      colorAttachments: [color(view("preNormal"), [0, 0, 0, 0]), color(view("preIds"), [0, 0, 0, 0])],
      depthStencilAttachment: {
        view: view("preDepth"), depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 0,
        stencilLoadOp: "clear", stencilStoreOp: "discard", stencilClearValue: 0,
      },
    });
    pass.setBindGroup(0, this.groups.scene);
    pass.setStencilReference(1);
    this.drawGeometry(pass, "Pre");
    this.drawItems(pass, "Pre");
    if (ground) {
      pass.setPipeline(this.pipes.gridPre);
      pass.draw(3);
    }
    pass.end();
    // 3. Ambient occlusion.
    if (S.ssao && S.aoStrength > 0 && !wire) {
      for (const [target, pipe] of [["aoRaw", "ssao"], ["ao", "blur"]]) {
        pass = enc.beginRenderPass({ colorAttachments: [color(view(target), [1, 1, 1, 1])] });
        pass.setPipeline(this.pipes[pipe]);
        pass.setBindGroup(0, this.groups[pipe]);
        pass.draw(3);
        pass.end();
      }
    } else clearOnly("ao", 1);
    // 4. Main color pass (4x MSAA): opaque meshes, points and curves, then the
    //    grid over the ground; in wireframe shading (X-ray) the grid first,
    //    then wires over everything.
    pass = enc.beginRenderPass({
      colorAttachments: [color(view("msaaColor"), [0, 0, 0, 0], view("resolved"))],
      depthStencilAttachment: {
        view: view("msaaDepth"), depthLoadOp: "clear", depthStoreOp: seeThrough ? "store" : "discard", depthClearValue: 0,
      },
    });
    pass.setBindGroup(0, this.groups.scene);
    if (wire) {
      if (ground) {
        pass.setPipeline(this.pipes.gridMain);
        pass.draw(3);
      }
      this.drawItems(pass, "Main");
      this.drawGeometry(pass, "Wire");
    } else {
      this.drawGeometry(pass, "Main");
      this.drawItems(pass, "Main");
      if (ground) {
        pass.setPipeline(this.pipes.gridMain);
        pass.draw(3);
      }
    }
    pass.end();
    // 5. See-through meshes: weighted blended OIT against the opaque depth.
    if (seeThrough) {
      pass = enc.beginRenderPass({
        colorAttachments: [color(view("oitAccumMsaa"), [0, 0, 0, 0], view("accum")),
          color(view("oitRevealMsaa"), [1, 1, 1, 1], view("reveal"))],
        depthStencilAttachment: { view: view("msaaDepth"), depthLoadOp: "load", depthStoreOp: "discard" },
      });
      pass.setBindGroup(0, this.groups.scene);
      this.drawGeometry(pass, "Transparent");
      pass.end();
    } else clearOnly("reveal", 1);
    // 6. Composite, then overlay lines and text labels.
    pass = enc.beginRenderPass({
      colorAttachments: [color(this.context.getCurrentTexture().createView(), [0, 0, 0, 1])],
    });
    pass.setPipeline(this.pipes.composite);
    pass.setBindGroup(0, this.groups.composite);
    pass.draw(3);
    if (nLines) {
      pass.setPipeline(this.pipes.lines);
      pass.setBindGroup(0, this.groups.lines);
      pass.setBindGroup(1, this.lineGroup);
      pass.draw(6, nLines);
    }
    if (nGlyphs) {
      pass.setPipeline(this.pipes.text);
      pass.setBindGroup(0, this.groups.text);
      pass.setBindGroup(1, this.glyphGroup);
      pass.draw(6, nGlyphs);
    }
    pass.end();
    dev.queue.submit([enc.finish()]);
  }

  async readIds(x0: number, y0: number, w: number, h: number): Promise<IdPixel[]> {
    const out: IdPixel[] = Array.from({ length: w * h }, () => ({ object: 0, element: 0, segment: 0, flags: 0 }));
    const [W, H] = this.size;
    const cx0 = Math.max(x0, 0), cy0 = Math.max(y0, 0);
    const cx1 = Math.min(x0 + w, W), cy1 = Math.min(y0 + h, H);
    if (cx1 <= cx0 || cy1 <= cy0 || !this.t.preIds) return out;
    const cw = cx1 - cx0, ch = cy1 - cy0;
    const bytesPerRow = Math.ceil((cw * 16) / 256) * 256;
    const buf = this.device.createBuffer({ size: bytesPerRow * ch, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.t.preIds, origin: [cx0, cy0] }, { buffer: buf, bytesPerRow }, [cw, ch]);
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const ids = new Uint32Array(buf.getMappedRange());
    for (let y = 0; y < ch; y++)
      for (let x = 0; x < cw; x++) {
        const i = (y * bytesPerRow) / 4 + 4 * x;
        out[(y + cy0 - y0) * w + (x + cx0 - x0)] = { object: ids[i], element: ids[i + 1], segment: ids[i + 2], flags: ids[i + 3] };
      }
    buf.unmap();
    buf.destroy();
    return out;
  }
}

function align4(n: number) {
  return (n + 3) & ~3;
}
