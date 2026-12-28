// WebGL2 helpers: the context with what the renderer needs, programs that
// compile without blocking the page, textures and framebuffers.

export class Unsupported extends Error {}

export interface Context {
  gl: WebGL2RenderingContext;
  zeroToOne: boolean; // clip z is 0..w, as in WebGPU (EXT_clip_control)
  samples: number; // MSAA of the HDR target
}

export function createContext(canvas: HTMLCanvasElement): Context {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, powerPreference: "high-performance" });
  if (!gl) throw new Unsupported("WebGL2 is not available in this browser");
  // Either makes RGBA16F renderable; phones often have only the second.
  if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float"))
    throw new Unsupported("this GPU cannot render to half-float textures");
  const clip = gl.getExtension("EXT_clip_control");
  if (clip) clip.clipControlEXT(clip.LOWER_LEFT_EXT, clip.ZERO_TO_ONE_EXT);
  const counts = gl.getInternalformatParameter(gl.RENDERBUFFER, gl.RGBA16F, gl.SAMPLES) as Int32Array;
  return { gl, zeroToOne: !!clip, samples: Math.min(4, counts?.[0] ?? 0) };
}

// A linked program; samplers get fixed texture units in the order of `samplers`.
export interface Program { program: WebGLProgram; uniforms: Record<string, WebGLUniformLocation | null> }

export interface ProgramSource { vert: string; frag: string; defines?: string[]; samplers?: string[]; uniforms?: string[] }

// Compiles all programs at once (in parallel where the driver can) and
// resolves when they are ready.
export async function buildPrograms<K extends string>(ctx: Context, sources: Record<K, ProgramSource>): Promise<Record<K, Program>> {
  const { gl } = ctx;
  const compile = (type: number, src: string, defines: string[]) => {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, `#version 300 es\n${defines.map((d) => `#define ${d}\n`).join("")}${src}`);
    gl.compileShader(s);
    return s;
  };
  const jobs = (Object.entries(sources) as [K, ProgramSource][]).map(([name, s]) => {
    const defines = [...(s.defines ?? []), ...(ctx.zeroToOne ? ["CLIP_ZO"] : [])];
    const program = gl.createProgram()!;
    const shaders = [compile(gl.VERTEX_SHADER, s.vert, defines), compile(gl.FRAGMENT_SHADER, s.frag, defines)];
    for (const x of shaders) gl.attachShader(program, x);
    gl.linkProgram(program);
    return { name, s, program, shaders };
  });
  const parallel = gl.getExtension("KHR_parallel_shader_compile");
  const out = {} as Record<K, Program>;
  for (const { name, s, program, shaders } of jobs) {
    while (parallel && !gl.isContextLost() && !gl.getProgramParameter(program, parallel.COMPLETION_STATUS_KHR))
      await new Promise((r) => setTimeout(r, 4));
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = shaders.map((x) => gl.getShaderInfoLog(x)).join("\n") + gl.getProgramInfoLog(program);
      throw new Error(gl.isContextLost() ? "WebGL context lost" : `shader ${name}: ${log}`);
    }
    for (const x of shaders) gl.deleteShader(x);
    gl.useProgram(program);
    const block = gl.getUniformBlockIndex(program, "Frame");
    if (block !== gl.INVALID_INDEX) gl.uniformBlockBinding(program, block, 0);
    (s.samplers ?? []).forEach((u, i) => gl.uniform1i(gl.getUniformLocation(program, u), i));
    out[name] = {
      program, uniforms: Object.fromEntries((s.uniforms ?? []).map((u) => [u, gl.getUniformLocation(program, u)])),
    };
  }
  return out;
}

export function texture(gl: WebGL2RenderingContext, format: number, w: number, h: number, filter: number = gl.NEAREST): WebGLTexture {
  const t = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texStorage2D(gl.TEXTURE_2D, 1, format, w, h);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, filter);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
  return t;
}

// A framebuffer over textures (or MSAA renderbuffers), color attachments in order.
export function framebuffer(gl: WebGL2RenderingContext, color: (WebGLTexture | WebGLRenderbuffer)[],
  depth?: { attachment: number; target: WebGLTexture | WebGLRenderbuffer }): WebGLFramebuffer {
  const fb = gl.createFramebuffer()!;
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  const attach = (at: number, x: WebGLTexture | WebGLRenderbuffer) => {
    if (x instanceof WebGLRenderbuffer) gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, x);
    else gl.framebufferTexture2D(gl.FRAMEBUFFER, at, gl.TEXTURE_2D, x, 0);
  };
  color.forEach((x, i) => attach(gl.COLOR_ATTACHMENT0 + i, x));
  if (depth) attach(depth.attachment, depth.target);
  gl.drawBuffers(color.length ? color.map((_, i) => gl.COLOR_ATTACHMENT0 + i) : [gl.NONE]);
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  if (status !== gl.FRAMEBUFFER_COMPLETE && !gl.isContextLost())
    throw new Unsupported(`framebuffer incomplete (0x${status.toString(16)})`);
  return fb;
}

export function renderbuffer(gl: WebGL2RenderingContext, samples: number, format: number, w: number, h: number): WebGLRenderbuffer {
  const r = gl.createRenderbuffer()!;
  gl.bindRenderbuffer(gl.RENDERBUFFER, r);
  gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, format, w, h);
  return r;
}
