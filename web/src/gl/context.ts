// WebGL2 helpers: the context with what the renderer needs, programs (compiled
// in parallel where the driver can), textures and framebuffers.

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

// A linked program. Its samplers have fixed texture units.
export interface Program {
  program: WebGLProgram;
  uniforms: Record<string, WebGLUniformLocation>;
  units: Record<string, number>; // of each sampler
}

export interface ProgramSource { vert: string; frag: string; defines?: string[] }
export interface ProgramJob { program: WebGLProgram; shaders: WebGLShader[] }

// Starts compiling; the driver may do it in parallel until finishProgram().
export function startProgram({ gl, zeroToOne }: Context, s: ProgramSource): ProgramJob {
  const defines = [...(s.defines ?? []), ...(zeroToOne ? ["CLIP_ZO"] : [])];
  const head = `#version 300 es\n${defines.map((d) => `#define ${d}\n`).join("")}`;
  const program = gl.createProgram()!;
  const shaders = ([[gl.VERTEX_SHADER, s.vert], [gl.FRAGMENT_SHADER, s.frag]] as const).map(([type, src]) => {
    const x = gl.createShader(type)!;
    gl.shaderSource(x, head + src);
    gl.compileShader(x);
    gl.attachShader(program, x);
    return x;
  });
  gl.linkProgram(program);
  return { program, shaders };
}

// Resolves when finishProgram() will not block (where the driver can tell).
export async function compiled({ gl }: Context, { program }: ProgramJob) {
  const parallel = gl.getExtension("KHR_parallel_shader_compile");
  while (parallel && !gl.isContextLost() && !gl.getProgramParameter(program, parallel.COMPLETION_STATUS_KHR))
    await new Promise((r) => setTimeout(r, 4));
}

export function finishProgram({ gl }: Context, { program, shaders }: ProgramJob, name: string): Program {
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = shaders.map((x) => gl.getShaderInfoLog(x)).join("\n") + gl.getProgramInfoLog(program);
    throw new Error(gl.isContextLost() ? "WebGL context lost" : `shader ${name}: ${log}`);
  }
  for (const x of shaders) gl.deleteShader(x);
  gl.useProgram(program);
  const block = gl.getUniformBlockIndex(program, "Frame");
  if (block !== gl.INVALID_INDEX) gl.uniformBlockBinding(program, block, 0);
  const out: Program = { program, uniforms: {}, units: {} };
  const samplers: number[] = [gl.SAMPLER_2D, gl.SAMPLER_2D_SHADOW, gl.UNSIGNED_INT_SAMPLER_2D];
  for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i++) {
    const { name: u, type } = gl.getActiveUniform(program, i)!;
    const at = gl.getUniformLocation(program, u);
    if (!at) continue; // in the Frame block
    out.uniforms[u] = at;
    if (samplers.includes(type)) gl.uniform1i(at, (out.units[u] = Object.keys(out.units).length));
  }
  return out;
}

export function texture(gl: WebGL2RenderingContext, format: number, w: number, h: number, filter: number = gl.NEAREST,
  levels = 1): WebGLTexture {
  const max = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
  if (w > max || h > max) throw new Error(`the scene needs a ${w} x ${h} texture; WebGL allows ${max} here`);
  const t = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texStorage2D(gl.TEXTURE_2D, levels, format, w, h);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, levels > 1 ? gl.LINEAR_MIPMAP_LINEAR : filter);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
  return t;
}

// A framebuffer over textures (or MSAA renderbuffers), color attachments in order.
export function framebuffer(gl: WebGL2RenderingContext, color: (WebGLTexture | WebGLRenderbuffer)[],
  depth?: { attachment: number; target: WebGLTexture | WebGLRenderbuffer }, level = 0): WebGLFramebuffer {
  const fb = gl.createFramebuffer()!;
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  const attach = (at: number, x: WebGLTexture | WebGLRenderbuffer) => {
    if (x instanceof WebGLRenderbuffer) gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, x);
    else gl.framebufferTexture2D(gl.FRAMEBUFFER, at, gl.TEXTURE_2D, x, level);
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
