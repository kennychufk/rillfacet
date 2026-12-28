// Lighting inputs of the MatCap and Environment PBR styles on WebGL2
// (../environment.ts makes them; ../prefilter.ts is the WebGPU counterpart).
// Apart from renderer.ts so that embedded viewers, which only draw the Studio
// style, do not carry it.
import fullscreenVert from "./shaders/fullscreen.vert.glsl";
import prefilterFrag from "./shaders/prefilter.frag.glsl";
import { environmentSource, makeEnvironment, makeMatcap } from "../environment";
import { type Vec3 } from "../math";
import { type Context, finishProgram, framebuffer, startProgram, texture } from "./context";

export interface GLEnvironment { tex: WebGLTexture; mips: number; sh: Float32Array; sunDir: Vec3 }

export class Looks {
  private matcapNow: { preset: number; tex: WebGLTexture } | null = null;
  private envNow: { preset: number; env: GLEnvironment } | null = null;

  constructor(private ctx: Context) {}

  matcap(preset: number): WebGLTexture {
    if (this.matcapNow?.preset !== preset) {
      const { gl } = this.ctx;
      if (this.matcapNow) gl.deleteTexture(this.matcapNow.tex);
      const tex = texture(gl, gl.SRGB8_ALPHA8, 256, 256, gl.LINEAR);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 256, gl.RGBA, gl.UNSIGNED_BYTE, makeMatcap(preset, 256));
      this.matcapNow = { preset, tex };
    }
    return this.matcapNow.tex;
  }

  environment(preset: number): GLEnvironment {
    if (this.envNow?.preset !== preset) {
      if (this.envNow) this.ctx.gl.deleteTexture(this.envNow.env.tex);
      this.envNow = { preset, env: this.build(preset) };
    }
    return this.envNow.env;
  }

  // Mip k holds the reflection for roughness (k / (mips - 1))^2.
  private build(preset: number): GLEnvironment {
    const { gl } = this.ctx;
    const { width: w, height: h, sh, levels, sunDir } = environmentSource(makeEnvironment(preset));
    const mips = levels.length;
    const chain = () => {
      const t = texture(gl, gl.RGBA16F, w, h, gl.LINEAR, mips);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      return t;
    };
    const src = chain();
    levels.forEach((half, m) => gl.texSubImage2D(gl.TEXTURE_2D, m, 0, 0, w >> m, h >> m, gl.RGBA, gl.HALF_FLOAT, half));
    const tex = chain();
    const p = finishProgram(this.ctx, startProgram(this.ctx, { vert: fullscreenVert, frag: prefilterFrag }), "prefilter");
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindTexture(gl.TEXTURE_2D, src);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    for (let m = 0; m < mips; m++) {
      const fb = framebuffer(gl, [tex], undefined, m);
      const t = mips > 1 ? m / (mips - 1) : 0;
      gl.viewport(0, 0, w >> m, h >> m);
      gl.uniform4f(p.uniforms.params, t * t, mips, w, 0);
      gl.uniform2f(p.uniforms.size, w >> m, h >> m);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.deleteFramebuffer(fb);
    }
    gl.deleteVertexArray(vao);
    gl.deleteProgram(p.program);
    gl.deleteTexture(src);
    return { tex, mips, sh, sunDir };
  }
}
