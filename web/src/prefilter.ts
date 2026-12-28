// The WebGPU environment of the Environment PBR style (EnvironmentMap::build in
// src/rillfacet/environment.cpp): the native env_prefilter.wgsl GGX prefilter,
// unchanged, over environment.ts's mip chain.
import prefilterSrc from "./shaders/native_env_prefilter.wgsl";
import { type EnvironmentImage, environmentSource } from "./environment";
import { type Vec3 } from "./math";

export interface GpuEnvironment { view: GPUTextureView; texture: GPUTexture; mips: number; sh: Float32Array; sunDir: Vec3 }

// Mip k holds the reflection for roughness (k / (mips - 1))^2.
export function buildEnvironment(device: GPUDevice, img: EnvironmentImage): GpuEnvironment {
  const { width: w, height: h, sh, levels } = environmentSource(img);
  const mips = levels.length;
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const src = device.createTexture({ size: [w, h], format: "rgba16float", usage, mipLevelCount: mips });
  levels.forEach((half, m) => device.queue.writeTexture({ texture: src, mipLevel: m }, half,
    { bytesPerRow: (w >> m) * 8, rowsPerImage: h >> m }, [w >> m, h >> m]));
  const dst = device.createTexture({
    size: [w, h], format: "rgba16float", mipLevelCount: mips,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
  });
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
    ],
  });
  const pipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module: device.createShaderModule({ code: prefilterSrc }), entryPoint: "main" },
  });
  const sampler = device.createSampler({
    addressModeU: "repeat", addressModeV: "clamp-to-edge", magFilter: "linear", minFilter: "linear", mipmapFilter: "linear",
  });
  const srcView = src.createView();
  const enc = device.createCommandEncoder();
  const temp: GPUBuffer[] = [];
  for (let m = 0; m < mips; m++) {
    const t = mips > 1 ? m / (mips - 1) : 0;
    const ubo = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ubo, 0, new Float32Array([t * t, mips, w, 0]));
    temp.push(ubo);
    const group = device.createBindGroup({
      layout, entries: [{ binding: 0, resource: { buffer: ubo } }, { binding: 1, resource: srcView },
        { binding: 2, resource: sampler }, { binding: 3, resource: dst.createView({ baseMipLevel: m, mipLevelCount: 1 }) }],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil((w >> m) / 8), Math.ceil((h >> m) / 8));
    pass.end();
  }
  device.queue.submit([enc.finish()]);
  device.queue.onSubmittedWorkDone().then(() => {
    src.destroy();
    for (const b of temp) b.destroy();
  });
  return { view: dst.createView(), texture: dst, mips, sh, sunDir: img.sunDir };
}
