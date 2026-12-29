// WGSL and GLSL (src/gl/shaders) sources, includes resolved at build time, and
// the native colormaps (vite.config.ts).
declare module "*.wgsl" {
  const src: string;
  export default src;
}
declare module "*.glsl" {
  const src: string;
  export default src;
}
declare module "virtual:colormaps" {
  export const names: string[];
  export const nodes: string; // base64: 86 RGB entries per map
}
