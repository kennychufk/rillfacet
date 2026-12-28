// GLSL port of shaders/common/frame.wgsl: per-frame constants shared by every
// pass, filled by fillFrame() (src/frame.ts). The WGSL is the reference:
// change it first, then this.
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
precision highp sampler2DShadow;

layout(std140) uniform Frame {
  mat4 view;
  mat4 proj;
  mat4 view_proj;
  mat4 inv_view_proj;
  mat4 inv_proj;
  mat4 inv_view;
  mat4 light_view_proj;
  vec4 camera_pos;
  vec4 viewport;
  vec4 sun_dir;
  vec4 bg_top;
  vec4 bg_bottom;
  vec4 grid_minor;
  vec4 grid_major;
  vec4 grid_params;
  vec4 grid_plane;
  vec4 axis_u;
  vec4 axis_v;
  vec4 wire;
  vec4 wire_mode;
  vec4 select_color;
  vec4 active_color;
  vec4 outline_color;
  vec4 style;
  vec4 style2;
  vec4 env;
  vec4 ao;
  vec4 post;
  vec4 slice;
  vec4 sh[9];
} frame;

const float PI = 3.14159265358979;
const uint GROUND_ID = 0xffffffffu;

// The matrices are WebGPU's (clip z in 0..w). With EXT_clip_control the
// context takes them as they are (CLIP_ZO); otherwise z is remapped to -w..w.
// Window depth, gl_FragCoord.z and gl_FragDepth equal WebGPU's either way.
// Framebuffers are bottom-up here: a WGSL pixel y is height - y.
vec4 to_clip(vec4 p) {
#ifdef CLIP_ZO
  return p;
#else
  return vec4(p.xy, 2.0 * p.z - p.w, p.w);
#endif
}

vec3 srgb_to_linear(vec3 c) {
  return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThanEqual(c, vec3(0.04045)));
}

vec3 linear_to_srgb(vec3 c) {
  vec3 x = clamp(c, 0.0, 1.0);
  return mix(1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055, x * 12.92, lessThanEqual(x, vec3(0.0031308)));
}

vec3 unpack_srgb(uint c) {
  return srgb_to_linear(vec3(uvec3(c, c >> 8u, c >> 16u) & 255u) / 255.0);
}

bool is_ortho() {
  return frame.camera_pos.w > 0.5;
}

vec3 view_dir(vec3 p) {
  if (is_ortho()) return normalize(vec3(frame.view[0].z, frame.view[1].z, frame.view[2].z));
  return normalize(frame.camera_pos.xyz - p);
}

float view_depth(float depth) {
  vec4 v = frame.inv_proj * vec4(0.0, 0.0, max(depth, 1e-7), 1.0);
  return -v.z / v.w;
}

bool occluded(float scene_depth, float depth) {
  return view_depth(scene_depth) < view_depth(depth) * 0.997 - 1e-4;
}

vec3 to_view(vec3 n) {
  return normalize((frame.view * vec4(n, 0.0)).xyz);
}
