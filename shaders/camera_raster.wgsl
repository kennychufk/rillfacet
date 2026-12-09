// Batched camera rasterizer (src/rillfacet/camera_raster.h): every env of a
// chunk in one pass. Entry points:
//   vs_shadow                     depth tile per env from the first directional light
//   vs_main + fs_rgb/fs_geo/fs_all  the env's pinhole proxy (radiance, z-depth, label)
//   cs_remap                      proxy -> distorted output + background + sensor
//                                 (background: the env's panorama, else the sky)
//   vs_full + fs_resolve          (with transmissive triangles) the background
//                                 into the proxy radiance, before them
//   cs_blur                       the opaque proxy radiance, blurred (what a
//                                 hazy transmissive wall scatters)
//   vs_main + fs_tmul / fs_tadd / fs_tgeo*  thin-walled transmissive triangles,
//                                 after the opaque ones (see shade_t)
// The proxy radiance's alpha is the coverage (the background shows through
// 1 - alpha); with transmissive triangles fs_resolve fills it in first.
// Instances are body * n + env (n = envs in the chunk); env e's tile is row
// e % T of layer e / T. SEG_FORMAT / SEG_NONE are substituted at load
// (r16uint / 0xffffu, or r32uint / 0xffffffffu). Solid (3D) textures:
// common/solid_texture.wgsl, evaluated at the interpolated body-local
// position; UV (2D) textures: common/uv_texture.wgsl, at the interpolated
// uv (a UV-texture slot's vertices carry its metric UVs).
enable clip_distances;

#include "common/noise.wgsl"
#include "common/solid_texture.wgsl"
#include "common/uv_texture.wgsl"

const PI: f32 = 3.14159265358979;
const NONE: u32 = SEG_NONE;    // label of "nothing"

struct Frame {
  ambient: vec4f,         // uniform sky radiance (rgb); w = envmap intensity (0 = none)
  misc: vec4f,            // envmap mip count, directional light count, shadows (0/1), bias (m)
  shadow_c: vec4f,        // shadow box center, half extent r (across the light)
  lx: vec4f,              // shadow frame axes; lx.w > 0: the box is centered lx.w
  ly: vec4f,              //   ahead of each env's camera instead of at shadow_c
  lz: vec4f,              // lz = direction the light travels; lz.w = depth range
                          //   toward the light (casters up to there cast)
  dir: array<vec4f, 4>,   // toward each directional light (light 0 casts the shadows)
  col: array<vec4f, 4>,   // its irradiance (rgb)
  sh: array<vec4f, 9>,    // envmap irradiance, SH coefficients (rgb), times intensity
};

struct View {
  proj: vec4f,            // proxy clip: x = proj.x X + proj.y Z, y = proj.z Y + proj.w Z
  zp: vec4f,              // z_clip = zp.x Z + zp.y; near, far
  out: vec4u,             // W, H, output tiles per layer, supersample
  proxy: vec4f,           // proxy W, H, f, 0
  tiles: vec4u,           // proxy tiles per layer T, shadow tiles per layer Ts, shadow res, outputs
  chunk: vec4u,           // e0, n, bodies, material slots
  rng: vec4u,             // seed, per-env remap tables (0 / 1)
  pc: vec4f,              // proxy principal point (cx, cy)
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> view: View;
// Per env (row): per body (pos, visible), quat xyzw; the camera last.
@group(0) @binding(2) var poses: texture_2d<f32>;

// Linear base color, roughness; metallic, texture layer (-1 = none), solid
// texture row (-1 = none), its bump (0 / 1); normal map layer (-1 = none),
// its scale, transmission (transmissive triangles only), 1 spare.
struct Mat { c: vec4f, p: vec4f, n: vec4f };
@group(0) @binding(3) var<storage, read> mats: array<Mat>;
// Solid texture parameter rows (linear colors), [envs * solid slots].
@group(0) @binding(20) var<storage, read> solid_rows: array<SolidRow>;
@group(0) @binding(4) var shadow_tex: texture_depth_2d_array;
@group(0) @binding(5) var shadow_cmp: sampler_comparison;
@group(0) @binding(6) var base_tex: texture_2d_array<f32>;
@group(0) @binding(7) var repeat_lin: sampler;
@group(0) @binding(8) var env_tex: texture_2d<f32>;
@group(0) @binding(9) var clamp_lin: sampler;
// Directional albedo of the BRDF by (n_dot_v, roughness): GGX scale and
// bias (F0 * x + y) and Burley diffuse (rillfacet.render.raster.brdf_lut).
@group(0) @binding(19) var brdf_lut: texture_2d<f32>;
// Tangent-space normal maps (linear, glTF's convention), sampled like base_tex.
@group(0) @binding(22) var normal_tex: texture_2d_array<f32>;

fn qrot(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn srgb(c: vec3f) -> vec3f {
  let x = clamp(c, vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055, 12.92 * x, x <= vec3f(0.0031308));
}

// Equirectangular lookup of a z-up world direction (Mitsuba's envmap
// mapping with the renderers' z-up rotation).
fn env_uv(d: vec3f) -> vec2f {
  return vec2f(atan2(d.x, d.y) / (2.0 * PI), acos(clamp(d.z, -1.0, 1.0)) / PI);
}

fn background(d: vec3f) -> vec3f {
  var c = frame.ambient.rgb;
  if (frame.ambient.w > 0.0) {
    c += textureSampleLevel(env_tex, clamp_lin, env_uv(d), 0.0).rgb * frame.ambient.w;
  }
  return c;
}

// ---- vertex stage -----------------------------------------------------------

struct VIn {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv: vec2f,
  @location(3) slot: u32,
};

struct Body { p: vec4f, q: vec4f };   // p.w = visible

fn body(b: u32, e: u32) -> Body {
  return Body(textureLoad(poses, vec2u(2u * b, e), 0), textureLoad(poses, vec2u(2u * b + 1u, e), 0));
}

// Shadow-map coordinates of world point p in env e's box: x, y in [-1, 1]
// across the light, z in [0, 1] from lz.w toward the light to r beyond the
// box center.
fn shadow_xyz(p: vec3f, e: u32) -> vec3f {
  var c = frame.shadow_c.xyz;
  if (frame.lx.w > 0.0) {
    let cb = body(view.chunk.z, e);
    c = cb.p.xyz + qrot(cb.q, vec3f(0.0, 0.0, frame.lx.w));
  }
  let d = p - c;
  let r = frame.shadow_c.w;
  return vec3f(dot(d, frame.lx.xyz) / r, dot(d, frame.ly.xyz) / r,
               (dot(d, frame.lz.xyz) + frame.lz.w) / (frame.lz.w + r));
}

struct SOut { @builtin(position) pos: vec4f, @builtin(clip_distances) cd: array<f32, 2> };

@vertex fn vs_shadow(v: VIn, @builtin(instance_index) inst: u32) -> SOut {
  let n = view.chunk.y;
  let e = inst % n;
  let bp = body(inst / n, e);
  let s = shadow_xyz(bp.p.xyz + qrot(bp.q, v.p), e);
  let x = s.x;
  let y = s.y;
  let z = s.z;
  let Ts = f32(view.tiles.y);
  let t = f32(e % view.tiles.y);
  var o: SOut;
  o.pos = vec4f(x, 1.0 - ((1.0 - y) + 2.0 * t) / Ts, z, 1.0);
  o.cd = array<f32, 2>(1.0 + y, 1.0 - y);
  if (bp.p.w == 0.0) {
    o.pos = vec4f(0.0, 0.0, -1.0, 1.0);
    o.cd = array<f32, 2>(-1.0, -1.0);
  }
  return o;
}

struct VOut {
  @builtin(position) pos: vec4f,
  @builtin(clip_distances) cd: array<f32, 2>,
  @location(0) wp: vec3f,
  @location(1) n: vec3f,
  @location(2) uv: vec2f,
  @location(3) z: f32,
  @location(4) @interpolate(flat) ids: vec4u,   // slot, env (in chunk), body
  @location(5) @interpolate(flat) cam: vec3f,
  @location(6) lp: vec3f,                        // body-local position
  @location(7) @interpolate(flat) bq: vec4f,     // body rotation
};

@vertex fn vs_main(v: VIn, @builtin(instance_index) inst: u32) -> VOut {
  let n = view.chunk.y;
  let e = inst % n;
  let b = inst / n;
  let bp = body(b, e);
  let cb = body(view.chunk.z, e);
  let wp = bp.p.xyz + qrot(bp.q, v.p);
  let c = qrot(vec4f(-cb.q.xyz, cb.q.w), wp - cb.p.xyz);   // camera frame (OpenCV)
  let xc = view.proj.x * c.x + view.proj.y * c.z;
  let yc = view.proj.z * c.y + view.proj.w * c.z;
  let w = c.z;
  let T = f32(view.tiles.x);
  let t = f32(e % view.tiles.x);
  var o: VOut;
  o.pos = vec4f(xc, w * (1.0 - (1.0 + 2.0 * t) / T) + yc / T, view.zp.x * c.z + view.zp.y, w);
  o.cd = array<f32, 2>(w + yc, w - yc);
  if (bp.p.w == 0.0) {
    o.pos = vec4f(0.0, 0.0, -1.0, 1.0);
    o.cd = array<f32, 2>(-1.0, -1.0);
  }
  o.wp = wp;
  o.n = qrot(bp.q, v.n);
  o.uv = v.uv;
  o.z = c.z;
  o.ids = vec4u(v.slot, e, b, 0u);
  o.cam = cb.p.xyz;
  o.lp = v.p;
  o.bq = bp.q;
  return o;
}

// ---- fragment stage ---------------------------------------------------------

struct FIn {
  @location(0) wp: vec3f,
  @location(1) n: vec3f,
  @location(2) uv: vec2f,
  @location(3) z: f32,
  @location(4) @interpolate(flat) ids: vec4u,
  @location(5) @interpolate(flat) cam: vec3f,
  @location(6) lp: vec3f,
  @location(7) @interpolate(flat) bq: vec4f,
};

// Fraction of light 0 reaching p (3x3 PCF in the env's shadow tile).
fn lit(p: vec3f, n: vec3f, e: u32) -> f32 {
  let r = frame.shadow_c.w;
  let res = f32(view.tiles.z);
  let sc = shadow_xyz(p + n * (2.0 * r / res), e);            // one texel of normal offset
  let x = sc.x;
  let y = sc.y;
  let z = sc.z;
  let bias = frame.misc.w / (frame.lz.w + r);
  let Ts = view.tiles.y;
  let t = f32(e % Ts);
  let layer = e / Ts;
  let base = vec2f(0.5 * (x + 1.0), 0.5 * (1.0 - y));
  let texel = 1.0 / res;
  var s = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let uvt = clamp(base + vec2f(f32(i), f32(j)) * texel, vec2f(0.5 * texel), vec2f(1.0 - 0.5 * texel));
      let uv = vec2f(uvt.x, (uvt.y + t) / f32(Ts));
      s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv, layer, z - bias);
    }
  }
  return select(s / 9.0, 1.0, abs(x) > 1.0 || abs(y) > 1.0 || z > 1.0);
}

fn albedo(n_dot_v: f32, roughness: f32) -> vec3f {
  let n = f32(textureDimensions(brdf_lut).x);
  let uv = (vec2f(n_dot_v, roughness) * (n - 1.0) + 0.5) / n;
  return textureSampleLevel(brdf_lut, clamp_lin, uv, 0.0).xyz;
}

fn sh_irradiance(n: vec3f) -> vec3f {
  let s = frame.sh;
  var e = s[0].rgb * 0.282095;
  e += (s[1].rgb * n.y + s[2].rgb * n.z + s[3].rgb * n.x) * 0.488603;
  e += (s[4].rgb * (n.x * n.y) + s[5].rgb * (n.y * n.z) + s[7].rgb * (n.x * n.z)) * 1.092548;
  e += s[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0));
  e += s[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
  return max(e, vec3f(0.0));
}

fn smith_g1(n_dot: f32, a2: f32) -> f32 {
  return 2.0 * n_dot / (n_dot + sqrt(a2 + (1.0 - a2) * n_dot * n_dot));
}

fn schlick_weight(c: f32) -> f32 {
  let m = clamp(1.0 - c, 0.0, 1.0);
  return m * m * m * m * m;
}

// The solid texture's bumped normal: finite differences of its height h
// along two tangents of N (as Mitsuba's backend: N - grad h * bump; there
// the tangents are the triangle's edges), body-local through the body's
// rotation q.
fn solid_bump(r: SolidRow, p: vec3f, fl: f32, h0: f32, N: vec3f, q: vec4f) -> vec3f {
  let a = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(N.x) > 0.9);
  let t1 = normalize(cross(N, a));
  let t2 = cross(N, t1);
  let qi = vec4f(-q.xyz, q.w);
  let eps = sp(r, ST_EPS) / sp(r, ST_SCALE);
  let h1 = solid_texture(r, p + eps * qrot(qi, t1), fl).x;
  let h2 = solid_texture(r, p + eps * qrot(qi, t2), fl).x;
  let g = (t1 * (h1 - h0) + t2 * (h2 - h0)) * (sp(r, ST_BUMP) / eps);
  return normalize(N - g);
}

// N perturbed by a tangent-space normal map texel `t` (glTF's convention:
// +x along increasing u, +y toward the image's top, i.e. decreasing v),
// x / y scaled by `k`. Tangent and bitangent are the surface gradients of u
// and -v from the pixel derivatives of position (dpx, dpy) and uv (dux,
// duy), so no tangents are stored and mirrored mappings work.
fn normal_mapped(N: vec3f, t: vec3f, k: f32, dpx: vec3f, dpy: vec3f, dux: vec2f, duy: vec2f) -> vec3f {
  let g11 = dot(dpx, dpx);
  let g12 = dot(dpx, dpy);
  let g22 = dot(dpy, dpy);
  let det = g11 * g22 - g12 * g12;
  if (!(det > 1e-12 * g11 * g22)) { return N; }
  let inv = 1.0 / det;
  let gu = ((g22 * dux.x - g12 * duy.x) * dpx + (g11 * duy.x - g12 * dux.x) * dpy) * inv;
  let gv = ((g22 * dux.y - g12 * duy.y) * dpx + (g11 * duy.y - g12 * dux.y) * dpy) * inv;
  let tu = gu - N * dot(N, gu);
  let tv = -gv + N * dot(N, gv);
  if (dot(tu, tu) < 1e-30 || dot(tv, tv) < 1e-30) { return N; }
  let m = t * 2.0 - 1.0;
  let n = normalize(tu) * (m.x * k) + normalize(tv) * (m.y * k) + N * max(m.z, 0.0);
  return select(N, normalize(n), dot(n, n) > 1e-12);
}

// Linear radiance toward the camera under the directional lights (light 0
// shadowed), the uniform sky and the environment. The BRDF is Mitsuba's
// principled one without sheen / clearcoat / transmission: Burley diffuse
// with retro-reflection, GGX (alpha = roughness^2) with separable Smith
// masking and Schlick's Fresnel toward the base color for metals.
fn shade(i: FIn, front: bool) -> vec3f {
  return shade_k(i, front, 1.0).rgb;
}

// shade() with the diffuse lobe scaled by kd (a transmissive wall's
// 1 - transmission); w = the surface's roughness after any texture.
fn shade_k(i: FIn, front: bool, kd: f32) -> vec4f {
  let m = mats[(view.chunk.x + i.ids.y) * view.chunk.w + i.ids.x];
  let layer = i32(m.p.y);
  let tex = textureSample(base_tex, repeat_lin, i.uv, max(layer, 0));
  var base = select(m.c.rgb, m.c.rgb * tex.rgb, layer >= 0);
  var rough = clamp(m.c.a, 0.03, 1.0);
  let metal = m.p.x;
  let nlayer = i32(m.n.x);
  let ntex = textureSample(normal_tex, repeat_lin, i.uv, max(nlayer, 0)).xyz;
  let V = normalize(i.cam - i.wp);
  let dwx = dpdx(i.wp);
  let dwy = dpdy(i.wp);
  let face = cross(dwx, dwy);                                 // flat shading without normals
  // a proxy pixel's body-local footprint (m), for the solid texture's
  // filtering (derivatives: before any non-uniform branch)
  let dpx = dpdx(i.lp);
  let dpy = dpdy(i.lp);
  let fl = max(length(dpx), length(dpy));
  let dux = dpdx(i.uv);                                       // UV textures: their
  let duy = dpdy(i.uv);                                       // footprint and gradients
  let fu = max(length(dux), length(duy));
  // Without vertex normals: the face normal, on the side its winding faces
  // (the camera's y-down projection mirrors the winding seen in clip space)
  var N = select(normalize(face) * select(1.0, -1.0, front), normalize(i.n), dot(i.n, i.n) > 1e-12);
  let back = dot(N, V) < 0.0;
  // The normal map perturbs the front side's normal; the back side sees
  // its mirror image (a thin sheet), as Mitsuba's twosided BSDF does.
  if (nlayer >= 0) {
    N = normal_mapped(N, ntex, m.n.y, dwx, dwy, dux, duy);
  }
  N = select(N, -N, back);                                    // two-sided
  let srow = i32(m.p.z);
  if (srow >= 0) {
    let r = solid_rows[u32(srow)];
    let is_uv = ut_is_uv(r);
    var s: vec4f;
    if (is_uv) { s = uv_texture(r, i.uv, fu); } else { s = solid_texture(r, i.lp, fl); }
    base = s.yzw;
    rough = clamp(nz_lerp(sp(r, ST_ROUGH0), sp(r, ST_ROUGH1), s.x), 0.03, 1.0);
    if (m.p.w > 0.0) {
      if (is_uv) {
        N = uv_bump(r, i.uv, fu, s.x, N, i.bq, dpx, dpy, dux, duy);
      } else {
        N = solid_bump(r, i.lp, fl, s.x, N, i.bq);
      }
    }
  }
  let NdV = max(dot(N, V), 1e-4);
  let F0 = mix(vec3f(0.04), base, metal);
  let a2 = rough * rough * rough * rough;
  let Fo = schlick_weight(NdV);
  let gv = smith_g1(NdV, a2);
  var c = vec3f(0.0);
  let nd = u32(frame.misc.y);
  for (var l = 0u; l < nd; l++) {
    let L = frame.dir[l].xyz;
    let NdL = dot(N, L);
    if (NdL <= 0.0) { continue; }
    let H = normalize(L + V);
    let NdH = max(dot(N, H), 0.0);
    let LdH = max(dot(L, H), 0.0);
    let dd = NdH * NdH * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * dd * dd);
    let G = gv * smith_g1(NdL, a2);
    let F = F0 + (1.0 - F0) * schlick_weight(LdH);
    let spec = D * G * F / (4.0 * NdV * NdL);
    let Fi = schlick_weight(NdL);
    let rr = 2.0 * rough * LdH * LdH;
    let burley = (1.0 - 0.5 * Fi) * (1.0 - 0.5 * Fo) + rr * (Fo + Fi + Fo * Fi * (rr - 1.0));
    let diff = (1.0 - metal) * base / PI * burley * kd;
    var vis = 1.0;
    if (l == 0u && frame.misc.z > 0.0) { vis = lit(i.wp, N, i.ids.y); }
    c += (diff + spec) * NdL * frame.col[l].rgb * vis;
  }
  // Uniform sky: exactly the BRDF's directional albedo (no occlusion).
  let alb = albedo(NdV, rough);
  let fe = F0 * alb.x + alb.y;
  let diffuse_albedo = base * (1.0 - metal) * alb.z * kd;
  c += frame.ambient.rgb * (diffuse_albedo + fe);
  if (frame.ambient.w > 0.0) {
    c += diffuse_albedo / PI * sh_irradiance(N);
    let R = reflect(-V, N);
    let lod = sqrt(rough) * (frame.misc.x - 1.0);
    c += textureSampleLevel(env_tex, clamp_lin, env_uv(R), lod).rgb * frame.ambient.w * fe;
  }
  return vec4f(c, rough);
}

// ---- thin-walled transmission -------------------------------------------------
//
// A transmissive slot is a thin dielectric sheet (IOR 1.5, no bending): of
// the light the wall does not reflect (Schlick, F0 = 0.04), a fraction
// `transmission` passes through, tinted by the base color; haze = roughness
// of that is scattered (here: the blurred background, rad_blur) and the
// rest passes straight (the multiply pass); the remaining 1 - transmission
// is the ordinary diffuse lobe. The multiply and add passes commute, so
// overlapping walls (both sides of a tube) need no sorting.

@group(0) @binding(23) var rad_blur: texture_2d_array<f32>;

struct FInP {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) n: vec3f,
  @location(2) uv: vec2f,
  @location(3) z: f32,
  @location(4) @interpolate(flat) ids: vec4u,
  @location(5) @interpolate(flat) cam: vec3f,
  @location(6) lp: vec3f,
  @location(7) @interpolate(flat) bq: vec4f,
};

fn fin(i: FInP) -> FIn {
  return FIn(i.wp, i.n, i.uv, i.z, i.ids, i.cam, i.lp, i.bq);
}

struct TWall { mul: vec3f, add: vec3f };

fn shade_t(ip: FInP, front: bool) -> TWall {
  let i = fin(ip);
  let m = mats[(view.chunk.x + i.ids.y) * view.chunk.w + i.ids.x];
  let tr = clamp(m.n.z, 0.0, 1.0);
  let layer = i32(m.p.y);
  let tex = textureSample(base_tex, repeat_lin, i.uv, max(layer, 0));
  let tint = select(m.c.rgb, m.c.rgb * tex.rgb, layer >= 0);
  let c = shade_k(i, front, 1.0 - tr);
  let rough = clamp(c.w, 0.03, 1.0);
  let a2 = rough * rough * rough * rough;
  // the share of the background seen blurred: the GGX lobe's width
  let haze = clamp(4.0 * rough * rough, 0.0, 1.0);
  let V = normalize(i.cam - i.wp);
  let face = cross(dpdx(i.wp), dpdy(i.wp));
  var N = select(normalize(face) * select(1.0, -1.0, front), normalize(i.n), dot(i.n, i.n) > 1e-12);
  N = select(N, -N, dot(N, V) < 0.0);                         // toward the viewer
  let NdV = max(dot(N, V), 1e-4);
  let F = 0.04 + 0.96 * schlick_weight(NdV);
  let through = tr * (1.0 - F) * tint;
  // Lights behind the wall: a thin sheet's rough transmission is the GGX
  // reflection lobe with the light mirrored through the sheet (straight
  // through = the mirror direction), the far side's shadow for light 0.
  var lt = vec3f(0.0);
  let gv = smith_g1(NdV, a2);
  let nd = u32(frame.misc.y);
  for (var l = 0u; l < nd; l++) {
    let L = frame.dir[l].xyz;
    let NdLb = dot(N, L);
    if (NdLb >= 0.0) { continue; }
    let Lm = L - 2.0 * NdLb * N;
    let NdL = -NdLb;
    let Hm = normalize(Lm + V);
    let NdH = max(dot(N, Hm), 0.0);
    let dd = NdH * NdH * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * dd * dd);
    let G = gv * smith_g1(NdL, a2);
    let Fl = 0.04 + 0.96 * schlick_weight(NdL);
    var vis = 1.0;
    if (l == 0u && frame.misc.z > 0.0) { vis = lit(i.wp, -N, i.ids.y); }
    lt += D * G / (4.0 * NdV) * (1.0 - Fl) * frame.col[l].rgb * vis;
  }
  let dims = vec2f(textureDimensions(rad_blur).xy);
  let e = i.ids.y;
  let blur = textureSampleLevel(rad_blur, clamp_lin, ip.pos.xy / dims, e / view.tiles.x, 0.0).rgb;
  return TWall(through * (1.0 - haze), c.rgb + through * haze * blur + tr * tint * lt);
}

@fragment fn fs_tmul(i: FInP, @builtin(front_facing) front: bool) -> FRgb {
  let t = shade_t(i, front);
  return FRgb(vec4f(t.mul, 1.0));
}

@fragment fn fs_tadd(i: FInP, @builtin(front_facing) front: bool) -> FRgb {
  let t = shade_t(i, front);
  return FRgb(vec4f(t.add, 1.0));
}

struct FGeo12 { @location(1) z: f32, @location(2) s: u32 };

@fragment fn fs_tgeo_all(i: FIn) -> FGeo12 {
  return FGeo12(i.z, i.ids.z);
}

struct FRgb { @location(0) c: vec4f };
struct FGeo { @location(0) z: f32, @location(1) s: u32 };
struct FAll { @location(0) c: vec4f, @location(1) z: f32, @location(2) s: u32 };

@fragment fn fs_rgb(i: FIn, @builtin(front_facing) front: bool) -> FRgb {
  return FRgb(vec4f(shade(i, front), 1.0));
}

@fragment fn fs_geo(i: FIn) -> FGeo {
  return FGeo(i.z, i.ids.z);
}

@fragment fn fs_all(i: FIn, @builtin(front_facing) front: bool) -> FAll {
  return FAll(vec4f(shade(i, front), 1.0), i.z, i.ids.z);
}

// ---- remap (compute) --------------------------------------------------------

// Gain rgb, vignetting; shot, read; background panorama layer (-1 = none),
// its yaw, intensity.
struct Lens { g: vec4f, n: vec4f, b: vec4f };
@group(0) @binding(10) var<storage, read> lens: array<Lens>;
// Background panoramas (equirect, the envmap mapping), seen only.
@group(0) @binding(21) var bg_tex: texture_2d_array<f32>;
// Per output pixel: proxy position of the center ray (x, y), d/du (x, y);
// d/dv (x, y), r^2, 0. One table, or one per env (view.rng.y = 1).
@group(0) @binding(11) var<storage, read> remap: array<vec4f>;
@group(0) @binding(12) var proxy_rad: texture_2d_array<f32>;
@group(0) @binding(13) var proxy_depth: texture_2d_array<f32>;
@group(0) @binding(14) var proxy_seg: texture_2d_array<u32>;
@group(0) @binding(15) var out_rgb: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(16) var out_lin: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(17) var out_depth: texture_storage_2d_array<r32float, write>;
@group(0) @binding(18) var out_seg: texture_storage_2d_array<SEG_FORMAT, write>;

// Panorama b.x rotated by yaw b.y about +z, times b.z, at the mip level of
// a pixel spanning `footprint` radians (a texel spans 2 pi / width).
fn panorama(d: vec3f, b: vec4f, footprint: f32) -> vec3f {
  let c = cos(b.y);
  let s = sin(b.y);
  let d0 = vec3f(c * d.x + s * d.y, -s * d.x + c * d.y, d.z);
  let w = f32(textureDimensions(bg_tex, 0).x);
  let top = f32(textureNumLevels(bg_tex)) - 1.0;
  let lod = clamp(log2(max(footprint, 1e-12) * w / (2.0 * PI)), 0.0, top);
  return textureSampleLevel(bg_tex, clamp_lin, env_uv(d0), i32(b.x), lod).rgb * b.z;
}

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

fn u01(h: u32) -> f32 {
  return (f32(h >> 8u) + 0.5) / 16777216.0;
}

// Three independent standard normals per (seed, env, pixel) (Box-Muller).
fn gauss3(env: u32, pix: u32) -> vec3f {
  let h0 = pcg(view.rng.x ^ pcg(env ^ pcg(pix)));
  let h1 = pcg(h0);
  let h2 = pcg(h1);
  let h3 = pcg(h2);
  let r0 = sqrt(-2.0 * log(u01(h0)));
  let r1 = sqrt(-2.0 * log(u01(h2)));
  let t0 = 2.0 * PI * u01(h1);
  let t1 = 2.0 * PI * u01(h3);
  return vec3f(r0 * cos(t0), r0 * sin(t0), r1 * cos(t1));
}

@compute @workgroup_size(8, 8, 1)
fn cs_remap(@builtin(global_invocation_id) g: vec3u) {
  let W = view.out.x;
  let H = view.out.y;
  let e = g.z;
  if (g.x >= W || g.y >= H || e >= view.chunk.y) { return; }
  let pix = g.y * W + g.x;
  let r = pix + select(0u, (view.chunk.x + e) * W * H, view.rng.y != 0u);
  let m0 = remap[2u * r];
  let m1 = remap[2u * r + 1u];
  let PW = view.proxy.x;
  let PH = view.proxy.y;
  let T = view.tiles.x;
  let t = e % T;
  let layer = e / T;
  let row0 = f32(t) * PH;
  let atlas_h = f32(T) * PH;
  let To = view.out.z;
  let oxy = vec2u(g.x, (e % To) * H + g.y);
  let olayer = e / To;
  let outputs = view.tiles.w;

  if ((outputs & 3u) != 0u) {
    let S = view.out.w;
    var acc = vec4f(0.0);
    for (var j = 0u; j < S; j++) {
      for (var i = 0u; i < S; i++) {
        let o = (vec2f(f32(i), f32(j)) + 0.5) / f32(S) - 0.5;
        let p = m0.xy + o.x * m0.zw + o.y * m1.xy;            // proxy pixel coordinates
        let q = clamp(p + 0.5, vec2f(0.5), vec2f(PW, PH) - 0.5);
        acc += textureSampleLevel(proxy_rad, clamp_lin, vec2f(q.x / PW, (q.y + row0) / atlas_h),
                                  layer, 0.0);
      }
    }
    acc /= f32(S * S);
    let env = view.chunk.x + e;
    let cq = textureLoad(poses, vec2u(2u * view.chunk.z + 1u, e), 0);
    let ray = vec3f((m0.xy - view.pc.xy) / view.proxy.z, 1.0);
    let d = qrot(cq, normalize(ray));
    let ln = lens[env];
    var bg: vec3f;
    if (ln.b.x >= 0.0) {
      // the output pixel's size on the image plane (z = 1)
      bg = panorama(d, ln.b, max(length(m0.zw), length(m1.xy)) / view.proxy.z);
    } else {
      bg = background(d);
    }
    let L = acc.rgb + (1.0 - acc.a) * bg;
    var x = ln.g.rgb * (1.0 - ln.g.w * m1.z) * L;
    if (ln.n.x > 0.0 || ln.n.y > 0.0) {
      let v = ln.n.x * max(x, vec3f(0.0)) + ln.n.y * ln.n.y;
      x += sqrt(v) * gauss3(env, pix);
    }
    x = max(x, vec3f(0.0));
    if ((outputs & 1u) != 0u) { textureStore(out_rgb, oxy, olayer, vec4f(srgb(x), 1.0)); }
    if ((outputs & 2u) != 0u) { textureStore(out_lin, oxy, olayer, vec4f(x, 1.0)); }
  }

  if ((outputs & 12u) != 0u) {
    // The center ray's 4 proxy neighbors: the nearest one's label; z-depth
    // interpolated in 1/z (exact on planes) where all 4 are hits of that
    // label at similar depths, else the nearest's.
    let p = m0.xy;
    let p0 = floor(p);
    let f = p - p0;
    var z: array<f32, 4>;
    var s: array<u32, 4>;
    var w: array<f32, 4>;
    var best = 0u;
    for (var k = 0u; k < 4u; k++) {
      let dx = f32(k & 1u);
      let dy = f32(k >> 1u);
      let xi = u32(clamp(p0.x + dx, 0.0, PW - 1.0));
      let yi = u32(clamp(p0.y + dy, 0.0, PH - 1.0)) + t * u32(PH);
      z[k] = textureLoad(proxy_depth, vec2u(xi, yi), layer, 0).r;
      s[k] = textureLoad(proxy_seg, vec2u(xi, yi), layer, 0).r;
      w[k] = select(1.0 - f.x, f.x, dx > 0.0) * select(1.0 - f.y, f.y, dy > 0.0);
      if (w[k] > w[best]) { best = k; }
    }
    let label = s[best];
    let hit = label != NONE;
    var depth = 0.0;
    if (hit) {
      depth = z[best];
      var same = true;
      var zmin = z[0];
      var zmax = z[0];
      var inv = 0.0;
      for (var k = 0u; k < 4u; k++) {
        same = same && s[k] == label;
        zmin = min(zmin, z[k]);
        zmax = max(zmax, z[k]);
        inv += w[k] / max(z[k], 1e-9);
      }
      if (same && zmax - zmin < 0.05 * depth) { depth = 1.0 / inv; }
    }
    if ((outputs & 4u) != 0u) { textureStore(out_depth, oxy, olayer, vec4f(depth, 0.0, 0.0, 0.0)); }
    if ((outputs & 8u) != 0u) { textureStore(out_seg, oxy, olayer, vec4u(label, 0u, 0u, 0u)); }
  }
}

// ---- blur (compute) -----------------------------------------------------------

@group(0) @binding(24) var out_blur: texture_storage_2d_array<rgba16float, write>;

// Each env's proxy tile (background already resolved, fs_resolve),
// Gaussian-blurred within the tile (sigma = 1/24 of the proxy width): the
// light a hazy wall scatters.
@compute @workgroup_size(8, 8, 1)
fn cs_blur(@builtin(global_invocation_id) g: vec3u) {
  let PW = u32(view.proxy.x);
  let PH = u32(view.proxy.y);
  let e = g.z;
  if (g.x >= PW || g.y >= PH || e >= view.chunk.y) { return; }
  let T = view.tiles.x;
  let t = e % T;
  let layer = e / T;
  let sigma = max(view.proxy.x / 24.0, 1.0);
  let R = i32(ceil(2.0 * sigma));
  var acc = vec3f(0.0);
  var wsum = 0.0;
  for (var j = -R; j <= R; j++) {
    for (var k = -R; k <= R; k++) {
      let x = u32(clamp(i32(g.x) + k, 0, i32(PW) - 1));
      let y = u32(clamp(i32(g.y) + j, 0, i32(PH) - 1)) + t * PH;
      let w = exp(-f32(j * j + k * k) / (2.0 * sigma * sigma));
      acc += w * textureLoad(proxy_rad, vec2u(x, y), layer, 0).rgb;
      wsum += w;
    }
  }
  textureStore(out_blur, vec2u(g.x, g.y + t * PH), layer, vec4f(acc / wsum, 1.0));
}

// ---- background resolve (scenes with transmissive triangles) ------------------

// A fullscreen triangle over proxy layer `instance_index`: adds the
// background where nothing covers it (blend factor OneMinusDstAlpha) and
// sets the coverage to 1, so the transmissive multiply pass tints the
// background too (cs_remap then adds none).
struct VFull { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) layer: u32 };

@vertex fn vs_full(@builtin(vertex_index) k: u32, @builtin(instance_index) l: u32) -> VFull {
  let xy = vec2f(f32((k << 1u) & 2u), f32(k & 2u));
  return VFull(vec4f(xy * 2.0 - 1.0, 0.0, 1.0), l);
}

@fragment fn fs_resolve(i: VFull) -> FRgb {
  let PH = view.proxy.y;
  let t = u32(floor(i.pos.y / PH));
  let e = i.layer * view.tiles.x + t;
  if (e >= view.chunk.y) { discard; }
  let p = vec2f(i.pos.x, i.pos.y - f32(t) * PH) - 0.5;
  let cq = textureLoad(poses, vec2u(2u * view.chunk.z + 1u, e), 0);
  let d = qrot(cq, normalize(vec3f((p - view.pc.xy) / view.proxy.z, 1.0)));
  let ln = lens[view.chunk.x + e];
  var bg: vec3f;
  if (ln.b.x >= 0.0) {
    bg = panorama(d, ln.b, 1.0 / view.proxy.z);
  } else {
    bg = background(d);
  }
  return FRgb(vec4f(bg, 1.0));
}
