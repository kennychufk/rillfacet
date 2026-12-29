// GLSL port of shaders/common/scene.wgsl: what passes that shade 3D geometry
// sample, and the inputs of a style (styles/*.glsl).
uniform sampler2DShadow shadow_map;
uniform sampler2D ao_tex;
uniform sampler2D matcap_tex;  // MatCap style
uniform sampler2D colormaps;   // 256 x N, one colormap per row
uniform sampler2D env_tex;     // equirect; mip k = blurrier (rougher)

struct Surface {
  vec3 albedo;
  vec3 n;
  vec3 v;
  vec3 p;
  float ao;
  float shadow;
  float metallic;
  float roughness;
};

// A value's color through colormap `row` over `range` (colormap() in scene.wgsl).
vec3 value_color(float value, vec2 range, float row) {
  float t = (value - range.x) / max(range.y - range.x, 1e-20);
  vec2 uv = vec2((clamp(t, 0.0, 1.0) * 255.0 + 0.5) / 256.0, (row + 0.5) / float(textureSize(colormaps, 0).y));
  return textureLod(colormaps, uv, 0.0).rgb;
}

float sample_ao() {
  return mix(1.0, texelFetch(ao_tex, ivec2(gl_FragCoord.xy), 0).r, frame.style.x);
}

// Sun shadow, 3x3 percentage-closer filtering. Returns 1 when lit.
float sample_shadow(vec3 p, vec3 n) {
  if (frame.style.z < 0.5) return 1.0;
  vec4 lp = frame.light_view_proj * vec4(p + n * 0.01, 1.0);
  vec2 uv = lp.xy * 0.5 + 0.5;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || lp.z > 1.0) return 1.0;
  vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
  float lit = 0.0;
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++)
      lit += textureLod(shadow_map, vec3(uv + vec2(x, y) * texel, lp.z - 0.0015), 0.0);
  return mix(1.0, lit / 9.0, frame.sun_dir.w);
}

// Equirectangular lookup in a z-up world, rotated by frame.env.x.
vec2 env_uv(vec3 d) {
  float phi = atan(d.y, d.x) + frame.env.x;
  float theta = acos(clamp(d.z, -1.0, 1.0));
  return vec2(phi / (2.0 * PI) + 0.5, theta / PI);
}

// Diffuse light arriving from the whole environment around normal n.
vec3 env_irradiance(vec3 n) {
  float c = cos(frame.env.x);
  float s = sin(frame.env.x);
  vec3 d = vec3(c * n.x - s * n.y, s * n.x + c * n.y, n.z);
  vec3 r = frame.sh[0].rgb * 0.886227;
  r += frame.sh[1].rgb * (1.023328 * d.y) + frame.sh[2].rgb * (1.023328 * d.z) + frame.sh[3].rgb * (1.023328 * d.x);
  r += frame.sh[4].rgb * (0.858086 * d.x * d.y) + frame.sh[5].rgb * (0.858086 * d.y * d.z);
  r += frame.sh[6].rgb * (0.247708 * (3.0 * d.z * d.z - 1.0));
  r += frame.sh[7].rgb * (0.858086 * d.x * d.z) + frame.sh[8].rgb * (0.429043 * (d.x * d.x - d.y * d.y));
  return max(r, vec3(0.0));
}
