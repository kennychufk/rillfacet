// GLSL port of shaders/common/scene.wgsl: what passes that shade 3D geometry
// sample, and the inputs of a style (styles/*.glsl).
uniform sampler2DShadow shadow_map;
uniform sampler2D ao_tex;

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
