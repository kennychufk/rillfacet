// GLSL port of shaders/styles/pbr.wgsl: metal/roughness materials lit by an
// environment image.
vec3 env_brdf(vec3 f0, float roughness, float n_dot_v) {
  const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
  const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
  vec4 r = roughness * c0 + c1;
  float a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
  vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + ab.y;
}

vec3 shade(Surface s) {
  float n_dot_v = max(dot(s.n, s.v), 1e-4);
  vec3 f0 = mix(vec3(0.04), s.albedo, s.metallic);
  vec3 diffuse = s.albedo * (1.0 - s.metallic) * env_irradiance(s.n);
  float lod = sqrt(s.roughness) * frame.env.z;
  vec3 reflected = textureLod(env_tex, env_uv(reflect(-s.v, s.n)), lod).rgb;
  vec3 specular = reflected * env_brdf(f0, s.roughness, n_dot_v);
  float occlusion = s.ao * mix(0.35, 1.0, s.shadow);
  return (diffuse + specular) * occlusion * frame.env.y;
}
