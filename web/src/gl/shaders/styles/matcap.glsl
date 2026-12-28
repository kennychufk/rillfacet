// GLSL port of shaders/styles/matcap.wgsl: lighting baked into a sphere picture.
vec3 shade(Surface s) {
  vec3 n = to_view(s.n);
  vec4 m = textureLod(matcap_tex, vec2(n.x, -n.y) * 0.485 + 0.5, 0.0);
  vec3 tint = mix(vec3(1.0), s.albedo * 1.6, frame.style2.x);
  float occlusion = s.ao * mix(0.6, 1.0, s.shadow);
  return (m.rgb * tint + vec3(m.a)) * occlusion;
}
