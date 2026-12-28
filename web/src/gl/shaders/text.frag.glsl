// Signed-distance-field glyphs with a halo (shaders/overlay_text.wgsl fs_main).
precision highp float;
uniform highp sampler2D font_atlas;
in vec2 v_uv;
flat in vec4 v_color;
flat in vec4 v_halo;
flat in vec2 v_params;
out vec4 color;

void main() {
  float sdf = textureLod(font_atlas, v_uv, 0.0).r;
  float w = max(fwidth(sdf) * 0.7, 1e-3);
  float fill = smoothstep(0.5 - w, 0.5 + w, sdf);
  float edge = 0.5 - v_params.x;
  float halo = smoothstep(edge - w, edge + w, sdf) * v_halo.a;
  float a_fill = fill * v_color.a;
  float a = a_fill + halo * (1.0 - a_fill);
  vec3 rgb = mix(v_halo.rgb, v_color.rgb, a_fill / max(a, 1e-4));
  color = vec4(rgb * a, a) * v_params.y;
}
