// Fragments on the far side of the slice plane are cut away.
uniform bool sliced;  // the object is cut

bool clipped(vec3 p) {
  return sliced && dot(frame.slice.xyz, p) > frame.slice.w;
}
