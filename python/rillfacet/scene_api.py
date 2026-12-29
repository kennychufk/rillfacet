"""Backend-neutral scene for simulator visualizations.

Visualization code describes WHAT to show through a :class:`Scene`; backends
decide HOW: :class:`NativeBackend` drives an ``rillfacet.Viewer`` window, and
the web stream / eval recorder backends (rillfacet web viewer) send the same
calls to a browser or to disk. So one task visualization serves ``--gui``,
live streaming and replay.

The scene is split by how often things change, so streaming stays cheap:

- rigid meshes: body-local vertices and triangles once, then one pose per
  (instance, body) per frame (:class:`RigidMesh`);
- deformable meshes (cloth, soft bodies) and curves (ropes, rods): triangles
  and edges once, then every vertex per frame (:class:`DeformableMesh`,
  :class:`Curves`), optionally colored by a value per element
  (:class:`Quantity`);
- boxes, points, polylines: small geometry, resent when it changes;
- labels: world-anchored text, either fixed strings or VALUES formatted by
  the backend (``fmt``), so a stream carries numbers, not strings;
- channels: named value arrays (per-env metrics, batch stats) that panels
  and plots read. The native backend keeps them only for the application;
- images: uint8 camera images per instance and view (:class:`Images`), for
  the web viewer's camera panel. The native backend ignores them.

Handles keep their latest state, so a backend attached later (a browser
connecting mid-run) can be sent the whole scene.

Every object also carries DISPLAY DEFAULTS (:meth:`_Object.set_display`:
shown or hidden, opacity) that viewers start from; the user changes them in
the viewer (the native Structures list, the web Display panel), so they are
a starting point, not state that is streamed or recorded per frame. An
overlay that is only sometimes wanted is created hidden.

For camera rendering (``rillfacet.render``) a scene also carries what a
viewer ignores: PBR materials on rigid meshes (per instance, for domain
randomization), :class:`Light` s, a :class:`Background` (per-instance
panoramas the cameras see) and :class:`CameraSensor` s mounted on bodies.

Poses are ``[..., 7]`` = translation xyz + quaternion xyzw. Arrays may be
numpy or torch (CUDA ok); they are converted where a backend needs host data.
Colors are sRGB in 0..1.
"""
from __future__ import annotations

import numpy as np

__all__ = ["Scene", "Backend", "NativeBackend", "RigidMesh",
           "DeformableMesh", "Curves", "Quantity", "Boxes",
           "Points", "Polyline", "Labels", "Material", "Light",
           "Background", "CameraSensor", "Images", "box_mesh", "skin",
           "compose", "segment_palette", "tet_surface", "as_scene"]


def _host(a, dtype=np.float32) -> np.ndarray:
    """numpy copy-free view of ``a`` (torch tensors are moved to the host)."""
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=dtype)


def _rgb(c) -> tuple:
    return tuple(float(x) for x in c)


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

#: Unit-box template: corners and outward-wound triangles.
_BOX_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
                        dtype=np.float32)
_BOX_TRIS = np.array([[0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7],
                      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
                     dtype=np.int32)


def box_mesh(lo, hi):
    """Axis-aligned boxes ``lo``/``hi`` ``[n, 3]`` as ONE mesh:
    ``([8n, 3] vertices, [12n, 3] triangles)``."""
    lo = np.asarray(lo, np.float32).reshape(-1, 3)
    hi = np.asarray(hi, np.float32).reshape(-1, 3)
    verts = lo[:, None, :] + _BOX_CORNERS[None] * (hi - lo)[:, None, :]
    tris = _BOX_TRIS[None] + (8 * np.arange(len(lo)))[:, None, None]
    return verts.reshape(-1, 3).astype(np.float32), tris.reshape(-1, 3)


def skin(local, vertex_body, poses):
    """World vertices of rigid bodies: ``local`` ``[V, 3]`` body-local
    vertices, ``vertex_body`` ``[V]`` their body index, ``poses``
    ``[n, B, 7]`` -> ``[n, V, 3]``. numpy or torch (same type as ``poses``;
    ``local`` / ``vertex_body`` must live on its device)."""
    if hasattr(poses, "detach"):
        import torch
        cross = torch.linalg.cross
    else:
        cross = np.cross
    p = poses[:, vertex_body]
    t, qv, qw = p[..., :3], p[..., 3:6], p[..., 6:7]
    u = 2.0 * cross(qv, local[None])
    return t + local[None] + qw * u + cross(qv, u)


def segment_palette(n):
    """``[n, 3]`` distinct colors, the native viewer's default segment colors
    (``SurfaceMesh::set_segments``): golden-ratio hue steps, soft
    saturation."""
    h = np.mod(0.61803398875 * np.arange(n) + 0.08, 1.0)
    rgb = np.clip(np.stack([np.abs(h * 6 - 3) - 1, 2 - np.abs(h * 6 - 2),
                            2 - np.abs(h * 6 - 4)], axis=-1), 0.0, 1.0)
    return ((0.92 * 0.45 + 0.55 * rgb) * 0.95).astype(np.float32)


def compose(a, b):
    """Pose product ``a * b`` of ``[..., 7]`` poses (broadcasting): pose
    ``b`` given in frame ``a``, expressed in ``a``'s parent frame. numpy or
    torch (both the same type)."""
    if hasattr(a, "detach"):
        import torch
        cross, cat = torch.linalg.cross, torch.cat
        a, b = torch.broadcast_tensors(a, b)
    else:
        cross, cat = np.cross, np.concatenate
        a, b = np.broadcast_arrays(np.asarray(a, np.float64),
                                   np.asarray(b, np.float64))
    av, aw, bv, bw = a[..., 3:6], a[..., 6:7], b[..., 3:6], b[..., 6:7]
    u = 2.0 * cross(av, b[..., :3])
    t = a[..., :3] + b[..., :3] + aw * u + cross(av, u)
    qv = aw * bv + bw * av + cross(av, bv)
    qw = aw * bw - (av * bv).sum(-1)[..., None]
    return cat([t, qv, qw], -1)


def tet_surface(vertices, tets):
    """The outer surface of a tetrahedral mesh: ``([T, 3] triangles, [T] the
    tetrahedron behind each)``, wound outward at ``vertices`` ``[V, 3]`` and
    numbered as the native viewer's volume meshes number theirs."""
    x = _host(vertices).reshape(-1, 3)
    tets = _host(tets, np.int64).reshape(-1, 4)
    # Each face with the corner opposite to it.
    f = tets[:, [[0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 3, 1], [1, 2, 3, 0]]]
    f = f.reshape(-1, 4)
    _, inverse, count = np.unique(np.sort(f[:, :3], axis=1), axis=0,
                                  return_inverse=True, return_counts=True)
    outer = count[inverse.reshape(-1)] == 1
    f, cell = f[outer], np.repeat(np.arange(len(tets)), 4)[outer]
    a, b, c, d = (x[f[:, k]].astype(np.float64) for k in range(4))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) > 0
    f[inward, 1], f[inward, 2] = f[inward, 2], f[inward, 1].copy()
    return f[:, :3].astype(np.uint32), cell


# --------------------------------------------------------------------------
# scene objects
# --------------------------------------------------------------------------

class _Object:
    kind = ""

    def __init__(self, scene: "Scene", name: str):
        self.scene, self.name = scene, name
        self.visible, self.opacity = True, 1.0

    def _changed(self, what: str) -> None:
        self.scene._update(self, what)

    def set_display(self, *, visible=None, opacity=None) -> None:
        """Display defaults: shown (``visible``) and ``opacity`` (0..1, below
        1 is see-through). Viewers start from them and let the user change
        them; they are part of the object's snapshot, not of its per-frame
        state."""
        if visible is not None:
            self.visible = bool(visible)
        if opacity is not None:
            self.opacity = float(opacity)
        self._changed("display")

    def display(self) -> dict | None:
        """The non-default display defaults, or None (snapshot attrs)."""
        d = {}
        if not self.visible:
            d["visible"] = False
        if self.opacity != 1.0:
            d["opacity"] = self.opacity
        return d or None

    def state(self) -> tuple:
        """``(attrs, arrays)``: everything needed to rebuild this object,
        as JSON-able attributes and numpy arrays (see
        :meth:`Scene.snapshot`)."""
        raise NotImplementedError


class Material:
    """A PBR metallic-roughness material (glTF 2.0's model): ``base_color``
    sRGB, ``metallic`` and ``roughness`` in 0..1, and an optional
    ``base_color_texture`` (an image path or an ``[H, W, 3|4]`` sRGB array,
    uint8 or 0..1 float) sampled at the mesh UVs (origin top-left, glTF's
    convention). The texture is multiplied by ``base_color``, as in glTF.

    ``normal_texture``: an optional tangent-space normal map (an image path
    or an ``[H, W, 3|4]`` array, uint8 or 0..1 float, read as LINEAR data)
    at the same UVs, glTF's ``normalTexture``: +x along increasing u, +y
    toward the image's top (decreasing v), +z out of the surface;
    ``normal_scale`` scales its x and y. The tangent frame comes from the
    UVs (no stored tangents), so mirrored mappings work. It changes the
    shading normal only (not silhouettes or shadows); Mitsuba and the raster
    backend render it. Not with ``solid_texture`` / ``uv_texture`` (those
    have their own ``bump``).

    ``solid_texture``: the base color and roughness come from a procedural
    SOLID (3D) texture evaluated at the body-local position instead of UVs
    (:mod:`rillfacet.solid_texture`: wood, marble, granite, ...; no UVs
    needed), with per-instance parameters
    :attr:`RigidMesh.material_solid_texture`
    (``set_materials(solid_texture=...)``). Until they are set, every
    instance shows the plain family in ``base_color`` and ``roughness``;
    after, those two are not used. ``bump`` also perturbs the shading
    normal by the texture's height (the parameters' ``bump``
    amplitude), at about twice the shading cost of a texture without
    it. Mitsuba, the raster backend and the Cycles backend (OSL: on OptiX
    and the CPU) render solid and UV textures.

    ``uv_texture``: the slot can instead take its base color and roughness
    from a procedural UV (2D) texture evaluated at the mesh's metric UVs
    (:mod:`rillfacet.uv_texture`: stripes, tiles, fabric, labels, ...),
    with per-instance parameters :attr:`RigidMesh.material_uv_texture`
    (``set_materials(uv_texture=...)``). A row of family ``none`` (the
    default) leaves that instance to the solid texture (when
    ``solid_texture`` is also set) or the ordinary material, so one slot
    can be plain, solid- or UV-textured per instance. Its triangles need
    UVs (:attr:`RigidMesh.slot_has_uvs`).

    ``transmission`` (0..1, > 0 makes the slot TRANSMISSIVE): a thin-walled
    dielectric sheet (IOR 1.5, light passes without bending), glTF's
    ``KHR_materials_transmission`` + ``thinWalled``. Of the light the wall
    does not reflect (Fresnel), ``transmission`` passes through tinted by
    the base color, scattered in proportion to the roughness (frosted:
    a blur of what lies behind); the rest is the diffuse lobe. Per instance
    in :attr:`RigidMesh.material_transmission` (``set_materials(
    transmission=...)``; 0 there draws that instance opaque). The raster,
    Mitsuba and Cycles backends render it; transmissive triangles cast no
    shadow in the raster backend, and the viewers draw them opaque."""

    def __init__(self, name, base_color=(0.8, 0.8, 0.8), metallic=0.0,
                 roughness=0.5, base_color_texture=None, solid_texture=False,
                 bump=False, uv_texture=False, normal_texture=None,
                 normal_scale=1.0, transmission=0.0):
        self.name = str(name)
        self.base_color = _rgb(base_color)
        self.metallic, self.roughness = float(metallic), float(roughness)
        self.base_color_texture = base_color_texture
        self.solid_texture, self.bump = bool(solid_texture), bool(bump)
        self.uv_texture = bool(uv_texture)
        if ((self.solid_texture or self.uv_texture)
                and base_color_texture is not None):
            raise ValueError("Material: solid_texture / uv_texture or "
                             "base_color_texture, not both")
        if self.bump and not (self.solid_texture or self.uv_texture):
            raise ValueError("Material: bump needs solid_texture=True or "
                             "uv_texture=True")
        self.normal_texture = normal_texture
        self.normal_scale = float(normal_scale)
        self.transmission = float(np.clip(transmission, 0.0, 1.0))
        if self.procedurally_textured and normal_texture is not None:
            raise ValueError("Material: solid_texture / uv_texture or "
                             "normal_texture, not both (use bump)")

    @property
    def procedurally_textured(self) -> bool:
        """A solid- or UV-texture slot."""
        return self.solid_texture or self.uv_texture

    def state(self) -> dict:
        def ref(tex):
            return tex if isinstance(tex, str) else None if tex is None else "<array>"
        d = dict(name=self.name, base_color=self.base_color,
                 metallic=self.metallic, roughness=self.roughness,
                 texture=ref(self.base_color_texture),
                 solid_texture=self.solid_texture,
                 uv_texture=self.uv_texture, bump=self.bump)
        if self.normal_texture is not None:
            d.update(normal_texture=ref(self.normal_texture),
                     normal_scale=self.normal_scale)
        if self.transmission > 0:
            d["transmission"] = self.transmission
        return d

    @property
    def transmissive(self) -> bool:
        """A thin-walled transmissive slot (``transmission`` > 0)."""
        return self.transmission > 0

    def __repr__(self):
        kinds = [k for k, on in (("solid texture", self.solid_texture),
                                 ("UV texture", self.uv_texture)) if on]
        kind = (", textured" if self.base_color_texture is not None
                else ", " + " / ".join(kinds) + (" + bump" if self.bump
                                                 else "")
                if kinds else "")
        if self.normal_texture is not None:
            kind += ", normal map"
        return (f"Material({self.name!r}, base_color={self.base_color}, "
                f"metallic={self.metallic}, roughness={self.roughness}{kind})")


class RigidMesh(_Object):
    """Rigid bodies of one simulator, drawn for ``instances`` copies (envs).

    ``local_vertices`` ``[V, 3]`` are body-local, ``vertex_body`` ``[V]`` the
    body of each vertex, ``triangles`` ``[T, 3]`` index them, and
    ``body_triangle_offsets`` ``[B+1]`` group the triangles by body (bodies
    in order, contiguous). A segment is one (instance, body):
    ``segment = instance * B + body``. ``offsets`` ``[instances, 3]`` shift
    each instance render-side (a display grid). Segment names are
    ``"<instance name>/<body name>"`` (just the body name for one instance);
    ``instance_names`` default to ``env0``, ``env1``, ...

    Appearance for camera renderers (viewers ignore it): ``normals`` and
    ``uvs`` ``[V, 3|2]`` (body-local), ``metric_uvs`` ``[V, 2]`` (UVs in
    meters for UV textures, NaN where none,
    :func:`rillfacet.assets.metric_uvs`; default: ``uvs`` rescaled per
    body), and ``materials`` (a list of
    :class:`Material`) with ``triangle_material`` ``[T]`` the material slot
    of each triangle. Each instance has its own copy of every slot's
    parameters (:meth:`set_materials`), so appearance is randomized per env
    by writing arrays; solid-texture materials have a row of solid texture
    parameters per instance (:attr:`material_solid_texture`), UV-texture
    materials a row of UV texture parameters (:attr:`material_uv_texture`).
    Without
    materials, renderers shade each segment with its segment color
    (roughness 0.5, not metallic)."""
    kind = "rigid_mesh"

    def __init__(self, scene, name, local_vertices, vertex_body, triangles,
                 body_triangle_offsets, *, instances=1, offsets=None,
                 body_names=None, instance_names=None, colors=None,
                 smooth=False, normals=None, uvs=None, materials=None,
                 triangle_material=None, metric_uvs=None):
        super().__init__(scene, name)
        self.local_vertices = _host(local_vertices)
        self.vertex_body = np.asarray(vertex_body, np.int64)
        self.triangles = np.asarray(triangles, np.uint32).reshape(-1, 3)
        self.body_triangle_offsets = np.asarray(body_triangle_offsets,
                                                np.int64)
        self.num_bodies = len(self.body_triangle_offsets) - 1
        self.instances = int(instances)
        self.offsets = (np.zeros((self.instances, 3), np.float32)
                        if offsets is None
                        else _host(offsets).reshape(self.instances, 3))
        B = self.num_bodies
        self.body_names = (list(body_names) if body_names is not None
                           else [f"body{b}" for b in range(B)])
        self.instance_names = (list(instance_names)
                               if instance_names is not None
                               else [f"env{k}" for k in range(self.instances)])
        base = np.broadcast_to(np.asarray(
            colors if colors is not None else (0.49, 0.678, 0.8),
            np.float32), (B, 3))
        self.segment_colors = np.tile(base, (self.instances, 1)).copy()
        self.segment_visible = np.ones(self.instances * B, bool)
        self.smooth = bool(smooth)
        self.poses = None                  # [instances, B, 7] once set
        self.world_vertices = None         # optional exact vertices (native)
        V, T = len(self.local_vertices), len(self.triangles)
        self.normals = (None if normals is None
                        else _host(normals).reshape(V, 3))
        self.uvs = None if uvs is None else _host(uvs).reshape(V, 2)
        if metric_uvs is not None:
            self.metric_uvs = _host(metric_uvs).reshape(V, 2)
        elif self.uvs is not None:
            from .assets import metric_uvs as _metric
            self.metric_uvs = np.full((V, 2), np.nan, np.float32)
            for b in range(self.num_bodies):
                t = self.triangles[self.body_triangle_offsets[b]:
                                   self.body_triangle_offsets[b + 1]]
                vs = np.unique(t)
                if len(vs):
                    idx = np.searchsorted(vs, t)
                    self.metric_uvs[vs] = _metric(self.local_vertices[vs],
                                                  idx, self.uvs[vs])
        else:
            self.metric_uvs = None
        self.materials = list(materials) if materials else []
        if self.materials:
            self.triangle_material = (
                np.zeros(T, np.int32) if triangle_material is None
                else np.asarray(triangle_material, np.int32).reshape(T))
            if self.triangle_material.max(initial=0) >= len(self.materials):
                raise ValueError("RigidMesh: triangle_material out of range")
        elif triangle_material is not None:
            raise ValueError("RigidMesh: triangle_material needs materials")
        else:
            self.triangle_material = None
        M, I = len(self.materials), self.instances
        self.material_base_color = np.tile(np.asarray(
            [m.base_color for m in self.materials], np.float32
        ).reshape(1, M, 3), (I, 1, 1))
        self.material_metallic = np.tile(np.asarray(
            [m.metallic for m in self.materials], np.float32), (I, 1))
        self.material_roughness = np.tile(np.asarray(
            [m.roughness for m in self.materials], np.float32), (I, 1))
        #: ``[instances, M]`` transmission (read on transmissive slots only)
        self.material_transmission = np.tile(np.asarray(
            [m.transmission for m in self.materials], np.float32), (I, 1))
        #: ``[instances, M, K]`` solid texture parameters (rows of every
        #: slot; read for the solid-texture ones), None without
        #: solid-texture materials
        self.material_solid_texture = None
        if any(m.solid_texture for m in self.materials):
            from .solid_texture import default_params
            self.material_solid_texture = default_params(self.materials, I)
        #: ``[instances, M, K]`` UV texture parameters (family ``none``
        #: until set), None without UV-texture materials
        self.material_uv_texture = None
        if any(m.uv_texture for m in self.materials):
            from .uv_texture import default_params as uv_default
            self.material_uv_texture = uv_default(self.materials, I)
            used = np.bincount(self.triangle_material,
                               minlength=len(self.materials)) > 0
            bad = [m.name for m, ok, u in zip(self.materials,
                                              self.slot_has_uvs, used)
                   if m.uv_texture and u and not ok]
            if bad:
                import warnings
                warnings.warn(f"RigidMesh {name!r}: UV-texture materials "
                              f"{bad} have triangles without UVs (drawn at "
                              "UV 0 there)")

    @property
    def slot_has_uvs(self) -> np.ndarray:
        """``[M]`` bool: every triangle of the material slot has finite
        metric UVs (slots without triangles: False), i.e. it can show a UV
        texture."""
        M = len(self.materials)
        if self.metric_uvs is None or not M:
            return np.zeros(M, bool)
        tri_ok = np.isfinite(self.metric_uvs[self.triangles]).all((1, 2))
        bad = np.bincount(self.triangle_material[~tri_ok], minlength=M)
        used = np.bincount(self.triangle_material, minlength=M)
        return (bad == 0) & (used > 0)

    @property
    def num_segments(self) -> int:
        """``instances * num_bodies``."""
        return self.instances * self.num_bodies

    def segment_names(self) -> list:
        """Name of every segment."""
        if self.instances == 1:
            return list(self.body_names)
        return [f"{k}/{n}" for k in self.instance_names
                for n in self.body_names]

    def set_poses(self, poses, world_vertices=None) -> None:
        """Body poses ``[instances, B, 7]``. ``world_vertices``
        ``[instances * V, 3]`` (un-offset), when the caller already has them
        (a simulator's own vertex buffer), lets a backend that draws
        vertices use them as is instead of skinning. It may be a
        zero-argument callable, evaluated only by a backend that uses it."""
        self.poses = poses
        self.world_vertices = world_vertices
        self._changed("poses")

    def set_segment_color(self, segment: int, rgb) -> None:
        """Color of one segment (sRGB); ``segment = instance * B + body``."""
        self.segment_colors[int(segment)] = _rgb(rgb)
        self._changed("colors")

    def set_segment_colors(self, colors) -> None:
        """Every segment's color at once, ``[num_segments, 3]`` (one update
        for a recolor of many segments)."""
        self.segment_colors[:] = _host(colors).reshape(-1, 3)
        self._changed("colors")

    def set_segment_visible(self, segment: int, on: bool) -> None:
        """Show or hide one segment."""
        self.segment_visible[int(segment)] = bool(on)
        self._changed("visibility")

    def material_index(self, name: str) -> int:
        """Slot of the material called ``name``."""
        for i, m in enumerate(self.materials):
            if m.name == name:
                return i
        raise KeyError(f"RigidMesh {self.name!r}: no material {name!r}")

    def set_materials(self, base_color=None, metallic=None,
                      roughness=None, solid_texture=None,
                      uv_texture=None, transmission=None) -> None:
        """Per-instance material parameters: ``base_color`` broadcasts to
        ``[instances, M, 3]`` (sRGB), ``metallic`` / ``roughness`` to
        ``[instances, M]`` (so does ``transmission``, used on the
        slots made with ``Material(transmission > 0)``), ``solid_texture``
        (parameter rows of
        :mod:`rillfacet.solid_texture`, e.g. ``solid_texture.sample_params(
        rng, (E, M))``) and ``uv_texture`` (rows of
        :mod:`rillfacet.uv_texture`) to ``[instances, M, K]``; None keeps
        the current values.
        E.g. ``base_color=rng.uniform(0, 1, (E, M, 3))`` randomizes every
        slot of every env; write a slice of :attr:`material_base_color` and
        pass it back to change a few."""
        I, M = self.instances, len(self.materials)
        if solid_texture is not None:
            if self.material_solid_texture is None:
                raise ValueError(f"RigidMesh {self.name!r}: no "
                                 "solid-texture material")
            self.material_solid_texture = np.ascontiguousarray(np.broadcast_to(
                _host(solid_texture), self.material_solid_texture.shape))
        if uv_texture is not None:
            if self.material_uv_texture is None:
                raise ValueError(f"RigidMesh {self.name!r}: no "
                                 "UV-texture material")
            self.material_uv_texture = np.ascontiguousarray(np.broadcast_to(
                _host(uv_texture), self.material_uv_texture.shape))
        if base_color is not None:
            self.material_base_color = np.ascontiguousarray(np.broadcast_to(
                _host(base_color), (I, M, 3)))
        if metallic is not None:
            self.material_metallic = np.ascontiguousarray(np.broadcast_to(
                _host(metallic), (I, M)))
        if roughness is not None:
            self.material_roughness = np.ascontiguousarray(np.broadcast_to(
                _host(roughness), (I, M)))
        if transmission is not None:
            self.material_transmission = np.ascontiguousarray(np.broadcast_to(
                _host(transmission), (I, M)), dtype=np.float32)
        self._changed("materials")

    def state(self):
        arrays = dict(local_vertices=self.local_vertices,
                      vertex_body=self.vertex_body.astype(np.int32),
                      triangles=self.triangles,
                      body_triangle_offsets=self.body_triangle_offsets
                      .astype(np.int32),
                      offsets=self.offsets,
                      segment_colors=self.segment_colors,
                      segment_visible=self.segment_visible)
        if self.poses is not None:
            arrays["poses"] = _host(self.poses)
        attrs = dict(instances=self.instances, body_names=self.body_names,
                     instance_names=self.instance_names, smooth=self.smooth)
        if self.normals is not None:
            arrays["normals"] = self.normals
        if self.uvs is not None:
            arrays["uvs"] = self.uvs
        if self.metric_uvs is not None:
            arrays["metric_uvs"] = self.metric_uvs
        if self.materials:
            attrs["materials"] = [m.state() for m in self.materials]
            arrays.update(triangle_material=self.triangle_material,
                          material_base_color=self.material_base_color,
                          material_metallic=self.material_metallic,
                          material_roughness=self.material_roughness)
            if any(m.transmissive for m in self.materials):
                arrays["material_transmission"] = self.material_transmission
            if self.material_solid_texture is not None:
                arrays["material_solid_texture"] = self.material_solid_texture
            if self.material_uv_texture is not None:
                arrays["material_uv_texture"] = self.material_uv_texture
        return attrs, arrays


#: The colormaps of the native viewer (``rillfacet.colormap_names()``).
COLORMAPS = ("viridis", "turbo", "coolwarm", "plasma", "magma", "inferno",
             "cividis", "RdBu_r", "twilight", "jet", "gray")


class Quantity:
    """What an object is colored by: one number per element, e.g. a cloth's
    speed, through a ``colormap`` (:data:`COLORMAPS`) spanning ``range``
    ``(lo, hi)``, with a legend ``"<object>: <name> (<unit>)"``. Without a
    range it spans the values: the current frame's, or all of a recording's.

    ``on``: ``"vertex"`` (the default), ``"face"`` (meshes), ``"cell"`` (the
    tetrahedra of a soft body, shown on its surface) or ``"edge"``
    (curves)."""
    ON = ("vertex", "face", "cell", "edge")

    def __init__(self, name, on="vertex", *, range=None, colormap="viridis",
                 unit=""):
        if on not in self.ON:
            raise ValueError(f"Quantity: on must be one of {self.ON}")
        if colormap not in COLORMAPS:
            raise ValueError(f"Quantity: no colormap {colormap!r}, "
                             f"one of {COLORMAPS}")
        self.name, self.on, self.unit = str(name), on, str(unit)
        self.colormap = colormap
        self.range = (None if range is None
                      else (float(range[0]), float(range[1])))

    @property
    def label(self) -> str:
        return f"{self.name} ({self.unit})" if self.unit else self.name

    def state(self) -> dict:
        # The surface of a soft body has no cells, only faces.
        return dict(name=self.name, unit=self.unit, colormap=self.colormap,
                    on="face" if self.on == "cell" else self.on,
                    range=self.range)


def _quantity(q, allowed, what):
    """``q`` (a :class:`Quantity`, its name or None), checked."""
    q = Quantity(q) if isinstance(q, str) else q
    if q is not None and q.on not in allowed:
        raise ValueError(f"{what}: a quantity on {q.on!r}, not one of "
                         f"{allowed}")
    return q


def _reshape(a, shape, what):
    """``a`` (numpy, or a torch tensor on any device) as float ``shape``."""
    if not hasattr(a, "detach"):
        a = np.asarray(a, np.float32)
    if int(np.prod(a.shape)) != int(np.prod(shape)):
        raise ValueError(f"{what}: expected {tuple(shape)}, "
                         f"got {tuple(a.shape)}")
    return a.reshape(shape)


class _Deforming(_Object):
    """Vertices that all move, for ``instances`` copies (envs) shifted
    render-side by ``offsets``. ``vertices`` ``[instances, V, 3]`` and
    ``values`` ``[instances, M]`` hold the latest state (references: numpy,
    or torch on any device)."""

    def __init__(self, scene, name, vertices, *, instances, offsets, color,
                 instance_names, quantity, pick=None):
        super().__init__(scene, name)
        shape = np.shape(vertices)
        if len(shape) not in (2, 3) or shape[-1] != 3:
            raise ValueError(f"{type(self).__name__}: vertices must be "
                             "[V, 3] or [instances, V, 3]")
        I = shape[0] if len(shape) == 3 else 1
        self.instances = I if instances is None else int(instances)
        if I not in (1, self.instances):
            raise ValueError(f"{type(self).__name__}: vertices of {I} "
                             f"instances, not {self.instances}")
        self.offsets = (np.zeros((self.instances, 3), np.float32)
                        if offsets is None
                        else _host(offsets).reshape(self.instances, 3))
        self.instance_names = (list(instance_names)
                               if instance_names is not None
                               else [f"env{k}" for k in range(self.instances)])
        self.color = _rgb(color)
        self.quantity = quantity
        #: The vertices shown, of those the setters take (None: all of them)
        self._pick = pick
        self._given = shape[-2]
        self.num_vertices = self._given if pick is None else len(pick)
        self._gathers: dict = {}
        self.values = None
        if I < self.instances:
            vertices = np.broadcast_to(_host(vertices).reshape(1, -1, 3),
                                       (self.instances, shape[-2], 3))
        self.vertices = self._vertices(vertices)

    def _gather(self, x, index, key):
        """``x[:, index]``, on the device of ``x``."""
        if hasattr(x, "detach"):
            import torch
            k = (key, str(x.device))
            if k not in self._gathers:
                self._gathers[k] = torch.as_tensor(index, device=x.device)
            return x[:, self._gathers[k]]
        return x[:, index]

    def _vertices(self, v):
        v = _reshape(v, (self.instances, self._given, 3),
                     f"{self.name!r} vertices")
        return v if self._pick is None else self._gather(v, self._pick, "v")

    def _values(self, values):
        """``values`` as ``[instances, M]`` for the elements drawn."""
        if self.quantity is None:
            raise ValueError(f"{self.name!r}: values need a quantity")
        index = self._pick if self.quantity.on == "vertex" else None
        n = self._given if index is not None else self.num_values
        v = _reshape(values, (self.instances, n), f"{self.name!r} values")
        return v if index is None else self._gather(v, index, "v")

    @property
    def num_values(self) -> int:
        """Values per instance that the quantity needs."""
        raise NotImplementedError

    def set_vertices(self, vertices, values=None) -> None:
        """Every vertex, ``[instances, V, 3]`` (one instance: ``[V, 3]``),
        and with a quantity its ``values`` ``[instances, M]``."""
        self.vertices = self._vertices(vertices)
        if values is not None:
            self.values = self._values(values)
        self._changed("vertices")
        if values is not None:
            self._changed("values")

    def set_values(self, values) -> None:
        """New ``values`` ``[instances, M]`` for the quantity, vertices unchanged."""
        self.values = self._values(values)
        self._changed("values")

    def state(self):
        attrs = dict(instances=self.instances, color=self.color,
                     instance_names=self.instance_names,
                     num_vertices=self.num_vertices,
                     quantity=(None if self.quantity is None
                               else self.quantity.state()))
        arrays = dict(offsets=self.offsets, vertices=_host(self.vertices))
        if self.values is not None:
            arrays["values"] = _host(self.values)
        return attrs, arrays


class DeformableMesh(_Deforming):
    """A triangle mesh whose vertices all move, e.g. cloth, or the outer
    surface of a soft body (:meth:`Scene.soft_body`).

    ``triangles`` ``[T, 3]`` index one instance's vertices; ``smooth``
    interpolates normals over the mesh. An instance is one segment ("body")
    in the viewers. ``quantity`` (a :class:`Quantity`, or just its name)
    colors it by the ``values`` given with every
    :meth:`~_Deforming.set_vertices`, one per vertex or face."""
    kind = "mesh"

    def __init__(self, scene, name, vertices, triangles, *, instances=None,
                 offsets=None, color=(0.30, 0.58, 0.86), smooth=True,
                 instance_names=None, quantity=None, _pick=None, _cells=None):
        self.triangles = _host(triangles, np.uint32).reshape(-1, 3)
        q = _quantity(quantity, ("vertex", "face") if _cells is None
                      else ("vertex", "face", "cell"), "DeformableMesh")
        #: Of a soft body: the tetrahedron behind each triangle
        self.cells, self._num_cells = _cells or (None, 0)
        self.smooth = bool(smooth)
        super().__init__(scene, name, vertices, instances=instances,
                         offsets=offsets, color=color,
                         instance_names=instance_names, quantity=q,
                         pick=_pick)
        if self.triangles.max(initial=0) >= max(self.num_vertices, 1):
            raise ValueError(f"DeformableMesh {name!r}: triangle index out "
                             "of range")

    @property
    def num_values(self) -> int:
        return dict(vertex=self.num_vertices, face=len(self.triangles),
                    cell=self._num_cells)[self.quantity.on]

    def _values(self, values):
        v = super()._values(values)
        return (self._gather(v, self.cells, "c")
                if self.quantity.on == "cell" else v)

    def segment_names(self) -> list:
        return [self.name] if self.instances == 1 else self.instance_names

    def state(self):
        attrs, arrays = super().state()
        return (dict(attrs, smooth=self.smooth),
                dict(arrays, triangles=self.triangles))


class Curves(_Deforming):
    """Tubes of ``radius`` along edges between moving vertices: ropes, rods,
    cables. ``edges`` ``[E, 2]`` index one instance's vertices (default: one
    rope through all of them). ``quantity`` colors them by a value per vertex
    or per edge, as :class:`DeformableMesh`."""
    kind = "curves"

    def __init__(self, scene, name, vertices, edges=None, *, radius=0.01,
                 instances=None, offsets=None, color=(0.30, 0.58, 0.86),
                 instance_names=None, quantity=None):
        n = np.shape(vertices)[-2]
        self.edges = (np.stack([np.arange(n - 1), np.arange(1, n)], 1)
                      .astype(np.uint32) if edges is None
                      else _host(edges, np.uint32).reshape(-1, 2))
        if self.edges.max(initial=0) >= max(n, 1):
            raise ValueError(f"Curves {name!r}: edge index out of range")
        self.radius = float(radius)
        super().__init__(scene, name, vertices, instances=instances,
                         offsets=offsets, color=color,
                         instance_names=instance_names,
                         quantity=_quantity(quantity, ("vertex", "edge"),
                                            "Curves"))

    @property
    def num_values(self) -> int:
        return (self.num_vertices if self.quantity.on == "vertex"
                else len(self.edges))

    def state(self):
        attrs, arrays = super().state()
        return (dict(attrs, radius=self.radius),
                dict(arrays, edges=self.edges))


class Boxes(_Object):
    """Axis-aligned boxes ``lo``/``hi`` ``[n, 3]``, one color or one per
    box."""
    kind = "boxes"

    def __init__(self, scene, name, lo, hi, color=(0.8, 0.8, 0.8),
                 colors=None):
        super().__init__(scene, name)
        self.color = _rgb(color)
        self.lo = self.hi = self.colors = None
        self._set(lo, hi, colors)

    def _set(self, lo, hi, colors):
        self.lo = _host(lo).reshape(-1, 3)
        self.hi = _host(hi).reshape(-1, 3)
        self.colors = None if colors is None else _host(colors).reshape(-1, 3)

    def set_boxes(self, lo, hi, colors=None) -> None:
        """New corners ``[n, 3]``. Their number may change, except in a
        recording."""
        self._set(lo, hi, colors)
        self._changed("boxes")

    def state(self):
        arrays = dict(lo=self.lo, hi=self.hi)
        if self.colors is not None:
            arrays["colors"] = self.colors
        return dict(color=self.color), arrays


class Points(_Object):
    """Spheres at ``points`` ``[n, 3]``, all of one ``radius`` or each of its
    own (``radii`` ``[n]``). With a ``quantity`` (a :class:`Quantity` or its
    name) they are colored by the ``values`` ``[n]`` given with the points."""
    kind = "points"

    def __init__(self, scene, name, points, color, radius, quantity=None):
        super().__init__(scene, name)
        self.points = _host(points).reshape(-1, 3)
        self.color, self.radius = _rgb(color), float(radius)
        self.quantity = _quantity(quantity, ("vertex",), "Points")
        self.radii = self.values = None

    def set_points(self, points, radii=None, values=None) -> None:
        """New ``points`` ``[n, 3]`` with their ``radii`` and ``values``
        ``[n]``. NaN points are not drawn. Their number may change, except
        in a recording."""
        p = _host(points).reshape(-1, 3)
        if values is not None:
            if self.quantity is None:
                raise ValueError(f"{self.name!r}: values need a quantity")
            values = _reshape(_host(values), (len(p),),
                              f"{self.name!r} values")
        self.points, self.values = p, values
        self.radii = None if radii is None else _host(radii).reshape(-1)
        self._changed("points")

    def state(self):
        arrays = dict(points=self.points)
        if self.radii is not None:
            arrays["radii"] = self.radii
        if self.values is not None:
            arrays["values"] = self.values
        return (dict(color=self.color, radius=self.radius,
                     quantity=(None if self.quantity is None
                               else self.quantity.state())), arrays)


class Polyline(_Object):
    """A tube through ``points`` ``[n, 3]``."""
    kind = "polyline"

    def __init__(self, scene, name, points, color, radius, closed=False):
        super().__init__(scene, name)
        self.points = _host(points).reshape(-1, 3)
        self.color, self.radius = _rgb(color), float(radius)
        self.closed = bool(closed)

    def set_points(self, points) -> None:
        """New ``points`` ``[n, 3]``. Their number may change, except in a
        recording: there, repeat the last point of a path that grows."""
        self.points = _host(points).reshape(-1, 3)
        self._changed("points")

    def state(self):
        return (dict(color=self.color, radius=self.radius,
                     closed=self.closed), dict(points=self.points))


class Labels(_Object):
    """Screen-facing text at world ``anchors`` ``[n, 3]``.

    Either fixed ``texts`` (one per anchor), or VALUES shown through
    ``fmt`` (``"{:.3f}"``): :meth:`set_values` updates the numbers and each
    backend formats them itself. ``world_height`` > 0 makes the text that
    tall in world units (it shrinks with distance), else ``size_px``
    pixels. ``align`` (0..1, 0..1) places the anchor within the text box."""
    kind = "labels"

    def __init__(self, scene, name, anchors, *, texts=None, fmt=None,
                 color=(1.0, 1.0, 1.0, 1.0), align=(0.0, 0.0),
                 world_height=0.0, size_px=14.0):
        super().__init__(scene, name)
        if (texts is None) == (fmt is None):
            raise ValueError("Labels: pass exactly one of texts / fmt")
        self.anchors = _host(anchors).reshape(-1, 3)
        self.texts = None if texts is None else [str(t) for t in texts]
        self.fmt = fmt
        self.values = (None if fmt is None
                       else np.zeros(len(self.anchors), np.float32))
        c = tuple(float(x) for x in color)
        self.color = c if len(c) == 4 else c + (1.0,)
        self.align = tuple(float(x) for x in align)
        self.world_height, self.size_px = float(world_height), float(size_px)

    def set_values(self, values) -> None:
        """New numbers ``[n]``, shown through ``fmt``."""
        self.values = _host(values).reshape(-1)
        self._changed("values")

    def set_texts(self, texts) -> None:
        """New fixed texts, one per anchor. Recordings keep the first ones: use
        values for text that changes."""
        self.texts = [str(t) for t in texts]
        self._changed("texts")

    def state(self):
        attrs = dict(texts=self.texts, fmt=self.fmt, color=self.color,
                     align=self.align, world_height=self.world_height,
                     size_px=self.size_px)
        arrays = dict(anchors=self.anchors)
        if self.values is not None:
            arrays["values"] = self.values
        return attrs, arrays

    def strings(self) -> list:
        if self.texts is not None:
            return self.texts
        return [self.fmt.format(float(x)) for x in self.values]


class Light(_Object):
    """A light shared by every instance (env) of the scene.

    ``type``: ``"directional"`` (``direction`` it shines along, world;
    ``intensity`` = irradiance), ``"ambient"`` (uniform sky radiance
    ``intensity``, also the background) or ``"envmap"`` (an equirectangular
    HDR/LDR image ``envmap``, z-up, scaled by ``intensity``). ``color`` is
    linear RGB. Per-env lighting variation is left to the cameras'
    :attr:`CameraSensor.gain` (exposure / white balance)."""
    kind = "light"
    TYPES = ("directional", "ambient", "envmap")

    def __init__(self, scene, name, type="directional", *, intensity=1.0,
                 color=(1.0, 1.0, 1.0), direction=(0.0, 0.0, -1.0),
                 envmap=None):
        super().__init__(scene, name)
        if type not in self.TYPES:
            raise ValueError(f"Light: type must be one of {self.TYPES}")
        if type == "envmap" and envmap is None:
            raise ValueError("Light: envmap needs an image path")
        self.type = type
        self.intensity, self.color = float(intensity), _rgb(color)
        self.direction = _rgb(direction)
        self.envmap = envmap

    def set(self, *, intensity=None, color=None, direction=None) -> None:
        """Change some of the light's values."""
        if intensity is not None:
            self.intensity = float(intensity)
        if color is not None:
            self.color = _rgb(color)
        if direction is not None:
            self.direction = _rgb(direction)
        self._changed("light")

    def state(self):
        return (dict(type=self.type, intensity=self.intensity,
                     color=self.color, direction=self.direction,
                     envmap=self.envmap), {})


class Background(_Object):
    """Per-instance panoramas that the cameras SEE where they see no
    geometry: SEEN ONLY, they light nothing (the :class:`Light` s still do,
    shared by every instance), so a backend just looks them up for the
    camera rays that miss.

    ``images``: a pool of ``N`` equirectangular panoramas ``[N, H, W, 3]``
    (linear RGB, HDR allowed; numpy or torch), z-up with
    :class:`Light`'s envmap mapping (e.g. :func:`rillfacet.sky.sky_images`).
    Each instance shows panorama :attr:`index` (``-1`` = none: the lights'
    background, the ambient color and the envmap, as without a
    background), rotated by :attr:`yaw` (radians, counterclockwise about +z
    seen from above: a feature at azimuth ``a`` in the image is seen at
    ``a + yaw``) and scaled by :attr:`intensity`. :meth:`set` changes them
    per instance at the cost of a small buffer write, e.g. a new draw for
    the envs that start an episode; new images mean a new background
    (``scene.background`` with the same name). One background per scene."""
    kind = "background"

    def __init__(self, scene, name, images, *, instances=1, index=None,
                 yaw=None, intensity=None):
        super().__init__(scene, name)
        imgs = _host(images)
        if imgs.ndim != 4 or imgs.shape[-1] != 3:
            raise ValueError("Background: images must be [N, H, W, 3]")
        self.images = np.ascontiguousarray(imgs)
        self.instances = int(instances)
        I = self.instances
        self.index = np.zeros(I, np.int32)
        self.yaw = np.zeros(I, np.float32)
        self.intensity = np.ones(I, np.float32)
        self._assign(index, yaw, intensity)

    @property
    def num_images(self) -> int:
        return len(self.images)

    def _assign(self, index, yaw, intensity):
        I = self.instances
        if index is not None:
            index = np.broadcast_to(np.asarray(index, np.int32), (I,))
            if np.any(index >= self.num_images) or np.any(index < -1):
                raise ValueError("Background: index out of range")
            self.index = index.copy()
        if yaw is not None:
            self.yaw = np.broadcast_to(_host(yaw), (I,)).copy()
        if intensity is not None:
            self.intensity = np.broadcast_to(_host(intensity), (I,)).copy()

    def set(self, *, index=None, yaw=None, intensity=None) -> None:
        """Per-instance panorama ``index`` ``[instances]`` (-1 = none),
        ``yaw`` and ``intensity`` (each broadcast; None keeps the current
        values). Write a slice of the attributes and pass them back to
        change a few instances."""
        self._assign(index, yaw, intensity)
        self._changed("background")

    def state(self):
        return (dict(instances=self.instances),
                dict(images=self.images.astype(np.float16), index=self.index,
                     yaw=self.yaw, intensity=self.intensity))


class Images(_Object):
    """Images to LOOK AT, e.g. what a vision policy saw: uint8 sRGB
    ``[instances, views, height, width, 3]``, ``views`` the names of the
    second axis. :meth:`set_images` holds a reference (numpy, or a torch
    tensor on any device); a stream copies it only for a client that asked
    for images, a recorder logs every call as the ``(name, "images")``
    track. Not scene content: a :class:`CameraSensor` renders from the
    scene, this only carries pixels the caller already has."""
    kind = "images"

    def __init__(self, scene, name, instances, views, height, width):
        super().__init__(scene, name)
        self.instances, self.views = int(instances), [str(v) for v in views]
        self.height, self.width = int(height), int(width)
        self.images = None

    @property
    def shape(self) -> tuple:
        return (self.instances, len(self.views), self.height, self.width, 3)

    def set_images(self, images) -> None:
        """New pixels, uint8 of :attr:`shape`."""
        if tuple(images.shape) != self.shape:
            raise ValueError(f"Images {self.name!r}: expected {self.shape}, "
                             f"got {tuple(images.shape)}")
        self.images = images
        self._changed("images")

    def state(self):
        return (dict(instances=self.instances, views=self.views,
                     height=self.height, width=self.width), {})


class CameraSensor(_Object):
    """A camera (an image sensor, not the viewer's camera) per instance.

    Intrinsics are OpenCV's: ``K`` ``[3, 3]`` for a ``width`` x ``height``
    image (pixel centers at integers) and optional distortion ``dist``
    (OpenCV order k1 k2 p1 p2 [k3 [k4 k5 k6 [s1 s2 s3 s4]]], tilt not
    supported). The camera frame is OpenCV's too: x right, y down, z
    forward. Per-instance intrinsics (domain randomization of the lens,
    e.g. a focus-dependent calibration): ``K`` ``[instances, 3, 3]`` and
    ``dist`` ``[instances, n]``; :attr:`per_instance_intrinsics` is then
    True, ``K`` / ``dist`` keep that shape and :meth:`intrinsics` gives
    one instance's. Not every renderer supports them (raster and Mitsuba
    do).

    ``mount`` (a :class:`RigidMesh` or its name) and ``body`` attach the
    camera to a body: its pose is that body's pose times ``local_pose``
    (``[7]`` or ``[instances, 7]``). Without a mount, ``local_pose`` is the
    camera's world pose and ``instances`` must be given.

    Per-instance lens and sensor values, for domain randomization:
    ``aperture_radius`` (m, 0 = pinhole; a lens of focal length f at
    f-number N has f / 2N) and ``focus_distance`` (m) give depth of field;
    ``gain`` ``[3]`` or ``[instances, 3]`` multiplies the linear RGB
    (exposure and white balance); ``vignetting`` is the fraction of light
    lost at the image corner farthest from the principal point (falloff
    ``1 - v r^2``, ``r`` = 1 there); ``shot_noise`` / ``read_noise`` add
    sensor noise of variance ``shot_noise * x + read_noise^2`` to each
    channel of the linear image ``x`` (white = 1). Renderers apply them in
    that order (:mod:`rillfacet.render.sensor`). ``near`` / ``far`` clip
    the z-depth.
    """
    kind = "camera_sensor"

    def __init__(self, scene, name, width, height, K, *, dist=None,
                 mount=None, body=0, local_pose=(0, 0, 0, 0, 0, 0, 1),
                 instances=None, near=0.01, far=10.0, aperture_radius=0.0,
                 focus_distance=1.0, gain=(1.0, 1.0, 1.0), vignetting=0.0,
                 shot_noise=0.0, read_noise=0.0):
        super().__init__(scene, name)
        self.width, self.height = int(width), int(height)
        self.mount = (None if mount is None
                      else mount if isinstance(mount, str) else mount.name)
        self.body = int(body)
        if self.mount is not None:
            m = scene.objects.get(self.mount)
            if not isinstance(m, RigidMesh):
                raise ValueError(f"CameraSensor: no rigid mesh {self.mount!r}")
            if not 0 <= self.body < m.num_bodies:
                raise ValueError("CameraSensor: body out of range")
            if instances is not None and int(instances) != m.instances:
                raise ValueError("CameraSensor: instances != the mount's")
            instances = m.instances
        elif instances is None:
            raise ValueError("CameraSensor: give a mount or instances")
        self.instances = int(instances)
        self._set_intrinsics(K, dist)
        self.near, self.far = float(near), float(far)
        self.local_pose = None
        self.set_local_pose(local_pose, _notify=False)
        self.aperture_radius = self.focus_distance = self.gain = None
        self.vignetting = self.shot_noise = self.read_noise = None
        self.set_lens(aperture_radius=aperture_radius,
                      focus_distance=focus_distance, gain=gain,
                      vignetting=vignetting, shot_noise=shot_noise,
                      read_noise=read_noise, _notify=False)

    def _set_intrinsics(self, K, dist) -> None:
        K = np.asarray(K, np.float64)
        per = K.ndim == 3 or (dist is not None
                              and np.asarray(dist).ndim == 2)
        I = self.instances
        if per:
            K = np.broadcast_to(K.reshape(-1, 3, 3), (I, 3, 3)).copy()
        else:
            K = K.reshape(3, 3)
        d = None if dist is None else np.asarray(dist, np.float64)
        if d is not None:
            d = (np.broadcast_to(d.reshape(-1, d.shape[-1]),
                                 (I, d.shape[-1])).copy() if per
                 else d.ravel())
            if not np.any(d):
                d = None
            elif d.shape[-1] > 12 and np.any(d[..., 12:]):
                raise ValueError("CameraSensor: tilted sensors (tau_x, "
                                 "tau_y) are not supported")
        self.per_instance_intrinsics = bool(per)
        self.K, self.dist = K, d

    def intrinsics(self, i=0):
        """``(K [3, 3], dist [n] | None)`` of instance ``i``."""
        if not self.per_instance_intrinsics:
            return self.K, self.dist
        return self.K[i], None if self.dist is None else self.dist[i]

    def set_local_pose(self, pose, _notify=True) -> None:
        """``[7]`` or ``[instances, 7]``: the camera in its mount body's
        frame (or in the world, without a mount). numpy or torch."""
        if hasattr(pose, "detach"):
            self.local_pose = pose.reshape(-1, 7).expand(self.instances, 7)
        else:
            self.local_pose = np.broadcast_to(
                np.asarray(pose, np.float32).reshape(-1, 7),
                (self.instances, 7)).copy()
        if _notify:
            self._changed("pose")

    def set_lens(self, *, aperture_radius=None, focus_distance=None,
                 gain=None, vignetting=None, shot_noise=None, read_noise=None,
                 _notify=True) -> None:
        """Per-instance (or shared) lens / sensor values."""
        I = self.instances
        for name, v in (("vignetting", vignetting), ("shot_noise", shot_noise),
                        ("read_noise", read_noise)):
            if v is not None:
                v = np.broadcast_to(_host(v), (I,)).astype(np.float32)
                if (v < 0).any() or (name == "vignetting" and (v > 1).any()):
                    raise ValueError(f"CameraSensor: {name} out of range")
                setattr(self, name, v.copy())
        if aperture_radius is not None:
            self.aperture_radius = np.broadcast_to(
                _host(aperture_radius), (I,)).copy()
        if focus_distance is not None:
            self.focus_distance = np.broadcast_to(
                _host(focus_distance), (I,)).copy()
        if gain is not None:
            self.gain = np.broadcast_to(_host(gain), (I, 3)).copy()
        if _notify:
            self._changed("lens")

    def world_poses(self):
        """``[instances, 7]`` camera poses in the world (env-local frame):
        the mount body's current poses composed with :attr:`local_pose`.
        torch if the mount's poses or the local pose are torch."""
        local = self.local_pose
        if self.mount is None:
            return local
        m = self.scene.objects.get(self.mount)
        if m is None:
            raise RuntimeError(f"CameraSensor {self.name!r}: mount "
                               f"{self.mount!r} was removed")
        if m.poses is None:
            raise RuntimeError(f"CameraSensor {self.name!r}: the mount has "
                               "no poses yet (set_poses)")
        body = m.poses[:, self.body]
        if hasattr(body, "detach") or hasattr(local, "detach"):
            import torch
            dev = body.device if hasattr(body, "device") else local.device
            body = torch.as_tensor(body, device=dev).float()
            local = torch.as_tensor(local, device=dev).float()
            return compose(body, local)
        return compose(np.asarray(body), local).astype(np.float32)

    def state(self):
        attrs = dict(width=self.width, height=self.height,
                     K=self.K.tolist(),
                     dist=None if self.dist is None else self.dist.tolist(),
                     mount=self.mount, body=self.body,
                     instances=self.instances, near=self.near, far=self.far)
        return attrs, dict(local_pose=_host(self.local_pose),
                           aperture_radius=self.aperture_radius,
                           focus_distance=self.focus_distance, gain=self.gain,
                           vignetting=self.vignetting,
                           shot_noise=self.shot_noise,
                           read_noise=self.read_noise)


# --------------------------------------------------------------------------
# scene + backends
# --------------------------------------------------------------------------

class Backend:
    """What a scene sends its changes to. ``create`` gets a new object,
    ``update`` the object and what changed ("poses", "colors",
    "visibility", "materials", "vertices", "boxes", "points", "values", "texts",
    "light", "background", "pose", "lens", "display"), ``remove`` its
    name. Backends skip
    the object kinds they do not draw. ``draw_overlay`` is called once per
    frame with every label set (immediate-mode viewers rebuild text each
    frame)."""

    def create(self, obj) -> None: ...
    def update(self, obj, what: str) -> None: ...
    def remove(self, name: str) -> None: ...
    def set_channels(self, channels: dict) -> None: ...   # the changed ones
    def look_at(self, eye, target) -> None: ...
    def draw_overlay(self, labels) -> None: ...


class Scene:
    """What to show: named objects, mirrored to every attached backend.

    Add objects with the methods below, keep the handles they return, and call
    the handles' setters every frame. Backends are passed here or attached
    later: :class:`NativeBackend` (a window or offscreen pictures),
    :class:`rillfacet.web.server.StreamBackend` (a browser, live),
    :class:`rillfacet.web.record.Recorder` (recordings, web pages) and the
    camera renderers of :mod:`rillfacet.render`. A scene without a backend is
    fine too: :func:`rillfacet.web.clip.write_html` takes it as it is.

    Units are up to you (labels say meters), z is up. Adding a name again
    replaces the object."""

    def __init__(self, *backends: Backend):
        self.backends = list(backends)
        self.objects: dict = {}
        self.channels: dict = {}
        self.camera = None                   # (eye, target) once set

    # -- backends -----------------------------------------------------------

    def add_backend(self, backend: Backend) -> None:
        """Attach a backend and send it everything shown so far."""
        self.backends.append(backend)
        for obj in self.objects.values():
            backend.create(obj)
        if self.camera is not None:
            backend.look_at(*self.camera)
        if self.channels:
            backend.set_channels(self.channels)

    def snapshot(self) -> dict:
        """The whole scene as data: ``{"objects": [{"kind", "name",
        "attrs", "arrays"}], "camera": (eye, target) | None, "channels":
        {name: array}}`` (host numpy arrays, JSON-able attrs). What a
        backend attached late, a record or a web client starts from."""
        objs = []
        for o in self.objects.values():
            attrs, arrays = o.state()
            disp = o.display()
            if disp is not None:
                attrs = dict(attrs, display=disp)
            objs.append(dict(kind=o.kind, name=o.name, attrs=attrs,
                             arrays=arrays))
        return dict(objects=objs, camera=self.camera,
                    channels={k: (v if np.isscalar(v) else _host(v))
                              for k, v in self.channels.items()})

    def backend(self, cls):
        """The first attached backend of type ``cls``, or None."""
        return next((b for b in self.backends if isinstance(b, cls)), None)

    # -- objects ------------------------------------------------------------

    def _add(self, obj):
        if obj.name in self.objects:
            self.remove(obj.name)
        self.objects[obj.name] = obj
        for b in self.backends:
            b.create(obj)
        return obj

    def _update(self, obj, what):
        for b in self.backends:
            b.update(obj, what)

    def remove(self, name: str) -> None:
        """Remove an object from every backend."""
        if self.objects.pop(name, None) is not None:
            for b in self.backends:
                b.remove(name)

    def rigid_mesh(self, name, local_vertices, vertex_body, triangles,
                   body_triangle_offsets, **kw) -> RigidMesh:
        """Bodies that only translate and rotate, e.g. a robot: geometry once,
        then :meth:`RigidMesh.set_poses` every frame.
        :func:`rillfacet.assets.merge_bodies` makes these arguments from one
        mesh per body. ``kw``: see :class:`RigidMesh`."""
        return self._add(RigidMesh(self, name, local_vertices, vertex_body,
                                   triangles, body_triangle_offsets, **kw))

    def boxes(self, name, lo, hi, color=(0.8, 0.8, 0.8),
              colors=None) -> Boxes:
        """Axis-aligned boxes between corners ``lo`` and ``hi`` ``[n, 3]``."""
        return self._add(Boxes(self, name, lo, hi, color, colors))

    def deformable_mesh(self, name, vertices, triangles,
                        **kw) -> DeformableMesh:
        """Cloth, or any mesh whose vertices all move."""
        return self._add(DeformableMesh(self, name, vertices, triangles, **kw))

    def soft_body(self, name, vertices, tets, *, smooth=False,
                  color=(0.42, 0.66, 0.72), **kw) -> DeformableMesh:
        """The outer surface of tetrahedra ``tets`` ``[C, 4]``. Its setters
        take ALL vertices of the tetrahedral mesh (and values per vertex, or
        per tetrahedron with ``Quantity(on="cell")``); only the surface is
        kept, sent and recorded."""
        n = np.shape(vertices)[-2]
        rest = _host(vertices).reshape(-1, n, 3)[0]
        tris, cells = tet_surface(rest, tets)
        pick, index = np.unique(tris, return_inverse=True)
        return self._add(DeformableMesh(
            self, name, vertices, index.reshape(-1, 3), smooth=smooth,
            color=color, _pick=pick.astype(np.int64),
            _cells=(cells, len(_host(tets, np.int64).reshape(-1, 4))), **kw))

    def curves(self, name, vertices, edges=None, **kw) -> Curves:
        """Ropes, rods, cables."""
        return self._add(Curves(self, name, vertices, edges, **kw))

    def points(self, name, points, color, radius, quantity=None) -> Points:
        """Spheres at ``points`` ``[n, 3]``."""
        return self._add(Points(self, name, points, color, radius, quantity))

    def polyline(self, name, points, color, radius,
                 closed=False) -> Polyline:
        """A tube through ``points`` ``[n, 3]``: a path, a trail, an axis."""
        return self._add(Polyline(self, name, points, color, radius, closed))

    def labels(self, name, anchors, **kw) -> Labels:
        """Text at world ``anchors`` ``[n, 3]``: ``texts=[...]``, or ``fmt=`` and
        :meth:`Labels.set_values` for numbers. ``kw``: see :class:`Labels`."""
        return self._add(Labels(self, name, anchors, **kw))

    def light(self, name, type="directional", **kw) -> Light:
        """A light for camera renderers; viewers ignore it."""
        return self._add(Light(self, name, type, **kw))

    def background(self, name, images, **kw) -> Background:
        """Panoramas that cameras see behind the scene, one per instance."""
        return self._add(Background(self, name, images, **kw))

    def camera_sensor(self, name, width, height, K, **kw) -> CameraSensor:
        """A camera per instance for the renderers of :mod:`rillfacet.render`."""
        return self._add(CameraSensor(self, name, width, height, K, **kw))

    def images(self, name, instances, views, height, width) -> Images:
        """Pictures the web viewer shows in its cameras panel."""
        return self._add(Images(self, name, instances, views, height, width))

    # -- per frame ----------------------------------------------------------

    def set_channels(self, **channels) -> None:
        """Named values (per-env arrays or scalars) for panels and plots.
        Backends are sent the channels passed here; :attr:`channels` keeps
        the latest value of every channel."""
        changed = {k: (v if np.isscalar(v) else _host(v))
                   for k, v in channels.items()}
        self.channels.update(changed)
        for b in self.backends:
            b.set_channels(changed)

    def look_at(self, eye, target) -> None:
        """Where viewers start: from world point ``eye`` toward ``target``."""
        self.camera = (tuple(map(float, eye)), tuple(map(float, target)))
        for b in self.backends:
            b.look_at(*self.camera)

    def draw_overlay(self) -> None:
        """Per-frame text for immediate-mode backends: call from the viewer
        callback (a native ``Viewer`` rebuilds its overlay every frame)."""
        labels = [o for o in self.objects.values() if isinstance(o, Labels)]
        for b in self.backends:
            b.draw_overlay(labels)


class NativeBackend(Backend):
    """Mirrors a :class:`Scene` into an ``rillfacet.Viewer``: rigid and
    deformable meshes and boxes become segmented surface meshes, points
    point clouds, curves and polylines curve networks, labels overlay
    text. Display defaults
    (:meth:`_Object.set_display`) set the structures' visible / opacity.
    :meth:`structure` returns the viewer structure behind an object for
    native-only features (picking, the inspector)."""

    def __init__(self, viewer):
        from . import _rillfacet as native
        self.v = viewer
        self._native = native
        self._skin_cache: dict = {}        # rigid mesh name -> device arrays
        self._colored: set = set()         # objects colored by their quantity

    def structure(self, name: str):
        return self.v.scene.get(name)

    # -- create / update ----------------------------------------------------

    def create(self, obj) -> None:
        sc = self.v.scene
        if isinstance(obj, RigidMesh):
            m = sc.add_mesh(obj.name)
            V = len(obj.local_vertices)
            tris = (obj.triangles[None].astype(np.int64)
                    + V * np.arange(obj.instances)[:, None, None])
            T = int(obj.body_triangle_offsets[-1])
            seg = np.concatenate(
                [obj.body_triangle_offsets[:-1] + k * T
                 for k in range(obj.instances)] + [[obj.instances * T]])
            m.set_geometry(self._rigid_vertices(obj),
                           tris.reshape(-1, 3).astype(np.uint32))
            m.set_segments(seg.astype(np.uint32), obj.segment_names())
            m.rigid_segments = True
            m.smooth_shading = obj.smooth
            m.color_source = self._native.ColorSource.SegmentPalette
            for s in range(obj.num_segments):
                m.set_segment_color(s, _rgb(obj.segment_colors[s]))
                if not obj.segment_visible[s]:
                    m.set_segment_visible(s, False)
        elif isinstance(obj, DeformableMesh):
            m = sc.add_mesh(obj.name)
            T = len(obj.triangles)
            m.set_geometry(self._world(obj),
                           self._instanced(obj, obj.triangles))
            m.set_segments((T * np.arange(obj.instances + 1))
                           .astype(np.uint32), obj.segment_names())
            m.smooth_shading, m.color = obj.smooth, obj.color
            self._color_by(m, obj)
        elif isinstance(obj, Curves):
            c = sc.add_curves(obj.name)
            c.set_nodes(self._world(obj))
            c.set_edges(self._instanced(obj, obj.edges))
            c.color, c.radius = obj.color, obj.radius
            self._color_by(c, obj)
        elif isinstance(obj, Boxes):
            m = sc.add_mesh(obj.name)
            m.set_geometry(*box_mesh(obj.lo, obj.hi))
            m.color = obj.color
            self._box_colors(m, obj)
        elif isinstance(obj, Points):
            p = sc.add_points(obj.name)
            p.set_points(obj.points, obj.radii)
            p.color, p.radius = obj.color, obj.radius
            self._color_by(p, obj)
        elif isinstance(obj, Polyline):
            c = sc.add_curves(obj.name)
            c.set_polyline(obj.points, obj.closed)
            c.color, c.radius = obj.color, obj.radius
        self._display(obj)

    def _display(self, obj) -> None:
        s = self.structure(obj.name)
        if s is not None and hasattr(s, "visible"):
            s.visible, s.opacity = obj.visible, obj.opacity

    def update(self, obj, what: str) -> None:
        s = self.structure(obj.name)
        if s is None:
            return
        if what == "display":
            self._display(obj)
            return
        if isinstance(obj, RigidMesh):
            if what == "poses":
                s.set_positions(self._rigid_vertices(obj))
            elif what == "colors":
                for i in range(obj.num_segments):
                    s.set_segment_color(i, _rgb(obj.segment_colors[i]))
            elif what == "visibility":
                for i in range(obj.num_segments):
                    s.set_segment_visible(i, bool(obj.segment_visible[i]))
        elif isinstance(obj, (DeformableMesh, Curves)):
            if what == "vertices":
                set_ = (s.set_positions if isinstance(obj, DeformableMesh)
                        else s.set_nodes)
                set_(self._world(obj))
            elif what == "values":
                self._color_by(s, obj)
        elif isinstance(obj, Boxes):
            verts, tris = box_mesh(obj.lo, obj.hi)
            if s.num_vertices == len(verts):
                s.set_positions(verts)
            else:
                s.set_geometry(verts, tris)
            self._box_colors(s, obj)
        elif isinstance(obj, Points):
            s.set_points(obj.points, obj.radii)
            self._color_by(s, obj)
        elif isinstance(obj, Polyline):
            s.set_polyline(obj.points, obj.closed)

    def remove(self, name: str) -> None:
        self._skin_cache.pop(name, None)
        self._colored.discard(name)
        if self.structure(name) is not None:
            self.v.scene.remove(name)

    def look_at(self, eye, target) -> None:
        self.v.camera.look_at(eye, target)

    def draw_overlay(self, labels) -> None:
        ov = self.v.overlay
        for lab in labels:
            kw = dict(color=lab.color, align=lab.align)
            if lab.world_height > 0.0:
                kw["world_height"] = lab.world_height
            else:
                kw["size_px"] = lab.size_px
            for text, a in zip(lab.strings(), lab.anchors):
                ov.text(text, (float(a[0]), float(a[1]), float(a[2])), **kw)

    # -- helpers ------------------------------------------------------------

    def _color_by(self, s, obj) -> None:
        """Colors ``s`` by the values of ``obj``, if it has any. The color
        source is set only when that changes: the user may pick another."""
        q = obj.quantity
        if q is None:
            return
        if obj.values is None:
            if obj.name in self._colored:
                self._colored.discard(obj.name)
                s.color_source = self._native.ColorSource.Uniform
            return
        kind = dict(vertex="Vertex", edge="Edge").get(q.on, "Face")
        s.add_scalar(q.label, getattr(self._native.ElementKind, kind),
                     _host(obj.values).reshape(-1))
        if obj.name not in self._colored:
            self._colored.add(obj.name)
            s.color_quantity, s.colormap = q.label, q.colormap
            if q.range is not None:
                s.range = q.range
            s.color_source = self._native.ColorSource.Quantity

    @staticmethod
    def _world(obj) -> np.ndarray:
        """``[instances * V, 3]`` vertices, grid offsets applied."""
        return (_host(obj.vertices) + obj.offsets[:, None, :]).reshape(-1, 3)

    @staticmethod
    def _instanced(obj, index) -> np.ndarray:
        """One instance's ``[n, k]`` vertex indices for all of them."""
        first = obj.num_vertices * np.arange(obj.instances, dtype=np.uint32)
        return (index[None] + first[:, None, None]).reshape(
            -1, index.shape[1]).astype(np.uint32)

    def _box_colors(self, m, obj: Boxes) -> None:
        if obj.colors is None:
            m.color_source = self._native.ColorSource.Uniform
            return
        m.add_color("value", self._native.ElementKind.Vertex,
                    np.repeat(obj.colors, 8, axis=0))
        m.color_quantity = "value"
        m.color_source = self._native.ColorSource.Quantity

    def _rigid_vertices(self, obj: RigidMesh) -> np.ndarray:
        """``[instances * V, 3]`` world vertices, grid offsets applied."""
        V = len(obj.local_vertices)
        if obj.world_vertices is not None:
            wv = obj.world_vertices
            w = _host(wv() if callable(wv) else wv).reshape(obj.instances, V, 3)
        elif obj.poses is not None:
            poses = obj.poses
            if hasattr(poses, "detach"):          # skin on the pose device
                import torch
                key = (obj.name, str(poses.device))
                if key not in self._skin_cache:
                    self._skin_cache.clear()
                    self._skin_cache[key] = (
                        torch.as_tensor(obj.local_vertices,
                                        device=poses.device),
                        torch.as_tensor(obj.vertex_body,
                                        device=poses.device))
                local, vb = self._skin_cache[key]
                w = _host(skin(local, vb, poses.float()))
            else:
                w = skin(obj.local_vertices, obj.vertex_body,
                         _host(poses)).astype(np.float32)
        else:                                      # rest pose
            w = np.broadcast_to(obj.local_vertices, (obj.instances, V, 3))
        return (w + obj.offsets[:, None, :]).reshape(-1, 3).astype(np.float32)


_WRAPPED: dict = {}


def as_scene(target) -> Scene:
    """``target`` if it is a :class:`Scene`, else a scene drawing into the
    ``rillfacet.Viewer`` ``target`` (one shared scene per viewer)."""
    if isinstance(target, Scene):
        return target
    key = id(target)
    sc = _WRAPPED.get(key)
    if sc is None or sc.backend(NativeBackend).v is not target:
        sc = _WRAPPED[key] = Scene(NativeBackend(target))
    return sc
