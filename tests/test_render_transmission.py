"""Thin-walled transmission (``Material(transmission=)``): the raster
backend against Mitsuba's ``principledthin`` and Cycles' Principled "Thin
Wall", the geometry passes, and opaque scenes untouched."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rillfacet.scene_api import Material, Scene              # noqa: E402

try:
    from rillfacet.render.raster import RasterRenderer
    RasterRenderer(chunk=1).close()
except Exception as e:                                       # noqa: BLE001
    pytest.skip(f"no raster renderer: {e}", allow_module_level=True)

W, H = 128, 96
K = np.array([[100.0, 0, 63.5], [0, 100.0, 47.5], [0, 0, 1]])
IDENTITY = np.array([0, 0, 0, 0, 0, 0, 1.0])
TINT = (0.7, 0.9, 1.0)
SUN = (0.2, -0.3, 1.0)       # from the camera's side


def _quad(x0, x1, y0, y1, z):
    return (np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float),
            np.array([[0, 1, 2], [0, 2, 3]]))


def sheet_scene(R, transmission, roughness, sun=SUN, transmissive=True, I=1):
    """A red | blue backplane at z = 3 over the image's upper part (sky
    below it) and a 1 x 1 m tinted sheet at z = 1.5 across both."""
    sc = Scene(R)
    parts = [_quad(-2, 0, -2, 0.3, 3), _quad(0, 2, -2, 0.3, 3),
             _quad(-0.5, 0.5, -0.5, 0.5, 1.5)]
    verts, tris, vb, offs, n = [], [], [], [0], 0
    for b, (v, f) in enumerate(parts):
        verts.append(v)
        tris.append(f + n)
        vb += [b] * len(v)
        n += len(v)
        offs.append(offs[-1] + len(f))
    mats = [Material("red", (0.8, 0.1, 0.1), roughness=0.8),
            Material("blue", (0.1, 0.2, 0.8), roughness=0.8),
            Material("glass", TINT, roughness=roughness,
                     transmission=transmission if transmissive else 0.0)]
    m = sc.rigid_mesh("m", np.concatenate(verts).astype(np.float32),
                      np.array(vb), np.concatenate(tris), offs, instances=I,
                      materials=mats,
                      triangle_material=np.array([0, 0, 1, 1, 2, 2]))
    p = np.zeros((I, 3, 7), np.float32)
    p[..., 6] = 1
    m.set_poses(p)
    sc.light("sky", "ambient", intensity=0.5)
    sc.light("sun", "directional", direction=sun, intensity=2.0)
    sc.camera_sensor("c", W, H, K, instances=I, local_pose=IDENTITY,
                     near=0.05, far=10.0)
    return sc, m


def regions(img):
    """Through the sheet: over red, over the sky; the sheet over blue lies
    in its own sun shadow (the references block it fully, the raster casts
    none), so it is not compared."""
    return np.stack([img[25:45, 38:56].mean((0, 1)),
                     img[64:78, 45:82].mean((0, 1))])


def _linear(R, *a, **kw):
    sheet_scene(R, *a, **kw)
    return R.render("c", outputs=("linear",))["linear"][0].float().cpu().numpy()


def _mitsuba():
    pytest.importorskip("mitsuba")
    from rillfacet.render.mitsuba import MitsubaRenderer
    try:
        return MitsubaRenderer(spp=256, integrator={"type": "path", "max_depth": 6})
    except Exception as e:                                   # noqa: BLE001
        pytest.skip(f"no Mitsuba CUDA variant: {e}")


def test_zero_transmission_is_the_opaque_material():
    a = _linear(RasterRenderer(), 0.0, 0.3)
    b = _linear(RasterRenderer(), 0.0, 0.3, transmissive=False)
    sheet = (slice(20, 80), slice(32, 96))
    np.testing.assert_allclose(a[sheet], b[sheet], atol=2e-3)


def test_tint_and_haze():
    clear = regions(_linear(RasterRenderer(), 0.9, 0.05))
    # the sky through a clear wall: tinted (red < green < blue), the
    # backplane's red passes as red
    assert clear[1, 0] < clear[1, 1] < clear[1, 2]
    assert clear[0, 0] > 2 * clear[0, 1]
    # frosted: the red / blue edge blurs across the sheet's middle
    sharp = _linear(RasterRenderer(), 0.9, 0.05)[35, 60:68, 2]
    hazy = _linear(RasterRenderer(), 0.9, 0.5)[35, 60:68, 2]
    assert np.ptp(hazy) < 0.6 * np.ptp(sharp)


def test_geometry_passes_see_the_wall():
    R = RasterRenderer()
    sheet_scene(R, 0.9, 0.3)
    out = R.render("c", outputs=("depth", "segmentation"))
    seg = out["segmentation"][0].cpu().numpy()
    depth = out["depth"][0].cpu().numpy()
    assert seg[48, 64] == seg[30, 45] and seg[48, 64] != seg[10, 10]
    np.testing.assert_allclose(depth[48, 64], 1.5, rtol=1e-4)
    np.testing.assert_allclose(depth[10, 10], 3.0, rtol=1e-4)


@pytest.mark.parametrize("transmission,roughness", [(0.9, 0.05), (0.9, 0.3)])
def test_matches_mitsuba(transmission, roughness):
    """(Half-transmissive walls are compared with Cycles only: Mitsuba's
    principledthin weights a partly transmissive sheet's diffuse lobe ~25%
    below Cycles' and the raster's.)"""
    a = regions(_linear(RasterRenderer(), transmission, roughness))
    b = regions(_linear(_mitsuba(), transmission, roughness))
    np.testing.assert_allclose(a, b, rtol=0.15, atol=0.02)


def test_backlit_rough_wall_glows_like_mitsuba():
    """The sun behind a rough wall: its light through the sheet (the
    mirrored GGX lobe) is the brightest part of the image in both."""
    sun = (0.4, -0.3, -1.0)
    a = regions(_linear(RasterRenderer(), 0.9, 0.6, sun=sun))[1]
    b = regions(_linear(_mitsuba(), 0.9, 0.6, sun=sun))[1]
    np.testing.assert_allclose(a, b, rtol=0.3)


@pytest.mark.parametrize("transmission", [0.9, 0.5])
def test_matches_cycles(transmission):
    pytest.importorskip("bpy")
    from rillfacet.render.cycles import CyclesRenderer
    a = regions(_linear(RasterRenderer(), transmission, 0.3))
    b = regions(_linear(CyclesRenderer(spp=64), transmission, 0.3))
    np.testing.assert_allclose(a, b, rtol=0.25, atol=0.03)


def test_per_instance_transmission():
    R = RasterRenderer()
    _, m = sheet_scene(R, 0.9, 0.05, I=2)
    tr = m.material_transmission.copy()
    tr[1, 2] = 0.0
    m.set_materials(transmission=tr)
    img = R.render("c", outputs=("linear",))["linear"].float().cpu().numpy()
    sky = [regions(img[i])[1] for i in range(2)]
    assert not np.allclose(sky[0], sky[1], atol=0.05)
