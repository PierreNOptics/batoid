import batoid
import yaml
import numpy as np
from test_helpers import timer, do_pickle, all_obj_diff, init_gpu


def collimated(thx=0.0, thy=0.0, n=1.0, nx=32, lx=0.1, z=-0.5):
    """Grid of collimated rays travelling in +z toward the lens plane z=0.

    thx, thy are the incoming slopes vx/vz, vy/vz.
    """
    x = np.linspace(-lx/2, lx/2, nx)
    x, y = np.meshgrid(x, x)
    x = x.ravel()
    y = y.ravel()
    w = np.hypot(x, y) <= lx/2
    x = x[w]
    y = y[w]
    d = np.array([thx, thy, 1.0])
    d /= np.sqrt(np.sum(d*d))
    v = d / n
    return batoid.RayVector(
        x, y, np.full_like(x, z),
        np.full_like(x, v[0]), np.full_like(x, v[1]), np.full_like(x, v[2]),
        t=0.0, wavelength=500e-9
    )


def propagate_to_plane(rv, z):
    """Return (x, y, t) of rays propagated (in vacuum-like straight lines) to
    the global plane at height z.
    """
    dt = (z - rv.z)/rv.vz
    return rv.x + rv.vx*dt, rv.y + rv.vy*dt, rv.t + dt


@timer
def test_properties():
    rng = np.random.default_rng(5)
    for _ in range(20):
        f = rng.uniform(-5.0, 5.0)
        lens = batoid.ParaxialLens(f)
        assert lens.f == f
        assert isinstance(lens.f, float)
        assert lens.surface == batoid.Plane()
        assert lens.inMedium == lens.outMedium
        do_pickle(lens)

    # Integer focal lengths are stored as float
    assert batoid.ParaxialLens(2).f == 2.0
    assert isinstance(batoid.ParaxialLens(2).f, float)

    # Also exposed via batoid.optic
    assert batoid.optic.ParaxialLens is batoid.ParaxialLens

    # Optional kwargs round-trip too
    lens = batoid.ParaxialLens(
        1.5,
        name='PL',
        obscuration=batoid.ObscNegation(batoid.ObscCircle(0.1)),
        coordSys=batoid.CoordSys(origin=[0, 0, 0.1]),
        inMedium=batoid.ConstMedium(1.2),
        outMedium=batoid.ConstMedium(1.2),
    )
    assert lens.name == 'PL'
    do_pickle(lens)


@timer
def test_ne():
    objs = [
        batoid.ParaxialLens(1.0),
        batoid.ParaxialLens(2.0),
        batoid.ParaxialLens(-1.0),
        batoid.ParaxialLens(1.0, name='a'),
        batoid.ParaxialLens(1.0, coordSys=batoid.CoordSys(origin=[0, 0, 1])),
        batoid.ParaxialLens(1.0, obscuration=batoid.ObscCircle(0.1)),
        batoid.ParaxialLens(
            1.0,
            inMedium=batoid.ConstMedium(1.1),
            outMedium=batoid.ConstMedium(1.1)
        ),
        # Same surface, but a different optic type
        batoid.RefractiveInterface(batoid.Plane()),
        batoid.Detector(batoid.Plane()),
    ]
    all_obj_diff(objs)


@timer
def test_on_axis_focus():
    """A collimated on-axis beam converges to (0, 0, f) for f > 0."""
    for f in [0.5, 1.0, 3.0]:
        lens = batoid.ParaxialLens(f)
        rv = lens.interact(collimated())
        assert not np.any(rv.failed)
        assert not np.any(rv.vignetted)
        # rays land on the lens plane
        np.testing.assert_allclose(rv.z, 0.0, rtol=0, atol=1e-15)
        x, y, _ = propagate_to_plane(rv, f)
        np.testing.assert_allclose(x, 0.0, rtol=0, atol=1e-14)
        np.testing.assert_allclose(y, 0.0, rtol=0, atol=1e-14)


@timer
def test_slope_update():
    """The outgoing slope is u' = u - x/f in both x and y, and |v| = 1/n is
    preserved.
    """
    rng = np.random.default_rng(57)
    for _ in range(10):
        f = rng.uniform(0.2, 3.0) * rng.choice([-1, 1])
        thx, thy = rng.uniform(-0.05, 0.05, size=2)
        n = rng.uniform(1.0, 1.5)
        lens = batoid.ParaxialLens(
            f,
            inMedium=batoid.ConstMedium(n),
            outMedium=batoid.ConstMedium(n)
        )
        rv = collimated(thx, thy, n=n)
        out = lens.interact(rv.copy())
        np.testing.assert_allclose(
            out.vx/out.vz, thx - out.x/f, rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            out.vy/out.vz, thy - out.y/f, rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            np.sqrt(out.vx**2 + out.vy**2 + out.vz**2), 1/n,
            rtol=0, atol=1e-14
        )
        assert np.all(out.vz > 0)


@timer
def test_off_axis_focus():
    """A collimated beam with slope (ux, uy) converges to (f ux, f uy, f)."""
    rng = np.random.default_rng(577)
    for _ in range(10):
        f = rng.uniform(0.5, 3.0)
        thx, thy = rng.uniform(-0.1, 0.1, size=2)
        lens = batoid.ParaxialLens(f)
        rv = lens.interact(collimated(thx, thy))
        x, y, _ = propagate_to_plane(rv, f)
        np.testing.assert_allclose(x, f*thx, rtol=0, atol=1e-13)
        np.testing.assert_allclose(y, f*thy, rtol=0, atol=1e-13)


@timer
def test_negative_focal_length():
    """f < 0 diverges: rays appear to come from the virtual focus (0, 0, f)."""
    f = -1.0
    lens = batoid.ParaxialLens(f)
    rv = lens.interact(collimated())
    x, y, _ = propagate_to_plane(rv, f)
    np.testing.assert_allclose(x, 0.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(y, 0.0, rtol=0, atol=1e-14)
    # and they spread out going forward
    r_in = np.hypot(rv.x, rv.y)
    x2, y2, _ = propagate_to_plane(rv, 1.0)
    w = r_in > 0
    assert np.all(np.hypot(x2, y2)[w] > r_in[w])


@timer
def test_perfect_wavefront():
    """The lens is ideal: the optical path from a plane wavefront to the ideal
    image point is the same for every ray, on and off axis.
    """
    rng = np.random.default_rng(5772)
    for _ in range(10):
        f = rng.uniform(0.5, 3.0)
        thx, thy = rng.uniform(-0.1, 0.1, size=2)
        n = rng.uniform(1.0, 1.5)
        lens = batoid.ParaxialLens(
            f,
            inMedium=batoid.ConstMedium(n),
            outMedium=batoid.ConstMedium(n)
        )
        rv = collimated(thx, thy, n=n)
        # Start the rays on a common incoming wavefront: t = n * (r . dhat)
        dhat = np.array([thx, thy, 1.0])
        dhat /= np.sqrt(np.sum(dhat*dhat))
        rv = batoid.RayVector(
            rv.x, rv.y, rv.z, rv.vx, rv.vy, rv.vz,
            t=n*(rv.x*dhat[0] + rv.y*dhat[1] + rv.z*dhat[2]),
            wavelength=500e-9
        )
        out = lens.interact(rv)
        image = np.array([f*thx, f*thy, f])
        d = np.sqrt(
            (image[0]-out.x)**2 + (image[1]-out.y)**2 + (image[2]-out.z)**2
        )
        opl = out.t + n*d
        np.testing.assert_allclose(opl - np.mean(opl), 0.0, rtol=0, atol=1e-14)


@timer
def test_shifted_lens():
    """Lens with a shifted coordSys: rays are returned in the lens frame, and
    land on its plane.
    """
    f = 1.0
    dz = 0.25
    lens = batoid.ParaxialLens(f, coordSys=batoid.CoordSys(origin=[0, 0, dz]))
    rv = collimated()
    out = lens.interact(rv.copy())
    assert out.coordSys == lens.coordSys
    np.testing.assert_allclose(out.z, 0.0, rtol=0, atol=1e-15)
    # Converting back to global puts them at z = dz and focus at z = dz + f
    out = out.toCoordSys(batoid.CoordSys())
    np.testing.assert_allclose(out.z, dz, rtol=0, atol=1e-15)
    x, y, _ = propagate_to_plane(out, dz + f)
    np.testing.assert_allclose(x, 0.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(y, 0.0, rtol=0, atol=1e-14)


@timer
def test_refract_and_rSplit():
    lens = batoid.ParaxialLens(2.0)
    rv = collimated(0.01, -0.02)
    out1 = lens.interact(rv.copy())
    out2 = lens.refract(rv.copy())
    out3, reflected = lens.rSplit(rv.copy())
    assert out1 == out2
    assert out1 == out3
    assert reflected is None


@timer
def test_failed_rays():
    """Rays that cannot reach the lens plane are flagged failed/vignetted; rays
    that already failed are left alone.
    """
    lens = batoid.ParaxialLens(1.0)
    rv = collimated(nx=8)
    nray = len(rv)

    # Make one ray parallel to the lens plane (vz = 0).
    vx = rv.vx.copy()
    vz = rv.vz.copy()
    vx[0], vz[0] = 1.0, 0.0
    # Mark another as already failed.
    failed = np.zeros(nray, dtype=bool)
    failed[1] = True
    rv = batoid.RayVector(
        rv.x, rv.y, rv.z, vx, rv.vy, vz,
        t=0.0, wavelength=500e-9, failed=failed, vignetted=failed
    )
    x1, y1, z1 = rv.x[1], rv.y[1], rv.z[1]
    out = lens.interact(rv)
    assert out.failed[0] and out.vignetted[0]
    assert out.failed[1] and out.vignetted[1]
    # The previously failed ray was not propagated
    assert (out.x[1], out.y[1], out.z[1]) == (x1, y1, z1)
    assert not np.any(out.failed[2:])


@timer
def test_trace_in_compound_optic():
    """ParaxialLens works inside a CompoundOptic and traceFull."""
    f = 1.5
    telescope = batoid.CompoundOptic(
        [
            batoid.ParaxialLens(f, name='PL'),
            batoid.Detector(
                batoid.Plane(),
                name='D',
                coordSys=batoid.CoordSys(origin=[0, 0, f])
            ),
        ],
        name='system'
    )
    do_pickle(telescope)
    rv = collimated(0.02, 0.01)
    out = telescope.trace(rv.copy())
    w = ~out.vignetted
    assert np.sum(w) == len(rv)
    np.testing.assert_allclose(out.x[w], f*0.02, rtol=0, atol=1e-13)
    np.testing.assert_allclose(out.y[w], f*0.01, rtol=0, atol=1e-13)

    tf = telescope.traceFull(rv.copy())
    assert set(tf.keys()) == {'PL', 'D'}
    assert tf['D']['out'] == out


@timer
def test_withGlobalShift():
    """Interface helpers that rebuild the optic must keep it a ParaxialLens."""
    lens = batoid.ParaxialLens(1.0, name='PL')
    shifted = lens.withGlobalShift([0, 0, 0.1])
    assert isinstance(shifted, batoid.ParaxialLens)
    assert shifted.f == lens.f
    np.testing.assert_allclose(shifted.coordSys.origin, [0, 0, 0.1])

    rotated = lens.withLocalRotation(batoid.RotZ(0.1))
    assert isinstance(rotated, batoid.ParaxialLens)
    assert rotated.f == lens.f


@timer
def test_parse():
    config = yaml.safe_load("""
    type: CompoundOptic
    name: system
    inMedium: 1.0
    items:
      -
        type: ParaxialLens
        name: PL
        f: 2.5
        obscuration:
          type: ClearCircle
          radius: 0.2
      -
        type: Detector
        name: D
        surface:
          type: Plane
        coordSys:
          z: 2.5
    """)
    optic = batoid.parse.parse_optic(config)
    lens = optic['PL']
    assert isinstance(lens, batoid.ParaxialLens)
    assert lens.f == 2.5
    assert lens.obscuration == batoid.ObscNegation(batoid.ObscCircle(0.2))
    do_pickle(optic)

    out = optic.trace(collimated(lx=0.2))
    w = ~out.vignetted
    np.testing.assert_allclose(out.x[w], 0.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(out.y[w], 0.0, rtol=0, atol=1e-13)


if __name__ == '__main__':
    init_gpu()
    test_properties()
    test_ne()
    test_on_axis_focus()
    test_slope_update()
    test_off_axis_focus()
    test_negative_focal_length()
    test_perfect_wavefront()
    test_shifted_lens()
    test_refract_and_rSplit()
    test_failed_rays()
    test_trace_in_compound_optic()
    test_withGlobalShift()
    test_parse()
