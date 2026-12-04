import batoid
import yaml
import numpy as np
from test_helpers import timer, do_pickle, init_gpu, rays_allclose


@timer
def test_prescreen():
    """Add an OPDScreen in front of LSST entrance pupil.  The OPD that comes out
    should be _negative_ the added phase delay by convention.
    """
    lsst = batoid.Optic.fromYaml("LSST_r.yaml")
    wavelength = 620e-9

    z_ref = batoid.zernikeGQ(
        lsst, 0, 0, wavelength, rings=10, reference='chief', jmax=37, eps=0.61
    )
    rng = np.random.default_rng(577)

    for i in range(4, 38):
        amplitude = rng.uniform(0.1, 0.2)
        zern = batoid.Zernike(
            np.array([0]*i+[amplitude])*wavelength,
            R_outer=4.18, R_inner=0.61*4.18
        )

        tel = batoid.CompoundOptic(
            (
                batoid.optic.OPDScreen(
                    batoid.Plane(),
                    zern,
                    name='PS',
                    obscuration=batoid.ObscNegation(batoid.ObscCircle(5.0)),
                    coordSys=lsst.stopSurface.coordSys
                ),
                *lsst.items
            ),
            name='PS0',
            backDist=lsst.backDist,
            pupilSize=lsst.pupilSize,
            inMedium=lsst.inMedium,
            stopSurface=lsst.stopSurface,
            sphereRadius=lsst.sphereRadius,
            pupilObscuration=lsst.pupilObscuration
        )
        do_pickle(tel)

        zGQ = batoid.zernikeGQ(
            tel, 0, 0, wavelength, rings=10, reference='chief', jmax=37, eps=0.61
        )
        zTA = batoid.zernikeTA(
            tel, 0, 0, wavelength, nrad=10, naz=60, reference='chief', jmax=37, eps=0.61
        )

        z_expect = np.zeros_like(zGQ)
        z_expect[i] = -amplitude  # Longer OPL => negative OPD
        np.testing.assert_allclose(
            (zGQ-z_ref)[4:], z_expect[4:],
            rtol=0, atol=5e-4
        )
        # Distortion makes this comparison less precise
        np.testing.assert_allclose(
            zGQ[4:], zTA[4:],
            rtol=0, atol=5e-3
        )


@timer
def test_zeroscreen():
    """Add a zero phase OPDScreen in front of LSST entrance pupil.  Should have
    _no_ effect.
    """
    lsst = batoid.Optic.fromYaml("LSST_r.yaml")

    screens = [
        batoid.optic.OPDScreen(
            batoid.Plane(),
            batoid.Plane(),
            name='PS',
            coordSys=lsst.stopSurface.coordSys
        ),
        batoid.optic.OPDScreen(
            batoid.Paraboloid(100.0),
            batoid.Plane(),
            name='PS',
            coordSys=lsst.stopSurface.coordSys
        ),
        batoid.optic.OPDScreen(
            batoid.Quadric(11.0, -0.5),
            batoid.Plane(),
            name='PS',
            coordSys=lsst.stopSurface.coordSys
        ),
        batoid.optic.OPDScreen(
            batoid.Zernike([0, 0, 0, 0, 300e-9, 0, 0, 400e-9, -600e-9]),
            batoid.Zernike([0]*22),
            name='PS',
            coordSys=lsst.stopSurface.coordSys
        )
    ]

    for screen in screens:
        tel = batoid.CompoundOptic(
            (screen, *lsst.items),
            name='PS0',
            backDist=lsst.backDist,
            pupilSize=lsst.pupilSize,
            inMedium=lsst.inMedium,
            stopSurface=lsst.stopSurface,
            sphereRadius=lsst.sphereRadius,
            pupilObscuration=lsst.pupilObscuration
        )
        do_pickle(tel)

        rng = np.random.default_rng(57)
        thx = np.deg2rad(rng.uniform(-1, 1))
        thy = np.deg2rad(rng.uniform(-1, 1))
        rays = batoid.RayVector.asPolar(
            optic=tel, wavelength=620e-9,
            theta_x=thx, theta_y=thy,
            nrad=5, naz=60
        )

        tf1 = tel.traceFull(rays)
        tf2 = lsst.traceFull(rays)

        np.testing.assert_allclose(
            tf1['PS']['in'].v,
            tf1['PS']['out'].v,
            rtol=0, atol=1e-14
        )

        for key in tf2:
            rays_allclose(
                tf1[key]['out'],
                tf2[key]['out'],
                atol=1e-13
            )

        through_screen = batoid.trace.refractScreen(
            screen.surface, rays, screen.screen
        )
        np.testing.assert_allclose(
            tf1['PS']['out'].v,
            through_screen.v,
            rtol=0, atol=1e-14
        )



@timer
def test_z4_focus():
    """Test thin lens approximation
    """
    from scipy.optimize import minimize_scalar

    R = 0.5  # symmetric biconvex surface curvature radii
    d = 0.01  # front/back separation
    n0 = 1.0003
    n1 = 1.46
    # Lens-maker equation for focal length:
    f_inv = (n1-n0)*(2/R + (n1-n0)*d/R**2)
    f = 1/f_inv

    # With R = 0.5, sag is approximately -r^2 / (2 R)
    # So with 2 surfaces, total lens thickness is ~ -r^2 / R
    # With the refractive index difference, total delay is ~ -(n1-n0) r^2 / R
    # Z4 is sqrt(3) (2 r^2 - 1)
    # Ignoring the constant part, we can solve for the Z4 coefficient:
    #   a4 sqrt(3) 2 r^2 = -(n1-n0) r^2 / R
    #   a4 = -(n1-n0) / (2 sqrt(3) R)
    a4 = -(n1-n0) / (2 * np.sqrt(3) * R)

    biconvex_str = f"""
    type: CompoundOptic
    inMedium: {n0}
    backDist: 1.0
    stopSurface:
        type: Interface
        surface:
            type: Plane
        coordSys:
            z: 0.0
    pupilSize: 0.1
    pupilObscuration: 0.0
    items:
        -
            type: RefractiveInterface
            surface:
                type: Sphere
                R: {-R}
            coordSys:
                z: {+d/2}
            inMedium: {n0}
            outMedium: {n1}
            name: 'L1'
        -
            type: RefractiveInterface
            surface:
                type: Sphere
                R: {R}
            coordSys:
                z: {-d/2}
            inMedium: {n1}
            outMedium: {n0}
            name: 'L2'
        -
            type: Detector
            surface:
                type: Plane
            coordSys:
                z: {-f}
            inMedium: {n0}
            name: D
    """
    biconvex = batoid.parse.parse_optic(
        yaml.safe_load(biconvex_str)
    )

    screen_str = f"""
    type: CompoundOptic
    inMedium: {n0}
    backDist: 1.0
    stopSurface:
      type: Interface
      surface:
        type: Plane
      coordSys:
        z: 0.0
    pupilSize: 0.1
    pupilObscuration: 0.0
    items:
      -
        type: OPDScreen
        surface:
          type: Plane
        screen:
          type: Zernike
          coef: [0.0, 0.0, 0.0, 0.0, {a4}]
        inMedium: {n0}
        outMedium: {n0}
        name: screen
      -
        type: Detector
        surface:
          type: Plane
        coordSys:
          z: {-f}
        inMedium: {n0}
        name: D
    """
    screen = batoid.parse.parse_optic(
        yaml.safe_load(screen_str)
    )

    # Merit function to compute RMS spot size under given surface displacement
    def meritSpot(shift, telescope, surface, wavelength, axis=2):
        rays = batoid.RayVector.asPolar(
            optic=telescope,
            wavelength=wavelength,
            theta_x=0, theta_y=0,
            nrad=10, naz=60
        )
        displacement = np.zeros(3)
        displacement[axis] = shift
        perturbed = telescope.withGloballyShiftedOptic(surface, displacement)
        perturbed.trace(rays)
        w = ~rays.vignetted
        return np.sqrt(np.var(rays.x[w]) + np.var(rays.y[w]))  # meters

    x_biconvex = minimize_scalar(
            meritSpot,
            (-0.01, 0.0, 0.01),
            args=(biconvex, "D", 500e-9)
        )

    x_screen = minimize_scalar(
        meritSpot,
        (-0.01, 0.0, 0.01),
        args=(screen, "D", 500e-9)
    )

    np.testing.assert_allclose(x_biconvex.x, 0, rtol=0, atol=1e-3)
    np.testing.assert_allclose(x_screen.x, 0, rtol=0, atol=1e-3)


@timer
def test_screen_matches_trace_refractScreen():
    """OPDScreen.interact should agree with the C++ batoid.trace.refractScreen
    for non-trivial screens, curved substrates and both ray directions.
    """
    rng = np.random.default_rng(5772156)
    surfaces = [
        batoid.Plane(),
        batoid.Paraboloid(5.0),
        batoid.Quadric(11.0, -0.5),
        batoid.Sphere(-7.0),
    ]
    screens = [
        batoid.Zernike([0, 0, 1e-4, -2e-4, 3e-4, 1e-4], R_outer=1.0),
        batoid.Paraboloid(20.0),
        batoid.Plane(),
    ]
    size = 1000
    for surface in surfaces:
        for screen in screens:
            for direction in [-1, 1]:
                x = rng.uniform(-0.5, 0.5, size=size)
                y = rng.uniform(-0.5, 0.5, size=size)
                vx = rng.uniform(-0.05, 0.05, size=size)
                vy = rng.uniform(-0.05, 0.05, size=size)
                vz = direction*np.sqrt(1 - vx*vx - vy*vy)
                z = np.full_like(x, -direction*0.5)
                rv = batoid.RayVector(
                    x, y, z, vx, vy, vz, t=rng.uniform(0, 1e-3, size=size),
                    wavelength=500e-9
                )
                optic = batoid.optic.OPDScreen(surface, screen)
                rv1 = optic.interact(rv.copy())
                rv2 = batoid.trace.refractScreen(surface, rv.copy(), screen)
                rays_allclose(rv1, rv2, atol=1e-13)


@timer
def test_screen_failed_rays():
    """Rays that miss the substrate fail, and already failed rays are left
    untouched by the screen.
    """
    surface = batoid.Sphere(1.0)
    screen = batoid.Zernike([0, 0, 1e-4, 2e-4], R_outer=1.0)
    for cls in [batoid.optic.OPDScreen, batoid.optic.OPDScreenZemax]:
        _check_failed_rays(cls(surface, screen), surface, screen)


def _check_failed_rays(optic, surface, screen):
    x = np.array([0.0, 0.1, 5.0, 0.2])
    y = np.array([0.0, 0.1, 5.0, 0.2])
    failed = np.array([False, False, False, True])
    rv = batoid.RayVector(
        x, y, np.full_like(x, -0.5), 0.0, 0.0, 1.0,
        wavelength=500e-9, failed=failed, vignetted=failed
    )
    out = optic.interact(rv.copy())
    # Ray outside the sphere's radius can't intersect
    np.testing.assert_array_equal(out.failed, [False, False, True, True])
    # Untouched directions and times for failed rays
    np.testing.assert_array_equal(out.v[2:], rv.v[2:])
    np.testing.assert_array_equal(out.t[2:], rv.t[2:])
    # Good rays: |v| preserved, time increased by the screen OPD
    w = ~out.failed
    np.testing.assert_allclose(
        np.sqrt(np.sum(out.v[w]**2, axis=-1)), 1.0, rtol=0, atol=1e-14
    )
    dt = batoid.intersect(surface, rv.copy()).t[w]
    np.testing.assert_allclose(
        out.t[w], dt + screen.sag(out.x[w], out.y[w]), rtol=0, atol=1e-14
    )


@timer
def test_zemax_properties():
    screen = batoid.optic.OPDScreenZemax(
        batoid.Paraboloid(10.0),
        batoid.Zernike([0, 0, 0, 0, 1e-6]),
        name='PSZ',
        obscuration=batoid.ObscCircle(0.5)
    )
    assert isinstance(screen, batoid.OPDScreen)
    assert batoid.OPDScreenZemax is batoid.optic.OPDScreenZemax
    do_pickle(screen)
    # Not equal to the same OPDScreen
    plain = batoid.optic.OPDScreen(
        screen.surface, screen.screen,
        name='PSZ', obscuration=batoid.ObscCircle(0.5)
    )
    assert screen != plain
    assert plain != screen


@timer
def test_zemax_convention():
    """OPDScreenZemax adds the same OPD as OPDScreen but deflects rays by
    +s grad(OPD)/n.  That's the OPDScreen deflection of the screen -OPD/n.
    """
    rng = np.random.default_rng(1618)
    coef = [0, 0, 1e-4, -2e-4, 3e-4, 1e-4]
    size = 1000
    for surface in [batoid.Plane(), batoid.Paraboloid(5.0), batoid.Sphere(-7.0)]:
        for n in [1.0, 1.5]:
            for direction in [-1, 1]:
                x = rng.uniform(-0.5, 0.5, size=size)
                y = rng.uniform(-0.5, 0.5, size=size)
                vx = rng.uniform(-0.05, 0.05, size=size)
                vy = rng.uniform(-0.05, 0.05, size=size)
                vz = direction*np.sqrt(1 - vx*vx - vy*vy)
                rv = batoid.RayVector(
                    x, y, np.full_like(x, -direction*0.5),
                    vx/n, vy/n, vz/n,
                    wavelength=500e-9
                )
                screen = batoid.Zernike(coef, R_outer=1.0)
                flipped = batoid.Zernike(-np.array(coef)/n, R_outer=1.0)
                zemax = batoid.optic.OPDScreenZemax(surface, screen)
                rv1 = zemax.interact(rv.copy())
                rv2 = batoid.optic.OPDScreen(surface, flipped).interact(
                    rv.copy()
                )
                rv3 = batoid.optic.OPDScreen(surface, screen).interact(
                    rv.copy()
                )
                np.testing.assert_allclose(rv1.r, rv2.r, rtol=0, atol=1e-13)
                np.testing.assert_allclose(rv1.v, rv2.v, rtol=0, atol=1e-13)
                np.testing.assert_allclose(rv1.t, rv3.t, rtol=0, atol=1e-13)
                np.testing.assert_array_equal(rv1.failed, rv3.failed)


@timer
def test_zemax_zeroscreen():
    """A zero OPDScreenZemax in front of LSST has no effect."""
    lsst = batoid.Optic.fromYaml("LSST_r.yaml")
    screen = batoid.optic.OPDScreenZemax(
        batoid.Plane(), batoid.Plane(),
        name='PS', coordSys=lsst.stopSurface.coordSys
    )
    tel = batoid.CompoundOptic(
        (screen, *lsst.items),
        name='PS0',
        backDist=lsst.backDist,
        pupilSize=lsst.pupilSize,
        inMedium=lsst.inMedium,
        stopSurface=lsst.stopSurface,
        sphereRadius=lsst.sphereRadius,
        pupilObscuration=lsst.pupilObscuration
    )
    do_pickle(tel)
    rays = batoid.RayVector.asPolar(
        optic=tel, wavelength=620e-9,
        theta_x=np.deg2rad(0.3), theta_y=np.deg2rad(-0.2),
        nrad=5, naz=60
    )
    tf1 = tel.traceFull(rays)
    tf2 = lsst.traceFull(rays)
    for key in tf2:
        rays_allclose(tf1[key]['out'], tf2[key]['out'], atol=1e-13)


@timer
def test_zemax_parse():
    config = yaml.safe_load("""
    type: OPDScreenZemax
    name: PSZ
    surface:
      type: Plane
    screen:
      type: Zernike
      coef: [0.0, 0.0, 0.0, 0.0, 1.0e-6]
    """)
    screen = batoid.parse.parse_optic(config)
    assert isinstance(screen, batoid.optic.OPDScreenZemax)
    assert screen.screen == batoid.Zernike([0.0, 0.0, 0.0, 0.0, 1.0e-6])


if __name__ == '__main__':
    init_gpu()
    test_prescreen()
    test_zeroscreen()
    test_z4_focus()
    test_screen_matches_trace_refractScreen()
    test_screen_failed_rays()
    test_zemax_properties()
    test_zemax_convention()
    test_zemax_zeroscreen()
    test_zemax_parse()
