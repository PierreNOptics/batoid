import batoid
import yaml
import numpy as np
from test_helpers import timer, do_pickle, all_obj_diff, init_gpu


def monomial_exponents(nterm):
    """Exponents (p, q) of x^p y^q in XPolynom order: increasing total degree,
    then decreasing power of x (x, y, x^2, xy, y^2, x^3, ...).
    """
    out = []
    d = 1
    while len(out) < nterm:
        for p in range(d, -1, -1):
            out.append((p, d-p))
        d += 1
    return out[:nterm]


def xpolynom_sag(coef, R_norm=1.0, x0=0.0, y0=0.0):
    def f(x, y):
        u = (np.asarray(x) - x0)/R_norm
        v = (np.asarray(y) - y0)/R_norm
        result = np.zeros(np.broadcast(u, v).shape)
        for a, (p, q) in zip(coef, monomial_exponents(len(coef))):
            result = result + a * u**p * v**q
        return result
    return f


def xpolynom_grad(coef, R_norm=1.0, x0=0.0, y0=0.0):
    def f(x, y):
        u = (np.asarray(x) - x0)/R_norm
        v = (np.asarray(y) - y0)/R_norm
        dzdx = np.zeros(np.broadcast(u, v).shape)
        dzdy = np.zeros_like(dzdx)
        for a, (p, q) in zip(coef, monomial_exponents(len(coef))):
            if p > 0:
                dzdx = dzdx + a * p * u**(p-1) * v**q / R_norm
            if q > 0:
                dzdy = dzdy + a * q * u**p * v**(q-1) / R_norm
        return dzdx, dzdy
    return f


def random_xpolynom(rng, maxterm=14):
    nterm = rng.integers(1, maxterm+1)
    coef = rng.normal(0.0, 1e-3, size=nterm)
    R_norm = rng.uniform(0.5, 2.0)
    x0, y0 = rng.uniform(-0.1, 0.1, size=2)
    return coef, R_norm, x0, y0


@timer
def test_properties():
    rng = np.random.default_rng(5)
    for i in range(30):
        coef, R_norm, x0, y0 = random_xpolynom(rng)
        xp = batoid.XPolynom(coef, R_norm=R_norm, x_origin=x0, y_origin=y0)
        np.testing.assert_array_equal(xp.coef, coef)
        assert xp.R_norm == R_norm
        assert xp.x_origin == x0
        assert xp.y_origin == y0
        do_pickle(xp)
    # Defaults
    xp = batoid.XPolynom([1e-3, 2e-3])
    assert xp.R_norm == 1.0
    assert xp.x_origin == 0.0
    assert xp.y_origin == 0.0
    do_pickle(xp)


@timer
def test_monomial_order():
    """Each coefficient selects the documented monomial."""
    x = np.array([0.3, -0.7, 1.1])
    y = np.array([0.5, 0.2, -0.4])
    expected = [x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3]
    for i, e in enumerate(expected):
        coef = np.zeros(i+1)
        coef[i] = 1.0
        xp = batoid.XPolynom(coef)
        np.testing.assert_allclose(xp.sag(x, y), e, rtol=0, atol=1e-14)


@timer
def test_sag():
    rng = np.random.default_rng(57)
    for i in range(30):
        coef, R_norm, x0, y0 = random_xpolynom(rng)
        xp = batoid.XPolynom(coef, R_norm=R_norm, x_origin=x0, y_origin=y0)
        sag = xpolynom_sag(coef, R_norm, x0, y0)
        for j in range(10):
            x, y = rng.uniform(-1.0, 1.0, size=2)
            np.testing.assert_allclose(
                xp.sag(x, y), sag(x, y), rtol=0, atol=1e-14
            )
        # Piston is omitted: sag is zero at the expansion origin
        np.testing.assert_allclose(xp.sag(x0, y0), 0.0, rtol=0, atol=1e-15)
        # Check vectorization
        x = rng.uniform(-1.0, 1.0, size=(10, 10))
        y = rng.uniform(-1.0, 1.0, size=(10, 10))
        np.testing.assert_allclose(
            xp.sag(x, y), sag(x, y), rtol=0, atol=1e-14
        )
        # Make sure non-unit stride arrays also work
        np.testing.assert_allclose(
            xp.sag(x[::5, ::2], y[::5, ::2]),
            sag(x, y)[::5, ::2],
            rtol=0, atol=1e-14
        )


@timer
def test_normal():
    rng = np.random.default_rng(577)
    for i in range(30):
        coef, R_norm, x0, y0 = random_xpolynom(rng)
        xp = batoid.XPolynom(coef, R_norm=R_norm, x_origin=x0, y_origin=y0)
        grad = xpolynom_grad(coef, R_norm, x0, y0)
        x = rng.uniform(-1.0, 1.0, size=(10, 10))
        y = rng.uniform(-1.0, 1.0, size=(10, 10))
        dzdx, dzdy = grad(x, y)
        normal = np.dstack([-dzdx, -dzdy, np.ones_like(x)])
        normal /= np.sqrt(np.sum(np.square(normal), axis=-1))[..., None]
        np.testing.assert_allclose(
            xp.normal(x, y), normal, rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            xp.normal(x[::5, ::2], y[::5, ::2]),
            normal[::5, ::2],
            rtol=0, atol=1e-14
        )


@timer
def test_paraboloid():
    """x^2 + y^2 terms reproduce a Paraboloid."""
    rng = np.random.default_rng(5772)
    for i in range(10):
        R = 1./rng.normal(0.0, 0.3)
        xp = batoid.XPolynom([0, 0, 1/(2*R), 0, 1/(2*R)])
        para = batoid.Paraboloid(R)
        x = rng.uniform(-1.0, 1.0, size=1000)
        y = rng.uniform(-1.0, 1.0, size=1000)
        np.testing.assert_allclose(
            xp.sag(x, y), para.sag(x, y), rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            xp.normal(x, y), para.normal(x, y), rtol=0, atol=1e-14
        )
        # Ray tracing agrees too
        rv = batoid.RayVector(
            x, y, np.full_like(x, -1.0),
            rng.uniform(-0.05, 0.05, size=1000),
            rng.uniform(-0.05, 0.05, size=1000),
            np.ones_like(x)
        )
        rv.vz[:] = np.sqrt(1 - rv.vx**2 - rv.vy**2)
        r1 = batoid.reflect(xp, rv.copy())
        r2 = batoid.reflect(para, rv.copy())
        np.testing.assert_allclose(r1.r, r2.r, rtol=0, atol=1e-12)
        np.testing.assert_allclose(r1.v, r2.v, rtol=0, atol=1e-12)


@timer
def test_tilt():
    """Linear terms are a tilted plane, with the R_norm scaling."""
    R_norm = 2.0
    xp = batoid.XPolynom([0.1, -0.2], R_norm=R_norm)
    x = np.linspace(-1, 1, 11)
    y = np.linspace(-1, 1, 11)[::-1]
    np.testing.assert_allclose(
        xp.sag(x, y), (0.1*x - 0.2*y)/R_norm, rtol=0, atol=1e-15
    )
    normal = np.array([-0.1/R_norm, 0.2/R_norm, 1.0])
    normal /= np.sqrt(np.sum(normal**2))
    np.testing.assert_allclose(
        xp.normal(x, y), np.broadcast_to(normal, (11, 3)), rtol=0, atol=1e-15
    )


@timer
def test_intersect():
    rng = np.random.default_rng(57721)
    size = 10_000
    for i in range(10):
        coef, R_norm, x0, y0 = random_xpolynom(rng)
        xp = batoid.XPolynom(coef, R_norm=R_norm, x_origin=x0, y_origin=y0)
        xpCoordSys = batoid.CoordSys(origin=[0, 0, -1])
        x = rng.uniform(-1.0, 1.0, size=size)
        y = rng.uniform(-1.0, 1.0, size=size)
        z = np.full_like(x, -100.0)
        # If we shoot rays straight up, then it's easy to predict the
        # intersection
        vx = np.zeros_like(x)
        vy = np.zeros_like(x)
        vz = np.ones_like(x)
        rv = batoid.RayVector(x, y, z, vx, vy, vz)
        rv2 = batoid.intersect(xp, rv.copy(), xpCoordSys)
        assert rv2.coordSys == xpCoordSys
        rv2 = rv2.toCoordSys(batoid.CoordSys())
        np.testing.assert_allclose(rv2.x, x)
        np.testing.assert_allclose(rv2.y, y)
        np.testing.assert_allclose(
            rv2.z, xp.sag(x, y)-1, rtol=0, atol=1e-12
        )

        # Oblique rays land on the surface too
        vx = rng.uniform(-0.05, 0.05, size=size)
        vy = rng.uniform(-0.05, 0.05, size=size)
        vz = np.sqrt(1 - vx*vx - vy*vy)
        rv = batoid.RayVector(x, y, np.full_like(x, -0.1), vx, vy, vz)
        rv2 = batoid.intersect(xp, rv.copy())
        w = ~rv2.failed
        assert np.all(w)
        np.testing.assert_allclose(
            rv2.z[w], xp.sag(rv2.x[w], rv2.y[w]), rtol=0, atol=1e-12
        )


@timer
def test_ne():
    objs = [
        batoid.XPolynom([0.0]),
        batoid.XPolynom([1e-3]),
        batoid.XPolynom([0.0, 1e-3]),
        batoid.XPolynom([1e-3, 0.0]),
        batoid.XPolynom([1e-3], R_norm=2.0),
        batoid.XPolynom([1e-3], x_origin=0.1),
        batoid.XPolynom([1e-3], y_origin=0.1),
        batoid.Plane(),
        batoid.Paraboloid(1.0),
    ]
    all_obj_diff(objs)


@timer
def test_parse():
    config = yaml.safe_load("""
    type: XPolynom
    coef: [0.0, 0.0, 1.0e-3, 0.0, 2.0e-3]
    R_norm: 0.5
    x_origin: 0.01
    """)
    xp = batoid.parse.parse_surface(config)
    assert xp == batoid.XPolynom(
        [0.0, 0.0, 1e-3, 0.0, 2e-3], R_norm=0.5, x_origin=0.01
    )


if __name__ == '__main__':
    init_gpu()
    test_properties()
    test_monomial_order()
    test_sag()
    test_normal()
    test_paraboloid()
    test_tilt()
    test_intersect()
    test_ne()
    test_parse()
