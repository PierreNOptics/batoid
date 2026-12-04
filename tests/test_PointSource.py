import batoid
import numpy as np
from test_helpers import timer, init_gpu


def check_point_source(rv, source, stop_x, stop_y, n=1.0, atol=1e-12):
    """Rays should start on lines through `source`, travel away from it, have
    |v| = 1/n, and cross the stop plane z=0 at (stop_x, stop_y).
    """
    source = np.asarray(source, dtype=float)
    d = rv.r - source
    dhat = d / np.sqrt(np.sum(d*d, axis=-1))[:, None]
    vhat = rv.v / np.sqrt(np.sum(rv.v*rv.v, axis=-1))[:, None]
    # Each ray is directed along the line from the source through its start
    # point (or start point coincides with the source).
    np.testing.assert_allclose(
        np.cross(vhat, dhat), 0.0, rtol=0, atol=atol
    )
    np.testing.assert_allclose(
        np.sqrt(np.sum(rv.v*rv.v, axis=-1)), 1/n, rtol=0, atol=1e-14
    )
    out = batoid.intersect(batoid.Plane(), rv.copy())
    np.testing.assert_allclose(out.x, stop_x, rtol=0, atol=atol)
    np.testing.assert_allclose(out.y, stop_y, rtol=0, atol=atol)


@timer
def test_asPolar_point_source():
    rng = np.random.default_rng(57721)
    for _ in range(5):
        source = np.array([
            rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5),
            rng.uniform(2.0, 10.0)
        ])
        rv = batoid.RayVector.asPolar(
            backDist=20.0, wavelength=500e-9,
            outer=1.0, inner=0.2, nrad=5, naz=30,
            source=source
        )
        stop_x, stop_y = batoid.utils.hexapolar(
            outer=1.0, inner=0.2, nrad=5, naz=30
        )
        check_point_source(rv, source, stop_x, stop_y)


@timer
def test_asGrid_point_source():
    source = np.array([0.1, -0.2, 5.0])
    rv = batoid.RayVector.asGrid(
        backDist=20.0, wavelength=500e-9,
        nx=16, lx=1.0,
        source=source
    )
    rv0 = batoid.RayVector.asGrid(
        backDist=20.0, wavelength=500e-9, nx=16, lx=1.0, dirCos=[0, 0, -1]
    )
    out0 = batoid.intersect(batoid.Plane(), rv0.copy())
    check_point_source(rv, source, out0.x, out0.y)


@timer
def test_point_source_in_medium():
    n = 1.5
    source = np.array([0.0, 0.0, 5.0])
    rv = batoid.RayVector.asPolar(
        backDist=20.0, wavelength=500e-9,
        outer=1.0, nrad=4, naz=12,
        source=source, medium=batoid.ConstMedium(n)
    )
    stop_x, stop_y = batoid.utils.hexapolar(outer=1.0, nrad=4, naz=12)
    check_point_source(rv, source, stop_x, stop_y, n=n)


@timer
def test_collimated_in_medium():
    """|v| = 1/n for a collimated beam in a dense medium."""
    for n in [1.0, 1.0003, 1.5]:
        rv = batoid.RayVector.asPolar(
            backDist=20.0, wavelength=500e-9,
            outer=1.0, nrad=4, naz=12,
            theta_x=0.01, theta_y=-0.02,
            medium=batoid.ConstMedium(n)
        )
        np.testing.assert_allclose(
            np.sqrt(np.sum(rv.v*rv.v, axis=-1)), 1/n, rtol=0, atol=1e-14
        )


if __name__ == '__main__':
    init_gpu()
    test_asPolar_point_source()
    test_asGrid_point_source()
    test_point_source_in_medium()
    test_collimated_in_medium()
