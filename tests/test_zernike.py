import unittest

import numpy as np

from pykato.zernike import fringe_to_nm, noll_to_nm, polar_coordinates, radial, wavefront_to_phase_delay, zernike, zernike_fit, zernike_remove, zernike_surface


class TestZernike(unittest.TestCase):
    # pylint: disable=missing-class-docstring

    def test_fringe_to_nm(self):
        self.assertEqual([fringe_to_nm(j) for j in range(1, 10)], [(0, 0), (1, 1), (1, -1), (2, 0), (2, 2), (2, -2), (3, 1), (3, -1), (4, 0)])
        self.assertEqual(fringe_to_nm(16), (6, 0))
        self.assertEqual(fringe_to_nm(36), (10, 0))
        self.assertEqual(fringe_to_nm(37), (12, 0))
        for j in (0, 38):
            with self.assertRaises(ValueError):
                fringe_to_nm(j)

    def test_noll_to_nm(self):
        self.assertEqual([noll_to_nm(j) for j in range(1, 12)], [(0, 0), (1, 1), (1, -1), (2, 0), (2, -2), (2, 2), (3, -1), (3, 1), (3, -3), (3, 3), (4, 0)])

    def test_radial(self):
        rho = np.linspace(0, 1, 11)
        np.testing.assert_allclose(radial(4, 0, rho), 6 * rho**4 - 6 * rho**2 + 1)
        np.testing.assert_allclose(radial(3, 1, rho), 3 * rho**3 - 2 * rho)
        np.testing.assert_allclose(radial(3, 0, rho), 0)  # n - m odd

    def test_polar_coordinates(self):
        rho, theta = polar_coordinates((5, 7), center=(2.0, 1.0), radius=2.0)
        self.assertEqual(rho[1, 2], 0.0)
        self.assertAlmostEqual(rho[1, 4], 1.0)  # 2 px right of centre
        self.assertAlmostEqual(theta[3, 2], np.pi / 2)  # +y = increasing row

    def test_noll_normalization(self):
        rho, theta = polar_coordinates((801, 801), radius=400.0)
        inside = rho <= 1
        for n, m in ((2, 0), (2, 2), (3, -1), (4, 0)):
            self.assertAlmostEqual(np.mean(zernike(n, m, rho[inside], theta[inside], normalize=True) ** 2), 1.0, delta=0.01)

    def test_fit_recovers_coefficients_on_annulus(self):
        shape, center, radius = (300, 340), (180.3, 140.7), 120.0
        rho, _ = polar_coordinates(shape, center, radius)
        excluded = (rho > 1) | (rho < 0.2)
        rng = np.random.default_rng(0)
        for ordering, normalize in (("fringe", False), ("noll", True)):
            coeffs = rng.normal(size=15)
            surface = zernike_surface(coeffs, shape, 15, center, radius, ordering, normalize)
            np.testing.assert_allclose(zernike_fit(surface, 15, center, radius, excluded, ordering, normalize), coeffs, atol=1e-9)
            residual, fitted = zernike_remove(np.ma.masked_array(surface, mask=excluded), 15, center, radius, ordering=ordering, normalize=normalize)
            np.testing.assert_allclose(fitted, coeffs, atol=1e-9)
            self.assertTrue(np.array_equal(residual.mask, excluded))
            self.assertLess(np.abs(residual).max(), 1e-9)

    def test_fit_subset_and_nan(self):
        shape, center, radius = (200, 200), (99.5, 99.5), 90.0
        surface = zernike_surface([1.5, -0.7], shape, [2, 4], center, radius)  # tilt x and power only
        surface[50, 60] = np.nan  # non-finite pixels are ignored
        np.testing.assert_allclose(zernike_fit(surface, [2, 3, 4], center, radius), [1.5, 0.0, -0.7], atol=1e-9)

    def test_wavefront_to_phase_delay(self):
        shape = (128, 128)
        rho, theta = polar_coordinates(shape)
        tilt_defocus = 0.8 * rho * np.cos(theta) + 0.5 * (2 * rho**2 - 1)  # radians, no wrapping
        astig = 0.3 * rho**2 * np.cos(2 * theta)
        wavefront = np.ma.masked_array(np.exp(1j * (tilt_defocus + astig)), mask=rho > 1)
        residual = wavefront_to_phase_delay(wavefront, λ=2 * np.pi)  # λ = 2π -> result in radians
        self.assertTrue(np.array_equal(residual.mask, rho > 1))
        # only the part of the astigmatism orthogonal to piston/tilt/defocus remains
        expected, _ = zernike_remove(np.ma.masked_array(astig, mask=rho > 1), 4)
        np.testing.assert_allclose(residual.compressed(), expected.compressed(), atol=1e-9)
