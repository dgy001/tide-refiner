"""Numeric-policy regression checks on generated data."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import portable


class NumericalTests(unittest.TestCase):
    def test_barycentric_and_dot_order(self):
        rows = np.array([[1.e16, 1., -1.e16], [1., 2., 3.], [3., 4., 5.]])
        np.testing.assert_array_equal(portable.dot_rows(rows, np.ones_like(rows)), [0., 6., 12.])
        np.testing.assert_array_equal(portable.barycentric([.5, .25, .25], rows[[1, 2, 2]]), [2., 3., 4.])
        with self.assertRaises(ValueError):
            portable.dot_rows(np.zeros((3, 4)), rows)

    def test_zero_extended_filter(self):
        image = (np.arange(7*6*3).reshape(7, 6, 3) % 17 - 7).astype(float)
        for sigma in (1.5, 2.5, 3.5):
            values = (sigma, sigma, 0.)
            result = portable.gaussian_filter(image, values, mode="constant")
            np.testing.assert_allclose(result, gaussian_filter(image, values, mode="constant"), atol=2e-15)
            np.testing.assert_array_equal(result, portable.gaussian_filter(image, values, mode="constant"))
        with self.assertRaises(ValueError):
            portable.gaussian_filter(image, 2., mode="wrap")

    def test_minimize_rejects_other_contracts(self):
        with self.assertRaises(ValueError):
            portable.minimize(None, [0], args=(), jac=False, method="BFGS", options={})

    def test_exact_optimizer_interface(self):
        def objective(x, scale):
            u, v = x
            r = v - u*u
            return scale*r*r + (u-1)**2, np.array([-4*scale*u*r+2*(u-1), 2*scale*r])

        folder = Path(os.environ.get("SENTRY_LBFGSB", portable.HERE / "numerics/scipy"))
        if not folder.is_dir():
            self.skipTest("Extract the pinned SciPy sources for solver tests")
        start = np.array([-1.2, 1.0])
        def solve(limit):
            return portable.minimize(objective, start, args=(100.,), method="L-BFGS-B", jac=True,
                                     options=dict(maxiter=limit, ftol=1e-13, gtol=1e-7, maxcor=9, maxls=22))
        portable.library.cache_clear()
        self.addCleanup(portable.library.cache_clear)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PIN_BUILD=tmp):
            result = solve(100)
            np.testing.assert_allclose(result.x, [1., 1.], atol=2e-6)
            np.testing.assert_array_equal(result.x, solve(100).x)
            self.assertEqual(solve(1).nit, 1)
            np.testing.assert_array_equal(start, [-1.2, 1.0])


if __name__ == "__main__":
    unittest.main()
