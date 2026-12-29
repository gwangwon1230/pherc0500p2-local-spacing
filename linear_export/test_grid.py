"""Offline, synthetic regression tests for grid fitting and interpolation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fit_grid as fg
import compare_ct as ct


def lattice(h, w):
    y, x = np.indices((h, w), dtype=float)
    return np.stack((x, y), axis=-1)


def plane(uv):
    x, y = np.moveaxis(uv, -1, 0)
    return np.stack((4 + x, 6 + y, 8 + .125*x - .25*y), axis=-1)


class FitTests(unittest.TestCase):
    def test_affine_surface_is_fixed(self):
        uv = lattice(3, 4)*2
        base = plane(lattice(5, 7))
        for mode in ('ad', 'bc', 'bilinear'):
            with self.subTest(mode=mode):
                result, info = fg.fit(plane(uv), uv, np.ones((2, 3), bool),
                                      base, 1., mode=mode)
                self.assertGreater(info['samples'], 0)
                np.testing.assert_array_equal(result, base)

    def test_bias_decreases_under_motion_cap(self):
        uv = lattice(3, 4)*2
        base = plane(lattice(5, 7))
        shifted = base + [0., 0., .25]
        result, info = fg.fit(plane(uv), uv, np.ones((2, 3), bool), shifted, 1.)
        moved = np.linalg.norm(result-shifted, axis=-1)
        self.assertLessEqual(moved.max(), info['move_cap_voxels'])
        self.assertLess(np.mean(np.linalg.norm(result-base, axis=-1)), .2)

    def test_twisted_quad_inverse_and_hole(self):
        # Destination X=4u, Y=(3+u)v. Its analytic inverse is independent
        # of the Newton iteration and the XYZ patch also has a mixed term.
        uv = np.array([[[0., 0.], [4., 0.]], [[0., 3.], [4., 4.]]])
        src = np.array([[[1., 3., 2.], [3., 3., 2.5]],
                        [[1., 6., 1.], [3., 6., 6.5]]])
        x, y = np.moveaxis(lattice(5, 5), -1, 0)
        u, v = x/4, y/(3+x/4)
        target = np.stack((1+2*u, 3+3*v, 2+.5*u-v+5*u*v), axis=-1)
        active = v <= 1
        active[2, 1] = False
        grid = np.full_like(target, -1.)
        grid[active] = 0
        target[~active] = -1
        guess = np.stack((u, y/4), axis=-1)
        actual = fg.inverse_nodes(src, uv, np.ones((1, 1), bool), grid, guess)
        np.testing.assert_allclose(actual, target, rtol=0, atol=1e-9)

    def test_inverse_uses_neighbor_on_shared_edges(self):
        uv = lattice(3, 3)
        src = plane(uv)
        grid = np.full_like(src, -1.)
        grid[:2, :2] = 0
        keep = np.array([[True, False], [False, False]])
        result = fg.inverse_nodes(src, uv, keep, grid, uv)
        np.testing.assert_array_equal(result[:2, :2], src[:2, :2])
        np.testing.assert_array_equal(result[grid < 0], grid[grid < 0])

    def test_inverse_rejects_unsupported_and_folded_maps(self):
        uv = lattice(2, 2)
        src = plane(uv)
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            fg.inverse_nodes(src, uv, np.zeros((1, 1), bool), src, uv)
        folded = uv.copy()
        folded[1, 1] = [.25, .25]
        with self.assertRaisesRegex(ValueError, 'folded'):
            fg.inverse_nodes(src, folded, np.ones((1, 1), bool), src, uv)

    def test_guard_checks_neighboring_faces_in_both_directions(self):
        # Edge lengths change by <15% and each normal rotates by <8 degrees,
        # but the ridge changes from acute to obtuse normal separation.
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                uv = lattice(2, 3)
                base = np.dstack((uv, np.full((2, 3), 2.)))
                base[:, 1, 2] += .875
                if transpose:
                    base = base.transpose(1, 0, 2)
                ridge = base[..., 2] > 2
                safe, risky = base.copy(), base.copy()
                safe[ridge, 2] += .0625
                risky[ridge, 2] += .25
                np.testing.assert_array_equal(fg.guard(base, safe, 1.), safe)
                np.testing.assert_array_equal(fg.guard(base, risky, 1.), base)

    def test_fit_rejects_inconsistent_or_empty_support(self):
        uv = lattice(3, 3)
        src = plane(uv)
        keep = np.ones((2, 2), bool)
        hole = src.copy()
        hole[1, 1] = -1
        cases = [(src, uv[:2], keep, src), (src, uv, keep[:1], src),
                 (hole, uv, keep, src), (src, uv, ~keep, src),
                 (src, uv, keep, hole)]
        for i, args in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                fg.fit(*args, pitch=1.)


class SamplingTests(unittest.TestCase):
    def test_bilinear_centers_borders_and_outside(self):
        uv = lattice(3, 4)
        q = plane(uv)
        q[..., 2] = 3 + uv[..., 0]*uv[..., 1]
        xy = np.array([[0, 0], [3, 2], [3, .5], [.5, .5], [1.3, 1.7],
                       [-.001, 1], [3.001, 1], [2, 2.001]])
        value, ok = ct.interpolate(q, xy)
        np.testing.assert_array_equal(ok, [True]*5 + [False]*3)
        x, y = xy[:5].T
        expected = np.column_stack((4+x, 6+y, 3+x*y))
        np.testing.assert_allclose(value[ok], expected, rtol=0, atol=1e-12)

    def test_interpolation_requires_four_supported_nodes(self):
        grid = plane(lattice(3, 3))
        grid[0, 0] = -1
        _, ok = ct.interpolate(grid, np.array([[.8, .2], [1., .1], [0., 1.]]))
        np.testing.assert_array_equal(ok, [False, True, True])

    def test_trilinear_voxel_centers_and_axis_order(self):
        z, y, x = np.indices((5, 6, 7))
        volume = (11 + 3*x + 5*y + 7*z + x*y).astype(np.uint8)
        points = np.array([[0., 0., 0.], [5., 1., 3.], [2.5, 3.5, .5],
                           [.125, 4.25, 2.875]])
        a, b, c = points.T
        expected = 11 + 3*a + 5*b + 7*c + a*b
        np.testing.assert_allclose(ct.trilinear(volume, points), expected, atol=1e-12)

    def test_comparison_rejects_shape_pitch_or_mask_changes(self):
        base = plane(lattice(3, 4))
        hole = base.copy()
        hole[1, 1] = -1
        for i, alt in enumerate(((base[:2], 1.), (base, 2.), (hole, 1.))):
            reads = [(base, 1.), (base, 1.), alt]
            with self.subTest(case=i), patch.object(ct, 'read_mesh', side_effect=reads):
                with self.assertRaisesRegex(ValueError, 'mismatched geometry'):
                    ct.mesh_inputs(Path('source'), Path('base'), Path('other'))


if __name__ == '__main__':
    unittest.main()
