import numpy as np
import scipy.sparse as sp

import cvxpy
from cvxpy import error
from cvxpy.tests.base_test import BaseTest


class TestDgp(BaseTest):
    def test_product(self) -> None:
        x = cvxpy.Variable((), pos=True)
        y = cvxpy.Variable((), pos=True)
        prod = x * y
        self.assertTrue(prod.is_dgp())
        self.assertTrue(prod.is_log_log_convex())
        self.assertTrue(prod.is_log_log_concave())

        prod *= prod
        self.assertTrue(prod.is_dgp())
        self.assertTrue(prod.is_log_log_convex())
        self.assertTrue(prod.is_log_log_concave())

        prod *= 5.0
        self.assertTrue(prod.is_dgp())
        self.assertTrue(prod.is_log_log_convex())
        self.assertTrue(prod.is_log_log_concave())

        prod *= -5.0
        self.assertTrue(not prod.is_dgp())
        self.assertTrue(not prod.is_log_log_convex())
        self.assertTrue(not prod.is_log_log_concave())

    def test_product_with_unconstrained_variables_is_not_dgp(self) -> None:
        x = cvxpy.Variable()
        y = cvxpy.Variable()
        prod = x * y
        self.assertTrue(not prod.is_dgp())
        self.assertTrue(not prod.is_log_log_convex())
        self.assertTrue(not prod.is_log_log_concave())

        z = cvxpy.Variable((), pos=True)
        prod = x * z
        self.assertTrue(not prod.is_dgp())
        self.assertTrue(not prod.is_log_log_convex())
        self.assertTrue(not prod.is_log_log_concave())

    def test_division(self) -> None:
        x = cvxpy.Variable(pos=True)
        y = cvxpy.Variable(pos=True)
        div = x / y

        self.assertTrue(div.is_log_log_affine())

        posynomial = 5.0 * x * y + 1.2 * y * y
        div = x / y
        self.assertTrue(div.is_log_log_affine())

        div = posynomial / (3.0 * x * y ** (-0.1))
        self.assertTrue(div.is_log_log_convex())
        self.assertFalse(div.is_log_log_concave())
        self.assertTrue(div.is_dgp())

        div = posynomial / (3.0 * x + y)
        self.assertFalse(div.is_log_log_convex())
        self.assertFalse(div.is_log_log_concave())
        self.assertFalse(div.is_dgp())

    def test_add(self) -> None:
        x = cvxpy.Variable(pos=True)
        y = cvxpy.Variable(pos=True)
        expr = x + y
        self.assertTrue(expr.is_dgp())
        self.assertTrue(expr.is_log_log_convex())
        self.assertTrue(not expr.is_log_log_concave())

        posynomial = 5.0 * x * y + 1.2 * y * y
        self.assertTrue(posynomial.is_dgp())
        self.assertTrue(posynomial.is_log_log_convex())

    def test_add_with_unconstrained_variables_is_not_dgp(self) -> None:
        x = cvxpy.Variable()
        y = cvxpy.Variable(pos=True)
        expr = x + y
        self.assertTrue(not expr.is_dgp())
        self.assertTrue(not expr.is_log_log_convex())
        self.assertTrue(not expr.is_log_log_concave())

        posynomial = 5.0 * x * y + 1.2 * y * y
        self.assertTrue(not posynomial.is_dgp())
        self.assertTrue(not posynomial.is_log_log_convex())
        self.assertTrue(not posynomial.is_log_log_concave())

    def test_monomials(self) -> None:
        x = cvxpy.Variable(pos=True)
        y = cvxpy.Variable(pos=True)
        z = cvxpy.Variable(pos=True)
        monomial = 5.0 * (x ** 0.1) * y ** (-0.1) * z ** (3)
        self.assertTrue(monomial.is_dgp())
        self.assertTrue(monomial.is_log_log_convex())
        self.assertTrue(monomial.is_log_log_concave())

        monomial *= -1.0
        self.assertTrue(not monomial.is_dgp())
        self.assertTrue(not monomial.is_log_log_convex())
        self.assertTrue(not monomial.is_log_log_concave())

    def test_maximum(self) -> None:
        x = cvxpy.Variable(pos=True)
        y = cvxpy.Variable(pos=True)
        z = cvxpy.Variable(pos=True)
        monomial = 5.0 * (x ** 0.1) * y ** (-0.1) * z ** (3)
        posynomial = 5.0 * x * y + 1.2 * y * y
        another_posynomial = posynomial * posynomial
        expr = cvxpy.maximum(monomial, posynomial, another_posynomial)
        self.assertTrue(expr.is_dgp())
        self.assertTrue(expr.is_log_log_convex())
        self.assertTrue(not expr.is_log_log_concave())

        expr = posynomial * expr
        self.assertTrue(expr.is_dgp())
        self.assertTrue(expr.is_log_log_convex())
        self.assertTrue(not expr.is_log_log_concave())

        expr = posynomial * expr + expr
        self.assertTrue(expr.is_dgp())
        self.assertTrue(expr.is_log_log_convex())

    def test_minimum(self) -> None:
        x = cvxpy.Variable(pos=True)
        y = cvxpy.Variable(pos=True)
        z = cvxpy.Variable(pos=True)
        monomial = 5.0 * (x ** 0.1) * y ** (-0.1) * z ** (3)
        posynomial = 5.0 * x * y + 1.2 * y * y
        another_posynomial = posynomial * posynomial
        expr = cvxpy.minimum(monomial, 1 / posynomial, 1 / another_posynomial)
        self.assertTrue(expr.is_dgp())
        self.assertTrue(not expr.is_log_log_convex())
        self.assertTrue(expr.is_log_log_concave())

        expr = (1 / posynomial) * expr
        self.assertTrue(expr.is_dgp())
        self.assertTrue(not expr.is_log_log_convex())
        self.assertTrue(expr.is_log_log_concave())

        expr = expr ** 2
        self.assertTrue(expr.is_dgp())
        self.assertTrue(not expr.is_log_log_convex())
        self.assertTrue(expr.is_log_log_concave())

    def test_constant(self) -> None:
        x = cvxpy.Constant(1.0)
        self.assertTrue(x.is_dgp())
        self.assertFalse((-1.0*x).is_dgp())

    def test_geo_mean(self) -> None:
        x = cvxpy.Variable(3, pos=True)
        p = [1, 2, 0.5]
        geo_mean = cvxpy.geo_mean(x, p)
        self.assertTrue(geo_mean.is_dgp())
        self.assertTrue(geo_mean.is_log_log_affine())
        self.assertTrue(geo_mean.is_log_log_convex())
        self.assertTrue(geo_mean.is_log_log_concave())

    def test_geo_mean_scalar1(self) -> None:
        x = cvxpy.Variable(1, pos=True)
        p = np.array([2])
        geo_mean = cvxpy.geo_mean(x, p)
        self.assertTrue(geo_mean.is_dgp())
        prob = cvxpy.Problem(
            cvxpy.Maximize(geo_mean),
            [x == 2],
        )
        prob.solve()
        self.assertAlmostEqual(prob.value, 2)

    def test_geo_mean_scalar2(self) -> None:
        x = cvxpy.Variable(pos=True)
        p = np.array([2])
        geo_mean = cvxpy.geo_mean(x, p)
        self.assertTrue(geo_mean.is_dgp())

    def test_inv_prod(self) -> None:
        x = cvxpy.Variable(2)
        # # test inv_prod with scalar value
        prob1 = cvxpy.Problem(
            cvxpy.Minimize(cvxpy.inv_prod(x[0]) + cvxpy.inv_prod(x[:2])),
            [cvxpy.sum(x) == 2],
        )
        prob1.solve()

        # compare inv_prod with inv_pos
        prob2 = cvxpy.Problem(
            cvxpy.Minimize(cvxpy.inv_prod(x[:1]) + cvxpy.inv_prod(x[:2])),
            [cvxpy.sum(x) == 2],
        )
        prob2.solve()

        prob3 = cvxpy.Problem(
            cvxpy.Minimize(cvxpy.inv_pos(x[0]) + cvxpy.inv_prod(x[:2])),
            [cvxpy.sum(x) == 2],
        )
        prob3.solve()
        self.assertAlmostEqual(prob2.value, prob3.value, 4)

    def test_builtin_sum(self) -> None:
        x = cvxpy.Variable(2, pos=True)
        self.assertTrue(sum(x).is_log_log_convex())

    def test_gmatmul(self) -> None:
        x = cvxpy.Variable(2, pos=True)
        A = cvxpy.Variable((2, 2))
        with self.assertRaises(Exception) as cm:
            cvxpy.gmatmul(A, x)
        self.assertEqual(str(cm.exception),
                         "gmatmul(A, X) requires that A be constant.")

        x = cvxpy.Variable(2)
        A = np.ones((4, 2))
        with self.assertRaises(Exception) as cm:
            cvxpy.gmatmul(A, x)
        self.assertEqual(str(cm.exception),
                         "gmatmul(A, X) requires that X be positive.")

        x = cvxpy.Variable(3, pos=True)
        A = np.ones((4, 3))
        gmatmul = cvxpy.gmatmul(A, x)
        self.assertTrue(gmatmul.is_dgp())
        self.assertTrue(gmatmul.is_log_log_affine())
        self.assertTrue(gmatmul.is_log_log_convex())
        self.assertTrue(gmatmul.is_log_log_concave())
        self.assertTrue(gmatmul.is_nonneg())
        self.assertTrue(gmatmul.is_incr(0))
        self.assertTrue(cvxpy.gmatmul(-A, x).is_decr(0))

        x = cvxpy.Variable((2, 3), pos=True)
        A = np.array([[2., -1.], [0., 3.]])
        gmatmul = cvxpy.gmatmul(A, x)
        self.assertTrue(gmatmul.is_dgp())
        self.assertTrue(gmatmul.is_log_log_affine())
        self.assertTrue(gmatmul.is_log_log_convex())
        self.assertTrue(gmatmul.is_log_log_concave())
        self.assertFalse(gmatmul.is_incr(0))
        self.assertFalse(gmatmul.is_decr(0))

    def test_power_sign(self) -> None:
        x = cvxpy.Variable(pos=True)
        self.assertTrue((x**1).is_nonneg())
        self.assertFalse((x**1).is_nonpos())

    def test_sparse_constant_not_allowed(self) -> None:
        sparse_matrix = cvxpy.Constant(sp.csc_array(np.array([[1.0, 2.0]])))
        self.assertFalse(sparse_matrix.is_log_log_constant())

    def test_numeric_bounds(self) -> None:
        x = cvxpy.Variable(pos=True, bounds=[0.5, 5.0])

        prob = cvxpy.Problem(cvxpy.Minimize(x))
        prob.solve(gp=True)
        self.assertAlmostEqual(x.value, 0.5, places=4)

        prob = cvxpy.Problem(cvxpy.Maximize(x))
        prob.solve(gp=True)
        self.assertAlmostEqual(x.value, 5.0, places=4)

    def test_numeric_bounds_one_sided(self) -> None:
        x = cvxpy.Variable(pos=True, bounds=[2.0, None])
        prob = cvxpy.Problem(cvxpy.Minimize(x), [x <= 10.0])
        prob.solve(gp=True)
        self.assertAlmostEqual(x.value, 2.0, places=4)

        y = cvxpy.Variable(pos=True, bounds=[None, 3.0])
        prob = cvxpy.Problem(cvxpy.Maximize(y))
        prob.solve(gp=True)
        self.assertAlmostEqual(y.value, 3.0, places=4)

    def test_numeric_bounds_vector(self) -> None:
        x = cvxpy.Variable(3, pos=True, bounds=[0.5, 5.0])
        prob = cvxpy.Problem(cvxpy.Minimize(cvxpy.sum(x)))
        prob.solve(gp=True)
        np.testing.assert_allclose(x.value, 0.5 * np.ones(3), atol=1e-4)

    def test_sparse_variable_not_dgp(self) -> None:
        """Test that sparse/diag + pos/neg variables are rejected at construction."""
        rows = np.array([0, 1, 2])
        cols = np.array([0, 1, 2])

        # pos + sparsity
        with self.assertRaises(ValueError):
            cvxpy.Variable((3, 3), sparsity=(rows, cols), pos=True)

        # neg + sparsity
        with self.assertRaises(ValueError):
            cvxpy.Variable((3, 3), sparsity=(rows, cols), neg=True)

        # pos + diag
        with self.assertRaises(ValueError):
            cvxpy.Variable(3, diag=True, pos=True)

        # neg + diag
        with self.assertRaises(ValueError):
            cvxpy.Variable(3, diag=True, neg=True)

    def test_pnorm_scalar(self) -> None:
        """Regression test: scalar DGP pnorm must canonicalize x, not the exponent p."""
        # pnorm of a single positive scalar equals that scalar,
        # so the minimum subject to x >= lb must be lb.
        x = cvxpy.Variable(pos=True)
        prob = cvxpy.Problem(cvxpy.Minimize(cvxpy.pnorm(x, p=2)), [x >= 2.5])
        prob.solve(gp=True)
        self.assertEqual(prob.status, cvxpy.OPTIMAL)
        np.testing.assert_allclose(x.value, 2.5, atol=1e-4)

        x = cvxpy.Variable(pos=True)
        prob = cvxpy.Problem(cvxpy.Minimize(cvxpy.pnorm(x, p=3)), [x >= 4.0])
        prob.solve(gp=True)
        self.assertEqual(prob.status, cvxpy.OPTIMAL)
        np.testing.assert_allclose(x.value, 4.0, atol=1e-4)

    def test_dgp_sum_3d_axis(self) -> None:
        """Test DGP sum canonicalizer on 3D with 2+ keep dimensions.

        Uses non-uniform weights on sum(x, axis=1) in the objective so
        element ordering matters.  A reshape-order bug would transpose
        the canonical expression, multiplying wrong weights with wrong
        sums and producing a different objective value.
        """
        # x shape (2, 3, 4), reduce axis=1 → output shape (2, 4)
        x = cvxpy.Variable((2, 3, 4), pos=True)
        c = np.random.RandomState(42).uniform(0.5, 2.0, (2, 3, 4))
        s = cvxpy.sum(x, axis=1)  # shape (2, 4)

        # Non-uniform weights — transposition changes which weight
        # multiplies which sum element, altering the optimal value.
        w = np.array([[1, 2, 3, 4],
                      [5, 6, 7, 8]], dtype=float)

        # Minimize weighted sum; at optimum x == c (tight lower bound).
        prob = cvxpy.Problem(cvxpy.Minimize(cvxpy.sum(cvxpy.multiply(w, s))),
                             [x >= c])
        prob.solve(gp=True)

        expected_s = np.sum(c, axis=1)  # shape (2, 4)
        expected_obj = float(np.sum(w * expected_s))
        self.assertAlmostEqual(prob.value, expected_obj, places=2)

    def test_dgp_pnorm_3d_axis(self) -> None:
        """Test DGP pnorm canonicalizer on 3D with 2+ keep dimensions.

        Constrains x == c so the pnorm result is deterministic, then
        checks that the objective value matches the expected pnorm.
        Because pnorm(x, axis=1) appears in the objective (not just
        as a .value query), element ordering matters.
        """
        x = cvxpy.Variable((2, 3, 4), pos=True)
        c = np.random.RandomState(43).uniform(0.5, 2.0, (2, 3, 4))

        # axis=1, p=2: reduce middle axis, output shape (2, 4)
        pn = cvxpy.pnorm(x, p=2, axis=1)
        prob = cvxpy.Problem(cvxpy.Minimize(cvxpy.sum(pn)), [x == c])
        prob.solve(gp=True)

        expected = np.linalg.norm(c, ord=2, axis=1)  # shape (2, 4)
        self.assertAlmostEqual(prob.value, float(np.sum(expected)), places=2)

    def test_dgp_infeasible_no_crash(self) -> None:
        """Infeasible DGP problem should not crash in invert()."""
        x = cvxpy.Variable(pos=True)
        prob = cvxpy.Problem(cvxpy.Minimize(x), [x >= 2, x <= 1])
        prob.solve(solver=cvxpy.CLARABEL, gp=True)
        self.assertIn(prob.status, [cvxpy.INFEASIBLE, cvxpy.INFEASIBLE_INACCURATE])

    def test_pnorm_negative_p_dgp(self) -> None:
        """pnorm with p < 0 is log-log concave, so Maximize should be DGP."""
        x = cvxpy.Variable(3, pos=True)
        # Maximize pnorm(x, p=-1) s.t. x <= 2, x >= 0.5
        # Optimal: all x_i = 2, pnorm = (3 * 2^(-1))^(-1) = 2/3
        prob = cvxpy.Problem(
            cvxpy.Maximize(cvxpy.pnorm(x, p=-1)),
            [x <= 2, x >= 0.5],
        )
        self.assertTrue(prob.is_dgp())
        prob.solve(gp=True, solver=cvxpy.SCS)
        self.assertEqual(prob.status, cvxpy.OPTIMAL)
        self.assertAlmostEqual(prob.value, 2.0 / 3.0, places=3)

        # Minimize pnorm(x, p=-1) should NOT be DGP.
        prob2 = cvxpy.Problem(
            cvxpy.Minimize(cvxpy.pnorm(x, p=-1)),
            [x <= 2, x >= 0.5],
        )
        self.assertFalse(prob2.is_dgp())

    def test_norm1_dgp(self) -> None:
        """Regression test: norm1 is log-log convex (sum of positives)."""
        x = cvxpy.Variable(2, pos=True)
        self.assertTrue(cvxpy.norm1(x).is_log_log_convex())
        # minimize x1 + x2 s.t. x1 * x2 >= 4 has optimum 4 at x = (2, 2).
        prob = cvxpy.Problem(cvxpy.Minimize(cvxpy.norm(x, 1)), [x[0] * x[1] >= 4])
        self.assertTrue(prob.is_dgp())
        prob.solve(gp=True, solver=cvxpy.CLARABEL)
        self.assertAlmostEqual(prob.value, 4.0, places=4)
        self.assertItemsAlmostEqual(x.value, [2.0, 2.0], places=4)

    def test_quad_form_dgp(self) -> None:
        """Regression test: QuadForm must be canonicalized, not copied verbatim."""
        x = cvxpy.Variable(2, pos=True)
        P = np.array([[2.0, 1.0], [1.0, 3.0]])
        prob = cvxpy.Problem(cvxpy.Minimize(cvxpy.quad_form(x, P)), [x[0] * x[1] >= 4])
        self.assertTrue(prob.is_dgp())
        prob.solve(gp=True, solver=cvxpy.CLARABEL)
        # With x2 = 4/x1, the objective is 2*x1^2 + 8 + 48/x1^2,
        # minimized at x1^2 = sqrt(24) with optimum 8 + 8*sqrt(6).
        self.assertAlmostEqual(prob.value, 8 + 8 * np.sqrt(6), places=4)
        self.assertAlmostEqual(x.value @ P @ x.value, prob.value, places=4)

    def test_diag_vec_is_not_dgp(self) -> None:
        """Build a diagonal matrix from a positive vector and check its log-log curvature.

        The entries off the diagonal are zero, so the matrix has no log transform
        and is not DGP. This must hold for variables, parameters, and offset
        diagonals. A 1-by-1 result has no zero entries and stays log-log affine,
        as does extracting the diagonal of a positive matrix.
        """
        d = cvxpy.Variable(2, pos=True)
        p = cvxpy.Parameter(2, pos=True, value=[2.0, 5.0])
        for expr in (cvxpy.diag(d), cvxpy.diag(p), cvxpy.diag(d, k=1)):
            self.assertFalse(expr.is_log_log_convex())
            self.assertFalse(expr.is_log_log_concave())

        self.assertTrue(cvxpy.diag(cvxpy.Variable(1, pos=True)).is_log_log_affine())
        self.assertTrue(cvxpy.diag(cvxpy.Variable((2, 2), pos=True)).is_log_log_affine())

    def test_diag_vec_product_raises(self) -> None:
        """Bound the sum of diag(d) @ M with d fixed, which should be 41.

        Canonicalization used to read the zeros of diag(d) as ones and solve
        to 51 with an optimal status. Check that the problem is now rejected and
        that scaling the rows with multiply gives the hand-computed value.
        """
        M = np.array([[1.0, 2.0], [3.0, 4.0]])
        d = cvxpy.Variable(2, pos=True)
        y = cvxpy.Variable(pos=True)
        fixed = d == np.array([2.0, 5.0])

        problem = cvxpy.Problem(cvxpy.Minimize(y), [cvxpy.sum(cvxpy.diag(d) @ M) <= y, fixed])
        with self.assertRaises(error.DGPError):
            problem.solve(gp=True, solver=cvxpy.CLARABEL)

        scaled = cvxpy.multiply(cvxpy.reshape(d, (2, 1), order="F"), M)
        problem = cvxpy.Problem(cvxpy.Minimize(y), [cvxpy.sum(scaled) <= y, fixed])
        problem.solve(gp=True, solver=cvxpy.CLARABEL)
        self.assertAlmostEqual(y.value, 41.0, places=3)
