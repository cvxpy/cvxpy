"""
Copyright, the CVXPY authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
import numpy as np
import pytest
import scipy.sparse as sp

import cvxpy as cp
import cvxpy.settings as s
from cvxpy.reductions.dqcp2dcp.dqcp2dcp import Dqcp2Dcp
from cvxpy.reductions.solvers import bisection
from cvxpy.tests import base_test

SOLVER = cp.CLARABEL


class TestDqcp(base_test.BaseTest):
    def test_basic_with_interval(self) -> None:
        x = cp.Variable()
        expr = cp.ceil(x)

        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconvex())
        self.assertTrue(expr.is_quasiconcave())
        self.assertFalse(expr.is_convex())
        self.assertFalse(expr.is_concave())
        self.assertFalse(expr.is_dcp())
        self.assertFalse(expr.is_dgp())

        problem = cp.Problem(cp.Minimize(expr), [x >= 12, x <= 17])
        self.assertTrue(problem.is_dqcp())
        self.assertFalse(problem.is_dcp())
        self.assertFalse(problem.is_dgp())

        red = Dqcp2Dcp(problem)
        reduced = red.reduce()
        self.assertTrue(reduced.is_dcp())
        self.assertEqual(len(reduced.parameters()), 1)
        soln = bisection.bisect(reduced, low=12, high=17, solver=cp.SCS)
        self.assertAlmostEqual(soln.opt_val, 12.0, places=3)

        problem.unpack(soln)
        self.assertEqual(soln.opt_val, problem.value)
        self.assertAlmostEqual(x.value, 12.0, places=3)

    def test_basic_without_interval(self) -> None:
        x = cp.Variable()
        expr = cp.ceil(x)

        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconvex())
        self.assertTrue(expr.is_quasiconcave())
        self.assertFalse(expr.is_convex())
        self.assertFalse(expr.is_concave())
        self.assertFalse(expr.is_dcp())
        self.assertFalse(expr.is_dgp())

        problem = cp.Problem(cp.Minimize(expr), [x >= 12, x <= 17])
        self.assertTrue(problem.is_dqcp())
        self.assertFalse(problem.is_dcp())
        self.assertFalse(problem.is_dgp())

        red = Dqcp2Dcp(problem)
        reduced = red.reduce()
        self.assertTrue(reduced.is_dcp())
        self.assertEqual(len(reduced.parameters()), 1)
        soln = bisection.bisect(reduced, solver=cp.SCS)
        self.assertAlmostEqual(soln.opt_val, 12.0, places=3)

        problem.unpack(soln)
        self.assertEqual(soln.opt_val, problem.value)
        self.assertAlmostEqual(x.value, 12.0, places=3)

    def test_basic_solve(self) -> None:
        x = cp.Variable()
        expr = cp.ceil(x)

        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconvex())
        self.assertTrue(expr.is_quasiconcave())
        self.assertFalse(expr.is_convex())
        self.assertFalse(expr.is_concave())
        self.assertFalse(expr.is_dcp())
        self.assertFalse(expr.is_dgp())

        problem = cp.Problem(cp.Minimize(expr), [x >= 12, x <= 17])
        self.assertTrue(problem.is_dqcp())
        self.assertFalse(problem.is_dcp())
        self.assertFalse(problem.is_dgp())
        problem.solve(SOLVER, qcp=True, low=12, high=17)
        self.assertAlmostEqual(problem.value, 12.0, places=3)
        self.assertAlmostEqual(x.value, 12.0, places=3)

        problem._clear_solution()
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(problem.value, 12.0, places=3)
        self.assertAlmostEqual(x.value, 12.0, places=3)

        problem._clear_solution()
        problem.solve(SOLVER, qcp=True, high=17)
        self.assertAlmostEqual(problem.value, 12.0, places=3)
        self.assertAlmostEqual(x.value, 12.0, places=3)

        problem._clear_solution()
        problem.solve(SOLVER, qcp=True, low=12)
        self.assertAlmostEqual(problem.value, 12.0, places=3)
        self.assertAlmostEqual(x.value, 12.0, places=3)

        problem._clear_solution()
        problem.solve(SOLVER, qcp=True, low=0, high=100)
        self.assertAlmostEqual(problem.value, 12.0, places=3)
        self.assertAlmostEqual(x.value, 12.0, places=3)

    def test_basic_maximization_with_interval(self) -> None:
        x = cp.Variable()
        expr = cp.ceil(x)

        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconvex())
        self.assertTrue(expr.is_quasiconcave())
        self.assertFalse(expr.is_convex())
        self.assertFalse(expr.is_concave())
        self.assertFalse(expr.is_dcp())
        self.assertFalse(expr.is_dgp())

        problem = cp.Problem(cp.Maximize(expr), [x >= 12, x <= 17])
        self.assertTrue(problem.is_dqcp())
        self.assertFalse(problem.is_dcp())
        self.assertFalse(problem.is_dgp())

        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(x.value, 17.0, places=3)

    def test_basic_maximum(self) -> None:
        x, y = cp.Variable(2)
        expr = cp.maximum(cp.ceil(x), cp.ceil(y))

        problem = cp.Problem(cp.Minimize(expr), [x >= 12, x <= 17, y >= 17.4])
        self.assertTrue(problem.is_dqcp())
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.objective.value, 18.0)
        self.assertLess(x.value, 17.1)
        self.assertGreater(x.value, 11.9)
        self.assertGreater(y.value, 17.3)

    def test_basic_minimum(self) -> None:
        x, y = cp.Variable(2)
        expr = cp.minimum(cp.ceil(x), cp.ceil(y))

        problem = cp.Problem(cp.Maximize(expr), [x >= 11.9, x <= 15.8, y >= 17.4])
        self.assertTrue(problem.is_dqcp())
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.objective.value, 16.0)
        self.assertLess(x.value, 16.0)
        self.assertGreater(x.value, 14.9)
        self.assertGreater(y.value, 17.3)

    def test_basic_composition(self) -> None:
        x, y = cp.Variable(2)
        expr = cp.maximum(cp.ceil(cp.ceil(x)), cp.ceil(cp.ceil(y)))

        problem = cp.Problem(cp.Minimize(expr), [x >= 12, x <= 17, y >= 17.4])
        self.assertTrue(problem.is_dqcp())
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.objective.value, 18.0)
        self.assertLess(x.value, 17.1)
        self.assertGreater(x.value, 11.9)
        self.assertGreater(y.value, 17.3)

        # This problem should have the same solution.
        expr = cp.maximum(cp.floor(cp.ceil(x)), cp.floor(cp.ceil(y)))
        problem = cp.Problem(cp.Minimize(expr), [x >= 12, x <= 17, y >= 17.4])
        self.assertTrue(problem.is_dqcp())
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.objective.value, 18.0)
        self.assertLess(x.value, 17.1)
        self.assertGreater(x.value, 11.9)
        self.assertGreater(y.value, 17.3)

    def test_basic_floor(self) -> None:
        x = cp.Variable()
        expr = cp.floor(x)

        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconvex())
        self.assertTrue(expr.is_quasiconcave())
        self.assertFalse(expr.is_convex())
        self.assertFalse(expr.is_concave())
        self.assertFalse(expr.is_dcp())
        self.assertFalse(expr.is_dgp())

        problem = cp.Problem(cp.Minimize(expr), [x >= 11.8, x <= 17])
        self.assertTrue(problem.is_dqcp())
        self.assertFalse(problem.is_dcp())
        self.assertFalse(problem.is_dgp())

        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.objective.value, 11.0)
        self.assertGreater(x.value, 11.7)

    def test_ceil_floor_near_integer_tolerance(self) -> None:
        """Values within solver noise of an integer evaluate to that integer."""
        x = cp.Variable()
        for noisy in [3 - 1e-10, 3 + 1e-10]:
            x.value = noisy
            self.assertEqual(cp.floor(x).value, 3.0)
            self.assertEqual(cp.ceil(x).value, 3.0)
        # Exact integers and clearly-non-integer values are unaffected.
        x.value = 4.0
        self.assertEqual(cp.floor(x).value, 4.0)
        self.assertEqual(cp.ceil(x).value, 4.0)
        x.value = 2.5
        self.assertEqual(cp.floor(x).value, 2.0)
        self.assertEqual(cp.ceil(x).value, 3.0)

    def test_basic_multiply_nonneg(self) -> None:
        x, y = cp.Variable(2, nonneg=True)
        expr = x * y
        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconcave())
        self.assertFalse(expr.is_quasiconvex())

        self.assertFalse(expr.is_dcp())

        problem = cp.Problem(cp.Maximize(expr), [x <= 12, y <= 6])
        self.assertTrue(problem.is_dqcp())
        self.assertFalse(problem.is_dcp())
        self.assertFalse(problem.is_dgp())

        problem.solve(cp.SCS, qcp=True)
        self.assertAlmostEqual(problem.objective.value, 72, places=1)
        self.assertAlmostEqual(x.value, 12, places=1)
        self.assertAlmostEqual(y.value, 6, places=1)

    def test_basic_multiply_nonpos(self) -> None:
        x, y = cp.Variable(2, nonpos=True)
        expr = x * y
        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconcave())
        self.assertFalse(expr.is_quasiconvex())

        self.assertFalse(expr.is_dcp())

        problem = cp.Problem(cp.Maximize(expr), [x >= -12, y >= -6])
        self.assertTrue(problem.is_dqcp())
        self.assertFalse(problem.is_dcp())
        self.assertFalse(problem.is_dgp())

        problem.solve(cp.SCS, qcp=True)
        self.assertAlmostEqual(problem.objective.value, 72, places=1)
        self.assertAlmostEqual(x.value, -12, places=1)
        self.assertAlmostEqual(y.value, -6, places=1)

    def test_multiply_solver_failure_during_bisection(self) -> None:
        # Regression test: CLARABEL fails (instead of reporting
        # infeasibility) at query points near the optimum of this badly
        # scaled problem; bisection used to re-solve the identical failing
        # subproblem until it raised "Max iters hit during bisection".
        x = cp.Variable(nonneg=True)
        y = cp.Variable(nonneg=True)
        problem = cp.Problem(cp.Maximize(cp.multiply(x, y)), [x + y <= 1e-4])
        with pytest.warns(RuntimeWarning):
            problem.solve(solver=cp.CLARABEL, qcp=True)
        self.assertIn(problem.status, s.SOLUTION_PRESENT)
        # optimal value is (5e-5)**2 = 2.5e-9; bisection eps is 1e-6
        self.assertAlmostEqual(problem.value, 2.5e-9, places=6)

    def test_basic_multiply_qcvx(self) -> None:
        x = cp.Variable(nonneg=True)
        y = cp.Variable(nonpos=True)
        expr = x * y
        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconvex())
        self.assertFalse(expr.is_quasiconcave())

        self.assertFalse(expr.is_dcp())

        problem = cp.Problem(cp.Minimize(expr), [x <= 7, y >= -6])
        self.assertTrue(problem.is_dqcp())
        self.assertFalse(problem.is_dcp())
        self.assertFalse(problem.is_dgp())

        problem.solve(cp.SCS, qcp=True)
        self.assertAlmostEqual(problem.objective.value, -42, places=1)
        self.assertAlmostEqual(x.value, 7, places=1)
        self.assertAlmostEqual(y.value, -6, places=1)

        x = cp.Variable(nonneg=True)
        y = cp.Variable(nonpos=True)
        expr = y * x
        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconvex())
        self.assertFalse(expr.is_quasiconcave())

        self.assertFalse(expr.is_dcp())

        problem = cp.Problem(cp.Minimize(expr), [x <= 7, y >= -6])
        self.assertTrue(problem.is_dqcp())
        self.assertFalse(problem.is_dcp())
        self.assertFalse(problem.is_dgp())

        problem.solve(cp.SCS, qcp=True)
        self.assertAlmostEqual(problem.objective.value, -42, places=1)
        self.assertAlmostEqual(x.value, 7, places=1)
        self.assertAlmostEqual(y.value, -6, places=1)

    def test_concave_multiply(self) -> None:
        x, y = cp.Variable(2, nonneg=True)
        expr = cp.sqrt(x) * cp.sqrt(y)
        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconcave())
        self.assertFalse(expr.is_quasiconvex())

        problem = cp.Problem(cp.Maximize(expr), [x <= 4, y <= 9])
        problem.solve(cp.SCS, qcp=True)
        self.assertAlmostEqual(problem.objective.value, 6, places=1)
        self.assertAlmostEqual(x.value, 4, places=1)
        self.assertAlmostEqual(y.value, 9, places=1)

        x, y = cp.Variable(2, nonneg=True)
        expr = (cp.sqrt(x) + 2.0) * (cp.sqrt(y) + 4.0)
        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconcave())
        self.assertFalse(expr.is_quasiconvex())

        problem = cp.Problem(cp.Maximize(expr), [x <= 4, y <= 9])
        problem.solve(cp.SCS, qcp=True)
        # (2 + 2) * (3 + 4) = 28
        self.assertAlmostEqual(problem.objective.value, 28, places=1)
        self.assertAlmostEqual(x.value, 4, places=1)
        self.assertAlmostEqual(y.value, 9, places=1)

    def test_basic_ratio(self) -> None:
        x = cp.Variable()
        y = cp.Variable(nonneg=True)
        expr = x / y
        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconcave())
        self.assertTrue(expr.is_quasiconvex())

        problem = cp.Problem(cp.Minimize(expr), [x == 12, y <= 6])
        self.assertTrue(problem.is_dqcp())

        problem.solve(cp.SCS, qcp=True)
        self.assertAlmostEqual(problem.objective.value, 2.0, places=1)
        self.assertAlmostEqual(x.value, 12, places=1)
        self.assertAlmostEqual(y.value, 6, places=1)

        x = cp.Variable()
        y = cp.Variable(nonpos=True)
        expr = x / y
        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconcave())
        self.assertTrue(expr.is_quasiconvex())

        problem = cp.Problem(cp.Maximize(expr), [x == 12, y >= -6])
        self.assertTrue(problem.is_dqcp())

        problem.solve(cp.SCS, qcp=True)
        self.assertAlmostEqual(problem.objective.value, -2.0, places=1)
        self.assertAlmostEqual(x.value, 12, places=1)
        self.assertAlmostEqual(y.value, -6, places=1)

    def test_lin_frac(self) -> None:
        x = cp.Variable((2,), nonneg=True)
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
        b = np.arange(2)
        C = 2 * A
        d = np.arange(2)
        lin_frac = (cp.matmul(A, x) + b) / (cp.matmul(C, x) + d)
        self.assertTrue(lin_frac.is_dqcp())
        self.assertTrue(lin_frac.is_quasiconvex())
        self.assertTrue(lin_frac.is_quasiconcave())

        problem = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 0, lin_frac <= 1])
        self.assertTrue(problem.is_dqcp())
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(problem.objective.value, 0, places=1)
        np.testing.assert_almost_equal(x.value, 0, decimal=5)

    def test_concave_frac(self) -> None:
        x = cp.Variable(nonneg=True)
        concave_frac = cp.sqrt(x) / cp.exp(x)
        self.assertTrue(concave_frac.is_dqcp())
        self.assertTrue(concave_frac.is_quasiconcave())
        self.assertFalse(concave_frac.is_quasiconvex())

        problem = cp.Problem(cp.Maximize(concave_frac))
        self.assertTrue(problem.is_dqcp())
        problem.solve(cp.SCS, qcp=True)
        self.assertAlmostEqual(problem.objective.value, 0.428, places=1)
        self.assertAlmostEqual(x.value, 0.5, places=1)

    def test_length(self) -> None:
        x = cp.Variable(5)
        expr = cp.length(x)
        self.assertTrue(expr.is_dqcp())
        self.assertTrue(expr.is_quasiconvex())
        self.assertFalse(expr.is_quasiconcave())

        problem = cp.Problem(cp.Minimize(expr), [x[0] == 2.0, x[1] == 1.0])
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.objective.value, 2)
        np.testing.assert_almost_equal(x.value, np.array([2, 1, 0, 0, 0]))

    def test_length_example(self) -> None:
        """Fix #1760."""
        n = 10
        np.random.seed(1)
        A = np.random.randn(n, n)
        x_star = np.random.randn(n)
        b = A @ x_star
        epsilon = 1e-2
        x = cp.Variable(n)
        mse = cp.sum_squares(A @ x - b)/n
        problem = cp.Problem(cp.Minimize(cp.length(x)), [mse <= epsilon])
        assert problem.is_dqcp()

        problem.solve(qcp=True)
        assert np.isclose(problem.value, 8)

    def test_length_monototicity(self) -> None:
        n = 5
        x = cp.Variable(n)
        self.assertTrue(cp.length(cp.abs(x)).is_incr(0))
        self.assertFalse(cp.length(cp.abs(x)-1).is_incr(0))
        self.assertTrue(cp.length(cp.abs(x)).is_dqcp())
        self.assertFalse(cp.length(cp.abs(x)-1).is_dqcp())
        self.assertTrue(cp.length(-cp.abs(x)).is_decr(0))
        self.assertFalse(cp.length(-cp.abs(x)+1).is_decr(0))

    def test_infeasible(self) -> None:
        x = cp.Variable(2)
        problem = cp.Problem(
            cp.Minimize(cp.length(x)), [x == -1, cp.ceil(x) >= 1])
        problem.solve(SOLVER, qcp=True)
        self.assertIn(problem.status, (s.INFEASIBLE, s.INFEASIBLE_INACCURATE))

    def test_sign(self) -> None:
        x = cp.Variable()
        problem = cp.Problem(cp.Minimize(cp.sign(x)), [-2 <= x, x <= -0.5])
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.objective.value, -1)
        self.assertLessEqual(x.value, 0)

        problem = cp.Problem(cp.Maximize(cp.sign(x)), [1 <= x, x <= 2])
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.objective.value, 1.0)
        self.assertGreater(x.value, 0)

        # Check that sign doesn't change value.
        vector = np.array([.1, -.3, .5])
        variable = cp.Variable(len(vector))
        problem = cp.Problem(cp.Maximize(vector @ variable),
                             [cp.norm2(variable) <= 1.])
        problem.solve(solver=cp.SCS)

        value = variable.value.copy()
        cp.sign(variable).value
        self.assertItemsAlmostEqual(value, variable.value)

        # sign is only QCP for univariate input.
        # See issue #1828
        x = cp.Variable(2)
        obj = cp.sum_squares(np.ones(2) - x)
        constr = [cp.sum(cp.sign(x)) <= 1]
        prob = cp.Problem(cp.Minimize(obj), constr)
        assert not prob.is_dqcp()

    def test_dist_ratio(self) -> None:
        x = cp.Variable(2)
        a = np.ones(2)
        b = np.zeros(2)
        problem = cp.Problem(cp.Minimize(cp.dist_ratio(x, a, b)), [x <= 0.8])
        problem.solve(cp.CLARABEL, qcp=True)
        np.testing.assert_almost_equal(problem.objective.value, 0.25, decimal=3)
        np.testing.assert_almost_equal(x.value, np.array([0.8, 0.8]), decimal=3)

    def test_dist_ratio_parameters(self) -> None:
        x = cp.Variable(1)
        x.value = np.array([0.0])
        a = cp.Parameter(1, value=np.array([0.0]))
        b = cp.Parameter(1, value=np.array([2.0]))
        expr = cp.dist_ratio(x, a, b)
        self.assertEqual(expr.value, 0.0)

        a.value = np.array([1.0])
        self.assertEqual(expr.value, 0.5)

        b.value = np.array([4.0])
        self.assertEqual(expr.value, 0.25)

    def test_infeasible_exp_constr(self) -> None:
        x = cp.Variable()
        constr = [cp.exp(cp.ceil(x)) <= -5]
        problem = cp.Problem(cp.Minimize(0), constr)
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.status, s.INFEASIBLE)

    def test_infeasible_inv_pos_constr(self) -> None:
        x = cp.Variable(nonneg=True)
        constr = [cp.inv_pos(cp.ceil(x)) <= -5]
        problem = cp.Problem(cp.Minimize(0), constr)
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.status, s.INFEASIBLE)

    def test_infeasible_logistic_constr(self) -> None:
        x = cp.Variable(nonneg=True)
        constr = [cp.logistic(cp.ceil(x)) <= -5]
        problem = cp.Problem(cp.Minimize(0), constr)
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.status, s.INFEASIBLE)

    def test_noop_exp_constr(self) -> None:
        x = cp.Variable()
        constr = [cp.exp(cp.ceil(x)) >= -5]
        problem = cp.Problem(cp.Minimize(0), constr)
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.status, s.OPTIMAL)

    def test_noop_inv_pos_constr(self) -> None:
        x = cp.Variable()
        constr = [cp.inv_pos(cp.ceil(x)) >= -5]
        problem = cp.Problem(cp.Minimize(0), constr)
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.status, s.OPTIMAL)

    def test_noop_logistic_constr(self) -> None:
        x = cp.Variable(nonneg=True)
        constr = [cp.logistic(cp.ceil(x)) >= -5]
        problem = cp.Problem(cp.Minimize(0), constr)
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.status, s.OPTIMAL)

    def test_gen_lambda_max_matrix_completion(self) -> None:
        A = cp.Variable((3, 3))
        B = cp.Variable((3, 3), PSD=True)
        gen_lambda_max = cp.gen_lambda_max(A, B)
        known_indices = tuple(zip(*[[0, 0], [0, 2], [1, 1]]))
        constr = [
          A[known_indices] == [1.0, 1.9, 0.8],
          B[known_indices] == [3.0, 1.4, 0.2],
        ]
        problem = cp.Problem(cp.Minimize(gen_lambda_max), constr)
        self.assertTrue(problem.is_dqcp())
        # smoke test
        problem.solve(cp.SCS, qcp=True)

    def test_condition_number(self) -> None:
        A = cp.Variable((2, 2), PSD=True)
        con_num = cp.condition_number(A)
        constr = [
            A[0][0] == 2.0,
            A[1][1] == 3.0,
            A[0][1] <= 2, A[0][1] >= 1,
            A[1][0] <= 2, A[1][0] >= 1,
        ]
        prob = cp.Problem(cp.Minimize(con_num), constr)
        self.assertTrue(prob.is_dqcp())
        # smoke test
        prob.solve(cp.SCS, qcp=True)
        ans = np.asarray([[2.0, 1.0],
                          [1.0, 3.0]])
        self.assertItemsAlmostEqual(A.value, ans, places=1)

    def test_card_ls(self) -> None:
        n = 10
        np.random.seed(0)
        A = np.random.randn(n, n)
        x_star = np.random.randn(n)
        b = cp.matmul(A, x_star)
        epsilon = 1e-3

        x = cp.Variable(n)
        objective_fn = cp.length(x)
        mse = cp.sum_squares(cp.matmul(A, x) - b)/n
        problem = cp.Problem(cp.Minimize(objective_fn), [mse <= epsilon])
        # smoke test
        problem.solve(SOLVER, qcp=True)

    def test_multiply_const(self) -> None:
        x = cp.Variable()
        obj = cp.Minimize(0.5 * cp.ceil(x))
        problem = cp.Problem(obj, [x >= 10])
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(x.value, 10, places=1)
        self.assertAlmostEqual(problem.value, 5, places=1)

        x = cp.Variable()
        obj = cp.Minimize(cp.ceil(x) * 0.5)
        problem = cp.Problem(obj, [x >= 10])
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(x.value, 10, places=1)
        self.assertAlmostEqual(problem.value, 5, places=1)

        x = cp.Variable()
        obj = cp.Maximize(-0.5 * cp.ceil(x))
        problem = cp.Problem(obj, [x >= 10])
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(x.value, 10, places=1)
        self.assertAlmostEqual(problem.value, -5, places=1)

        x = cp.Variable()
        obj = cp.Maximize(cp.ceil(x) * -0.5)
        problem = cp.Problem(obj, [x >= 10])
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(x.value, 10, places=1)
        self.assertAlmostEqual(problem.value, -5, places=1)

    def test_div_const(self) -> None:
        x = cp.Variable()
        obj = cp.Minimize(cp.ceil(x) / 0.5)
        problem = cp.Problem(obj, [x >= 10])
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(x.value, 10, places=1)
        self.assertAlmostEqual(problem.value, 20, places=1)

        x = cp.Variable()
        obj = cp.Maximize(cp.ceil(x) / -0.5)
        problem = cp.Problem(obj, [x >= 10])
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(x.value, 10, places=1)
        self.assertAlmostEqual(problem.value, -20, places=1)

    def test_reciprocal(self) -> None:
        x = cp.Variable(pos=True)
        problem = cp.Problem(cp.Minimize(1/x))
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(problem.value, 0, places=3)

    def test_abs(self) -> None:
        x = cp.Variable(pos=True)
        problem = cp.Problem(cp.Minimize(cp.abs(1/x)))
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(problem.value, 0, places=3)

        x = cp.Variable(neg=True)
        problem = cp.Problem(cp.Minimize(cp.abs(1/x)))
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(problem.value, 0, places=3)

    def test_tutorial_example(self) -> None:
        x = cp.Variable()
        y = cp.Variable(pos=True)
        objective_fn = -cp.sqrt(x) / y
        problem = cp.Problem(cp.Minimize(objective_fn), [cp.exp(x) <= y])
        # smoke test
        problem.solve(cp.SCS, qcp=True)

    def test_curvature(self) -> None:
        x = cp.Variable(3)
        expr = cp.length(x)
        self.assertEqual(expr.curvature, s.QUASICONVEX)
        expr = -cp.length(x)
        self.assertEqual(expr.curvature, s.QUASICONCAVE)
        expr = cp.ceil(x)
        self.assertEqual(expr.curvature, s.QUASILINEAR)
        self.assertTrue(expr.is_quasilinear())

    def test_tutorial_dqcp(self) -> None:
        # The sign of variables affects curvature analysis.
        x = cp.Variable(nonneg=True)
        concave_frac = x * cp.sqrt(x)
        constraint = [cp.ceil(x) <= 10]
        problem = cp.Problem(cp.Maximize(concave_frac), constraint)
        self.assertTrue(concave_frac.is_quasiconcave())
        self.assertTrue(constraint[0].is_dqcp())
        self.assertTrue(problem.is_dqcp())

        w = cp.Variable()
        fn = w * cp.sqrt(w)
        problem = cp.Problem(cp.Maximize(fn))
        self.assertFalse(fn.is_dqcp())
        self.assertFalse(problem.is_dqcp())

    def test_add_constant(self) -> None:
        # The sign of variables affects curvature analysis.
        x = cp.Variable()
        problem = cp.Problem(cp.Minimize(cp.ceil(x) + 5), [x >= 2])
        problem.solve(SOLVER, qcp=True)
        np.testing.assert_almost_equal(x.value, 2)
        np.testing.assert_almost_equal(problem.objective.value, 7)

    def test_max(self) -> None:
        x = cp.Variable(2, pos=True)
        obj = cp.max((1 - 2*cp.sqrt(x) + x) / x)
        problem = cp.Problem(cp.Minimize(obj), [x[0] <= 0.5, x[1] <= 0.9])
        self.assertTrue(problem.is_dqcp())
        problem.solve(cp.SCS, qcp=True)
        self.assertAlmostEqual(problem.objective.value, 0.1715, places=1)

    def test_min(self) -> None:
        x = cp.Variable(2)
        expr = cp.min(cp.ceil(x))
        problem = cp.Problem(cp.Maximize(expr),
                             [x[0] >= 11.9, x[0] <= 15.8, x[1] >= 17.4])
        self.assertTrue(problem.is_dqcp())
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(problem.objective.value, 16.0)
        self.assertLess(x[0].value, 16.0)
        self.assertGreater(x[0].value, 14.9)
        self.assertGreater(x[1].value, 17.3)

    def test_sum_of_qccv_not_dqcp(self) -> None:
        t = cp.Variable(5, pos=True)
        expr = cp.sum(cp.square(t) / t)
        self.assertFalse(expr.is_dqcp())

    def test_flip_bounds(self) -> None:
        x = cp.Variable(pos=True)
        problem = cp.Problem(cp.Maximize(cp.ceil(x)), [x <= 1])
        problem.solve(SOLVER, qcp=True, low=0, high=0.5)
        self.assertGreater(x.value, 0)
        self.assertLessEqual(x.value, 1)

        problem.solve(SOLVER, qcp=True, low=0, high=None)
        self.assertGreater(x.value, 0)
        self.assertLessEqual(x.value, 1)

        problem.solve(SOLVER, qcp=True, low=None, high=0.5)
        self.assertGreater(x.value, 0)
        self.assertLessEqual(x.value, 1)

    def test_scalar_sum(self) -> None:
        x = cp.Variable(pos=True)
        problem = cp.Problem(cp.Minimize(cp.sum(1/x)))
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(problem.value, 0, places=3)

        problem = cp.Problem(cp.Minimize(cp.cumsum(1/x, axis=None)))
        problem.solve(SOLVER, qcp=True)
        self.assertAlmostEqual(problem.value, 0, places=3)

    def test_parameter_bug(self) -> None:
        """Test bug with parameters arising from interaction of
        DQCP and DPP.

        https://github.com/cvxpy/cvxpy/issues/2386
        """
        x = cp.Variable()

        objective = cp.Minimize(cp.sqrt(x))

        constraints = [x <= 2, x >= 1]

        problem = cp.Problem(objective, constraints)

        problem.solve(qcp=True, solver=cp.SCS)

        self.assertAlmostEqual(x.value, objective.value, places=3)
        self.assertAlmostEqual(x.value, 1, places=3)

    def test_psd_constraint_bug(self) -> None:
        """Test bug with DQCP and PSD constraints.

        https://github.com/cvxpy/cvxpy/issues/2373
        """
        A = cp.Variable((2,2),symmetric=True)

        x = A[0,1]
        y = A[1,1]

        # assertions and constraints
        x = cp.atoms.affine.wraps.nonneg_wrap(x)
        y = cp.atoms.affine.wraps.nonneg_wrap(y)
        constraints = [A >> 0]

        # function
        f = x*y

        # create the problem
        problem = cp.Problem(cp.Maximize(f), constraints)

        # solve
        assert problem.is_dqcp()
        with pytest.raises(
            cp.SolverError,
            match="(Max iters hit during bisection|"
                  "Unable to find suitable interval for bisection|"
                  "Solver failed with status solver_error)"
        ):
            problem.solve(qcp=True, solver=cp.SCS, max_iters=1)

    def test_dist_ratio_dqcp(self) -> None:
        """dist_ratio DQCP problem should give correct result."""
        x = cp.Variable(2)
        a = np.array([0.0, 0.0])
        b = np.array([3.0, 0.0])
        atom = cp.dist_ratio(x, a, b)
        prob = cp.Problem(cp.Minimize(atom), [cp.norm(x) <= 2])
        prob.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob.status, s.OPTIMAL)
        self.assertAlmostEqual(prob.value, 0.0, places=3)

    def test_dqcp_power_infeasible(self) -> None:
        """DQCP with power(ceil(x), 2) <= -5 should be infeasible."""
        x = cp.Variable(nonneg=True)
        problem = cp.Problem(cp.Minimize(0), [cp.power(cp.ceil(x), 2) <= -5])
        problem.solve(SOLVER, qcp=True)
        self.assertEqual(problem.status, s.INFEASIBLE)

    def test_bisection_low_zero(self) -> None:
        """Bisection with low=0 should not infinite-loop."""
        x = cp.Variable()
        problem = cp.Problem(cp.Minimize(cp.ceil(x)), [x >= 15, x <= 17])
        problem.solve(SOLVER, qcp=True, low=0, high=100)
        self.assertEqual(problem.status, s.OPTIMAL)
        self.assertAlmostEqual(problem.value, 15.0, places=3)

    def test_length_verbose(self) -> None:
        """Regression test: verbose=True should not crash with length atom.

        Before the fix, _lower_problem() evaluated lazy constraints before
        t.value was assigned, causing TypeError: '<' not supported between
        instances of 'NoneType' and 'int'.
        """
        x = cp.Variable(5)
        problem = cp.Problem(cp.Minimize(cp.length(x)),
                             [x[0] == 2.0, x[1] == 1.0])
        problem.solve(SOLVER, qcp=True, verbose=True)
        self.assertEqual(problem.status, s.OPTIMAL)
        self.assertEqual(problem.objective.value, 2)

    def test_sign_verbose(self) -> None:
        """Regression test: verbose=True should not crash with sign atom."""
        x = cp.Variable()
        problem = cp.Problem(cp.Minimize(cp.sign(x)), [-2 <= x, x <= -0.5])
        problem.solve(SOLVER, qcp=True, verbose=True)
        self.assertEqual(problem.status, s.OPTIMAL)
        self.assertEqual(problem.objective.value, -1)

    def test_dist_ratio_verbose(self) -> None:
        """Regression test: verbose=True should not crash with dist_ratio."""
        x = cp.Variable(2)
        a = np.array([0.0, 0.0])
        b = np.array([3.0, 0.0])
        problem = cp.Problem(cp.Minimize(cp.dist_ratio(x, a, b)),
                             [cp.norm(x) <= 2])
        problem.solve(solver=SOLVER, qcp=True, verbose=True)
        self.assertEqual(problem.status, s.OPTIMAL)
        self.assertAlmostEqual(problem.value, 0.0, places=3)


class TestIrr(base_test.BaseTest):
    def test_irr_validation(self) -> None:
        """IRR accepts real vectors of length >= 2 and rejects other shapes or complex inputs."""
        self.assertEqual(cp.IRR(cp.Variable(2)).shape, ())
        self.assertEqual(cp.IRR(cp.Variable((4, 1))).shape, ())
        self.assertEqual(cp.IRR(cp.Variable((1, 4))).shape, ())

        for invalid in [
            cp.Variable(),
            cp.Variable(1),
            cp.Variable((1, 1)),
            cp.Variable((2, 2)),
            cp.Variable(3, complex=True),
        ]:
            with pytest.raises(ValueError):
                cp.IRR(invalid)

    def test_irr_properties_and_dqcp_grammar(self) -> None:
        """Verify IRR curvature, sign, monotonicity, domain, and DQCP composition rules."""
        x = cp.Variable(4)
        y = cp.Variable(4)
        z = cp.Variable(2, nonneg=True)
        expr = cp.IRR(x)

        self.assertEqual(expr.shape, ())
        self.assertTrue(expr.is_nonneg())
        self.assertFalse(expr.is_nonpos())
        self.assertFalse(expr.is_convex())
        self.assertFalse(expr.is_concave())
        self.assertFalse(expr.is_quasiconvex())
        self.assertTrue(expr.is_quasiconcave())
        self.assertEqual(expr.curvature, s.QUASICONCAVE)
        self.assertTrue(expr.is_dqcp())
        self.assertFalse(expr.is_dcp())
        self.assertFalse(expr.is_dgp())
        self.assertTrue(expr.is_incr(0))
        self.assertFalse(expr.is_decr(0))
        self.assertEqual(len(expr.domain), 1)

        # Valid DQCP objectives and constraints.
        self.assertTrue(cp.Problem(cp.Maximize(expr)).is_dqcp())
        self.assertTrue(cp.Problem(cp.Minimize(-expr)).is_dqcp())
        self.assertTrue(cp.Problem(cp.Maximize(cp.log1p(expr))).is_dqcp())
        self.assertTrue(cp.Problem(cp.Minimize(1 / expr)).is_dqcp())
        self.assertTrue(cp.Problem(cp.Maximize(cp.minimum(expr, cp.IRR(y)))).is_dqcp())
        self.assertTrue(cp.Problem(cp.Minimize(0), [expr >= 0.1]).is_dqcp())
        concave_cf = cp.hstack([-1.0, cp.sqrt(z[0]), cp.sqrt(z[1])])
        self.assertTrue(cp.IRR(concave_cf).is_quasiconcave())
        self.assertTrue(cp.Problem(cp.Maximize(cp.IRR(concave_cf))).is_dqcp())

        # Invalid DQCP compositions must be rejected.
        self.assertFalse(cp.Problem(cp.Minimize(expr)).is_dqcp())
        self.assertFalse(cp.Problem(cp.Minimize(0), [expr <= 0.1]).is_dqcp())
        self.assertFalse((expr + cp.IRR(y)).is_dqcp())
        self.assertFalse(cp.IRR(cp.hstack([-1.0, cp.square(z)])).is_dqcp())

    def test_irr_numeric(self) -> None:
        """Evaluate IRR numerically across standard, multi-root, tangential, and boundary inputs.

        Tests exact analytic roots, smallest-root selection for alternating cash flows,
        a double-root tangential case vs. a strictly positive perturbation, leading/trailing
        zeros, zero and nearly zero sums, negative-sum (-inf), pure-inflow (+inf),
        scale invariance, and non-finite inputs.
        """
        self.assertAlmostEqual(cp.IRR(np.array([-1.0, 2.0])).value, 1.0, places=12)
        self.assertAlmostEqual(cp.IRR(np.array([-100.0, 110.0])).value, 0.1, places=12)
        self.assertAlmostEqual(cp.IRR(np.array([-1.0, 0.0, 4.0])).value, 1.0, places=12)

        # p(u) = (u - 0.8)(u - 0.5)(u - 0.2) = u^3 - 1.5 u^2 + 0.66 u - 0.08:
        # largest root in (0, 1) is u* = 0.8, so smallest r* = 1/0.8 - 1 = 0.25.
        x_multi = np.array([-0.08, 0.66, -1.5, 1.0])
        self.assertAlmostEqual(cp.IRR(x_multi).value, 0.25, places=12)

        # Exact tangential root: p(u) = (4u - 3)^2 (4u - 1).
        x_dbl = np.array([-9., 60., -112., 64.])
        self.assertEqual(cp.IRR(x_dbl).value, 1 / 3)

        # Adding a positive multiple of (4u - 1) leaves only the root u = 1/4.
        x_near = x_dbl + 2.**-40 * np.array([-1., 4., 0., 0.])
        self.assertEqual(cp.IRR(x_near).value, 3.0)
        self.assertEqual(cp.IRR([0.5625 + 2.**-50, -1.5, 1]).value, np.inf)
        self.assertEqual(cp.IRR([1, -64, 1536, -16384, 65536]).value, 15.0)

        # Positive x_0 with finite root: p(u) = 1 - 5u + 5u^2 -> u* = (5 + sqrt(5)) / 10.
        r_pos0 = 1.0 / ((5.0 + np.sqrt(5.0)) / 10.0) - 1.0
        self.assertAlmostEqual(cp.IRR(np.array([1.0, -5.0, 5.0])).value, r_pos0, places=12)

        # Leading and trailing zeros.
        self.assertEqual(cp.IRR(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])).value, np.inf)
        self.assertAlmostEqual(cp.IRR(np.array([0.0, -1.0, 2.0, 0.0])).value, 1.0, places=12)

        # Zero-sum, including a tiny positive and negative perturbation.
        self.assertEqual(cp.IRR([-1.0, 0.125, 0.25, 0.625]).value, 0.0)
        self.assertEqual(cp.IRR([-1.0, 1.0 + 2.**-50]).value, 2.**-50)
        self.assertEqual(cp.IRR([-2.**-48, 1.0, -1.0]).value, -np.inf)
        self.assertEqual(cp.IRR(np.array([0.0, 0.0, 0.0])).value, 0.0)
        self.assertEqual(cp.IRR(np.array([-2.0, 1.0])).value, -np.inf)
        self.assertEqual(cp.IRR(np.array([1.0, 2.0, 3.0])).value, np.inf)

        # Scale invariance, extreme ratios, tiny tail coefficients, and sparse input.
        self.assertAlmostEqual(cp.IRR(np.array([-1e-12, 2e-12])).value, 1.0, places=12)
        self.assertAlmostEqual(cp.IRR(np.array([-1e12, 2e12])).value, 1.0, places=12)
        self.assertEqual(cp.IRR([-1.0, 1e120, 0.0, 1e119]).value, 1e120)
        self.assertEqual(cp.IRR([-1.0, 2.0, -1e-310]).value, 1.0)
        self.assertEqual(cp.IRR(sp.csc_array([[-1.0], [2.0]])).value, 1.0)
        self.assertTrue(np.isnan(cp.IRR(np.array([-1.0, np.nan])).value))

    def test_irr_grad(self) -> None:
        """Compare analytic Implicit Function Theorem gradient against finite differences.

        Checks standard, alternating, positive-x_0, and 2D column-vector cash flows,
        and verifies that non-smooth/out-of-domain points (repeated root, zero sum,
        negative sum, infinite IRR) return None.
        """
        eps = 1e-7
        for x_val in [
            np.array([-10.0, 4.0, 5.0, 6.0]),
            np.array([-0.08, 0.66, -1.5, 1.0]),
            np.array([1.0, -5.0, 5.0]),
        ]:
            x = cp.Variable(x_val.size)
            x.value = x_val
            grad = cp.IRR(x).grad[x].toarray().ravel()
            fd = np.array([
                (cp.IRR(x_val + eps * np.eye(x_val.size)[i]).value
                 - cp.IRR(x_val - eps * np.eye(x_val.size)[i]).value) / (2 * eps)
                for i in range(x_val.size)
            ])
            np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-6)

        # Column vector shape produces matching (n, 1) gradient.
        x_col = cp.Variable((3, 1))
        x_col.value = np.array([[-1.0], [0.6], [0.8]])
        self.assertEqual(cp.IRR(x_col).grad[x_col].shape, (3, 1))

        # Distinct roots remain differentiable even when they are close.
        x = cp.Variable(3)
        gap = 2.**-22
        x.value = [0.75**2 - gap**2, -1.5, 1.0]
        expr = cp.IRR(x)
        self.assertAlmostEqual(expr.value, 1 / (0.75 + gap) - 1, places=14)
        np.testing.assert_allclose(expr.grad[x].toarray()[-1, 0], 1 / (2 * gap))

        # Non-differentiable or non-finite points return None.
        for bad_val in [
            np.array([-9., 60., -112., 64.]),         # double root at u = 3/4
            np.array([-216., 1728., -4608., 4096.]),  # triple root at u = 3/8
            np.array([-1., 5., 4., -20., -4., 20.]),  # irrational double root at u = 1/sqrt(2)
            np.array([-1.0, 1.0, 0.0, 0.0]),          # r* = 0 boundary
            np.array([-2.0, 0.5, 0.5, 0.0]),          # negative sum (-inf)
            np.array([1.0, 1.0, 1.0, 1.0]),           # infinite IRR (+inf)
        ]:
            x = cp.Variable(bad_val.size)
            x.value = bad_val
            self.assertIsNone(cp.IRR(x).grad[x])

    def test_irr_superlevel_reduction(self) -> None:
        """Inspect Dqcp2Dcp lowering of IRR superlevel sets without invoking a solver.

        Checks that nonnegative-tail and n=1 cash flows emit pure linear constraints
        with no PSD variables, that t <= 0 emits sum(x) >= 0, that unassigned
        parameter t returns False, and that general n >= 2 emits Markov-Lukacs PSD
        variables of sizes (floor(n/2)+1) and (floor((n-1)/2)+1).
        """
        from cvxpy.reductions.dqcp2dcp import sets as dqcp_sets

        # Nonnegative tail via hstack uses LP fast path (no PSD variables).
        y = cp.Variable(3, nonneg=True)
        x_lp = cp.hstack([-1.0, y])
        c_lp = dqcp_sets.irr_sup(cp.IRR(x_lp), cp.Constant(0.25))
        self.assertEqual(len(c_lp), 1)
        self.assertFalse(any(v.is_psd() for v in c_lp[0].variables()))

        # n = 1 general cash flow uses 2-inequality LP (no PSD variables).
        x_n1 = cp.Variable(2)
        c_n1 = dqcp_sets.irr_sup(cp.IRR(x_n1), cp.Constant(0.25))
        self.assertEqual(len(c_n1), 1)
        self.assertEqual(c_n1[0].size, 2)
        self.assertFalse(any(v.is_psd() for v in c_n1[0].variables()))

        # General even (n=4) and odd (n=5) cash flows emit PSD variables of exact sizes.
        for n, expected_sizes in [(4, [2, 3]), (5, [3, 3])]:
            x_gen = cp.Variable(n + 1)
            c_gen = dqcp_sets.irr_sup(cp.IRR(x_gen), cp.Constant(0.2))
            self.assertEqual(len(c_gen), 1)
            psd_sizes = sorted(v.shape[0] for v in c_gen[0].variables() if v.is_psd())
            self.assertEqual(psd_sizes, expected_sizes)

        # Parameterized t: None -> False; t <= 0 -> sum(x) >= 0 (no PSD variables).
        p = cp.Parameter()
        x_gen = cp.Variable(4)
        lazy = dqcp_sets.irr_sup(cp.IRR(x_gen), p)
        self.assertEqual(len(lazy), 1)
        self.assertTrue(callable(lazy[0]))
        self.assertIs(lazy[0](), False)
        p.value = 0.0
        c_zero = lazy[0]()
        self.assertFalse(any(v.is_psd() for v in c_zero.variables()))
        p.value = -0.5
        c_neg = lazy[0]()
        self.assertFalse(any(v.is_psd() for v in c_neg.variables()))

    def test_irr_thresholds_boundaries_and_repeated_solve(self) -> None:
        """Check broadcast hurdles, zero hurdle, losing cash flow, and boundary bounds.

        Verifies scalar and broadcast hurdle constraints (including IRR(x) >= 0,
        which exercises the Constant zero guard in Dqcp2Dcp), re-solving after a
        Parameter changes, infeasibility of Maximize(IRR(x)) on losing cash flows,
        and convergence when the optimum lies on a user-supplied bisection bound.
        """
        x = cp.Variable(2)
        cash_flows = cp.Parameter(2, value=[1., 2.])
        problem = cp.Problem(cp.Minimize(0), [x == cash_flows, cp.IRR(x) >= [.25, .5]])
        problem.solve(qcp=True, solver=SOLVER)
        self.assertEqual(problem.status, s.OPTIMAL)
        cash_flows.value = [-1., 1.]
        problem.solve(qcp=True, solver=SOLVER)
        self.assertEqual(problem.status, s.INFEASIBLE)

        # Zero hurdle enforces sum(x) >= 0 without recursing on 0 <= IRR(x).
        zero = cp.Problem(cp.Minimize(0), [x == cash_flows, cp.IRR(x) >= 0])
        zero.solve(qcp=True, solver=SOLVER)
        self.assertEqual(zero.status, s.OPTIMAL)

        # Losing cash flow (sum(x) < 0) makes Maximize(IRR(x)) infeasible.
        losing = cp.Problem(cp.Maximize(cp.IRR(x)), [x == [-2.0, 1.0]])
        losing.solve(qcp=True, solver=SOLVER)
        self.assertEqual(losing.status, s.INFEASIBLE)

        # Optimum lying exactly on user-supplied low bound converges cleanly.
        boundary = cp.Problem(cp.Maximize(cp.IRR(x)), [x == [-1.0, 2.0]])
        boundary.solve(qcp=True, solver=SOLVER, low=1.0, high=2.0)
        self.assertEqual(boundary.status, s.OPTIMAL)
        self.assertAlmostEqual(boundary.value, 1.0, places=4)

    def test_irr_scale_invariance(self) -> None:
        """Verify 0-homogeneity of IRR across small (1e-3) and large (1e6) cash-flow scales.

        Checks both the LP fast path (HIGHS) and the general SDP path (CLARABEL)
        across 9 orders of magnitude to verify scale-invariant optimization.
        """
        expected_lp = (np.sqrt(5.0) - 1.0) / 2.0
        base_sdp = np.array([-1.0, 1.2, -0.3, 0.8])
        expected_sdp = cp.IRR(base_sdp).value

        for scale in (1e-3, 1.0, 1e6):
            y = cp.Variable(3, nonneg=True)
            prob_lp = cp.Problem(
                cp.Maximize(cp.IRR(cp.hstack([-scale, y]))),
                [cp.sum(y) <= 2.0 * scale, y <= scale],
            )
            prob_lp.solve(solver=cp.HIGHS, qcp=True)
            self.assertEqual(prob_lp.status, s.OPTIMAL)
            self.assertAlmostEqual(prob_lp.value, expected_lp, places=3)

            x = cp.Variable(4)
            c = base_sdp * scale
            prob_sdp = cp.Problem(
                cp.Maximize(cp.IRR(x)),
                [x[0] == c[0], x[1] <= c[1], x[2] == c[2], x[3] <= c[3]],
            )
            prob_sdp.solve(solver=SOLVER, qcp=True)
            self.assertEqual(prob_sdp.status, s.OPTIMAL)
            self.assertAlmostEqual(prob_sdp.value, expected_sdp, places=4)

    def test_irr_lp_fast_path_and_sdp_equivalence(self) -> None:
        """Maximize IRR over nonnegative inflows via both LP fast path and general SDP.

        With x_0 = -1, 0 <= y_i <= 1, sum(y) <= 2, putting cash flows as early as
        possible gives y* = (1, 1, 0) and exact optimal IRR = (sqrt(5) - 1) / 2.
        Solves the hstack formulation with pure LP solver HIGHS and the unrestricted
        variable formulation (forced through the SDP path) with CLARABEL.
        """
        expected = (np.sqrt(5.0) - 1.0) / 2.0

        y = cp.Variable(3, nonneg=True)
        prob_lp = cp.Problem(
            cp.Maximize(cp.IRR(cp.hstack([-1.0, y]))),
            [cp.sum(y) <= 2.0, y <= 1.0],
        )
        prob_lp.solve(solver=cp.HIGHS, qcp=True)
        self.assertEqual(prob_lp.status, s.OPTIMAL)
        self.assertAlmostEqual(prob_lp.value, expected, places=4)

        x = cp.Variable(4)
        prob_sdp = cp.Problem(
            cp.Maximize(cp.IRR(x)),
            [x[0] == -1.0, x[1:] >= 0, cp.sum(x[1:]) <= 2.0, x[1:] <= 1.0],
        )
        prob_sdp.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob_sdp.status, s.OPTIMAL)
        self.assertAlmostEqual(prob_sdp.value, expected, places=4)

    def test_irr_general_alternating_cash_flows(self) -> None:
        """Maximize IRR for cash flows with negative intermediate outflows (even and odd n).

        Checks an odd-degree (n=3) cash flow with fixed mid-life outflow against
        both CLARABEL and SCS, and an even-degree (n=4) convex combination of two
        alternating projects against a dense grid reference.
        """
        x_alt = cp.Variable(4)
        expected_alt = cp.IRR(np.array([-1.0, 1.2, -0.3, 0.8])).value
        prob_odd = cp.Problem(
            cp.Maximize(cp.IRR(x_alt)),
            [x_alt[0] == -1.0, x_alt[1] <= 1.2, x_alt[2] == -0.3, x_alt[3] <= 0.8],
        )
        prob_odd.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob_odd.status, s.OPTIMAL)
        self.assertAlmostEqual(prob_odd.value, expected_alt, places=4)

        prob_odd.solve(solver=cp.SCS, qcp=True)
        self.assertIn(prob_odd.status, (s.OPTIMAL, s.OPTIMAL_INACCURATE))
        self.assertAlmostEqual(prob_odd.value, expected_alt, places=3)

        p1 = np.array([-1.0, 0.9, -0.4, 0.5, 0.5])
        p2 = np.array([-1.0, 0.2, 0.6, -0.2, 1.2])
        alpha = cp.Variable()
        x_mix = alpha * p1 + (1.0 - alpha) * p2
        prob_even = cp.Problem(cp.Maximize(cp.IRR(x_mix)), [0 <= alpha, alpha <= 1])
        prob_even.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob_even.status, s.OPTIMAL)
        grid_best = max(cp.IRR(a * p1 + (1.0 - a) * p2).value for a in np.linspace(0, 1, 2001))
        self.assertAlmostEqual(prob_even.value, grid_best, places=3)

    def test_irr_hurdle_constraint_interior_minimum(self) -> None:
        """Enforce IRR(x) >= 1.0 where PV(x, r) has a strict interior minimum on [0, 1].

        For x[1:] = [0.59, -1.4, 1.0], the tail polynomial 0.59 u - 1.4 u^2 + u^3
        attains its minimum on [0.5, 1.0] at the interior point u* = (2.8 + sqrt(0.76))/6
        (~0.612) with value ~0.065939, strictly below the endpoint value 0.07 at u = 0.5.
        Maximizing -x[0] verifies the SDP enforces nonnegativity across all of [0.5, 1.0],
        and also checks column/row vector inputs and a Parameter hurdle rate.
        """
        u_min = (2.8 + np.sqrt(7.84 - 7.08)) / 6.0
        exact_min = 0.59 * u_min - 1.4 * u_min**2 + u_min**3
        endpoint_val = 0.59 * 0.5 - 1.4 * 0.25 + 0.125

        x = cp.Variable(4)
        prob = cp.Problem(
            cp.Maximize(-x[0]),
            [x[1] == 0.59, x[2] == -1.4, x[3] == 1.0, cp.IRR(x) >= 1.0],
        )
        prob.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob.status, s.OPTIMAL)
        self.assertAlmostEqual(prob.value, exact_min, places=4)
        self.assertLess(prob.value, endpoint_val - 1e-3)

        # Column vector with Parameter hurdle rate.
        r_param = cp.Parameter(nonneg=True, value=1.0)
        x_col = cp.Variable((4, 1))
        prob_col = cp.Problem(
            cp.Maximize(-x_col[0, 0]),
            [x_col[1, 0] == 0.59, x_col[2, 0] == -1.4, x_col[3, 0] == 1.0,
             cp.IRR(x_col) >= r_param],
        )
        prob_col.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob_col.status, s.OPTIMAL)
        self.assertAlmostEqual(prob_col.value, exact_min, places=4)

        # Row vector with Parameter hurdle rate.
        x_row = cp.Variable((1, 4))
        prob_row = cp.Problem(
            cp.Maximize(-x_row[0, 0]),
            [x_row[0, 1] == 0.59, x_row[0, 2] == -1.4, x_row[0, 3] == 1.0,
             cp.IRR(x_row) >= r_param],
        )
        prob_row.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob_row.status, s.OPTIMAL)
        self.assertAlmostEqual(prob_row.value, exact_min, places=4)

    def test_irr_concave_composition(self) -> None:
        """Maximize IRR composed with concave cash inflows sqrt(z_0), sqrt(z_1).

        By Cauchy-Schwarz, max_{z_0+z_1<=1} u*sqrt(z_0) + u^2*sqrt(z_1) = sqrt(u^2 + u^4),
        which equals 1 at u* = sqrt((sqrt(5) - 1) / 2), giving exact IRR = 1/u* - 1.
        """
        z = cp.Variable(2, nonneg=True)
        x = cp.hstack([-1.0, cp.sqrt(z[0]), cp.sqrt(z[1])])
        prob = cp.Problem(cp.Maximize(cp.IRR(x)), [z[0] + z[1] <= 1.0])
        prob.solve(solver=SOLVER, qcp=True)
        u_star = np.sqrt((np.sqrt(5.0) - 1.0) / 2.0)
        expected = 1.0 / u_star - 1.0
        self.assertEqual(prob.status, s.OPTIMAL)
        self.assertAlmostEqual(prob.value, expected, places=4)

    def test_irr_compositions_and_boundaries(self) -> None:
        """Test DQCP compositions (minimum, log1p, reciprocal), n=1, zero IRR, and verbose.

        Also checks that a negative hurdle constraint IRR(x) >= -0.5 is infeasible on a
        losing cash flow (sum(x) < 0) and that exp(IRR(x)) >= -5 is a valid no-op.
        """
        # n = 1 with pure LP solver.
        x_n1 = cp.Variable(2)
        prob_n1 = cp.Problem(cp.Maximize(cp.IRR(x_n1)), [x_n1[0] == -10.0, x_n1[1] <= 12.5])
        prob_n1.solve(solver=cp.HIGHS, qcp=True)
        self.assertEqual(prob_n1.status, s.OPTIMAL)
        self.assertAlmostEqual(prob_n1.value, 0.25, places=5)

        # Optimal IRR == 0 boundary.
        x_zero = cp.Variable(3)
        prob_zero = cp.Problem(
            cp.Maximize(cp.IRR(x_zero)),
            [x_zero[0] == -1.0, x_zero[1] <= 0.4, x_zero[2] <= 0.6],
        )
        prob_zero.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob_zero.status, s.OPTIMAL)
        self.assertAlmostEqual(prob_zero.value, 0.0, places=4)

        # Maximize minimum of two IRRs sharing a period-1 budget.
        x_a = cp.Variable(3)
        x_b = cp.Variable(3)
        prob_min = cp.Problem(
            cp.Maximize(cp.minimum(cp.IRR(x_a), cp.IRR(x_b))),
            [x_a[0] == -1.0, x_b[0] == -1.0,
             x_a[1] + x_b[1] <= 1.0, x_a[2] <= 1.0, x_b[2] <= 0.5],
        )
        prob_min.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob_min.status, s.OPTIMAL)
        self.assertAlmostEqual(cp.IRR(x_a).value, cp.IRR(x_b).value, places=3)
        self.assertAlmostEqual(prob_min.value, cp.IRR(x_a).value, places=3)

        # Monotone scalar compositions: log1p(IRR) and 1 / IRR.
        x_alt = cp.Variable(4)
        expected_alt = cp.IRR(np.array([-1.0, 1.2, -0.3, 0.8])).value
        constrs = [x_alt[0] == -1.0, x_alt[1] <= 1.2, x_alt[2] == -0.3, x_alt[3] <= 0.8]
        prob_log1p = cp.Problem(cp.Maximize(cp.log1p(cp.IRR(x_alt))), constrs)
        prob_log1p.solve(solver=SOLVER, qcp=True)
        self.assertAlmostEqual(prob_log1p.value, np.log1p(expected_alt), places=4)

        prob_inv = cp.Problem(cp.Minimize(1 / cp.IRR(x_alt)), constrs)
        prob_inv.solve(solver=SOLVER, qcp=True)
        self.assertAlmostEqual(prob_inv.value, 1.0 / expected_alt, places=3)

        # Negative hurdle constraint enforces domain sum(x) >= 0; exp(IRR(x)) >= -5 is no-op.
        x_neg = cp.Variable(3)
        prob_infeas = cp.Problem(
            cp.Minimize(0), [x_neg == np.array([-2.0, 0.5, 0.5]), cp.IRR(x_neg) >= -0.5]
        )
        prob_infeas.solve(solver=SOLVER, qcp=True)
        self.assertIn(prob_infeas.status, (s.INFEASIBLE, s.INFEASIBLE_INACCURATE))

        prob_noop = cp.Problem(
            cp.Minimize(0), [x_neg == np.array([-2.0, 0.5, 0.5]), cp.exp(cp.IRR(x_neg)) >= -5]
        )
        prob_noop.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob_noop.status, s.OPTIMAL)

        # verbose=True regression test (evaluates lazy constraint while t.value is None).
        x_v = cp.Variable(3)
        prob_v = cp.Problem(
            cp.Maximize(cp.IRR(x_v)), [x_v[0] == -1.0, x_v[1] <= 0.5, x_v[2] <= 0.8]
        )
        prob_v.solve(solver=SOLVER, qcp=True, verbose=True)
        self.assertEqual(prob_v.status, s.OPTIMAL)

    def test_irr_high_degree_conditioning(self) -> None:
        """Solve a 10-period alternating cash flow problem with small (~6.1%) IRR.

        Verifies numerical conditioning of the Bernstein-Mobius SDP representation
        when the discount interval [1/(1+r), 1] is narrow and polynomial degree is 10.
        """
        c10 = np.array([-10.0, 1.2, 1.2, 1.2, 1.2, -2.0, 2.0, 2.0, 2.0, 2.0, 4.0])
        x = cp.Variable(c10.size)
        prob = cp.Problem(cp.Maximize(cp.IRR(x)), [x <= c10, x[0] == c10[0]])
        prob.solve(solver=SOLVER, qcp=True)
        self.assertEqual(prob.status, s.OPTIMAL)
        self.assertAlmostEqual(prob.value, cp.IRR(c10).value, places=4)
