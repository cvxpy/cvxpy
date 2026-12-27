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

import cvxpy as cp
from cvxpy.reductions.solvers.defines import INSTALLED_SOLVERS
from cvxpy.tests.nlp_tests.derivative_checker import DerivativeChecker


def _check_derivatives(problem):
    """Compare the diff engine's objective value, gradient, and Hessian with CVXPY."""
    checker = DerivativeChecker(problem)
    checker._init_coo()
    assert checker.check_objective_value()
    assert checker.check_gradient()
    assert checker.check_hessian()


@pytest.mark.skipif('IPOPT' not in INSTALLED_SOLVERS, reason='IPOPT is not installed.')
class TestNDEinsum:

    def test_einsum_issue_3845(self):
        """Solve the issue #3845 example, whose einsum builds 4-D C-order reshapes.

        Maximizing sum(x)**2 over the box [-1, 1] from a positive start reaches
        the corner x = 1, where the objective equals 6**2 = 36.
        """
        x = cp.Variable((3, 2))
        x.value = np.ones((3, 2))
        problem = cp.Problem(cp.Maximize(cp.einsum("ij,kl->", x, x)), [x <= 1, x >= -1])

        problem.solve(solver=cp.IPOPT, nlp=True, verbose=False)
        assert problem.status == cp.OPTIMAL
        assert np.isclose(problem.value, 36.0, atol=1e-5)
        assert np.allclose(np.abs(x.value), 1.0, atol=1e-4)

        _check_derivatives(problem)

    @pytest.mark.parametrize("subscripts, shapes", [
        ("ij,kl->", [(3, 2), (3, 2)]),
        ("ij,jk->ik", [(3, 2), (2, 4)]),
        ("ij,jk,kl->il", [(3, 2), (2, 4), (4, 2)]),
        ("ij,kl->ijkl", [(3, 2), (2, 3)]),
        ("ij,kl->ilkj", [(3, 2), (2, 3)]),
        ("ijk,jk->i", [(2, 3, 4), (3, 4)]),
        ("ijk,ikl->jl", [(2, 3, 4), (2, 4, 5)]),
        ("ijk->kij", [(2, 3, 4)]),
        ("ijk->j", [(2, 3, 4)]),
        ("ii,jk->jk", [(3, 3), (3, 2)]),
    ])
    def test_einsum_least_squares(self, subscripts, shapes):
        """Fit einsum outputs to a random target and compare with NumPy.

        The objective adds a small quadratic penalty so the minimizer is
        unique. At the solution the einsum value must match NumPy's einsum on
        the solved operands, and the engine's derivatives must match finite
        differences.
        """
        rng = np.random.default_rng(0)
        xs = [cp.Variable(shape) for shape in shapes]
        expr = cp.einsum(subscripts, *xs)
        target = rng.normal(size=expr.shape)
        obj = cp.sum_squares(expr - target) + 0.01 * sum(cp.sum_squares(x) for x in xs)
        problem = cp.Problem(cp.Minimize(obj))
        for x in xs:
            x.value = rng.normal(size=x.shape)

        problem.solve(solver=cp.IPOPT, nlp=True, verbose=False)
        assert problem.status == cp.OPTIMAL

        values = [x.value for x in xs]
        expected = np.einsum(subscripts, *values)
        assert np.allclose(expr.value, expected, atol=1e-6)
        residual = expected - target
        ref_obj = np.sum(residual ** 2) + 0.01 * sum(np.sum(v ** 2) for v in values)
        assert np.isclose(problem.value, ref_obj, atol=1e-6)

        _check_derivatives(problem)

    @pytest.mark.parametrize("order", ["C", "F"])
    @pytest.mark.parametrize("shape", [(3, 2, 2), (2, 3, 1, 2)])
    def test_nd_reshape_orders(self, order, shape):
        """Reshape a matrix to 3-D and 4-D in C and Fortran order.

        A weighted sum with distinct weights makes the objective sensitive to
        the entry order, so matching the analytic bound solution checks the
        ordering of both the values and the derivatives.
        """
        rng = np.random.default_rng(2)
        x = cp.Variable((4, 3), bounds=[-1, 1])
        weights = rng.normal(size=shape)
        expr = cp.reshape(x, shape, order=order)
        problem = cp.Problem(cp.Minimize(cp.sum(cp.multiply(expr, weights))))
        x.value = np.zeros((4, 3))

        problem.solve(solver=cp.IPOPT, nlp=True, verbose=False)
        assert problem.status == cp.OPTIMAL

        # d/dx of the weighted sum is the weights reshaped back to x.shape.
        grad = np.reshape(weights, (4, 3), order=order)
        assert np.allclose(x.value, -np.sign(grad), atol=1e-5)
        assert np.isclose(problem.value, -np.sum(np.abs(grad)), atol=1e-5)

        _check_derivatives(problem)

    def test_nd_sum_keepdims(self):
        """Sum an N-D expression over one axis with keepdims=True."""
        rng = np.random.default_rng(3)
        x = cp.Variable((2, 3, 4))
        target = rng.normal(size=(2, 1, 4))
        problem = cp.Problem(cp.Minimize(
            cp.sum_squares(cp.sum(x, axis=1, keepdims=True) - target)
            + 0.01 * cp.sum_squares(x)))
        x.value = rng.normal(size=x.shape)

        problem.solve(solver=cp.IPOPT, nlp=True, verbose=False)
        assert problem.status == cp.OPTIMAL
        assert np.allclose(cp.sum(x, axis=1, keepdims=True).value,
                           np.sum(x.value, axis=1, keepdims=True))
        _check_derivatives(problem)


def test_einsum_issue_3845_derivatives():
    """Check #3845 4-D reshape derivatives without requiring IPOPT."""
    x = cp.Variable((3, 2))
    x.value = np.arange(6, dtype=float).reshape(3, 2) / 10
    problem = cp.Problem(cp.Maximize(cp.einsum("ij,kl->", x, x)), [x <= 1, x >= -1])
    _check_derivatives(problem)
