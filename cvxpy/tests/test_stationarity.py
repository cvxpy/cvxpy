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
from cvxpy.problems._stationarity import (
    _smooth_stationarity_residuals,
)


@pytest.mark.parametrize(
    "point, expected",
    [
        ([0.0, 0.0], 0.0),
        ([1.0, 1.0], np.sqrt(2)),
        ([0.0, 1.0], 1.0),
        ([1e-8, 1e-8], np.sqrt(2) * 1e-8),
    ],
)
def test_nonnegative_stationarity(point, expected):
    x = cp.Variable(2, nonneg=True)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(x + 1)))
    x.value = np.array(point)

    residuals = _smooth_stationarity_residuals(problem)

    np.testing.assert_allclose(
        residuals[x], expected, rtol=1e-7, atol=1e-12
    )


@pytest.mark.parametrize(
    "point, expected",
    [
        ([0.0, 0.0], 0.0),
        ([-1.0, -1.0], np.sqrt(2)),
        ([0.0, -1.0], 1.0),
    ],
)
def test_nonpositive_stationarity(point, expected):
    x = cp.Variable(2, nonpos=True)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(x - 1)))
    x.value = np.array(point)

    residuals = _smooth_stationarity_residuals(problem)

    np.testing.assert_allclose(residuals[x], expected)


def test_unrestricted_stationarity():
    x = cp.Variable(2)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(x - 2)))

    x.value = np.array([2.0, 2.0])
    assert _smooth_stationarity_residuals(problem)[x] == pytest.approx(0)

    x.value = np.array([3.0, 2.0])
    assert _smooth_stationarity_residuals(problem)[x] == pytest.approx(2)


def test_equality_stationarity():
    x = cp.Variable()
    constraint = x == 1
    problem = cp.Problem(
        cp.Minimize(cp.square(x - 3)), [constraint]
    )

    x.value = 1.0
    constraint.save_dual_value(4.0)

    assert _smooth_stationarity_residuals(problem)[x] == pytest.approx(0)

    constraint.save_dual_value(3.0)

    assert _smooth_stationarity_residuals(problem)[x] == pytest.approx(1)


def test_maximization_stationarity():
    x = cp.Variable()
    constraint = x <= 1
    problem = cp.Problem(
        cp.Maximize(-cp.square(x - 2)), [constraint]
    )

    x.value = 1.0
    constraint.save_dual_value(2.0)

    assert _smooth_stationarity_residuals(problem)[x] == pytest.approx(0)


def test_matrix_gradient_order():
    x = cp.Variable((2, 2), nonneg=True)
    coefficients = np.array([[2.0, -1.0], [4.0, -2.0]])

    problem = cp.Problem(
        cp.Minimize(cp.sum(cp.multiply(coefficients, x)))
    )

    x.value = np.array([[0.0, 2.0], [3.0, 0.0]])

    assert _smooth_stationarity_residuals(problem)[x] == pytest.approx(
        np.sqrt(14)
    )


def test_missing_primal_value():
    x = cp.Variable()
    problem = cp.Problem(cp.Minimize(cp.square(x)))

    with pytest.raises(ValueError):
        _smooth_stationarity_residuals(problem)


def test_missing_dual_value():
    x = cp.Variable()
    problem = cp.Problem(cp.Minimize(cp.square(x)), [x >= 1])
    x.value = 1.0

    with pytest.raises(ValueError):
        _smooth_stationarity_residuals(problem)


def test_unsupported_integer_variable():
    x = cp.Variable(integer=True)
    problem = cp.Problem(cp.Minimize(cp.square(x)))
    x.value = 1.0

    with pytest.raises(NotImplementedError):
        _smooth_stationarity_residuals(problem)


def test_stationarity_after_solve():
    x = cp.Variable(2, nonneg=True)
    constraint = cp.sum(x) == 1

    problem = cp.Problem(
        cp.Minimize(
            cp.sum_squares(x - np.array([-1.0, 2.0]))
        ),
        [constraint],
    )

    problem.solve(solver=cp.CLARABEL)

    assert problem.status == cp.OPTIMAL

    np.testing.assert_allclose(
        x.value, [0.0, 1.0], atol=1e-6
    )

    assert _smooth_stationarity_residuals(problem)[x] < 1e-6


def test_nonnegative_boundary_wrong_gradient():
    x = cp.Variable(nonneg=True)
    problem = cp.Problem(cp.Minimize(cp.square(x - 1)))

    x.value = 0.0

    assert _smooth_stationarity_residuals(problem)[x] == pytest.approx(2.0)


def test_nonpositive_boundary_wrong_gradient():
    x = cp.Variable(nonpos=True)
    problem = cp.Problem(cp.Minimize(cp.square(x + 1)))

    x.value = 0.0

    assert _smooth_stationarity_residuals(problem)[x] == pytest.approx(2.0)


def test_undefined_gradient():
    x = cp.Variable(nonneg=True)
    problem = cp.Problem(cp.Minimize(-cp.sqrt(x)))
    x.value = 0.0

    with pytest.raises(ValueError, match="gradient is unavailable"):
        _smooth_stationarity_residuals(problem)
