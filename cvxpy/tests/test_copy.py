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

import copy

import numpy as np
import pytest

import cvxpy as cp
from cvxpy.constraints import Equality


def test_leaf():
    a = cp.Variable()
    b = copy.copy(a)
    c = copy.deepcopy(a)

    assert a.id == b.id
    assert a.id != c.id

    assert id(a) == id(b)
    assert id(a) != id(c)


def test_constraint():
    x = cp.Variable()

    a = Equality(x, 0)
    b = copy.copy(a)
    c = copy.deepcopy(a)

    assert a.id == b.id
    assert a.id != c.id

    assert id(a) != id(b)
    assert id(a) != id(c)
    assert id(b) != id(c)


def test_expression():
    x = cp.Variable()

    a = x + 1
    b = copy.copy(a)
    c = copy.deepcopy(a)

    assert a.id != b.id
    assert a.id != c.id

    assert id(a) != id(b)
    assert id(a) != id(c)
    assert id(b) != id(c)


def test_problem():
    x = cp.Variable()
    y = cp.Variable()
    obj = cp.Minimize((x + y) ** 2)
    constraints = [x + y == 1]
    prob = cp.Problem(obj, constraints)
    prob_copy = copy.copy(prob)
    prob_deepcopy = copy.deepcopy(prob)

    assert id(prob) != id(prob_copy)
    assert id(prob) != id(prob_deepcopy)
    assert id(prob_copy) != id(prob_deepcopy)

    prob.solve()
    assert prob.status == cp.OPTIMAL

    prob_copy.solve()
    assert prob_copy.status == cp.OPTIMAL

    prob_deepcopy.solve()
    assert prob_deepcopy.status == cp.OPTIMAL


def test_constraints_in_problem():

    x = cp.Variable(name='x', nonneg=True)
    y = cp.Variable(name='y', nonneg=True)

    original_constraints = [
        x + y == 1
    ]
    shallow_constraints = copy.copy(original_constraints)

    obj = cp.Maximize((x + 2 * y))
    prob = cp.Problem(obj, shallow_constraints)
    prob.solve()
    assert prob.status == cp.OPTIMAL
    assert np.allclose(x.value, 0)
    assert np.allclose(y.value, 1)

    deep_constraints = copy.deepcopy(original_constraints)
    prob = cp.Problem(obj, deep_constraints)
    prob.solve()
    # The constraints refer to the original variables, so the problem is unbounded
    assert prob.status == cp.UNBOUNDED

    x_copied = deep_constraints[0].variables()[0]
    y_copied = deep_constraints[0].variables()[1]

    deep_obj = cp.Maximize((x_copied + 2 * y_copied))
    prob = cp.Problem(deep_obj, deep_constraints)
    prob.solve()
    # Can get back the same solution by using copied variables
    assert prob.status == cp.OPTIMAL
    assert np.allclose(x_copied.value, 0)
    assert np.allclose(y_copied.value, 1)


@pytest.mark.parametrize("canon_backend", [None, cp.SCIPY_CANON_BACKEND, cp.CPP_CANON_BACKEND])
def test_deepcopy_after_solve_uses_copied_leaves(canon_backend):
    """A deep copy made after a solve must not reuse the original leaves.

    Solving caches each node's canonical form, which records the ids of the
    variables and parameters it refers to. The deep copy gives its leaves new
    ids, so the copied constraint must act on the copied x and a, not on the
    originals.
    """
    x = cp.Variable(2)
    a = cp.Parameter(2, value=np.ones(2))
    constraints = [x <= a]
    cp.Problem(cp.Maximize(cp.sum(x)), constraints).solve(canon_backend=canon_backend)

    copied_constraints = copy.deepcopy(constraints)
    (x_copied,) = copied_constraints[0].variables()
    (a_copied,) = copied_constraints[0].parameters()
    a_copied.value = np.full(2, 5.0)

    prob = cp.Problem(cp.Maximize(cp.sum(x) + cp.sum(x_copied)),
                      constraints + copied_constraints)
    prob.solve(canon_backend=canon_backend)
    assert prob.status == cp.OPTIMAL
    assert np.isclose(prob.value, 12)
    assert np.allclose(x.value, 1)
    assert np.allclose(x_copied.value, 5)


def test_deepcopy_of_solved_problem_resolves():
    """A deep copy of a solved problem solves with its own leaves.

    The compiled program cached on the problem is keyed by the original
    variable and parameter ids, so the copy has to compile again.
    """
    x = cp.Variable(2)
    a = cp.Parameter(2, value=np.ones(2))
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x - 2)), [x <= a])
    prob.solve(solver=cp.SCS)

    prob_copy = copy.deepcopy(prob)
    (a_copied,) = prob_copy.parameters()
    a_copied.value = np.zeros(2)
    prob_copy.solve(solver=cp.SCS)
    assert prob_copy.status == cp.OPTIMAL
    assert np.isclose(prob_copy.value, 8, atol=1e-3)
    (x_copied,) = prob_copy.variables()
    assert np.allclose(x_copied.value, 0, atol=1e-3)

    # The original problem and its parameter are unchanged.
    prob.solve(solver=cp.SCS)
    assert np.allclose(a.value, 1)
    assert np.isclose(prob.value, 2, atol=1e-3)


def test_deepcopy_after_clarabel_solve():
    """Solver state such as a cached Clarabel solver is not copied."""
    x = cp.Variable(2)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x - 2)), [x <= 1])
    prob.solve(solver=cp.CLARABEL)
    assert prob._solver_cache

    prob_copy = copy.deepcopy(prob)
    assert prob_copy._solver_cache == {}
    assert prob._solver_cache
    prob_copy.solve(solver=cp.CLARABEL)
    assert np.isclose(prob_copy.value, 2)


def test_deepcopy_drops_solution():
    """The raw solution refers to the original ids, so the copy has none."""
    x = cp.Variable(2)
    a = cp.Parameter(2, value=np.ones(2))
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x - 2)), [x <= a])
    prob.solve(solver=cp.SCS)

    prob_copy = copy.deepcopy(prob)
    assert prob_copy._solution is None
    assert prob._solution is not None
    prob.unpack(prob._solution)


@pytest.mark.parametrize("dpp,quad_form_dpp", [(True, False), (False, True), (True, True)])
def test_deepcopy_rebuilds_scoped_canonical_forms(dpp, quad_form_dpp):
    """Canonical forms cached inside DPP scopes are rebuilt for the copy."""
    from contextlib import ExitStack

    from cvxpy.utilities import scopes

    with ExitStack() as stack:
        if dpp:
            stack.enter_context(scopes.dpp_scope())
        if quad_form_dpp:
            stack.enter_context(scopes.quad_form_dpp_scope())
        x = cp.Variable()
        _ = x.canonical_form
        y = copy.deepcopy(x)
        assert y.id != x.id
        assert y.canonical_form[0].data == y.id


def test_deepcopy_keeps_solution_copied_alongside():
    """Only the copied problem drops its solution, not a saved solution."""
    p = cp.Problem(cp.Minimize(1))
    p.solve()
    q, saved = copy.deepcopy((p, p.solution))
    assert q._solution is None
    assert saved is not None and saved.status == cp.OPTIMAL
