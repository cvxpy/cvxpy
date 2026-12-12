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

# Experimental stationarity diagnostics for smooth convex problems.

import numpy as np
import scipy.sparse as sp

import cvxpy as cp


def _variable_stationarity_residual(var, gradient):
    """Compute a unit-step projected-gradient residual.

    Currently supports real unrestricted, nonnegative, and
    nonpositive variables.
    """
    attrs = var.attributes
    nonneg = attrs["nonneg"]
    nonpos = attrs["nonpos"]

    if (
        var.num_attributes != int(nonneg) + int(nonpos)
        or var.bounds is not None
        or (nonneg and nonpos)
    ):
        raise NotImplementedError("Unsupported variable attributes.")

    if var.value is None:
        raise ValueError("Missing primal value.")

    if gradient is None:
        raise ValueError(
            "Lagrangian gradient is unavailable or undefined."
        )

    if sp.issparse(gradient):
        gradient = gradient.toarray()

    value = np.asarray(var.value)
    gradient = np.asarray(gradient).reshape(var.shape, order="F")

    if np.iscomplexobj(value) or np.iscomplexobj(gradient):
        raise NotImplementedError("Complex variables are unsupported.")

    if not np.all(np.isfinite(value)):
        raise ValueError("Nonfinite primal value.")

    if not np.all(np.isfinite(gradient)):
        raise ValueError("Nonfinite gradient.")

    if nonneg:
        residual = np.minimum(value, gradient)
    elif nonpos:
        residual = np.maximum(value, gradient)
    else:
        residual = gradient

    return np.linalg.norm(residual.ravel())


def _smooth_stationarity_residuals(problem):
    """Return per-variable stationarity residuals.

    Assumes the Lagrangian is differentiable at the supplied
    primal values. Supports explicit equality and inequality
    constraints. Does not certify feasibility or optimality.
    """
    if not problem.is_dcp():
        raise ValueError("Expected a DCP problem.")

    if isinstance(problem.objective, cp.Minimize):
        lagrangian = problem.objective.expr
    else:
        lagrangian = -problem.objective.expr

    for constraint in problem.constraints:
        if not isinstance(
            constraint,
            (cp.constraints.Equality, cp.constraints.Inequality),
        ):
            raise NotImplementedError("Unsupported constraint type.")

        dual = constraint.dual_value

        if dual is None:
            raise ValueError("Missing constraint dual value.")

        if not np.all(np.isfinite(dual)):
            raise ValueError("Nonfinite constraint dual value.")

        lagrangian = lagrangian + cp.vdot(dual, constraint.expr)

    gradients = lagrangian.grad

    return {
        var: _variable_stationarity_residual(
            var, gradients.get(var)
        )
        for var in problem.variables()
    }
