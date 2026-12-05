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

Cone matrix stuffing via the C diff engine. ``ConeMatrixStuffing.apply``
dispatches to ``stuff_cone_program`` for canon_backend="DIFFENGINE", which
produces a ``DiffengineConeProg``: a cone program that owns a live engine
program and re-evaluates the expression trees at the current parameter values,
rather than multiplying parameter tensors.
"""
from __future__ import annotations

import copy
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

import cvxpy.settings as s
from cvxpy.expressions.variable import Variable
from cvxpy.problems.objective import Minimize
from cvxpy.reductions.dcp2cone.cone_matrix_stuffing import (
    ConeProg,
    _permute_rows,
    order_cone_constraints,
)
from cvxpy.reductions.matrix_stuffing import (
    _has_parametric_bounds,
    extract_lower_bounds,
    extract_mip_idx,
    extract_upper_bounds,
)
from cvxpy.reductions.solvers.nlp_solvers.diff_engine.extractor import DiffEngineExtractor


class _Matrices(NamedTuple):
    """The concrete cone matrices at one set of parameter values."""

    q: np.ndarray
    d: float
    A: sp.csc_array
    b: np.ndarray
    P: sp.csc_array | None


def _apply_row_layout(matrices: _Matrices, perm) -> _Matrices:
    """Apply a signed row permutation ``(new_row, sign)`` to ``A`` and ``b``."""
    new_row, sign = perm
    b = np.empty_like(matrices.b)
    b[new_row] = matrices.b * sign
    return matrices._replace(A=_permute_rows(sp.csc_array(matrices.A), new_row, sign), b=b)


class DiffengineConeProg(ConeProg):
    """A cone program whose matrices are re-extracted by the C diff engine.

    Parameters stay symbolic in the compiled engine program; each
    ``apply_parameters()`` pushes the current values and re-evaluates
    ``(q, d, A, b, P)`` directly, instead of multiplying parameter tensors.
    A parameter-free problem takes the same path with an empty parameter
    vector, so the first extraction is also the last.

    Solver interfaces consume the concrete matrices. Only parameter-free
    programs can also expose them as constant-column tensors.
    """

    def __init__(self, extractor, x, variables, var_id_to_col, constraints,
                 parameters, param_id_to_col, matrices: _Matrices,
                 lower_bounds=None, upper_bounds=None) -> None:
        super().__init__(x, variables, var_id_to_col, constraints,
                         parameters, param_id_to_col,
                         lower_bounds=lower_bounds, upper_bounds=upper_bounds)
        self.extractor = extractor
        # The cone row layout ``with_row_layout`` applied, re-applied to every
        # later extraction.
        self._row_layout = None
        # The matrices at the parameter vector they were extracted at, so an
        # unchanged re-solve skips the extraction.
        self._matrices = matrices
        self._extracted_param_vec = self._param_vec()

    @property
    def has_quad_obj(self) -> bool:
        return self._matrices.P is not None

    def _param_vec(self) -> np.ndarray:
        """The current parameter values, flattened in the extractor's order.

        Reading ``p.value`` re-runs a CallbackParam's fold closure, so folded
        parametric constants are refreshed here as well.
        """
        if not self.parameters:
            return np.zeros(0)
        return np.concatenate([
            np.asarray(p.value, dtype=np.float64).flatten(order='F')
            for p in self.parameters])

    def apply_parameters(self, id_to_param_value=None, zero_offset: bool = False,
                         keep_zeros: bool = False, quad_obj: bool = False):
        """Re-evaluate the engine program at the current parameter values."""
        if zero_offset or keep_zeros:
            # The DPP-tensor differentiation contract (diffcp,
            # problem.derivative), which re-evaluation cannot honor.
            raise NotImplementedError(
                "The DIFFENGINE backend does not support the parameter "
                "differentiation contract (zero_offset/keep_zeros); solve "
                "without requires_grad, or use a tensor canon backend.")
        theta = self._param_vec()
        m = self._matrices
        if (not np.array_equal(theta, self._extracted_param_vec)
                or (quad_obj and m.P is None)):
            self.extractor.update_parameters(theta)
            m = _Matrices(*self.extractor.extract(quad_obj))
            if self._row_layout is not None:
                m = _apply_row_layout(m, self._row_layout)
            self._matrices, self._extracted_param_vec = m, theta
        if quad_obj:
            return m.P, m.q, m.d, m.A, m.b
        return m.q, m.d, m.A, m.b

    def with_row_layout(self, perm):
        """Keep the layout and re-apply it to every later extraction, since
        there are no parameter tensors to permute once."""
        assert not self.formatted, "already formatted"
        formatted = copy.copy(self)
        formatted.formatted = True
        if perm is not None:
            formatted._row_layout = perm
            formatted._matrices = _apply_row_layout(self._matrices, perm)
        return formatted

    def apply_param_jac(self, delc, delA, delb, active_params=None):
        raise NotImplementedError(
            "The DIFFENGINE backend does not support the parameter "
            "differentiation contract (problem.backward/derivative).")


class _ConstantDiffengineConeProg(DiffengineConeProg):
    """Expose the single constant column to consumers of the stuffing reduction.

    Construct these sparse tensors on demand: solver interfaces use the
    concrete matrices directly, including after a row layout is applied.
    """

    @property
    def q(self):
        m = self._matrices
        return sp.csc_array(np.append(m.q, m.d)[:, None])

    @property
    def A(self):
        m = self._matrices
        Ab = sp.hstack((m.A, sp.csc_array(m.b[:, None])), format="csc")
        return Ab.reshape((-1, 1), order="F").tocsc()

    @property
    def P(self):
        P = self._matrices.P
        return None if P is None else P.reshape((-1, 1), order="F").tocsc()


def stuff_cone_program(problem, cons, inverse_data, quad_obj):
    """Stuff a problem by evaluating the expression trees with the C diff
    engine instead of building parameter tensors.

    Produces a DiffengineConeProg, which keeps the engine program alive and
    re-extracts the cone matrices on every apply_parameters(). Parameters stay
    symbolic; a parameter-free problem is the degenerate case, where the
    parameter vector is empty and the extraction done here is the only one.

    ``cons`` are the lowered (but not yet ordered) constraints from
    ``ConeMatrixStuffing.apply``. Returns ``(new_prob, inverse_data)``.
    """
    variables = problem.variables()
    if _has_parametric_bounds(variables):
        raise NotImplementedError(
            f"The {s.DIFFENGINE_CANON_BACKEND} canonicalization backend "
            "does not support parametric variable bounds.")

    ordered_cons = order_cone_constraints(cons)
    inverse_data.cons_id_map = {con.id: con.id for con in ordered_cons}
    inverse_data.constraints = ordered_cons
    inverse_data.minimize = isinstance(problem.objective, Minimize)

    # One-shot extraction of the concrete cone matrices at x = 0.
    expr_list = [arg for c in ordered_cons for arg in c.args]
    params = problem.parameters()
    extractor = DiffEngineExtractor(inverse_data).build(
        problem.objective.expr, expr_list, params, quad_obj)
    matrices = _Matrices(*extractor.extract(quad_obj))

    n = inverse_data.x_length
    boolean, integer = extract_mip_idx(variables)
    x = Variable(n, boolean=boolean, integer=integer)
    lower_bounds = extract_lower_bounds(variables, n)
    upper_bounds = extract_upper_bounds(variables, n)

    prog_type = DiffengineConeProg if params else _ConstantDiffengineConeProg
    new_prob = prog_type(
        extractor, x, variables, inverse_data.var_offsets, ordered_cons,
        params, inverse_data.param_id_map, matrices,
        lower_bounds=lower_bounds, upper_bounds=upper_bounds)
    return new_prob, inverse_data
