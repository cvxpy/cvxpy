"""
Copyright 2025, the CVXPY developers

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
import sparsediffpy as sd

from cvxpy.reductions.inverse_data import InverseData
from cvxpy.reductions.solvers.nlp_solvers.diff_engine.converters import convert_expr
from cvxpy.reductions.solvers.nlp_solvers.diff_engine.helpers import (
    build_param_dict,
    build_var_dict,
)


class C_problem:
    """Adapt SparseDiffPy's used-variable CSR layout to CVXPY solver callbacks."""

    def __init__(self, objective_expr, constraint_exprs, inverse_data, parameters=(), verbose=True):
        variables = build_var_dict(inverse_data)
        constraint_exprs = list(constraint_exprs)
        params = build_param_dict(parameters)
        self._params = [(p, inverse_data.param_id_map[i]) for i, p in params.items()]
        obj = convert_expr(objective_expr, variables, params)
        cons = [convert_expr(c, variables, params) for c in constraint_exprs]
        self._size = inverse_data.x_length
        self._constant = objective_expr.is_constant() and all(
            c.is_constant() for c in constraint_exprs)
        if self._constant:
            # Problem requires a variable. Hold this internal coordinate at zero;
            # it has no solver column and introduces no second derivatives.
            obj = obj + sd.Variable(1, 1)
        self._problem = sd.Problem(obj, cons)
        offsets = {v: inverse_data.var_offsets[i] for i, v in variables.items()}
        blocks = [offsets[v] + np.arange(v.size) for v in self._problem.variables if v in offsets]
        self._cols = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.intp)
        self._identity = np.array_equal(self._cols, np.arange(self._size))
        # The public API returns structure with values; a point must be set
        # before the first structure query. Never infer sparsity from the values.
        self._problem.set_values(np.zeros(self._problem.n_vars))

    @classmethod
    def from_problem(cls, problem, verbose=True):
        return cls(problem.objective.expr, [c.expr for c in problem.constraints],
                   InverseData(problem), problem.parameters(), verbose)

    def update_params(self, theta):
        for p, start in self._params:
            p.value = theta[start:start+p.size].reshape(p.shape, order="F")

    def set_values(self, u):
        if not self._constant:
            self._problem.set_values(u if self._identity else u[self._cols])

    def objective_forward(self, u):
        self.set_values(u)
        return self._problem.objective()

    def constraint_forward(self, u):
        self.set_values(u)
        return self._problem.constraints()

    def gradient(self):
        if self._identity and not self._constant:
            return self._problem.gradient()
        result = np.zeros(self._size)
        if not self._constant:
            result[self._cols] = self._problem.gradient()
        return result

    def _structure(self, csr, hessian=False):
        rows = np.repeat(np.arange(csr.shape[0]), np.diff(csr.indptr))
        cols = self._cols[csr.indices]
        if hessian and not self._constant:
            rows = self._cols[rows]
        idx = np.flatnonzero(rows >= cols) if hessian else np.arange(len(cols))
        idx = idx[np.lexsort((cols[idx], rows[idx]))]
        return (rows[idx], cols[idx]), idx

    def init_jacobian_coo(self):
        self._jac, self._jac_idx = self._structure(self._problem.jacobian())

    def init_hessian_coo_lower_tri(self):
        H = self._problem.hessian(1., np.zeros(self._problem.total_constraint_size))
        self._hess, self._hess_idx = self._structure(H, hessian=True)

    def get_jacobian_sparsity_coo(self):
        return self._jac

    def get_problem_hessian_sparsity_coo(self):
        return self._hess

    def eval_jacobian_vals(self):
        # Gather into owned arrays; the public CSR's data is overwritten in place.
        return self._problem.jacobian().data[self._jac_idx]

    def eval_hessian_vals_coo_lower_tri(self, obj_factor, lagrange):
        return self._problem.hessian(obj_factor, lagrange).data[self._hess_idx]
