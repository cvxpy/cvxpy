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
import scipy.sparse as sp

import cvxpy.settings as s
from cvxpy.constraints import SvecPSD
from cvxpy.reductions.cone2cone.affine2direct import (
    DUAL_EXP,
    DUAL_POW3D,
    FREE,
    NONNEG,
    PSD,
    SOC,
    Dualize,
)
from cvxpy.reductions.solution import Solution
from cvxpy.reductions.solvers.conic_solvers.conic_solver import ConicSolver
from cvxpy.utilities.citations import CITATION_DICT
from cvxpy.utilities.psd_utils import TriangleKind


def _svec_to_coefficient_matrix(vector, dim):
    """Convert scaled, column-major lower-triangle coefficients to trace form."""
    matrix = np.zeros((dim, dim))
    index = 0
    for col in range(dim):
        for row in range(col, dim):
            value = vector[index]
            if row != col:
                value /= np.sqrt(2)
            matrix[row, col] = value
            matrix[col, row] = value
            index += 1
    return matrix


def _matrix_to_svec(matrix):
    """Convert a symmetric matrix to scaled, column-major lower-triangle form."""
    dim = matrix.shape[0]
    return np.array([
        matrix[row, col] * (np.sqrt(2) if row != col else 1)
        for col in range(dim)
        for row in range(col, dim)
    ])


def _bar_data(A_psd, c_psd, psd_dims):
    """Convert PSD cone data to MindOpt's trace-based matrix coefficients."""
    A_psd = A_psd.tocsc()
    A_psd.sum_duplicates()
    row_coeffs = {}
    c_bar_data = []
    offset = 0

    for psd_idx, dim in enumerate(psd_dims):
        tri_size = dim * (dim + 1) // 2
        block = A_psd[:, offset:offset + tri_size].tocoo()
        vectors = {}
        for row, col, value in zip(block.row, block.col, block.data):
            vector = vectors.setdefault(row, np.zeros(tri_size))
            vector[col] += value
        for row, vector in vectors.items():
            row_coeffs[row, psd_idx] = _svec_to_coefficient_matrix(vector, dim)

        matrix = _svec_to_coefficient_matrix(c_psd[offset:offset + tri_size], dim)
        if np.any(matrix):
            c_bar_data.append((psd_idx, matrix))
        offset += tri_size

    A_bar_data = [
        (row, psd_idx, matrix)
        for (row, psd_idx), matrix in sorted(row_coeffs.items())
        if np.any(matrix)
    ]
    return A_bar_data, c_bar_data


class MINDOPT(ConicSolver):
    """An interface for the MindOpt solver."""

    SUPPORTED_CONSTRAINTS = ConicSolver.SUPPORTED_CONSTRAINTS + [SvecPSD]
    PSD_TRIANGLE_KIND = TriangleKind.LOWER
    PSD_SQRT2_SCALING = True
    REQUIRED_MODULES = ("mindoptpy",)

    def name(self):
        return s.MINDOPT

    def import_solver(self) -> None:
        import mindoptpy  # noqa: F401

    def accepts(self, problem) -> bool:
        return (super().accepts(problem)
                and problem.objective.args[0].is_affine())

    def apply(self, problem):
        data, inv_data = Dualize.apply(problem)
        cone_dims = data["K_dir"]

        if cone_dims[SOC] or cone_dims[DUAL_EXP] or cone_dims[DUAL_POW3D]:
            raise ValueError(
                "MindOpt supports linear and PSD cones; unsupported cone data "
                "remained after canonicalization."
            )

        psd_start = cone_dims[FREE] + cone_dims[NONNEG]
        psd_dims = cone_dims[PSD]
        psd_size = sum(dim * (dim + 1) // 2 for dim in psd_dims)
        A = data[s.A]
        c = np.asarray(data[s.C]).reshape(-1)
        if A.shape[1] != psd_start + psd_size or c.size != psd_start + psd_size:
            raise ValueError("MindOpt received an unsupported cone layout.")

        data["A_bar_data"], data["c_bar_data"] = _bar_data(
            A[:, psd_start:], c[psd_start:], psd_dims
        )
        data[s.A] = A[:, :psd_start]
        data[s.C] = c[:psd_start]
        data[s.PARAM_PROB] = problem
        return data, inv_data

    def solve_via_data(self, data, warm_start: bool, verbose: bool, solver_opts,
                       solver_cache=None):
        import mindoptpy

        cone_dims = data["K_dir"]
        n_free = cone_dims[FREE]
        n_nonneg = cone_dims[NONNEG]
        n_vars = n_free + n_nonneg
        psd_dims = cone_dims[PSD]
        A = sp.csr_matrix(data[s.A])
        b = np.asarray(data[s.B]).reshape(-1)
        c = np.asarray(data[s.C]).reshape(-1)

        model = mindoptpy.Model()
        try:
            model.setParam("OutputFlag", int(verbose))
            for name, value in solver_opts.items():
                model.setParam(name, value)

            if n_vars:
                lower_bounds = np.concatenate((
                    np.full(n_free, -np.inf),
                    np.zeros(n_nonneg),
                ))
                variables = model.addMVar(
                    (n_vars,), lb=lower_bounds, name="dual_variables"
                )
                variable_list = variables.tolist()
            else:
                variables = None
                variable_list = []

            psd_variables = [
                model.addPsdVar(dim=dim, name=f"dual_psd_{idx}")
                for idx, dim in enumerate(psd_dims)
            ]

            psd_rows = {}
            for row, psd_idx, matrix in data["A_bar_data"]:
                psd_rows.setdefault(row, []).append((psd_idx, matrix))

            equality_constraints = []
            for row_idx in range(A.shape[0]):
                row = A.getrow(row_idx)
                if psd_variables:
                    expr = mindoptpy.PsdExpr()
                    if row.nnz:
                        expr.addTerms(
                            row.data,
                            [variable_list[idx] for idx in row.indices],
                        )
                    for psd_idx, matrix in psd_rows.get(row_idx, []):
                        expr.addTerms(matrix, psd_variables[psd_idx])
                else:
                    expr = mindoptpy.LinExpr()
                    if row.nnz:
                        expr.addTerms(
                            row.data,
                            [variable_list[idx] for idx in row.indices],
                        )
                equality_constraints.append(
                    model.addConstr(expr == b[row_idx], name=f"eq_{row_idx}")
                )

            objective = (
                mindoptpy.PsdExpr() if psd_variables else mindoptpy.LinExpr()
            )
            if c.size and np.any(c):
                objective.addTerms(c, variable_list)
            for psd_idx, matrix in data["c_bar_data"]:
                objective.addTerms(matrix, psd_variables[psd_idx])
            model.setObjective(objective, mindoptpy.MDO.MAXIMIZE)
            model.optimize()

            status_constants = mindoptpy.MDO.Status
            solver_status = model.Status
            has_solution = model.SolCount > 0
            if solver_status == status_constants.OPTIMAL and has_solution:
                status = s.OPTIMAL
            elif solver_status == status_constants.SUB_OPTIMAL and has_solution:
                status = s.OPTIMAL_INACCURATE
            elif solver_status == status_constants.INFEASIBLE:
                status = s.INFEASIBLE
            elif solver_status == status_constants.UNBOUNDED:
                status = s.UNBOUNDED
            elif solver_status in {
                getattr(status_constants, name)
                for name in (
                    "ITERATION_LIMIT", "TIME_LIMIT", "NODE_LIMIT",
                    "SOLUTION_LIMIT", "STALLING_NODE_LIMIT", "INTERRUPTED",
                )
                if hasattr(status_constants, name)
            } and has_solution:
                status = s.USER_LIMIT
            else:
                status = s.SOLVER_ERROR

            result = {
                s.STATUS: status,
                s.VALUE: model.ObjVal if status in s.SOLUTION_PRESENT else np.nan,
                s.PRIMAL: None,
                s.EQ_DUAL: None,
                "attr": {},
            }
            if status in s.SOLUTION_PRESENT:
                values = (
                    np.asarray(variables.getAttr(mindoptpy.MDO.Attr.X)).reshape(-1)
                    if variables is not None else np.empty(0)
                )
                result[s.PRIMAL] = {
                    FREE: values[:n_free],
                    NONNEG: values[n_free:],
                    PSD: [
                        _matrix_to_svec(
                            np.asarray(
                                variable.getAttr(mindoptpy.MDO.Attr.PsdX)
                            ).reshape(dim, dim)
                        )
                        for variable, dim in zip(psd_variables, psd_dims)
                    ],
                }
                result[s.EQ_DUAL] = np.asarray([
                    constraint.getAttr(mindoptpy.MDO.Attr.DualSoln)
                    for constraint in equality_constraints
                ])
                result["attr"] = {
                    s.SOLVE_TIME: model.SolverTime,
                    s.NUM_ITERS: model.IPM_NumIters,
                }
            return result
        finally:
            model.dispose()

    def invert(self, solution, inverse_data):
        dual_vars = (
            {s.EQ_DUAL: solution[s.EQ_DUAL]}
            if solution[s.EQ_DUAL] is not None else None
        )
        raw_solution = Solution(
            solution[s.STATUS],
            solution[s.VALUE],
            solution[s.PRIMAL],
            dual_vars,
            solution["attr"],
        )
        return Dualize.invert(raw_solution, inverse_data)

    def cite(self, data):
        return CITATION_DICT["MINDOPT"]
