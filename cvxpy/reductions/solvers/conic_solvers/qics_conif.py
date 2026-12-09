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

from typing import Any

import numpy as np
import scipy.sparse as sp

import cvxpy.settings as s
from cvxpy.constraints import SOC, SvecPSD
from cvxpy.reductions.solution import Solution, failure_solution
from cvxpy.reductions.solvers import utilities
from cvxpy.reductions.solvers.conic_solvers.conic_solver import ConicSolver
from cvxpy.utilities.citations import CITATION_DICT
from cvxpy.utilities.psd_utils import TriangleKind


def _svec_to_full_mat(cone_dims) -> sp.csc_array:
    """Build a block-diagonal map from SvecPSD constraints to QICS full matrices.

    Maps the NonNeg/SOC prefix via identity and each column-major upper-triangular
    scaled vector ``SvecPSD`` block of side ``d`` to a ``d * d`` row-major
    symmetric matrix vector. Off-diagonal entries are scaled by ``1 / sqrt(2)``
    so the linear map is isometric (its transpose maps QICS duals back to
    ``SvecPSD`` duals directly).
    """
    blocks: list[sp.sparray] = []
    prefix_dim = int(cone_dims.nonneg + sum(cone_dims.soc))
    if prefix_dim > 0:
        blocks.append(sp.eye_array(prefix_dim, format="csc"))

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for d in cone_dims.psd:
        d = int(d)
        tri_dim = d * (d + 1) // 2
        cols_tril, rows_tril = np.tril_indices(d)
        # Swapping tril indices gives column-major upper-triangle (r <= c) pairs.
        r, c = rows_tril, cols_tril
        k = np.arange(tri_dim)
        diag = r == c
        off = ~diag
        row_idx = np.concatenate([
            r[diag] * d + c[diag],
            r[off] * d + c[off],
            c[off] * d + r[off],
        ])
        col_idx = np.concatenate([k[diag], k[off], k[off]])
        vals = np.concatenate([
            np.ones(diag.sum()),
            np.full(2 * off.sum(), inv_sqrt2),
        ])
        blocks.append(sp.csc_array((vals, (row_idx, col_idx)), shape=(d * d, tri_dim)))

    return sp.block_diag(blocks, format="csc")


class QICS(ConicSolver):
    """An interface for the QICS solver."""

    MIP_CAPABLE = False
    SUPPORTED_CONSTRAINTS = ConicSolver.SUPPORTED_CONSTRAINTS + [SOC, SvecPSD]
    PSD_TRIANGLE_KIND = TriangleKind.UPPER
    PSD_SQRT2_SCALING = True
    REQUIRES_CONSTR = True
    REQUIRED_MODULES = ("qics",)

    STATUS_MAP = {
        "optimal": s.OPTIMAL,
        "pinfeas": s.INFEASIBLE,
        "dinfeas": s.UNBOUNDED,
        "near_optimal": s.OPTIMAL_INACCURATE,
        "near_pinfeas": s.INFEASIBLE_INACCURATE,
        "near_dinfeas": s.UNBOUNDED_INACCURATE,
        "illposed": s.SOLVER_ERROR,
        "unknown": s.SOLVER_ERROR,
    }

    def name(self) -> str:
        """The name of the solver."""
        return s.QICS

    def import_solver(self) -> None:
        """Imports the solver."""
        import qics  # noqa: F401

    def apply(self, problem) -> tuple[dict[str, Any], dict[str, Any]]:
        """Returns a new problem and data for inverting the new solution."""
        problem, data, inv_data = self._prepare_data_and_inv_data(problem)
        p = problem.cone_dims.zero
        c, d, A, b = problem.apply_parameters()

        inv_data[s.OFFSET] = d
        data[s.C] = c
        data[s.A] = -A[:p, :] if p > 0 else None
        data[s.B] = b[:p] if p > 0 else None
        data[s.G] = -A[p:, :] if A.shape[0] > p else None
        data[s.H] = b[p:] if b.shape[0] > p else None
        return data, inv_data

    def invert(self, solution: dict[str, Any], inverse_data: dict[str, Any]) -> Solution:
        """Returns the solution to the original problem given the inverse_data."""
        info = solution["info"]
        svec_mat = solution["svec_mat"]

        status = self.STATUS_MAP.get(info.get("sol_status"), s.SOLVER_ERROR)
        if status == s.SOLVER_ERROR and info.get("exit_status") in ("max_iter", "max_time"):
            status = s.USER_LIMIT

        attr = {
            s.SOLVE_TIME: info.get("solve_time"),
            s.NUM_ITERS: info.get("num_iter"),
            s.EXTRA_STATS: info,
        }

        if status in s.SOLUTION_PRESENT:
            opt_val = float(info["p_obj"]) + inverse_data[s.OFFSET]
            primal_vars = {
                inverse_data[self.VAR_ID]: np.asarray(info["x_opt"]).ravel(),
            }
            y_opt = np.asarray(info["y_opt"]).ravel()
            eq_dual_vars = utilities.get_dual_values(
                y_opt,
                utilities.extract_dual_value,
                inverse_data[self.EQ_CONSTR],
            )
            z_vec = np.asarray(info["z_opt"].vec).ravel()
            if svec_mat is not None:
                z_vec = svec_mat.T @ z_vec
            ineq_dual_vars = utilities.get_dual_values(
                z_vec,
                utilities.extract_dual_value,
                inverse_data[self.NEQ_CONSTR],
            )
            dual_vars = eq_dual_vars | ineq_dual_vars
            return Solution(status, opt_val, primal_vars, dual_vars, attr)
        return failure_solution(status, attr)

    def solve_via_data(
        self,
        data: dict[str, Any],
        warm_start: bool,
        verbose: bool,
        solver_opts: dict[str, Any],
        solver_cache=None,
    ) -> dict[str, Any]:
        """Returns the result of the call to qics.Solver.solve()."""
        import qics

        dims = data[ConicSolver.DIMS]
        c = np.asarray(data[s.C], dtype=float).reshape(-1, 1)
        n = c.shape[0]
        A = data[s.A]
        b = np.asarray(data[s.B], dtype=float).reshape(-1, 1) if data[s.B] is not None else None

        cones = []
        if dims.nonneg > 0:
            cones.append(qics.cones.NonNegOrthant(int(dims.nonneg)))
        for dim in dims.soc:
            cones.append(qics.cones.SecondOrder(int(dim) - 1))
        for dim in dims.psd:
            cones.append(qics.cones.PosSemidefinite(int(dim)))

        G = data[s.G]
        h = data[s.H]
        svec_mat = None
        if G is not None:
            h = np.asarray(h, dtype=float).reshape(-1, 1)
            if dims.psd:
                svec_mat = _svec_to_full_mat(dims)
                G = svec_mat @ G
                h = svec_mat @ h
        else:
            G = np.empty((0, n), dtype=float)
            h = np.empty((0, 1), dtype=float)

        model = qics.Model(c=c, A=A, b=b, G=G, h=h, cones=cones)
        opts = dict(solver_opts)
        opts.pop("use_quad_obj", None)
        opts.setdefault("verbose", 2 if verbose else 0)
        solver = qics.Solver(model, **opts)
        info = solver.solve()
        return {"info": info, "svec_mat": svec_mat}

    def cite(self, data) -> str:
        """Returns bibtex citation for the solver."""
        return CITATION_DICT["QICS"]
