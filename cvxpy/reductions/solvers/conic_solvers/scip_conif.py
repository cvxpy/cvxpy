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

import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import (
    coo_array,
    csc_array,
    csr_array,
    diags_array,
    dok_array,
    isspmatrix_csc,
    triu,
)
from scipy.sparse.csgraph import connected_components

import cvxpy.settings as s
from cvxpy.constraints import SOC
from cvxpy.reductions.dcp2cone.cone_matrix_stuffing import ConeProg
from cvxpy.reductions.solution import Solution, failure_solution
from cvxpy.reductions.solvers import utilities
from cvxpy.reductions.solvers.conic_solvers.conic_solver import (
    ConicSolver,
    dims_to_solver_dict,
)
from cvxpy.utilities.citations import CITATION_DICT
from cvxpy.utilities.linalg import sparse_cholesky

log = logging.getLogger(__name__)

_LARGE_QUAD_COEFF = 1e6

if TYPE_CHECKING:
    # pyscipopt is an optional dependency; imported only for type checking.
    from pyscipopt.scip import Model as ScipModel
else:
    # At runtime use a generic type so annotations resolve without pyscipopt.
    ScipModel = Any


# Mapping of SCIP to cvxpy status codes
STATUS_MAP = {
    # SOLUTION_PRESENT
    "optimal": s.OPTIMAL,
    "timelimit": s.OPTIMAL_INACCURATE,
    "gaplimit": s.OPTIMAL_INACCURATE,
    "nodelimit": s.OPTIMAL_INACCURATE,
    "totalnodelimit": s.OPTIMAL_INACCURATE,
    "bestsollimit": s.USER_LIMIT,
    # INF_OR_UNB
    "infeasible": s.INFEASIBLE,
    "unbounded": s.UNBOUNDED,
    "inforunbd": s.INFEASIBLE_OR_UNBOUNDED,
    # ERROR
    "userinterrupt": s.SOLVER_ERROR,
    "memlimit": s.SOLVER_ERROR,
    "sollimit": s.SOLVER_ERROR,
    "stallnodelimit": s.SOLVER_ERROR,
    "restartlimit": s.SOLVER_ERROR,
    "unknown": s.SOLVER_ERROR,
}


class ConstraintTypes:
    """Constraint type constants."""
    EQUAL = "EQUAL"
    LESS_THAN_OR_EQUAL = "LESS_THAN_OR_EQUAL"


class VariableTypes:
    """Variable type constants."""
    BINARY = "BINARY"
    INTEGER = "INTEGER"
    CONTINUOUS = "CONTINUOUS"


class SCIP(ConicSolver):
    """An interface to the SCIP solver."""

    MIP_CAPABLE = True
    BOUNDED_VARIABLES = True
    SUPPORTED_CONSTRAINTS = ConicSolver.SUPPORTED_CONSTRAINTS + [SOC]
    MI_SUPPORTED_CONSTRAINTS = SUPPORTED_CONSTRAINTS
    REQUIRED_MODULES = ("pyscipopt",)

    def name(self) -> str:
        """The name of the solver."""
        return 'SCIP'

    def import_solver(self) -> None:
        """Imports the solver."""
        import pyscipopt  # noqa: F401

    def supports_quad_obj(self) -> bool:
        """SCIP supports convex quadratic objectives via an epigraph constraint."""
        return True

    def apply(self, problem: ConeProg) -> tuple[dict, dict]:
        """Returns a new problem and data for inverting the new solution."""
        data, inv_data = super().apply(problem)
        variables = problem.x

        # Use of sets here is minor lift to speed up get_variable_type(...) below.
        data[s.BOOL_IDX] = set(int(t[0]) for t in variables.boolean_idx)
        data[s.INT_IDX] = set(int(t[0]) for t in variables.integer_idx)
        inv_data['is_mip'] = data[s.BOOL_IDX] or data[s.INT_IDX]

        # Add initial guess. NaN marks entries the user did not provide.
        data['init_value'] = utilities.stack_vals(problem.variables, np.nan)

        return data, inv_data

    def invert(self, solution: dict[str, Any], inverse_data: dict[str, Any]) -> Solution:
        """Returns the solution to the original problem given the inverse_data."""

        status = solution['status']
        attr = {
            s.SOLVE_TIME: solution[s.SOLVE_TIME],
            s.NUM_ITERS: solution[s.NUM_ITERS],
            s.EXTRA_STATS: solution,
        }
        dual_vars = None

        if status in s.SOLUTION_PRESENT:
            opt_val = solution['value'] + inverse_data[s.OFFSET]
            primal_vars = {inverse_data[SCIP.VAR_ID]: solution['primal']}

            if "eq_dual" in solution and not inverse_data['is_mip']:
                eq_dual = utilities.get_dual_values(
                    result_vec=solution['eq_dual'],
                    parse_func=utilities.extract_dual_value,
                    constraints=inverse_data[SCIP.EQ_CONSTR],
                )
                leq_dual = utilities.get_dual_values(
                    result_vec=solution['ineq_dual'],
                    parse_func=utilities.extract_dual_value,
                    constraints=inverse_data[SCIP.NEQ_CONSTR],
                )

                eq_dual.update(leq_dual)
                dual_vars = eq_dual

            return Solution(status, opt_val, primal_vars, dual_vars, attr)
        else:
            return failure_solution(status, attr)

    def solve_via_data(
            self,
            data: dict[str, Any],
            warm_start: bool,
            verbose: bool,
            solver_opts: dict[str, Any],
            solver_cache: dict | None = None,
    ) -> Solution:
        """Returns the result of the call to the solver."""
        from pyscipopt.scip import Model

        model = Model()
        model.redirectOutput()
        data, column_scale = self._scale_quad_columns(data)
        # Select quadratic formulation before _define_data converts data[s.A] to DOK.
        quad_selection = self._select_quad_obj(data)
        A, b, c, dims = self._define_data(data)
        if quad_selection is not None and quad_selection[0]:
            c = np.array(c, dtype=float, copy=True)
            for var_idx, delta_obj in quad_selection[0]:
                c[var_idx] += delta_obj
        variables = self._create_variables(model, data, c)
        has_quad_obj = self._add_quad_obj(model, variables, quad_selection)
        if warm_start:
            self._set_initial_solution(model, variables, data)
        constraints = self._add_constraints(model, variables, A, b, dims)
        is_mip = bool(data[s.BOOL_IDX] or data[s.INT_IDX])
        is_lp = not (is_mip or dims[s.SOC_DIM] or has_quad_obj)
        self._set_params(model, verbose, solver_opts, is_lp, is_mip)
        solution = self._solve(model, variables, constraints, dims, is_lp)
        if column_scale is not None and "primal" in solution:
            # User SOC constraints append auxiliary variables after the original columns.
            solution["primal"][:column_scale.size] *= column_scale

        return solution

    @staticmethod
    def _scale_quad_columns(data: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray | None]:
        """Substitute x = D z for high-curvature continuous coordinates.

        Charging the full curvature on an epigraph variable instead would
        amplify SCIP's absolute feasibility tolerance by the same factor.
        """
        P = data.get(s.P)
        if P is None or not P.nnz:
            return data, None
        curvature = 0.5 * P.diagonal()
        large = curvature > _LARGE_QUAD_COEFF
        if not large.any():
            return data, None
        large[list(data[s.BOOL_IDX] | data[s.INT_IDX])] = False
        if not large.any():
            return data, None

        scale = np.ones(curvature.size)
        scale[large] = 1.0 / np.sqrt(curvature[large])
        D = diags_array(scale, format="csc")
        scaled = data.copy()
        scaled[s.P] = D @ P @ D
        scaled[s.A] = data[s.A] @ D
        scaled[s.C] = data[s.C] * scale
        for key in (s.LOWER_BOUNDS, s.UPPER_BOUNDS, "init_value"):
            if data.get(key) is not None:
                scaled[key] = data[key] / scale
        return scaled, scale

    def _define_data(self, data: dict[str, Any]) -> tuple:
        """Define data parts from the data reference."""
        c = data[s.C]
        b = data[s.B]
        A = dok_array(data[s.A])
        # Save the dok_array.
        data[s.A] = A
        dims = dims_to_solver_dict(data[s.DIMS])
        return A, b, c, dims

    def _create_variables(self, model: ScipModel, data: dict[str, Any], c: np.ndarray) -> list:
        """Create a list of variables."""
        lb_arr = data.get(s.LOWER_BOUNDS)
        ub_arr = data.get(s.UPPER_BOUNDS)
        variables = []
        for n, obj in enumerate(c):
            var_type = get_variable_type(n=n, data=data)
            if var_type == VariableTypes.BINARY:
                var_lb, var_ub = 0, 1
            else:
                var_lb = lb_arr[n] if lb_arr is not None else None
                var_ub = ub_arr[n] if ub_arr is not None else None
            variables.append(
                model.addVar(
                    obj=obj,
                    name="x_%d" % n,
                    vtype=var_type,
                    lb=var_lb,
                    ub=var_ub,
                )
            )
        return variables

    _DENSE_FACTOR_MAX_DIM = 16

    @staticmethod
    def _epigraph_scale(raw_scale: float) -> float:
        """Keep O(1) constraints unscaled; rescale only extreme coefficients."""
        if raw_scale < 1e-2 or raw_scale > _LARGE_QUAD_COEFF:
            return raw_scale
        return 1.0

    @classmethod
    def _factor_small_dense_psd(
            cls,
            n: int,
            lr: np.ndarray,
            lc: np.ndarray,
            c_vals: np.ndarray,
    ) -> tuple[float, Any] | None:
        """Factor a small positive-definite block with dense equilibrated Cholesky.

        Falls back to ``None`` (letting the caller try ``sparse_cholesky``) if
        the block has a non-positive diagonal or is numerically singular.
        """
        A_dense = np.zeros((n, n), dtype=float)
        half_vals = 0.5 * c_vals
        A_dense[lr, lc] = half_vals
        A_dense[lc, lr] = half_vals
        diag = np.diag(A_dense)
        if not np.all(diag > 0.0):
            return None
        block_scale = cls._epigraph_scale(float(np.max(diag)))
        scale = np.sqrt(diag)
        inv_scale = 1.0 / scale
        A_scaled = A_dense * np.outer(inv_scale, inv_scale)
        A_scaled = 0.5 * (A_scaled + A_scaled.T)
        try:
            L = np.linalg.cholesky(A_scaled)
        except np.linalg.LinAlgError:
            return None
        norm_scale = scale / np.sqrt(block_scale)
        return block_scale, csr_array(L.T * norm_scale[None, :])

    @staticmethod
    def _detect_residual_soc(
            data: dict[str, Any],
            rows: np.ndarray,
            cols: np.ndarray,
            vals: np.ndarray,
    ) -> float | None:
        """Return ``0.5 * vals[0]`` if a diagonal continuous block represents residuals.

        Matches canonicalized least-squares residual costs ``0.5 * v0 * sum(r_i^2)``
        where each continuous column ``r_i`` appears exactly once in ``A``, in a
        distinct equality row that also references at least one other variable.
        """
        if rows.size < 2 or not np.all(rows == cols):
            return None
        if not (np.all(vals > 0.0) and np.allclose(vals, vals[0], rtol=1e-12, atol=0.0)):
            return None
        bool_idx = data[s.BOOL_IDX]
        int_idx = data[s.INT_IDX]
        if (bool_idx or int_idx) and any(
            int(i) in bool_idx or int(i) in int_idx for i in rows
        ):
            return None
        A = data.get(s.A)
        dims = data.get(s.DIMS)
        if A is None or dims is None:
            return None
        eq_dim = dims_to_solver_dict(dims)[s.EQ_DIM]
        if eq_dim < rows.size:
            return None
        A_csc = A if (isinstance(A, csc_array) or isspmatrix_csc(A)) else csc_array(A)
        if A_csc.nnz == 0:
            return None
        if np.any(A_csc.data == 0.0):
            A_csc = A_csc.copy()
            A_csc.eliminate_zeros()
        if np.any(A_csc.indptr[rows + 1] - A_csc.indptr[rows] != 1):
            return None
        eq_rows = A_csc.indices[A_csc.indptr[rows]]
        if np.any(eq_rows >= eq_dim) or np.unique(eq_rows).size != rows.size:
            return None
        eq_nz = A_csc.indices[A_csc.indices < eq_dim]
        row_counts = np.bincount(eq_nz, minlength=eq_dim)
        if not np.any(row_counts[eq_rows] >= 2):
            return None
        return float(0.5 * vals[0])

    @classmethod
    def _factor_psd_block(cls, A_comp: Any) -> tuple[float, Any] | None:
        """Factor ``A_comp = block_scale * (F^T F)`` with diagonal equilibration."""
        diag = A_comp.diagonal()
        if not np.all(diag > 0.0):
            return None
        block_scale = cls._epigraph_scale(float(np.max(diag)))
        scale = np.sqrt(diag)
        inv_scale = 1.0 / scale
        A_scaled = diags_array(inv_scale) @ A_comp @ diags_array(inv_scale)
        A_scaled = 0.5 * (A_scaled + A_scaled.T)
        try:
            sign, L_s, perm = sparse_cholesky(A_scaled)
        except ValueError:
            return None
        if sign > 0 and L_s.shape[1] > 0:
            norm_scale = scale / np.sqrt(block_scale)
            return block_scale, (L_s[perm, :].T @ diags_array(norm_scale)).tocsr()
        return None

    @classmethod
    def _select_quad_obj(cls, data: dict[str, Any]) -> tuple | None:
        """Partition ``data[s.P]`` into scaled direct blocks and factored SOC blocks.

        Choose the formulation from the current numerical coefficients, not
        the original expression or a cached sparsity pattern. Diagonal terms
        and connected components whose cross terms are all binary–binary stay
        direct so SCIP can exploit separability and binary linearization;
        direct components are grouped by order-of-magnitude scale and
        normalized onto their epigraph objective so tiny coefficients (e.g.
        ``1e-8``) keep ``O(1)`` quadratic constraint coefficients. Each
        connected component with a non-binary cross term is factored
        independently with diagonal equilibration so independent blocks or
        variables at different scales cannot drop small pivots.

        This is a performance heuristic, not a guarantee. If no positive
        factor is obtained for a component, its terms fall back to the direct
        form. In contrast, ``use_quad_obj=False`` constructs cones upstream,
        without passing P.

        Returns ``None`` if ``P`` has no nonzero terms, otherwise
        ``(binary_linear, direct_blocks, factored_blocks, residual_soc_blocks)``
        where:
        - ``binary_linear`` is a list of ``(var_idx, delta_obj)`` pairs for
          isolated diagonal binary terms (exact ``b_i^2 == b_i``),
        - each direct block is ``(rows, cols, vals, scale)``,
        - each factored block is ``(comp_vars, F, scale)`` with
          ``scale * (F.T @ F) == 0.5 * P_comp``, and
        - each residual SOC block is ``(var_indices, scale)`` reusing existing
          residual variables directly in a unit-coefficient SCIP SOC.
        """
        P = data.get(s.P)
        if P is None or P.nnz == 0:
            return None

        # The two triangles contribute once in total; only the diagonal
        # still needs the objective's factor of 1/2 in the direct form.
        P_sym = 0.5 * (P + P.T)
        P_coo = triu(P_sym, format="coo")
        nz = P_coo.data != 0.0
        if not np.any(nz):
            return None

        rows = P_coo.row[nz]
        cols = P_coo.col[nz]
        vals = P_coo.data[nz]

        bool_idx = data[s.BOOL_IDX]
        # Isolated diagonal binary entries satisfy b_i^2 == b_i exactly and can
        # be folded into the linear objective without an epigraph constraint.
        binary_linear: list[tuple[int, float]] = []
        if bool_idx:
            off_diag = rows != cols
            coupled_vars = set(
                np.concatenate([rows[off_diag], cols[off_diag]]).tolist()
            )
            iso_bin_mask = np.array(
                [
                    i == j and int(i) in bool_idx and int(i) not in coupled_vars
                    for i, j in zip(rows, cols)
                ],
                dtype=bool,
            )
            if np.any(iso_bin_mask):
                binary_linear = [
                    (int(i), 0.5 * float(v))
                    for i, v in zip(rows[iso_bin_mask], vals[iso_bin_mask])
                ]
                keep = ~iso_bin_mask
                if not np.any(keep):
                    return (binary_linear, [], [], [])
                rows = rows[keep]
                cols = cols[keep]
                vals = vals[keep]

        # Actual quadratic coefficients in 0.5 * x^T P x.
        coeffs = np.where(rows == cols, 0.5 * vals, vals)
        abs_coeffs = np.abs(coeffs)
        max_coeff = float(np.max(abs_coeffs))
        min_coeff = float(np.min(abs_coeffs))

        off_diag = rows != cols
        nonbinary = off_diag.copy()
        if bool_idx:
            nonbinary[off_diag] = [
                int(i) not in bool_idx or int(j) not in bool_idx
                for i, j in zip(rows[off_diag], cols[off_diag])
            ]
        # Fast path: no coupled non-binary terms and all coefficients within
        # four orders of magnitude -> a single residual SOC or direct epigraph.
        if not nonbinary.any() and max_coeff <= 1e4 * min_coeff:
            res_scale = cls._detect_residual_soc(data, rows, cols, vals)
            if res_scale is not None:
                return (binary_linear, [], [], [(rows, res_scale)])
            return (
                binary_linear,
                [(rows, cols, vals, cls._epigraph_scale(max_coeff))],
                [],
                [],
            )

        factored_blocks: list[tuple[np.ndarray, Any, float]] = []
        direct = np.ones(rows.size, dtype=bool)
        # For a diagonal objective each entry is already its own component.
        scales = abs_coeffs
        if off_diag.any():
            active = np.unique(np.concatenate([rows, cols]))
            local_rows = np.searchsorted(active, rows)
            local_cols = np.searchsorted(active, cols)
            adj = coo_array(
                (np.ones(rows.size, dtype=np.int8), (local_rows, local_cols)),
                shape=(active.size, active.size),
            )
            n_comp, labels = connected_components(adj, directed=False)
            edge_comp = labels[local_rows]
            comp_scale = np.zeros(n_comp)
            np.maximum.at(comp_scale, edge_comp, abs_coeffs)
            scales = comp_scale[edge_comp]

            # Index each component once instead of rescanning all edges and
            # variables for each block that needs a factorization.
            order = np.argsort(edge_comp, kind="stable")
            offsets = np.concatenate(([0], np.cumsum(np.bincount(edge_comp))))
            for comp_id in np.unique(edge_comp[nonbinary]):
                idx = order[offsets[comp_id]:offsets[comp_id + 1]]
                c_rows, c_cols, c_vals = rows[idx], cols[idx], vals[idx]
                comp_vars = np.unique(np.concatenate([c_rows, c_cols]))
                lr = np.searchsorted(comp_vars, c_rows)
                lc = np.searchsorted(comp_vars, c_cols)
                factored = None
                if comp_vars.size <= cls._DENSE_FACTOR_MAX_DIM:
                    factored = cls._factor_small_dense_psd(
                        comp_vars.size, lr, lc, c_vals
                    )
                if factored is None:
                    off = lr != lc
                    sym_r = np.concatenate([lr, lc[off]])
                    sym_c = np.concatenate([lc, lr[off]])
                    sym_v = 0.5 * np.concatenate([c_vals, c_vals[off]])
                    A_comp = coo_array(
                        (sym_v, (sym_r, sym_c)),
                        shape=(comp_vars.size, comp_vars.size),
                    ).tocsc()
                    factored = cls._factor_psd_block(A_comp)
                if factored is not None:
                    block_scale, F_comp = factored
                    factored_blocks.append((comp_vars, F_comp, block_scale))
                    direct[idx] = False

        direct_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        residual_soc_blocks: list[tuple[np.ndarray, float]] = []
        if not direct.any():
            return (binary_linear, direct_blocks, factored_blocks, residual_soc_blocks)
        buckets = np.floor(np.log10(scales[direct]) / 4.0)
        order = np.argsort(buckets, kind="stable")
        cuts = np.flatnonzero(np.diff(buckets[order])) + 1
        for idx in np.split(np.flatnonzero(direct)[order], cuts):
            m_rows, m_cols, m_vals = rows[idx], cols[idx], vals[idx]
            b_scale = float(np.max(scales[idx]))
            res_scale = cls._detect_residual_soc(data, m_rows, m_cols, m_vals)
            if res_scale is not None:
                residual_soc_blocks.append((m_rows, res_scale))
            else:
                direct_blocks.append(
                    (m_rows, m_cols, m_vals, cls._epigraph_scale(b_scale))
                )
        return (binary_linear, direct_blocks, factored_blocks, residual_soc_blocks)

    def _add_quad_obj(
            self,
            model: ScipModel,
            variables: list,
            selection: tuple | None,
    ) -> bool:
        """Add epigraph constraint(s) for the non-linearized quadratic terms.

        Returns True if any nonlinear constraint was added.
        """
        if selection is None:
            return False

        _, direct_blocks, factored_blocks, residual_soc_blocks = selection
        for block_idx, (rows, cols, vals, scale) in enumerate(direct_blocks):
            self._add_direct_quad_obj(
                model, variables, rows, cols, vals, scale, block_idx
            )
        for block_idx, (comp_vars, F_comp, scale) in enumerate(factored_blocks):
            self._add_factored_soc_quad_obj(
                model, variables, comp_vars, F_comp, scale, block_idx
            )
        for block_idx, (var_indices, scale) in enumerate(residual_soc_blocks):
            self._add_residual_soc_quad_obj(
                model, variables, var_indices, scale, block_idx
            )
        return bool(direct_blocks or factored_blocks or residual_soc_blocks)

    def _add_residual_soc_quad_obj(
            self,
            model: ScipModel,
            variables: list,
            var_indices: np.ndarray,
            scale: float,
            block_idx: int = 0,
    ) -> None:
        """Emit ``sum(r_i^2) <= t`` with objective ``scale * t`` reusing ``r_i``."""
        from pyscipopt.scip import quicksum

        prefix = "quad_obj" if block_idx == 0 else f"quad_obj_{block_idx}"
        t = model.addVar(
            obj=scale,
            name=f"{prefix}_res_soc_t",
            vtype=VariableTypes.CONTINUOUS,
            lb=0.0,
            ub=None,
        )
        s0 = model.addVar(
            obj=0.0,
            name=f"{prefix}_res_s0",
            vtype=VariableTypes.CONTINUOUS,
            lb=0.0,
            ub=None,
        )
        s1 = model.addVar(
            obj=0.0,
            name=f"{prefix}_res_s1",
            vtype=VariableTypes.CONTINUOUS,
            lb=None,
            ub=None,
        )
        model.addCons(s0 == 0.5 * t + 0.5)
        model.addCons(s1 == 0.5 * t - 0.5)
        lhs = s1 * s1 + quicksum(
            variables[int(i)] * variables[int(i)] for i in var_indices
        )
        model.addCons(lhs <= s0 * s0)

    def _add_direct_quad_obj(
            self,
            model: ScipModel,
            variables: list,
            rows: np.ndarray,
            cols: np.ndarray,
            vals: np.ndarray,
            scale: float = 1.0,
            block_idx: int = 0,
    ) -> None:
        """Add ``(0.5 / scale) * x^T P x <= t`` with objective ``scale * t``."""
        from pyscipopt.scip import Expr, Term

        inv_scale = 1.0 / scale
        terms = {
            Term(variables[int(i)], variables[int(j)]): (
                (0.5 * float(val) if i == j else float(val)) * inv_scale
            )
            for i, j, val in zip(rows, cols, vals)
        }
        name = "quad_obj_t" if block_idx == 0 else f"quad_obj_t_{block_idx}"
        epigraph_lb = (
            0.0 if (np.all(rows == cols) and np.all(vals >= 0.0)) else None
        )
        epigraph = model.addVar(
            obj=scale,
            name=name,
            vtype=VariableTypes.CONTINUOUS,
            lb=epigraph_lb,
            ub=None,
        )
        terms[Term(epigraph)] = -1.0
        model.addCons(Expr(terms) <= 0.0)

    def _add_factored_soc_quad_obj(
            self,
            model: ScipModel,
            variables: list,
            comp_vars: np.ndarray,
            F: Any,
            scale: float = 1.0,
            block_idx: int = 0,
    ) -> None:
        """Emit ``||F x_comp||_2^2 <= t`` with objective ``scale * t`` as a SCIP SOC."""
        from pyscipopt.scip import quicksum

        prefix = "quad_obj" if block_idx == 0 else f"quad_obj_{block_idx}"
        t = model.addVar(
            obj=scale,
            name=f"{prefix}_soc_t",
            vtype=VariableTypes.CONTINUOUS,
            lb=0.0,
            ub=None,
        )
        # s0 >= 0 and s0^2 - s1^2 = t, so ||(F x, s1)|| <= s0
        # is equivalent to ||F x||^2 <= t, including for rectangular F.
        exprs = [0.5 * t + 0.5, 0.5 * t - 0.5]
        names = [f"{prefix}_s0", f"{prefix}_s1"]
        for r in range(F.shape[0]):
            start, end = F.indptr[r], F.indptr[r + 1]
            exprs.append(
                quicksum(
                    float(val) * variables[int(comp_vars[int(col)])]
                    for col, val in zip(F.indices[start:end], F.data[start:end])
                )
            )
            names.append(f"{prefix}_y_{r}")
        _add_soc_from_exprs(model, exprs, names)

    def _set_initial_solution(
            self, model: ScipModel, variables: list, data: dict[str, Any]
    ) -> None:
        """Pass the values set on the user's variables to SCIP as a MIP start.

        Values are read from ``Variable.value`` and may be set on only some of
        the variables, so the start is registered as a *partial* solution and
        SCIP's ``completesol`` heuristic fills in the rest. ``addSol`` is used
        rather than ``trySol`` because the model is still in SCIP's problem
        creation stage, where ``trySol`` cannot be called.
        """
        init_value = data.get('init_value')
        if init_value is None:
            return
        init_value = np.asarray(init_value, dtype=float)
        known = np.flatnonzero(~np.isnan(init_value))
        if known.size == 0:
            return
        solution = model.createPartialSol()
        for idx in known:
            model.setSolVal(solution, variables[idx], init_value[idx])
        model.addSol(solution)

    def _add_constraints(
            self,
            model: ScipModel,
            variables: list,
            A: dok_array,
            b: np.ndarray,
            dims: dict[str, int | list],
    ) -> list:
        """Create a list of constraints."""

        # Equal constraints
        equal_constraints = self.add_model_lin_constr(
            model=model,
            variables=variables,
            rows=range(dims[s.EQ_DIM]),
            ctype=ConstraintTypes.EQUAL,
            A=A,
            b=b,
        )

        # Less than or equal constraints
        leq_start = dims[s.EQ_DIM]
        leq_end = dims[s.EQ_DIM] + dims[s.LEQ_DIM]
        inequal_constraints = self.add_model_lin_constr(
            model=model,
            variables=variables,
            rows=range(leq_start, leq_end),
            ctype=ConstraintTypes.LESS_THAN_OR_EQUAL,
            A=A,
            b=b,
        )

        # Second Order Cone constraints
        soc_start = leq_end
        soc_constrs = []
        new_leq_constrs = []
        for constr_len in dims[s.SOC_DIM]:
            soc_end = soc_start + constr_len
            soc_constr, new_leq, new_vars = self.add_model_soc_constr(
                model=model,
                variables=variables,
                rows=range(soc_start, soc_end),
                A=A,
                b=b,
            )
            soc_constrs.append(soc_constr)
            new_leq_constrs += new_leq
            variables += new_vars
            soc_start += constr_len

        return equal_constraints + inequal_constraints + new_leq_constrs + soc_constrs

    def _set_params(
            self,
            model: ScipModel,
            verbose: bool,
            solver_opts: dict | None,
            is_lp: bool,
            is_mip: bool,
    ) -> None:
        """Set model solve parameters."""
        from pyscipopt import SCIP_PARAMSETTING

        # Set model verbosity
        hide_output = not verbose
        model.hideOutput(hide_output)

        if not (is_lp or is_mip):
            # CVXPY conic problems have convex relaxations; SCIP's nonconvex
            # multistart heuristic adds redundant IPOPT solves on top of subnlp.
            try:
                model.setParam("heuristics/multistart/freq", -1)
            except KeyError:
                pass

        # Copy caller dict so CVXPY-only keys are not mutated out of it.
        opts = dict(solver_opts) if solver_opts else {}
        opts.pop("use_quad_obj", None)

        # General kwarg params
        scip_params = opts.pop("scip_params", {})
        if opts:
            try:
                model.setParams(opts)
            except KeyError as e:
                raise KeyError(
                    "One or more solver params in {} are not valid: {}".format(
                        list(opts.keys()),
                        e,
                    )
                )

        # Scip specific params
        if scip_params:
            try:
                model.setParams(scip_params)
            except KeyError as e:
                raise KeyError(
                    "One or more scip params in {} are not valid: {}".format(
                        list(scip_params.keys()),
                        e,
                    )
                )

        if is_lp:
            # These settings are needed  to allow the dual to be calculated
            model.setPresolve(SCIP_PARAMSETTING.OFF)
            model.setHeuristics(SCIP_PARAMSETTING.OFF)
            model.disablePropagation()

    def _solve(
            self,
            model: ScipModel,
            variables: list,
            constraints: list,
            dims: dict[str, int | list],
            is_lp: bool,
    ) -> dict[str, Any]:
        """Solve and return a solution if one exists."""

        try:
            model.optimize()
        except Exception as e:
            log.warning("Error encountered when optimising %s: %s", model, e)

        solution = {
            s.SOLVE_TIME: model.getSolvingTime(),
            s.NUM_ITERS: model.getNLPIterations(),
            "scip_status": model.getStatus(),
            "model": model,
        }

        if max(model.getNSols(), model.getNCountedSols()) > 0:
            sol = model.getBestSol()
            solution["primal"] = np.array([sol[v] for v in variables])

            # HACK can't get objective value directly if stopped due to time limit.
            if model.getStatus() == 'timelimit':
                # the solution value is not actually necessary
                # since CVXPY calculates it by evaluating the objective
                # at the solution.
                solution["value"] = np.nan
            else:
                solution["value"] = model.getObjVal()

            if is_lp:
                # Not the following code calculating the dual values does not
                # always return the correct values, see tests `test_scip_lp_2`
                # and `test_scip_socp_1`.
                vals = []

                # Get linear duals. Preserve row alignment for empty rows
                # (stored as None) so EQ_DUAL / INEQ_DUAL match EQ_DIM / LEQ_DIM.
                for lc in constraints:
                    if lc is None:
                        vals.append(0.0)
                    elif lc.isLinear():
                        dual = model.getDualsolLinear(lc)
                        vals.append(dual)

                solution["y"] = -np.array(vals)
                solution[s.EQ_DUAL] = solution["y"][0:dims[s.EQ_DIM]]
                solution[s.INEQ_DUAL] = solution["y"][dims[s.EQ_DIM]:]

        solution["status"] = STATUS_MAP[model.getStatus()]
        if solution["status"] == s.SOLVER_ERROR and model.getNCountedSols() > 0:
            solution["status"] = s.OPTIMAL_INACCURATE

        if model.getStatus() == 'timelimit' \
                and model.getNCountedSols() == 0 \
                and model.getNSols() == 0:
            solution["status"] = s.SOLVER_ERROR

        if model.getStatus() == 'timelimit' \
                and (model.getNSols() > 0 \
                or model.getNCountedSols() > 0):
            solution["status"] = s.OPTIMAL_INACCURATE

        return solution

    def add_model_lin_constr(
        self,
        model: ScipModel,
        variables: list,
        rows: Iterator,
        ctype: str,
        A: dok_array,
        b: np.ndarray,
    ) -> list:
        """Adds EQ/LEQ constraints to the model using the data from mat and vec.

        Return list contains constraints.
        """
        from pyscipopt.scip import quicksum

        constraints = []
        expr_list = {i: [] for i in rows}
        for (i, j), c in A.items():
            v = variables[j]
            try:
                expr_list[i].append((c, v))
            except Exception:
                pass

        for i in rows:
            # Ignore empty constraints.
            if expr_list[i]:
                expression = quicksum(coeff * var for coeff, var in expr_list[i])
                constraint = model.addCons(
                    (expression == b[i])
                    if ctype == ConstraintTypes.EQUAL
                    else (expression <= b[i])
                )
                constraints.append(constraint)
            else:
                constraints.append(None)

        return constraints

    def add_model_soc_constr(
        self,
        model: ScipModel,
        variables: list,
        rows: Iterator,
        A: dok_array,
        b: np.ndarray,
    ) -> tuple:
        """Adds SOC constraint to the model using the data from mat and vec.

        Return tuple contains (QConstr, list of Constr, and list of variables).
        """
        from pyscipopt.scip import quicksum

        # Assume first expression (i.e. t) is nonzero.
        expr_list = {i: [] for i in rows}
        for (i, j), c in A.items():
            v = variables[j]
            try:
                expr_list[i].append((c, v))
            except Exception:
                pass

        lin_expr_list = [
            b[i] - quicksum(coeff * var for coeff, var in expr_list[i])
            for i in rows
        ]
        return _add_soc_from_exprs(model, lin_expr_list, ["soc_t_%d" % i for i in rows])

    def cite(self, data):
        """Returns bibtex citation for the solver.

        Parameters
        ----------
        data : dict
            Data generated via an apply call.
        """
        return CITATION_DICT["SCIP"]


def _add_soc_from_exprs(
    model: ScipModel,
    exprs: list,
    var_names: list[str],
) -> tuple:
    """Bind affine expressions to auxiliary variables and add ``sum(v[1:]^2) <= v[0]^2``."""
    from pyscipopt.scip import quicksum

    soc_vars = [
        model.addVar(
            obj=0.0,
            name=name,
            vtype=VariableTypes.CONTINUOUS,
            lb=0.0 if idx == 0 else None,
            ub=None,
        )
        for idx, name in enumerate(var_names)
    ]
    lin_constrs = [
        model.addCons(var == expr)
        for var, expr in zip(soc_vars, exprs)
    ]
    soc_constr = model.addCons(
        quicksum(var * var for var in soc_vars[1:]) <= soc_vars[0] * soc_vars[0]
    )
    return soc_constr, lin_constrs, soc_vars

def get_variable_type(n: int, data: dict[str, Any]) -> str:
    """Given an index n, and a set of data,
    return the type of a variable with the same index."""
    if n in data[s.BOOL_IDX]:
        return VariableTypes.BINARY
    elif n in data[s.INT_IDX]:
        return VariableTypes.INTEGER
    return VariableTypes.CONTINUOUS
