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

_LARGE_QUAD_COEFF = 1e3
_SMALL_QUAD_COEFF = 1e-8
_MIN_EPIGRAPH_SCALE = 1e-8
_SMALL_EPIGRAPH_THRESHOLD = 1e-2
_BINARY_SOC_OFF_DIAG_RATIO = 4.0
_DENSE_FACTOR_MAX_DIM = 16
_MIN_SCALED_A_ENTRY = 1e-7
_MAX_SCALED_A_ENTRY = 1e7
_MAX_SCALED_BOUND = 1e14
_MIN_SCALED_SPAN = 1e-2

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
        """Substitute x = D z for continuous coordinates with extreme curvature.

        Rescaling continuous columns with very large (> 1e3) or tiny (< 1e-8)
        quadratic coefficients keeps quadratic constraints well-conditioned and
        ensures epigraph objectives stay in [1e-8, 1.0] (neither amplifying
        SCIP's feasibility tolerance nor dropping below SCIP's 1e-9 epsilon).
        """
        P = data.get(s.P)
        if P is None or not P.nnz:
            return data, None
        curvature = 0.5 * P.diagonal()
        extreme = (curvature > _LARGE_QUAD_COEFF) | (
            (curvature > 0.0) & (curvature < _SMALL_QUAD_COEFF)
        )
        if not extreme.any():
            return data, None
        discrete = data[s.BOOL_IDX] | data[s.INT_IDX]
        if discrete:
            extreme[list(discrete)] = False
        if not extreme.any():
            return data, None

        scale = np.ones(curvature.size)
        scale[extreme] = 1.0 / np.sqrt(curvature[extreme])

        A = data[s.A]
        A_csc = A if (isinstance(A, csc_array) or isspmatrix_csc(A)) else csc_array(A)

        # Propagate scale across 2-variable equalities (e.g. lifted r == x from
        # square(x[i]) or sum_squares) so SCIP presolve eliminating r does not
        # restore the unscaled curvature onto x.
        eq_dim = dims_to_solver_dict(data[s.DIMS])[s.EQ_DIM]
        if eq_dim > 0 and A_csc.nnz > 0:
            A_eq = A_csc[:eq_dim, :].tocsr()
            for r in range(eq_dim):
                start, end = A_eq.indptr[r], A_eq.indptr[r + 1]
                if end - start != 2:
                    continue
                j0, j1 = int(A_eq.indices[start]), int(A_eq.indices[start + 1])
                if j0 in discrete or j1 in discrete:
                    continue
                a0 = abs(float(A_eq.data[start]))
                a1 = abs(float(A_eq.data[start + 1]))
                if a0 == 0.0 or a1 == 0.0:
                    continue
                if extreme[j0] and not extreme[j1] and scale[j1] == 1.0:
                    scale[j1] = (a0 * scale[j0]) / a1
                elif extreme[j1] and not extreme[j0] and scale[j0] == 1.0:
                    scale[j0] = (a1 * scale[j1]) / a0

        c_vec = data[s.C]
        lb_arr = data.get(s.LOWER_BOUNDS)
        ub_arr = data.get(s.UPPER_BOUNDS)
        for j in np.flatnonzero(scale != 1.0):
            sj = float(scale[j])
            if sj < 1.0:
                if A_csc.nnz > 0:
                    col_data = np.abs(A_csc.data[A_csc.indptr[j]:A_csc.indptr[j + 1]])
                    col_nz = col_data[col_data > 0.0]
                    if col_nz.size:
                        a_min = float(np.min(col_nz))
                        if a_min >= _MIN_SCALED_A_ENTRY and a_min * sj < _MIN_SCALED_A_ENTRY:
                            sj = min(1.0, _MIN_SCALED_A_ENTRY / a_min)
                for arr in (lb_arr, ub_arr):
                    if arr is not None:
                        bval = abs(float(arr[j]))
                        if np.isfinite(bval) and bval > 0.0 and bval / sj > _MAX_SCALED_BOUND:
                            sj = min(1.0, max(sj, bval / _MAX_SCALED_BOUND))
            else:
                if A_csc.nnz > 0:
                    col_data = np.abs(A_csc.data[A_csc.indptr[j]:A_csc.indptr[j + 1]])
                    col_nz = col_data[col_data > 0.0]
                    if col_nz.size:
                        a_max = float(np.max(col_nz))
                        if a_max <= _MAX_SCALED_A_ENTRY and a_max * sj > _MAX_SCALED_A_ENTRY:
                            sj = max(1.0, _MAX_SCALED_A_ENTRY / a_max)
                cj = abs(float(c_vec[j]))
                if 0.0 < cj <= _MAX_SCALED_A_ENTRY and cj * sj > _MAX_SCALED_A_ENTRY:
                    sj = max(1.0, _MAX_SCALED_A_ENTRY / cj)
                if lb_arr is not None and ub_arr is not None:
                    lbj, ubj = float(lb_arr[j]), float(ub_arr[j])
                    if np.isfinite(lbj) and np.isfinite(ubj):
                        span = ubj - lbj
                        if span >= _MIN_SCALED_SPAN and span / sj < _MIN_SCALED_SPAN:
                            sj = max(1.0, span / _MIN_SCALED_SPAN)
            scale[j] = sj

        if np.all(scale == 1.0):
            return data, None

        D = diags_array(scale, format="csc")
        scaled = data.copy()
        scaled[s.P] = D @ P @ D
        scaled[s.A] = A_csc @ D
        scaled[s.C] = c_vec * scale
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

    @staticmethod
    def _small_epigraph_scale(raw_scale: float) -> float:
        """Scale small [1e-8, 1e-2) blocks onto the epigraph objective; keep others at 1.0."""
        if _MIN_EPIGRAPH_SCALE <= raw_scale < _SMALL_EPIGRAPH_THRESHOLD:
            return raw_scale
        return 1.0

    @classmethod
    def _factor_psd_block(cls, A_comp: Any) -> tuple[float, Any] | None:
        """Factor ``A_comp = block_scale * (F^T F)`` with diagonal equilibration."""
        diag = A_comp.diagonal()
        if not np.all(diag > 0.0):
            return None
        block_scale = cls._small_epigraph_scale(float(np.max(diag)))
        scale = np.sqrt(diag)
        inv_scale = 1.0 / scale
        norm_scale = scale / np.sqrt(block_scale)
        if A_comp.shape[0] <= _DENSE_FACTOR_MAX_DIM:
            A_dense = A_comp.toarray() * np.outer(inv_scale, inv_scale)
            A_dense = 0.5 * (A_dense + A_dense.T)
            try:
                L = np.linalg.cholesky(A_dense)
                return block_scale, csr_array(L.T * norm_scale[None, :])
            except np.linalg.LinAlgError:
                pass
        A_scaled = diags_array(inv_scale) @ A_comp @ diags_array(inv_scale)
        A_scaled = 0.5 * (A_scaled + A_scaled.T)
        try:
            sign, L_s, perm = sparse_cholesky(A_scaled)
        except (ValueError, np.linalg.LinAlgError):
            return None
        if sign > 0 and L_s.shape[1] > 0:
            return block_scale, (L_s[perm, :].T @ diags_array(norm_scale)).tocsr()
        return None

    @classmethod
    def _select_quad_obj(cls, data: dict[str, Any]) -> tuple | None:
        """Partition ``data[s.P]`` into linear binary terms, direct blocks, and factored SOCs.

        Choose the formulation from the current numerical coefficients, not
        the original expression or a cached sparsity pattern. Isolated diagonal
        binary terms fold into linear costs via ``b_i^2 == b_i``. Remaining
        diagonal terms and sparse or diagonally dominant binary–binary
        components stay in direct quadratic epigraphs (at most two: normal and
        small ``[1e-8, 1e-2)``); connected components with non-binary cross
        terms, or strongly coupled binary components whose off-diagonal mass
        exceeds ``4 * diag_mass``, are factored independently into SOC
        epigraphs with diagonal equilibration.

        This is a performance heuristic, not a guarantee. If no positive
        factor is obtained for a component, its terms fall back to the direct
        form. In contrast, ``use_quad_obj=False`` constructs cones upstream,
        without passing P.

        Returns ``None`` if ``P`` has no nonzero terms, otherwise
        ``(binary_linear, direct_blocks, factored_blocks)`` where:
        - ``binary_linear`` is a list of ``(var_idx, delta_obj)`` pairs for
          isolated diagonal binary terms (exact ``b_i^2 == b_i``),
        - each direct block is ``(rows, cols, vals, scale)`` with
          ``scale`` in ``[1e-8, 1.0]``, and
        - each factored block is ``(comp_vars, F, scale)`` with
          ``scale * (F.T @ F) == 0.5 * P_comp`` and ``scale`` in ``[1e-8, 1.0]``.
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
                    return (binary_linear, [], [])
                rows = rows[keep]
                cols = cols[keep]
                vals = vals[keep]

        abs_coeffs = np.abs(np.where(rows == cols, 0.5 * vals, vals))
        off_diag = rows != cols
        factored_blocks: list[tuple[np.ndarray, Any, float]] = []
        direct = np.ones(rows.size, dtype=bool)
        edge_scale = abs_coeffs

        if off_diag.any():
            nonbinary = off_diag.copy()
            if bool_idx:
                nonbinary[off_diag] = [
                    int(i) not in bool_idx or int(j) not in bool_idx
                    for i, j in zip(rows[off_diag], cols[off_diag])
                ]
            active = np.unique(np.concatenate([rows, cols]))
            local_rows = np.searchsorted(active, rows)
            local_cols = np.searchsorted(active, cols)
            adj = coo_array(
                (np.ones(rows.size, dtype=np.int8), (local_rows, local_cols)),
                shape=(active.size, active.size),
            )
            n_comp, labels = connected_components(adj, directed=False)
            edge_comp = labels[local_rows]
            comp_max = np.zeros(n_comp)
            np.maximum.at(comp_max, edge_comp, abs_coeffs)
            edge_scale = comp_max[edge_comp]

            order = np.argsort(edge_comp, kind="stable")
            offsets = np.concatenate(([0], np.cumsum(np.bincount(edge_comp))))
            has_nonbin = np.zeros(n_comp, dtype=bool)
            has_nonbin[edge_comp[nonbinary]] = True

            for comp_id in range(n_comp):
                idx = order[offsets[comp_id]:offsets[comp_id + 1]]
                c_rows, c_cols, c_vals = rows[idx], cols[idx], vals[idx]
                c_off = c_rows != c_cols
                if not c_off.any():
                    continue
                if not has_nonbin[comp_id]:
                    diag_mass = float(np.sum(c_vals[~c_off]))
                    off_mass = float(2.0 * np.sum(np.abs(c_vals[c_off])))
                    if not (
                        diag_mass > 0.0
                        and off_mass > _BINARY_SOC_OFF_DIAG_RATIO * diag_mass
                    ):
                        continue
                comp_vars = np.unique(np.concatenate([c_rows, c_cols]))
                lr = np.searchsorted(comp_vars, c_rows)
                lc = np.searchsorted(comp_vars, c_cols)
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
        if direct.any():
            d_rows, d_cols, d_vals = rows[direct], cols[direct], vals[direct]
            d_scales = edge_scale[direct]
            small = (d_scales >= _MIN_EPIGRAPH_SCALE) & (
                d_scales < _SMALL_EPIGRAPH_THRESHOLD
            )
            if small.any() and not small.all():
                for mask in (~small, small):
                    b_scale = cls._small_epigraph_scale(float(np.max(d_scales[mask])))
                    direct_blocks.append(
                        (d_rows[mask], d_cols[mask], d_vals[mask], b_scale)
                    )
            else:
                b_scale = cls._small_epigraph_scale(float(np.max(d_scales)))
                direct_blocks.append((d_rows, d_cols, d_vals, b_scale))
        return (binary_linear, direct_blocks, factored_blocks)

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

        _, direct_blocks, factored_blocks = selection
        for block_idx, (rows, cols, vals, scale) in enumerate(direct_blocks):
            self._add_direct_quad_obj(
                model, variables, rows, cols, vals, scale, block_idx
            )
        for block_idx, (comp_vars, F_comp, scale) in enumerate(factored_blocks):
            self._add_factored_soc_quad_obj(
                model, variables, comp_vars, F_comp, scale, block_idx
            )
        return bool(direct_blocks or factored_blocks)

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
