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
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_array

import cvxpy.settings as s
from cvxpy import Zero
from cvxpy.constraints import NonNeg
from cvxpy.reductions.dcp2cone.cone_matrix_stuffing import ConeProg
from cvxpy.reductions.solution import Solution, failure_solution
from cvxpy.reductions.solvers import utilities
from cvxpy.reductions.solvers.conic_solvers.conic_solver import ConicSolver
from cvxpy.utilities.citations import CITATION_DICT
from cvxpy.utilities.linalg import is_diagonal, sparse_cholesky
from cvxpy.utilities.versioning import Version
from cvxpy.utilities.warn import warn

log = logging.getLogger(__name__)


class PDLP(ConicSolver):
    """An interface to PDLP via OR-Tools."""

    SUPPORTED_CONSTRAINTS = ConicSolver.SUPPORTED_CONSTRAINTS
    BOUNDED_VARIABLES = True
    REQUIRED_MODULES = ("ortools",)

    # The key that maps to the pdlp.QuadraticProgram in the data returned by
    # apply().
    PDLP_MODEL = "pdlp_model"

    def name(self) -> str:
        """The name of the solver."""
        return 'PDLP'

    def import_solver(self) -> None:
        """Imports the solver."""
        import ortools  # noqa F401
        if Version(ortools.__version__) < Version('9.7.0'):
            raise RuntimeError(f'Version of ortools ({ortools.__version__}) '
                               f'is too old. Expected >= 9.7.0.')
        if Version(ortools.__version__) >= Version('9.16.0'):
            warn(
                f'Unrecognized version of ortools ({ortools.__version__}). '
                'Version support has been tested up to 9.15.x. '
                'Newer versions may work but are not officially supported. '
                'Please open a feature request on cvxpy if you encounter issues.'
            )

    def supports_quad_obj(self) -> bool:
        """PDLP supports quadratic objectives via diagonal reformulation."""
        return True

    @staticmethod
    def _decompose_quad_obj(P) -> tuple[np.ndarray | None, sp.csr_array | None]:
        """Decompose ``1/2 x^T P x`` for PDLP's diagonal objective interface.

        Returns ``(diag, aux_factor)``:
        - If ``P`` is zero, returns ``(None, None)``.
        - If ``P`` is diagonal, returns ``(diag, None)`` with no auxiliary variables.
        - Otherwise factors ``P = R^T R`` via ``sparse_cholesky`` and returns
          ``(None, R)`` so ``1/2 x^T P x = 1/2 ||y||_2^2`` with ``R x - y = 0``.
        """
        if P is None or P.nnz == 0:
            return None, None
        if is_diagonal(P):
            diag = np.asarray(P.diagonal(), dtype=float)
            if np.any(diag < -s.CHOL_ZERO_PIVOT_TOL):
                raise ValueError("Objective matrix is not positive semidefinite.")
            diag = np.maximum(diag, 0.0)
            if not np.any(diag > 0):
                return None, None
            return diag, None
        P_sym = 0.5 * (P + P.T)
        sign, L, perm = sparse_cholesky(P_sym)
        if sign < 0:
            raise ValueError("Objective matrix is not positive semidefinite.")
        if L.shape[1] == 0:
            return None, None
        R = L[perm, :].T.tocsr()
        return None, R

    def apply(self, problem: ConeProg) -> tuple[dict, dict]:
        """Returns a new problem and data for inverting the new solution."""
        from ortools.pdlp.python import pdlp

        # Create data and inv_data objects
        data = {}
        inv_data = {self.VAR_ID: problem.x.id}
        data[s.PARAM_PROB] = problem
        data[self.DIMS] = problem.cone_dims

        constr_map = problem.constr_map
        inv_data["constraints"] = constr_map[Zero] + constr_map[NonNeg]

        # Min 1/2 x'Px + c'x + d such that Ax + b = s, s \in cones.
        P = None
        if problem.has_quad_obj:
            P, c, d, A, b = problem.apply_parameters(quad_obj=True)
        else:
            c, d, A, b = problem.apply_parameters()
        A = csr_array(A)
        n_vars = c.size
        n_orig_constraints = A.shape[0]
        inv_data["n_vars"] = n_vars
        inv_data["n_orig_constraints"] = n_orig_constraints

        lower_bounds = (
            problem.lower_bounds if problem.lower_bounds is not None
            else np.full_like(c, -np.inf)
        )
        upper_bounds = (
            problem.upper_bounds if problem.upper_bounds is not None
            else np.full_like(c, np.inf)
        )

        constraint_lower_bounds = np.full_like(b, -np.inf)
        constraint_upper_bounds = np.full_like(b, np.inf)
        # Ax + b = 0
        num_eq = problem.cone_dims.zero
        constraint_lower_bounds[:num_eq] = -b[:num_eq]
        constraint_upper_bounds[:num_eq] = -b[:num_eq]
        # Ax + b >= 0
        constraint_lower_bounds[num_eq:] = -b[num_eq:]

        diag_obj, aux_factor = self._decompose_quad_obj(P)
        has_quad_obj = False
        if aux_factor is not None:
            k = aux_factor.shape[0]
            c = np.concatenate([c, np.zeros(k, dtype=c.dtype)])
            lower_bounds = np.concatenate([lower_bounds, np.full(k, -np.inf)])
            upper_bounds = np.concatenate([upper_bounds, np.full(k, np.inf)])
            # Append equality constraints R x - y = 0 for auxiliary variables y.
            A_top = sp.hstack([A, sp.csr_array((n_orig_constraints, k))], format='csr')
            A_bot = sp.hstack([aux_factor, -sp.eye_array(k, format='csr')], format='csr')
            A = sp.vstack([A_top, A_bot], format='csr')
            constraint_lower_bounds = np.concatenate([constraint_lower_bounds, np.zeros(k)])
            constraint_upper_bounds = np.concatenate([constraint_upper_bounds, np.zeros(k)])
            diag_obj = np.concatenate([np.zeros(n_vars), np.ones(k)])
            has_quad_obj = True
        elif diag_obj is not None:
            has_quad_obj = True

        data["num_constraints"], data["num_vars"] = A.shape
        data["has_quad_obj"] = has_quad_obj

        model = pdlp.QuadraticProgram()
        model.objective_offset = d.item() if isinstance(d, np.ndarray) else d
        model.objective_vector = c
        if diag_obj is not None:
            model.set_objective_matrix_diagonal(diag_obj)
        model.variable_lower_bounds = lower_bounds
        model.variable_upper_bounds = upper_bounds

        model.constraint_matrix = A
        model.constraint_lower_bounds = constraint_lower_bounds
        model.constraint_upper_bounds = constraint_upper_bounds

        data[self.PDLP_MODEL] = model
        # stores data in addition to the model
        data['lb'] = problem.lower_bounds
        data['ub'] = problem.upper_bounds
        data['l'] = constraint_lower_bounds
        data['u'] = constraint_upper_bounds
        data['A'], data['c'] = A, c
        return data, inv_data

    def invert(self, solution: dict[str, Any],
               inverse_data: dict[str, Any]) -> Solution:
        """Returns the solution to the original problem."""
        status = solution["status"]

        if status in s.SOLUTION_PRESENT:
            n_vars = inverse_data["n_vars"]
            n_orig_constraints = inverse_data["n_orig_constraints"]
            primal_vars = {
                inverse_data[self.VAR_ID]: solution["primal"][:n_vars]
            }
            dual_vars = utilities.get_dual_values(
                result_vec=solution["dual"][:n_orig_constraints],
                parse_func=utilities.extract_dual_value,
                constraints=inverse_data["constraints"],
            )
            return Solution(status, solution["value"], primal_vars, dual_vars,
                            {})
        else:
            return failure_solution(status)

    def solve_via_data(
            self,
            data: dict[str, Any],
            warm_start: bool,
            verbose: bool,
            solver_opts: dict[str, Any],
            solver_cache: dict | None = None,
    ) -> Solution:
        """Returns the result of the call to the solver."""
        from ortools.pdlp import solvers_pb2
        from ortools.pdlp.python import pdlp

        parameters = solvers_pb2.PrimalDualHybridGradientParams()
        parameters.verbosity_level = 3 if verbose else 0
        # CVXPY reductions can leave a messy problem (e.g., no variable
        # bounds), so we turn on presolving by default for LPs (GLOP presolve
        # is unsupported for QPs).
        parameters.presolve_options.use_glop = not data.get("has_quad_obj", False)
        if "parameters_proto" in solver_opts:
            proto = solver_opts["parameters_proto"]
            if not isinstance(proto, solvers_pb2.PrimalDualHybridGradientParams):
                log.error("parameters_proto must be a PrimalDualHybridGradientParams")
                return {"status": s.SOLVER_ERROR}
            parameters.MergeFrom(proto)
        if "time_limit_sec" in solver_opts:
            limit = float(solver_opts["time_limit_sec"])
            parameters.termination_criteria.time_sec_limit = limit

        result = pdlp.primal_dual_hybrid_gradient(data[self.PDLP_MODEL],
                                                  parameters)
        solution = {}
        solution["primal"] = result.primal_solution
        solution["dual"] = result.dual_solution
        solution["status"] = self._status_map(result.solve_log)

        convergence_info = self._get_convergence_info(
            result.solve_log.solution_stats,
            result.solve_log.solution_type
        )
        if convergence_info is not None:
            solution["value"] = convergence_info.primal_objective
        else:
            solution["value"] = -np.inf

        return solution

    @staticmethod
    def _get_convergence_info(stats, candidate_type):
        for convergence_info in stats.convergence_information:
            if convergence_info.candidate_type == candidate_type:
                return convergence_info
        return None

    def _status_map(self, solve_log):
        from ortools.pdlp import solve_log_pb2
        TerminationReason = solve_log_pb2.TerminationReason
        status = solve_log.termination_reason
        if status == TerminationReason.TERMINATION_REASON_OPTIMAL:
            return s.OPTIMAL
        elif status == TerminationReason.TERMINATION_REASON_PRIMAL_INFEASIBLE:
            return s.INFEASIBLE
        elif status == TerminationReason.TERMINATION_REASON_DUAL_INFEASIBLE:
            # Not technically correct, but this seems to be the convention.
            return s.UNBOUNDED
        elif status == TerminationReason.TERMINATION_REASON_TIME_LIMIT:
            return s.USER_LIMIT
        elif status == TerminationReason.TERMINATION_REASON_ITERATION_LIMIT:
            return s.USER_LIMIT
        elif status == TerminationReason.TERMINATION_REASON_KKT_MATRIX_PASS_LIMIT:
            return s.USER_LIMIT
        elif status == TerminationReason.TERMINATION_REASON_NUMERICAL_ERROR:
            log.warning('PDLP reported a numerical error.')
            return s.USER_LIMIT
        elif status == TerminationReason.TERMINATION_REASON_INVALID_PROBLEM:
            log.error('Invalid problem: %s', solve_log.termination_string)
            return s.SOLVER_ERROR
        elif status == TerminationReason.TERMINATION_REASON_INVALID_PARAMETER:
            log.error('Invalid parameter: %s', solve_log.termination_string)
            return s.SOLVER_ERROR
        elif status == TerminationReason.TERMINATION_REASON_PRIMAL_OR_DUAL_INFEASIBLE:
            return s.INFEASIBLE_OR_UNBOUNDED
        else:
            log.error("Unexpected status: %s Message: %s",
                      TerminationReason.Name(status),
                      solve_log.termination_string)
            return s.SOLVER_ERROR

    def cite(self, data):
        """Returns bibtex citation for the solver.

        Parameters
        ----------
        data : dict
            Data generated via an apply call.
        """
        return CITATION_DICT["PDLP"]
