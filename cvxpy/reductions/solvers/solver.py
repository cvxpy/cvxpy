"""
Copyright 2017 Robin Verschueren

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

import abc
import importlib.machinery
import importlib.util
from typing import Literal

from cvxpy import settings as s
from cvxpy.reductions.cone2cone.approx import APPROX_CONE_CONVERSIONS
from cvxpy.reductions.cone2cone.exact import EXACT_CONE_CONVERSIONS
from cvxpy.reductions.reduction import Reduction
from cvxpy.reductions.solvers.solver_inverse_data import SolverInverseData


def _reachable_cones(supported, conversion_maps) -> set[type]:
    """Return cones in *supported* or able to reach it via *conversion_maps*."""
    reachable: set[type] = set(supported)
    changed = True
    while changed:
        changed = False
        for conversions in conversion_maps:
            for src, tgts in conversions.items():
                if src not in reachable and tgts <= reachable:
                    reachable.add(src)
                    changed = True
    return reachable


def expand_cones(
    cones: set[type],
    supported: frozenset[type],
) -> tuple[set[type], list[tuple[Literal["exact", "approx"], set[type]]]]:
    """Expand unsupported cones via exact and approximate conversions to a fixed point.

    Parameters
    ----------
    cones : set[type]
        Mutable set of cone constraint types (modified in place).
    supported : frozenset[type]
        Cones the target solver natively supports.

    Returns
    -------
    (cones, steps) where *cones* is the (mutated) input set and *steps* is an
    ordered list of ``(kind, targets)`` pairs with ``kind`` in
    ``("exact", "approx")`` and ``targets`` the cones expanded in that step.
    """
    if cones <= supported:
        return cones, []

    exact_reachable = _reachable_cones(supported, (EXACT_CONE_CONVERSIONS,))
    reachable = _reachable_cones(
        supported, (EXACT_CONE_CONVERSIONS, APPROX_CONE_CONVERSIONS)
    )

    steps: list[tuple[Literal["exact", "approx"], set[type]]] = []
    while True:
        # Approximate unsupported cones that cannot reach *supported* via
        # exact conversions alone. Running this before exact conversions avoids
        # running ExactCone2Cone twice when an approximation emits a cone that
        # still needs an exact conversion (e.g. OpRelEntrConeQuad -> PSD -> SvecPSD).
        approx_targets = {
            co for co in (cones - exact_reachable)
            if co in APPROX_CONE_CONVERSIONS
            and APPROX_CONE_CONVERSIONS[co] <= reachable
        }
        if approx_targets:
            for co in approx_targets:
                cones.discard(co)
                cones.update(APPROX_CONE_CONVERSIONS[co])
            steps.append(("approx", approx_targets))

        # Exhaust consecutive exact conversions into one ExactCone2Cone step
        # (ExactCone2Cone converts transitively within a single apply()).
        exact_targets: set[type] = set()
        while True:
            new_exact = {
                co for co in (cones - supported)
                if co in EXACT_CONE_CONVERSIONS
                and EXACT_CONE_CONVERSIONS[co] <= reachable
            }
            if not new_exact:
                break
            exact_targets |= new_exact
            for co in new_exact:
                cones.discard(co)
                cones.update(EXACT_CONE_CONVERSIONS[co])
        if exact_targets:
            steps.append(("exact", exact_targets))

        if not approx_targets and not exact_targets:
            break

    return cones, steps


def _is_namespace_package(spec) -> bool:
    """Whether *spec* is a bare directory with no ``__init__.py``.

    Such a directory on ``sys.path`` (e.g. MOSEK's default license folder ``~/mosek``
    when Python runs from the home directory) imports as an empty namespace package,
    so it must not count as the solver being installed. ``find_spec`` marks a
    namespace package with no origin and the directories it found, so this reads
    the spec only and does not touch the filesystem.
    """
    return spec.origin is None and bool(spec.submodule_search_locations)


def module_spec_available(module: str) -> bool | None:
    """Return whether *module* can be imported without executing it.

    ``None`` means the top-level package exists, but a dotted component could
    not be decided by the path-based finder alone. That is ambiguous for
    non-path import hooks, so callers should fall back to importing.
    """
    parts = module.split(".")
    spec = importlib.util.find_spec(parts[0])
    if spec is None:
        return False
    if len(parts) == 1:
        return not _is_namespace_package(spec)

    search_path = spec.submodule_search_locations
    qualified_name = parts[0]
    for part in parts[1:]:
        if search_path is None:
            return None
        qualified_name = f"{qualified_name}.{part}"
        spec = importlib.machinery.PathFinder.find_spec(qualified_name, search_path)
        if spec is None:
            return None
        if qualified_name != module:
            search_path = spec.submodule_search_locations
    return True


class Solver(Reduction):
    """Generic interface for a solver that uses reduction semantics
    """

    DIMS = "dims"
    # ^ The key that maps to "ConeDims" in the data returned by apply().
    #
    #   There are separate ConeDims classes for cone programs vs QPs.
    #   See cone_matrix_stuffing.py and qp_matrix_stuffing.py for details.

    # Solver capabilities.
    MIP_CAPABLE = False
    BOUNDED_VARIABLES = False
    # Cone families supported directly on subvectors of the primal variable.
    DIR_CONE_KINDS: frozenset[str] = frozenset()
    # Whether this interface consumes the DPP parameter tensors directly --
    # diffcp needs apply_parameters' keep_zeros sparsity contract, which a
    # program that re-extracts its matrices cannot honor.
    REQUIRES_PARAM_TENSORS = False
    SOC_DIM3_ONLY = False

    # PSD constraint format. Overridden by solvers that support PSD constraints.
    # PSD_TRIANGLE_KIND: which triangle the solver expects (TriangleKind.LOWER
    # or TriangleKind.UPPER). None means no PSD support via this mechanism.
    # PSD_SQRT2_SCALING: whether off-diagonal entries are scaled by sqrt(2).
    PSD_TRIANGLE_KIND = None
    PSD_SQRT2_SCALING = None

    # Constraint support (overridden by ConicSolver and QpSolver).
    SUPPORTED_CONSTRAINTS = []
    REQUIRES_CONSTR = False

    # Optional backend availability checks. Built-in solvers should declare the
    # import names here so installed_solvers() does not import native libraries.
    REQUIRED_MODULES: tuple[str, ...] | None = None

    # Keys for inverse data.
    VAR_ID = 'var_id'
    DUAL_VAR_ID = 'dual_var_id'
    EQ_CONSTR = 'eq_constr'
    NEQ_CONSTR = 'other_constr'

    @abc.abstractmethod
    def name(self):
        """The name of the solver.
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def import_solver(self):
        """Imports the solver.
        """
        raise NotImplementedError()

    def is_installed(self) -> bool:
        """Is the solver installed?
        """
        if self.REQUIRED_MODULES is not None:
            module_availability = [
                module_spec_available(module) for module in self.REQUIRED_MODULES
            ]
            if all(available is True for available in module_availability):
                return True
            if any(available is False for available in module_availability):
                return False
        try:
            self.import_solver()
            return True
        except Exception as e:
            if not isinstance(e, ModuleNotFoundError):
                s.LOGGER.warning(
                    f"Encountered unexpected exception importing solver {self.name()}:\n"
                    + repr(e)
                )
            return False

    @abc.abstractmethod
    def solve_via_data(self, data, warm_start: bool, verbose: bool, solver_opts, solver_cache=None):
        """Solve a problem represented by data returned from apply.
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def cite(self, data):
        """Return bibtex citation for the solver.
        """
        raise NotImplementedError()

    def supports_quad_obj(self) -> bool:
        """Whether the solver supports quadratic objectives."""
        return False

    def can_solve(self, problem_form) -> bool:
        """Check if this solver can handle a problem with the given structure.

        Parameters
        ----------
        problem_form : ProblemForm
            Pre-canonicalization structural analysis of the problem.
        """
        if problem_form.is_mixed_integer() and not self.MIP_CAPABLE:
            return False

        if problem_form.is_mixed_integer():
            supported = frozenset(
                getattr(self, 'MI_SUPPORTED_CONSTRAINTS', self.SUPPORTED_CONSTRAINTS)
            )
        else:
            supported = frozenset(self.SUPPORTED_CONSTRAINTS)

        quad_obj = self.supports_quad_obj() and problem_form.has_quadratic_objective()
        cones = problem_form.cones(quad_obj=quad_obj).copy()
        expand_cones(cones, supported)

        if not problem_form.has_constraints() and self.REQUIRES_CONSTR:
            return False

        return cones.issubset(supported)

    def solve(self, problem, warm_start: bool, verbose: bool, solver_opts):
        """Solve the problem and return a Solution object.
        """
        data, inv_data = self.apply(problem)
        solution = self.solve_via_data(data, warm_start, verbose, solver_opts)
        inverse_data = SolverInverseData(inv_data, solver_instance=self, solver_options=solver_opts)
        return self.invert(solution, inverse_data)
