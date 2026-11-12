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

from cvxpy import settings as s
from cvxpy.reductions.canonical_maps import Recovery, RecoveryMap
from cvxpy.reductions.cone2cone.approx import APPROX_CONE_CONVERSIONS
from cvxpy.reductions.cone2cone.exact import EXACT_CONE_CONVERSIONS
from cvxpy.reductions.reduction import Reduction
from cvxpy.reductions.solvers.solver_inverse_data import SolverInverseData


def expand_cones(cones, supported):
    """Expand unsupported cones via exact and approximate conversions.

    Parameters
    ----------
    cones : set[type]
        Mutable set of cone constraint types (modified in place).
    supported : frozenset[type]
        Cones the target solver natively supports.

    Returns
    -------
    (cones, exact_targets, approx_targets) where *cones* is the
    (mutated) input set and the targets are the cones that were expanded.
    """
    # Compute which unsupported cones can transitively reach a
    # supported cone via the EXACT_CONE_CONVERSIONS DAG.
    reachable = set()
    changed = True
    while changed:
        changed = False
        for src, tgts in EXACT_CONE_CONVERSIONS.items():
            if src not in reachable and tgts & (supported | reachable):
                reachable.add(src)
                changed = True

    exact_targets = set()
    while True:
        new_targets = (cones & reachable) - supported
        if not new_targets:
            break
        exact_targets |= new_targets
        for co in new_targets:
            cones.discard(co)
            cones.update(EXACT_CONE_CONVERSIONS[co])

    approx_targets = (cones & APPROX_CONE_CONVERSIONS.keys()) - supported
    for co in approx_targets:
        cones.discard(co)
        cones.update(APPROX_CONE_CONVERSIONS[co])

    return cones, exact_targets, approx_targets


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

    def get_canonical_maps(self, problem):
        """Affine maps from ``param_vec`` to this interface's solver inputs.

        Interfaces are converted one at a time: an interface that overrides
        this returns a
        :class:`~cvxpy.reductions.canonical_maps.SolverInputMaps` in its
        solver's input format (input names, signs, row grouping, and matrix
        storage), and its ``apply`` evaluates those maps. The base
        implementation returns ``NotImplemented``, which keeps the
        interface's existing ``apply``.

        Parameters
        ----------
        problem : ParamConeProg
            The compiled program this interface's ``apply`` receives.
        """
        return NotImplemented

    def cached_canonical_maps(self, problem):
        """``get_canonical_maps(problem)``, cached with the compiled program.

        The cache holds either the maps or the ``NotImplemented`` sentinel, so
        DPP re-solves neither rebuild nor re-query them.

        The key is the interface class, which assumes that
        ``get_canonical_maps`` depends only on the class and the compiled
        program. Anything that changes the maps, such as whether the
        objective is quadratic, must change the compilation (and so the
        program the cache lives on). An interface whose maps depend on solver
        options or instance state must extend the key.
        """
        cache = problem.__dict__.setdefault('_canonical_maps_cache', {})
        key = type(self)
        if key not in cache:
            cache[key] = self.get_canonical_maps(problem)
        return cache[key]

    def canonical_recovery(self, problem) -> RecoveryMap:
        """Recovery of the compiled program's ``x`` and constraint duals.

        Declares how the solver's primal vector ``solver_x`` and dual vector
        ``solver_y`` relate to ``problem``. By default ``solver_x`` is ``x``
        and ``solver_y`` concatenates the constraint duals in the order of
        ``problem.constraints``; interfaces with another layout override this.
        """
        n_x = problem.x.size
        n_y = sum(c.size for c in problem.constraints)
        dual, offset = {}, 0
        for c in problem.constraints:
            dual[c.id] = Recovery.identity('y', n_y, offset, c.size)
            offset += c.size
        return RecoveryMap(n_x, n_y, {problem.x.id: Recovery.identity('x', n_x)}, dual)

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
