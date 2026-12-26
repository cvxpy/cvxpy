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

import importlib.abc
import importlib.machinery
import sys

import pytest

import cvxpy as cp
from cvxpy.error import DCPError, DGPError, DNLPError
from cvxpy.reductions.solvers import defines as slv_def
from cvxpy.reductions.solvers.solver import Solver, module_spec_available


class _BasePackageFinder(importlib.abc.MetaPathFinder):
    """Expose a top-level package through sys.meta_path without filesystem paths."""

    def __init__(self, package_name):
        self.package_name = package_name

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.package_name:
            return None
        spec = importlib.machinery.ModuleSpec(fullname, loader=None)
        spec.submodule_search_locations = []
        return spec


def test_module_spec_available_does_not_import_dotted_module(tmp_path, monkeypatch):
    package = tmp_path / "probe_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('package imported')\n")
    (package / "child.py").write_text("raise RuntimeError('child imported')\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    assert module_spec_available("probe_pkg.child") is True
    assert "probe_pkg" not in sys.modules
    assert "probe_pkg.child" not in sys.modules


def test_module_spec_available_rejects_bare_directory(tmp_path, monkeypatch):
    """A folder without __init__.py, like MOSEK's license folder ~/mosek, isn't a solver (#979)."""
    (tmp_path / "bare_solver_dir").mkdir()
    (tmp_path / "ns_parent" / "real_child").mkdir(parents=True)
    (tmp_path / "ns_parent" / "real_child" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))

    assert module_spec_available("bare_solver_dir") is False
    # A namespace parent is fine when the required module itself is a real package,
    # as with google.protobuf.
    assert module_spec_available("ns_parent.real_child") is True


def test_module_spec_available_uses_meta_path_for_base_package(monkeypatch):
    package_name = "meta_path_solver_backend"
    finder = _BasePackageFinder(package_name)
    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)

    assert module_spec_available(package_name) is True
    assert package_name not in sys.modules


def test_solver_is_installed_falls_back_when_dotted_module_is_ambiguous(monkeypatch):
    package_name = "ambiguous_solver_backend"
    finder = _BasePackageFinder(package_name)
    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)

    class AmbiguousSolver(Solver):
        REQUIRED_MODULES = (f"{package_name}.child",)
        import_called = False

        def name(self):
            return "AMBIGUOUS_SOLVER"

        def import_solver(self):
            self.import_called = True

        def apply(self, problem):
            raise NotImplementedError

        def invert(self, solution, inverse_data):
            raise NotImplementedError

        def solve_via_data(self, data, warm_start, verbose, solver_opts, solver_cache=None):
            raise NotImplementedError

        def cite(self, data):
            return ""

    solver = AmbiguousSolver()

    assert module_spec_available(f"{package_name}.child") is None
    assert solver.is_installed()
    assert solver.import_called
    assert package_name not in sys.modules


def test_solver_is_not_installed_when_ambiguous_fallback_import_fails(monkeypatch):
    package_name = "missing_ambiguous_solver_backend"
    finder = _BasePackageFinder(package_name)
    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)

    class MissingAmbiguousSolver(Solver):
        REQUIRED_MODULES = (f"{package_name}.child",)

        def name(self):
            return "MISSING_AMBIGUOUS_SOLVER"

        def import_solver(self):
            raise ModuleNotFoundError("missing")

        def apply(self, problem):
            raise NotImplementedError

        def invert(self, solution, inverse_data):
            raise NotImplementedError

        def solve_via_data(self, data, warm_start, verbose, solver_opts, solver_cache=None):
            raise NotImplementedError

        def cite(self, data):
            return ""

    assert not MissingAmbiguousSolver().is_installed()


def test_solver_is_installed_uses_required_modules(tmp_path, monkeypatch):
    package = tmp_path / "lazy_solver_backend"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('backend imported')\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    class LazySolver(Solver):
        REQUIRED_MODULES = ("lazy_solver_backend",)

        def name(self):
            return "LAZY_SOLVER"

        def import_solver(self):
            raise AssertionError("availability check imported the solver")

        def apply(self, problem):
            raise NotImplementedError

        def invert(self, solution, inverse_data):
            raise NotImplementedError

        def solve_via_data(self, data, warm_start, verbose, solver_opts, solver_cache=None):
            raise NotImplementedError

        def cite(self, data):
            return ""

    assert LazySolver().is_installed()
    assert "lazy_solver_backend" not in sys.modules


def test_solver_license_partitions():
    """Verify license policy lists are disjoint and cover all registered solvers."""
    commercial = set(slv_def.COMMERCIAL_SOLVERS)
    copyleft = set(slv_def.COPYLEFT_SOLVERS)
    permissive = set(slv_def.PERMISSIVE_SOLVERS)

    assert commercial.isdisjoint(copyleft)
    assert commercial.isdisjoint(permissive)
    assert copyleft.isdisjoint(permissive)

    all_registered = set(
        slv_def.SOLVER_MAP_CONIC.keys()
        | slv_def.SOLVER_MAP_QP.keys()
        | slv_def.SOLVER_MAP_NLP.keys()
    )
    assert commercial | copyleft | permissive == all_registered
    assert slv_def.OPEN_SOURCE_SOLVERS == frozenset(copyleft | permissive)


def test_capable_solvers_by_problem_type():
    """Verify capable_solvers filters solvers accurately across problem classes."""
    x = cp.Variable(2)
    X = cp.Variable((2, 2), symmetric=True)
    z = cp.Variable(2, integer=True)

    lp = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 0])
    lp_solvers = lp.capable_solvers()
    assert len(lp_solvers) == len(set(lp_solvers))
    for name in (cp.CLARABEL, cp.OSQP, cp.HIGHS, cp.GLPK, cp.MOSEK):
        assert name in lp_solvers
    for nlp_only in (cp.IPOPT, cp.UNO):
        assert nlp_only not in lp_solvers

    qp = cp.Problem(cp.Minimize(cp.sum_squares(x)), [x >= 1])
    qp_solvers = qp.capable_solvers()
    for name in (cp.CLARABEL, cp.OSQP, cp.PIQP, cp.MOSEK):
        assert name in qp_solvers
    for lp_only in (cp.GLOP, cp.PDLP, cp.CBC, cp.SCIPY):
        assert lp_only not in qp_solvers

    socp = cp.Problem(cp.Minimize(x[0]), [cp.norm2(x) <= 1])
    socp_solvers = socp.capable_solvers()
    for name in (cp.CLARABEL, cp.SCS, cp.ECOS, cp.MOSEK, cp.QOCO):
        assert name in socp_solvers
    for non_socp in (cp.OSQP, cp.PIQP, cp.DAQP, cp.GLOP, cp.HIGHS):
        assert non_socp not in socp_solvers

    sdp = cp.Problem(cp.Minimize(cp.trace(X)), [X >> 0])
    sdp_solvers = sdp.capable_solvers()
    for name in (cp.CLARABEL, cp.SCS, cp.MOSEK, cp.CVXOPT, cp.SDPA):
        assert name in sdp_solvers
    for non_sdp in (cp.ECOS, cp.QOCO, cp.OSQP, cp.GUROBI):
        assert non_sdp not in sdp_solvers

    exp_prob = cp.Problem(cp.Minimize(x[0]), [cp.exp(x[0]) <= 1])
    exp_solvers = exp_prob.capable_solvers()
    for name in (cp.CLARABEL, cp.SCS, cp.ECOS, cp.MOSEK):
        assert name in exp_solvers
    for non_exp in (cp.CVXOPT, cp.OSQP, cp.QOCO):
        assert non_exp not in exp_solvers

    milp = cp.Problem(cp.Minimize(cp.sum(z)), [z >= 0])
    milp_solvers = milp.capable_solvers()
    for name in (cp.HIGHS, cp.SCIP, cp.CBC, cp.GLPK_MI, cp.GUROBI, cp.MOSEK):
        assert name in milp_solvers
    for non_mip in (cp.CLARABEL, cp.SCS, cp.OSQP, cp.GLPK):
        assert non_mip not in milp_solvers

    misocp = cp.Problem(cp.Minimize(z[0]), [cp.norm2(z) <= 2])
    misocp_solvers = misocp.capable_solvers()
    for name in (cp.MOSEK, cp.GUROBI, cp.SCIP, cp.ECOS_BB):
        assert name in misocp_solvers
    for milp_only in (cp.HIGHS, cp.CBC, cp.SCIPY, cp.GLPK_MI, cp.CUOPT):
        assert milp_only not in misocp_solvers

    const_prob = cp.Problem(cp.Minimize(cp.Constant(1)))
    const_solvers = const_prob.capable_solvers()
    assert cp.CLARABEL in const_solvers
    assert cp.OSQP in const_solvers


def test_capable_solvers_filters(monkeypatch):
    """Verify open-source, permissive, installed, and missing keyword filters."""
    x = cp.Variable(2)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [x >= 1])

    all_solvers = prob.capable_solvers()
    open_src = prob.capable_solvers(only_open_source=True)
    permissive = prob.capable_solvers(only_permissive=True)

    assert set(open_src).isdisjoint(slv_def.COMMERCIAL_SOLVERS)
    assert cp.CLARABEL in open_src
    assert cp.ECOS in open_src
    assert cp.CVXOPT in open_src

    assert set(permissive) <= set(open_src)
    for name in (cp.CLARABEL, cp.SCS, cp.OSQP, cp.PIQP):
        assert name in permissive
    for non_perm in (cp.MOSEK, cp.GUROBI, cp.ECOS, cp.CVXOPT, cp.QPALM):
        assert non_perm not in permissive

    monkeypatch.setattr(
        slv_def.SOLVER_MAP_CONIC[cp.CLARABEL], "is_installed", lambda: True
    )
    monkeypatch.setattr(
        slv_def.SOLVER_MAP_CONIC[cp.MOSEK], "is_installed", lambda: False
    )
    installed = prob.capable_solvers(only_installed=True)
    missing = prob.capable_solvers(only_missing=True)

    assert cp.CLARABEL in installed
    assert cp.MOSEK in missing
    assert set(installed).isdisjoint(missing)
    assert set(installed) | set(missing) == set(all_solvers)

    with pytest.raises(ValueError, match="only_installed and only_missing"):
        prob.capable_solvers(only_installed=True, only_missing=True)


def test_capable_solvers_gp_and_nlp():
    """Verify DGP/DNLP grammar handling and error propagation in capable_solvers."""
    x = cp.Variable(2, pos=True)
    dgp_prob = cp.Problem(cp.Minimize(x[0] + x[1]), [x[0] * x[1] >= 1])

    with pytest.raises(DCPError):
        dgp_prob.capable_solvers()

    gp_solvers = dgp_prob.capable_solvers(gp=True)
    assert cp.CLARABEL in gp_solvers
    assert cp.SCS in gp_solvers
    assert cp.OSQP not in gp_solvers

    y = cp.Variable(2)
    dcp_prob = cp.Problem(cp.Minimize(cp.sum(y)), [y >= 0])
    with pytest.raises(DGPError):
        dcp_prob.capable_solvers(gp=True)

    z = cp.Variable(2)
    nlp_prob = cp.Problem(cp.Minimize(cp.sum_squares(z)), [z[0] * z[1] == 1])
    with pytest.raises(DCPError):
        nlp_prob.capable_solvers()

    assert nlp_prob.capable_solvers(nlp=True) == list(slv_def.SOLVER_MAP_NLP)
    assert nlp_prob.capable_solvers(nlp=True, only_open_source=True) == [
        cp.IPOPT, cp.UNO,
    ]
    assert nlp_prob.capable_solvers(nlp=True, only_permissive=True) == [cp.UNO]

    int_nlp = cp.Problem(cp.Minimize(cp.sum_squares(cp.Variable(2, integer=True))))
    assert int_nlp.capable_solvers(nlp=True) == []

    non_dnlp = cp.Problem(cp.Minimize(z[0]), [cp.abs(z[0]) >= 1])
    with pytest.raises(DNLPError):
        non_dnlp.capable_solvers(nlp=True)

    with pytest.raises(ValueError, match="gp.*nlp"):
        nlp_prob.capable_solvers(gp=True, nlp=True)
