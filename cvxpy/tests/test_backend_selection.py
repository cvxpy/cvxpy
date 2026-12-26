"""Tests for canonicalization backend selection logic.

Cover automatic routing, backend compatibility, and explicit overrides.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import cvxpy as cp
import cvxpy.settings as s
from cvxpy.cvxcore.python import canonInterface
from cvxpy.reductions.dcp2cone.cone_matrix_stuffing import ConeMatrixStuffing
from cvxpy.reductions.solvers.solving_chain_utils import get_canon_backend
from cvxpy.utilities.warn import CvxpyDeprecationWarning


class TestBackendSelectionDPP:
    """Tests for DPP-based backend selection."""

    def test_large_dpp_selects_coo(self):
        """DPP problem with >= 1000 params should select COO backend."""
        A = cp.Parameter((100, 20))  # 2000 params
        x = cp.Variable(20)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x)))

        assert prob.is_dpp()
        assert sum(p.size for p in prob.parameters()) >= s.DPP_PARAM_THRESHOLD

        chain = prob._construct_chain(solver=cp.CLARABEL)
        stuffing = [r for r in chain.reductions if isinstance(r, ConeMatrixStuffing)][0]
        assert stuffing.canon_backend == s.COO_CANON_BACKEND

    @pytest.mark.parametrize("override", [None, s.COO_CANON_BACKEND])
    def test_small_dpp_backend(self, monkeypatch, override):
        """Compile a scalar DPP problem and check which tensor backend builds its data."""
        if override is None:
            monkeypatch.delenv("CVXPY_DEFAULT_CANON_BACKEND", raising=False)
        else:
            monkeypatch.setenv("CVXPY_DEFAULT_CANON_BACKEND", override)
        calls = []
        get_backend = canonInterface.get_backend

        def record_backend(name, *args):
            calls.append(name)
            return get_backend(name, *args)

        monkeypatch.setattr(canonInterface, "get_backend", record_backend)
        x = cp.Variable()
        problem = cp.Problem(cp.Minimize(x), [x >= cp.Parameter(value=2)])
        problem.get_problem_data(cp.CLARABEL)
        assert set(calls) == {override or s.SCIPY_CANON_BACKEND}

    def test_exactly_threshold_selects_coo(self):
        """DPP problem with exactly DPP_PARAM_THRESHOLD params should select COO."""
        # Create parameter with exactly 1000 elements
        A = cp.Parameter((50, 20))  # 1000 params
        x = cp.Variable(20)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x)))

        assert prob.is_dpp()
        assert sum(p.size for p in prob.parameters()) == s.DPP_PARAM_THRESHOLD

        chain = prob._construct_chain(solver=cp.CLARABEL)
        stuffing = [r for r in chain.reductions if isinstance(r, ConeMatrixStuffing)][0]
        assert stuffing.canon_backend == s.COO_CANON_BACKEND

    def test_large_non_dpp(self, monkeypatch):
        """A large parameter product uses DIFFENGINE, not the DPP-only COO heuristic."""
        monkeypatch.delenv("CVXPY_DEFAULT_CANON_BACKEND", raising=False)
        A = cp.Parameter((100, 20))  # 2000 params
        B = cp.Parameter((20, 20))  # 400 more params
        x = cp.Variable(20)
        # A @ B @ x is not DPP (parameter * parameter in A @ B)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ B @ x)))

        assert not prob.is_dpp()
        assert sum(p.size for p in prob.parameters()) >= s.DPP_PARAM_THRESHOLD

        chain = prob._construct_chain(solver=cp.CLARABEL)
        stuffing = [r for r in chain.reductions if isinstance(r, ConeMatrixStuffing)][0]
        assert stuffing.canon_backend == s.DIFFENGINE_CANON_BACKEND

    def test_large_ignore_dpp(self, monkeypatch):
        """Ignoring DPP on a large parameter matrix selects DIFFENGINE by default."""
        monkeypatch.delenv("CVXPY_DEFAULT_CANON_BACKEND", raising=False)
        A = cp.Parameter((100, 20))  # 2000 params
        x = cp.Variable(20)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x)))

        assert prob.is_dpp()

        chain = prob._construct_chain(solver=cp.CLARABEL, ignore_dpp=True)
        stuffing = [r for r in chain.reductions if isinstance(r, ConeMatrixStuffing)][0]
        assert stuffing.canon_backend == s.DIFFENGINE_CANON_BACKEND


class TestBackendSelectionUserOverride:
    """Tests for user-specified backend override."""

    @pytest.mark.parametrize("via_env", [False, True], ids=["keyword", "environment"])
    def test_deprecated_cpp(self, monkeypatch, via_env):
        """Select CPP through each public override and check the warning and LP optimum."""
        pytest.importorskip("cvxpy.cvxcore.python._cvxcore")
        x = cp.Variable()
        problem = cp.Problem(cp.Minimize(x), [x >= 2])
        options = {}
        if via_env:
            monkeypatch.setenv("CVXPY_DEFAULT_CANON_BACKEND", "CPP")
        else:
            monkeypatch.delenv("CVXPY_DEFAULT_CANON_BACKEND", raising=False)
            options["canon_backend"] = cp.CPP_CANON_BACKEND
        with pytest.warns(CvxpyDeprecationWarning, match="CPP canonicalization backend"):
            assert problem.solve(solver=cp.CLARABEL, **options) == pytest.approx(2)

    def test_diffengine_environment(self, monkeypatch):
        """Name DIFFENGINE through the environment, where it is only a preference.

        A parameter-free problem must be stuffed by DIFFENGINE. A small DPP problem,
        affine gradients and an N-D problem cannot use it, so they must fall back to
        a tensor backend and still give the values known in closed form.
        """
        monkeypatch.setenv("CVXPY_DEFAULT_CANON_BACKEND", s.DIFFENGINE_CANON_BACKEND)
        x = cp.Variable(2)

        param_free = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 1])
        _, chain, _ = param_free.get_problem_data(cp.CLARABEL)
        assert chain.get(ConeMatrixStuffing).canon_backend == s.DIFFENGINE_CANON_BACKEND

        p = cp.Parameter(2, value=[1, 2])
        dpp = cp.Problem(cp.Minimize(cp.sum(x)), [x >= p])
        assert dpp.solve(solver=cp.CLARABEL) == pytest.approx(3)

        x.value = np.ones(2)
        np.testing.assert_array_equal(cp.sum(x).grad[x].toarray(), [[1], [1]])
        # broadcast_to(x, (2, 2)) repeats x[i] in both entries of column i.
        np.testing.assert_array_equal(
            cp.broadcast_to(x, (2, 2)).grad[x].toarray(), [[1, 1, 0, 0], [0, 0, 1, 1]])

        nd = cp.Variable((2, 2, 2))
        nd_problem = cp.Problem(cp.Minimize(cp.sum(nd)), [nd >= 1])
        assert nd_problem.solve(solver=cp.CLARABEL) == pytest.approx(8)

    def test_user_scipy_overrides_dpp_coo(self):
        """User-specified SCIPY should override DPP-based COO selection."""
        A = cp.Parameter((100, 20))  # 2000 params
        x = cp.Variable(20)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x)))

        assert prob.is_dpp()

        chain = prob._construct_chain(solver=cp.CLARABEL, canon_backend=s.SCIPY_CANON_BACKEND)
        stuffing = [r for r in chain.reductions if isinstance(r, ConeMatrixStuffing)][0]
        assert stuffing.canon_backend == s.SCIPY_CANON_BACKEND

    def test_user_cpp_overrides_dpp_coo(self):
        """User-specified CPP should override DPP-based COO selection."""
        A = cp.Parameter((100, 20))  # 2000 params
        x = cp.Variable(20)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x)))

        assert prob.is_dpp()

        chain = prob._construct_chain(solver=cp.CLARABEL, canon_backend=s.CPP_CANON_BACKEND)
        stuffing = [r for r in chain.reductions if isinstance(r, ConeMatrixStuffing)][0]
        assert stuffing.canon_backend == s.CPP_CANON_BACKEND

    def test_user_coo_for_small_problem(self):
        """User can explicitly request COO even for small problems."""
        x = cp.Variable(10)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x)))

        chain = prob._construct_chain(solver=cp.CLARABEL, canon_backend=s.COO_CANON_BACKEND)
        stuffing = [r for r in chain.reductions if isinstance(r, ConeMatrixStuffing)][0]
        assert stuffing.canon_backend == s.COO_CANON_BACKEND


class TestBackendSelectionFallback:
    """Tests for SCIPY fallback when CPP doesn't work."""

    def test_unsupported_cpp_atom_fallback_to_scipy(self):
        """Problems with atoms that don't support CPP should fallback to SCIPY."""
        x = cp.Variable((2, 3))
        # broadcast_to doesn't support CPP
        expr = cp.broadcast_to(x, (4, 2, 3))
        prob = cp.Problem(cp.Minimize(cp.sum(expr)), [x >= 0])

        assert not prob._supports_cpp()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            backend = get_canon_backend(prob, None)

        assert backend == s.SCIPY_CANON_BACKEND
        assert len(w) == 1
        assert "SCIPY" in str(w[0].message)

    def test_ndim_gt_2_fallback_to_scipy(self):
        """Problems with >2D expressions should fallback to SCIPY."""
        x = cp.Variable((2, 3, 4))  # 3D variable
        prob = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 0])

        assert prob._max_ndim() > 2

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            backend = get_canon_backend(prob, None)

        assert backend == s.SCIPY_CANON_BACKEND
        assert len(w) == 1
        assert "SCIPY" in str(w[0].message)

    def test_ndim_gt_2_user_override_respected(self):
        """User-specified COO for >2D problem should be respected."""
        x = cp.Variable((2, 3, 4))  # 3D variable
        prob = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 0])

        backend = get_canon_backend(prob, s.COO_CANON_BACKEND)
        assert backend == s.COO_CANON_BACKEND

    def test_ndim_gt_2_cpp_raises_error(self):
        """User-specified CPP for >2D problem should raise error."""
        x = cp.Variable((2, 3, 4))  # 3D variable
        prob = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 0])

        with pytest.raises(ValueError, match="dimension greater than 2"):
            get_canon_backend(prob, s.CPP_CANON_BACKEND)


class TestBackendSelectionSolve:
    """Integration tests that actually solve problems."""

    def test_large_dpp_solves_with_coo(self):
        """Large DPP problem should solve successfully with auto-selected COO."""
        np.random.seed(42)
        A = cp.Parameter((100, 20))
        A.value = np.random.randn(100, 20)
        b = np.random.randn(100)
        x = cp.Variable(20)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - b)))

        prob.solve(solver=cp.CLARABEL)
        assert prob.status == cp.OPTIMAL

    def test_small_dpp_solves_with_default(self):
        """Small DPP problem should solve successfully with automatic selection."""
        np.random.seed(42)
        A = cp.Parameter((10, 10))
        A.value = np.random.randn(10, 10)
        b = np.random.randn(10)
        x = cp.Variable(10)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - b)))

        prob.solve(solver=cp.CLARABEL)
        assert prob.status == cp.OPTIMAL

    def test_3d_problem_solves_with_scipy(self):
        """3D problem should solve successfully with auto-selected SCIPY."""
        x = cp.Variable((2, 3, 4))
        prob = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 0, cp.sum(x) >= 1])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Ignore the SCIPY fallback warning
            prob.solve(solver=cp.CLARABEL)

        assert prob.status == cp.OPTIMAL
