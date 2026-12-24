"""Tests for canonicalization backend selection logic.

Cover automatic routing, backend compatibility, and explicit overrides.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import cvxpy as cp
import cvxpy.settings as s
from cvxpy.lin_ops import backend_dispatch
from cvxpy.reductions.dcp2cone.cone_matrix_stuffing import ConeMatrixStuffing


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
        get_backend = backend_dispatch.get_backend

        def record_backend(name, *args):
            calls.append(name)
            return get_backend(name, *args)

        monkeypatch.setattr(backend_dispatch, "get_backend", record_backend)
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
    def test_removed_cpp(self, monkeypatch, via_env):
        """Request CPP while compiling an LP or building only its solving chain.

        Both entry points must raise the migration error, through either override.
        """
        x = cp.Variable()
        problem = cp.Problem(cp.Minimize(x), [x >= 2])
        monkeypatch.delenv("CVXPY_DEFAULT_CANON_BACKEND", raising=False)
        options = {}
        if via_env:
            monkeypatch.setenv("CVXPY_DEFAULT_CANON_BACKEND", "CPP")
        else:
            options["canon_backend"] = cp.CPP_CANON_BACKEND
        with pytest.raises(ValueError, match="CPP canonicalization backend has been removed"):
            problem.get_problem_data(cp.CLARABEL, **options)
        with pytest.raises(ValueError, match="CPP canonicalization backend has been removed"):
            problem._construct_chain(solver=cp.CLARABEL, **options)

    def test_user_scipy_overrides_dpp_coo(self):
        """User-specified SCIPY should override DPP-based COO selection."""
        A = cp.Parameter((100, 20))  # 2000 params
        x = cp.Variable(20)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x)))

        assert prob.is_dpp()

        chain = prob._construct_chain(solver=cp.CLARABEL, canon_backend=s.SCIPY_CANON_BACKEND)
        stuffing = [r for r in chain.reductions if isinstance(r, ConeMatrixStuffing)][0]
        assert stuffing.canon_backend == s.SCIPY_CANON_BACKEND

    def test_user_coo_for_small_problem(self):
        """User can explicitly request COO even for small problems."""
        x = cp.Variable(10)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x)))

        chain = prob._construct_chain(solver=cp.CLARABEL, canon_backend=s.COO_CANON_BACKEND)
        stuffing = [r for r in chain.reductions if isinstance(r, ConeMatrixStuffing)][0]
        assert stuffing.canon_backend == s.COO_CANON_BACKEND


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
