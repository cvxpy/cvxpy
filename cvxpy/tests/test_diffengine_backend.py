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
from __future__ import annotations

import os
import unittest
import unittest.mock

import numpy as np
import scipy.sparse as sp
from sparsediffpy import _sparsediffengine as _diffengine

import cvxpy as cp
import cvxpy.settings as s
from cvxpy.atoms.quad_form import SymbolicQuadForm
from cvxpy.reductions.dcp2cone.cone_matrix_stuffing import (
    ConeMatrixStuffing,
    ConeProg,
    ParamConeProg,
)
from cvxpy.reductions.solvers.defines import INSTALLED_MI_SOLVERS
from cvxpy.reductions.solvers.nlp_solvers.diff_engine.converters import (
    convert_expr,
    convert_symbolic_quad_form,
)
from cvxpy.tests.base_test import BaseTest

SOLVER = cp.CLARABEL
DIFFENGINE = s.DIFFENGINE_CANON_BACKEND


class TestDiffengineConverter(BaseTest):
    """Converter correctness and fail-loud behavior: unsupported constructs
    must raise immediately instead of silently miscompiling."""

    def test_unsupported_atom_raises(self) -> None:
        """convert_expr names the offending atom."""
        x = cp.Variable(4)
        with self.assertRaisesRegex(NotImplementedError, "cumsum"):
            convert_expr(cp.cumsum(x), {x.id: None}, 4, {})

    def test_symbolic_quad_form_block_indices_raises(self) -> None:
        x = cp.Variable(4)
        sqf = SymbolicQuadForm(x, sp.eye_array(4), cp.sum_squares(x),
                               block_indices=[np.array([0, 1]), np.array([2, 3])])
        with self.assertRaisesRegex(NotImplementedError, "block_indices"):
            convert_symbolic_quad_form(sqf, {}, 4, {})

    def test_symbolic_quad_form_unsupported_orig_raises(self) -> None:
        x = cp.Variable(4)
        sqf = SymbolicQuadForm(x, sp.eye_array(4), cp.norm1(x))
        with self.assertRaisesRegex(NotImplementedError, "norm1"):
            convert_symbolic_quad_form(sqf, {}, 4, {})

    def test_kron_parametric_operand_resolves(self) -> None:
        """A bare-Parameter kron operand stays symbolic and is re-evaluated
        between solves."""
        rng = np.random.default_rng(0)
        target = rng.standard_normal((4, 4))
        P = cp.Parameter((2, 2))
        X = cp.Variable((2, 2))
        prob = cp.Problem(cp.Minimize(cp.sum_squares(cp.kron(P, X) - target)))
        for seed in (1, 2):
            P_val = np.random.default_rng(seed).standard_normal((2, 2))
            P.value = P_val
            prob.solve(solver=SOLVER, canon_backend=DIFFENGINE, ignore_dpp=True)
            self.assertEqual(prob.status, cp.OPTIMAL)

            X_base = cp.Variable((2, 2))
            base = cp.Problem(
                cp.Minimize(cp.sum_squares(cp.kron(P_val, X_base) - target)))
            base.solve(solver=SOLVER)
            self.assertAlmostEqual(prob.value, base.value, places=3)


class TestDiffengineBackend(BaseTest):
    """End-to-end behavior of canon_backend='DIFFENGINE': same stuffed data
    and solutions as the default tensor backends, and loud rejection of what
    the engine cannot convert."""

    def test_sum_keepdims(self) -> None:
        """An axis sum with keepdims=True keeps the reduced axis, as a column
        for axis=1 and a row for axis=0."""
        X_val = np.array([[1.0, -2.0], [3.0, 0.0], [-0.5, 0.5]])
        X = cp.Variable((3, 2))
        for axis in (0, 1):
            with self.subTest(axis=axis):
                expected = np.abs(X_val).sum(axis=axis, keepdims=True)
                t = cp.Variable(expected.shape)
                prob = cp.Problem(
                    cp.Minimize(cp.sum(t)),
                    [X == X_val,
                     cp.sum(cp.abs(X), axis=axis, keepdims=True) <= t])
                prob.solve(solver=SOLVER, canon_backend=DIFFENGINE)
                self.assertEqual(prob.status, cp.OPTIMAL)
                self.assertItemsAlmostEqual(t.value, expected, places=4)

    def test_identity_transpose_is_a_no_op(self) -> None:
        """geo_mean(X, axis=0) moves axis 0 to position 0, which is a transpose
        with the identity permutation. Bound X entrywise by M and maximize the
        geometric mean of the first column; the optimum is the geometric mean
        of M[:, 0] = (1, 27, 1), which is 3. A square X checks the value and a
        non-square X checks that the shapes still line up."""
        M = np.array([[1.0, 2.0, 4.0, 1.0],
                      [27.0, 1.0, 1.0, 1.0],
                      [1.0, 1.0, 2.0, 1.0]])
        for n in (3, 4):
            with self.subTest(n=n):
                X = cp.Variable((3, n), nonneg=True)
                prob = cp.Problem(cp.Maximize(cp.geo_mean(X, axis=0)[0]),
                                  [X <= M[:, :n]])
                prob.solve(solver=SOLVER, canon_backend=DIFFENGINE)
                self.assertEqual(prob.status, cp.OPTIMAL)
                self.assertAlmostEqual(prob.value, 3.0, places=4)

    def test_constant_nonlinear_subtree_is_evaluated(self) -> None:
        """A nonlinear atom over plain constants is evaluated numerically;
        the engine cannot differentiate through it."""
        x = cp.Variable(2)
        const_term = cp.quad_over_lin(np.array([1.0, 1.0]), 1.0)  # == 2.0
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [cp.sum(x) >= const_term])
        prob.solve(solver=SOLVER, canon_backend=DIFFENGINE)
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertItemsAlmostEqual(x.value, np.array([1.0, 1.0]), places=4)

    def test_zero_divisor_raises(self) -> None:
        x = cp.Variable(3)
        divisor = np.array([1.0, 0.0, 2.0])
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x / divisor - 1.0)))
        with self.assertRaisesRegex(ValueError, "[Dd]ivision by zero"):
            prob.solve(solver=SOLVER, canon_backend=DIFFENGINE)

    def test_kron_var_left_const_right(self) -> None:
        """kron(X, C) exercises make_right_kron (with a structural zero in C)."""
        rng = np.random.default_rng(0)
        C = np.array([[1.0, 2.0], [0.0, 3.0]])
        X0 = rng.standard_normal((2, 2))
        X = cp.Variable((2, 2))
        target = np.kron(X0, C)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(cp.kron(X, C) - target)))
        prob.solve(solver=SOLVER, canon_backend=DIFFENGINE)
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, 0.0)
        self.assertItemsAlmostEqual(X.value, X0, places=3)

    def test_quad_objective_data_matches_cpp(self) -> None:
        """The extractor's Hessian path must produce the same stuffed
        (P, q, A) as the default CPP backend."""
        P0 = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
        q0 = np.array([1.0, -2.0, 0.5])
        x = cp.Variable(3)
        prob = cp.Problem(cp.Minimize(cp.quad_form(x, P0) + q0 @ x), [x >= -1])

        data_de, _, _ = prob.get_problem_data(cp.OSQP, canon_backend=DIFFENGINE)
        data_cpp, _, _ = prob.get_problem_data(cp.OSQP)
        for key in data_cpp:
            expected = data_cpp[key]
            if sp.issparse(expected):
                self.assertItemsAlmostEqual(
                    data_de[key].toarray(), expected.toarray(), places=10)
            elif isinstance(expected, np.ndarray):
                self.assertItemsAlmostEqual(data_de[key], expected, places=10)

    def test_ones_matmul_data_matches_cpp(self) -> None:
        """Products with a uniform vector c * 1 must stuff the same data as CPP."""
        m, n = 3, 4
        X = cp.Variable((m, n))
        x = cp.Variable(n)
        exprs = [
            np.ones(m) @ X,
            np.ones((1, m)) @ X,
            X @ np.ones(n),
            X @ np.ones((n, 1)),
            np.ones(n) @ x,
            np.full(m, 0.5) @ X,
            np.zeros(n) @ x,
            X[:, :1] @ np.ones((1, n)),
            np.ones((m, 1)) @ X[:1, :],
        ]
        for expr in exprs:
            prob = cp.Problem(cp.Minimize(cp.sum(X) + cp.sum(x)),
                              [expr <= np.arange(expr.size).reshape(expr.shape),
                               X >= -1, x >= -1])
            data_de, _, _ = prob.get_problem_data(SOLVER, canon_backend=DIFFENGINE)
            data_cpp, _, _ = prob.get_problem_data(SOLVER)
            for key in data_cpp:
                expected = data_cpp[key]
                if sp.issparse(expected):
                    self.assertItemsAlmostEqual(
                        data_de[key].toarray(), expected.toarray(), places=10)
                elif isinstance(expected, np.ndarray):
                    self.assertItemsAlmostEqual(data_de[key], expected, places=10)

    def test_quad_objective_dense_stored_diagonal(self) -> None:
        """A diagonal P stored as a dense array (H * np.eye(n)) must take the
        sparse quad_form binding, not become a dense n^2 Hessian block, and
        still produce the default backend's stuffed data."""
        n = 40  # diagonal density 1/n = 2.5% < SPARSE_DENSITY_THRESHOLD (5%)
        x = cp.Variable(n)
        prob = cp.Problem(cp.Minimize(cp.quad_form(x - 1, 3.0 * np.eye(n))), [x >= 0])

        make_quad_form = _diffengine.make_quad_form
        with unittest.mock.patch.object(
                _diffengine, "make_quad_form", side_effect=make_quad_form) as spy:
            data_de, _, _ = prob.get_problem_data(cp.OSQP, canon_backend=DIFFENGINE)
        self.assertEqual([c.args[2] for c in spy.call_args_list], ["sparse"])

        data_cpp, _, _ = prob.get_problem_data(cp.OSQP)
        for key in data_cpp:
            expected = data_cpp[key]
            if sp.issparse(expected):
                self.assertItemsAlmostEqual(
                    data_de[key].toarray(), expected.toarray(), places=10)
            elif isinstance(expected, np.ndarray):
                self.assertItemsAlmostEqual(data_de[key], expected, places=10)

    def test_lp_and_soc_data_matches_cpp(self) -> None:
        """LP and SOC stuffed data must match the default backend through the
        single-column tensor encode."""
        rng = np.random.default_rng(0)
        A0 = rng.standard_normal((4, 6))
        c0 = rng.standard_normal(6)
        x = cp.Variable(6)
        prob = cp.Problem(cp.Minimize(c0 @ x),
                          [A0 @ x <= 1, cp.norm2(x - 0.5) <= 2, cp.sum(x) == 0.5])
        data_de, _, _ = prob.get_problem_data(SOLVER, canon_backend=DIFFENGINE)
        data_cpp, _, _ = prob.get_problem_data(SOLVER)
        for key in data_cpp:
            expected = data_cpp[key]
            if sp.issparse(expected):
                self.assertItemsAlmostEqual(
                    data_de[key].toarray(), expected.toarray(), places=10)
            elif isinstance(expected, np.ndarray):
                self.assertItemsAlmostEqual(data_de[key], expected, places=10)

    def test_soc_solve_matches_default_with_duals(self) -> None:
        """SOC constraints exercise the cone restructuring at format time;
        primal, value, and duals must match the default path."""
        c = np.array([1.0, 2.0])
        center = np.array([1.0, 1.0])
        x = cp.Variable(2)
        constraints = [cp.norm(x - center) <= 2.0, x >= -5]
        prob = cp.Problem(cp.Minimize(c @ x), constraints)
        prob.solve(solver=SOLVER, canon_backend=DIFFENGINE)
        self.assertEqual(prob.status, cp.OPTIMAL)

        x_base = cp.Variable(2)
        base_cons = [cp.norm(x_base - center) <= 2.0, x_base >= -5]
        base = cp.Problem(cp.Minimize(c @ x_base), base_cons)
        base.solve(solver=SOLVER)
        self.assertAlmostEqual(prob.value, base.value, places=4)
        self.assertItemsAlmostEqual(x.value, x_base.value, places=4)
        for con_de, con_base in zip(constraints, base_cons):
            self.assertItemsAlmostEqual(
                con_de.dual_value, con_base.dual_value, places=4)

    def test_psd_solve_matches_default(self) -> None:
        """PSD constraints exercise the symmetric restructuring."""
        rng = np.random.default_rng(0)
        M = rng.standard_normal((2, 2))
        P_val = M @ M.T + np.eye(2)
        X = cp.Variable((2, 2), symmetric=True)
        prob = cp.Problem(cp.Minimize(cp.trace(P_val @ X)),
                          [X >> np.eye(2), cp.trace(X) <= 5])
        prob.solve(solver=SOLVER, canon_backend=DIFFENGINE)
        self.assertEqual(prob.status, cp.OPTIMAL)

        X_base = cp.Variable((2, 2), symmetric=True)
        base = cp.Problem(cp.Minimize(cp.trace(P_val @ X_base)),
                          [X_base >> np.eye(2), cp.trace(X_base) <= 5])
        base.solve(solver=SOLVER)
        self.assertAlmostEqual(prob.value, base.value, places=3)

    def test_explicit_diffengine_parametric_solves(self) -> None:
        """Explicit DIFFENGINE keeps the parameters symbolic and tracks their
        values across solves. ignore_dpp does not change that: it only picks
        the backend, which is already DIFFENGINE here."""
        for ignore_dpp in (False, True):
            with self.subTest(ignore_dpp=ignore_dpp):
                p = cp.Parameter()
                x = cp.Variable()
                prob = cp.Problem(cp.Minimize(cp.square(x - p)))
                for val in (1.0, -2.0):
                    p.value = val
                    prob.solve(solver=SOLVER, canon_backend=DIFFENGINE,
                               ignore_dpp=ignore_dpp)
                    self.assertEqual(prob.status, cp.OPTIMAL)
                    self.assertAlmostEqual(x.value, val, places=5)
                self.assertEqual(prob._cache.param_prog.parameters, [p])

    def test_parametric_bounds_rejected_on_explicit_request(self) -> None:
        """Parametric variable bounds are unsupported: an explicit DIFFENGINE
        request fails loudly (default selection falls back instead)."""
        lb = cp.Parameter(2)
        lb.value = np.array([0.5, 0.5])
        x = cp.Variable(2, bounds=[lb, 10])
        prob = cp.Problem(cp.Minimize(cp.sum(x)))
        with self.assertRaisesRegex(NotImplementedError, "parametric variable bounds"):
            prob.get_problem_data(cp.SCIPY, canon_backend=DIFFENGINE,
                                  ignore_dpp=True)

    @unittest.skipUnless(INSTALLED_MI_SOLVERS, "no mixed-integer solver installed")
    def test_mixed_integer(self) -> None:
        x = cp.Variable(3, integer=True)
        prob = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 0.5, x <= 3.7])
        prob.solve(canon_backend=DIFFENGINE)
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertItemsAlmostEqual(x.value, np.ones(3), places=4)


class TestDiffengineSelection(BaseTest):
    """canon_backend='DIFFENGINE' produces a cone program the solvers accept
    like any other, with or without parameters."""

    def _stuffing_backend(self, chain) -> str:
        stuffing = [r for r in chain.reductions
                    if isinstance(r, ConeMatrixStuffing)][0]
        return stuffing.canon_backend

    def test_truncated_chain_retains_tensors(self) -> None:
        """Stop a parameter-free chain at stuffing as gcsopt does and recover
        the linear objective and constraint, including their offsets.
        """
        x = cp.Variable()
        prob = cp.Problem(cp.Minimize(2 * x + 3), [5 * x + 7 >= 0])
        chain = prob._construct_chain(solver=cp.SCS, solver_opts={"use_quad_obj": False})
        stuffing = chain.get(ConeMatrixStuffing)
        chain.reductions = chain.reductions[:chain.reductions.index(stuffing) + 1]
        prog, _ = chain.apply(prob)
        np.testing.assert_array_equal(prog.q.toarray().ravel(), [2, 3])
        np.testing.assert_array_equal(prog.A.toarray().ravel(), [5, 7])

    def test_explicit_diffengine_param_free(self) -> None:
        x = cp.Variable(3)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x - 1)), [x >= 0])
        prob.solve(solver=SOLVER, canon_backend=DIFFENGINE)
        self.assertEqual(self._stuffing_backend(prob._cache.solving_chain),
                         DIFFENGINE)
        self.assertIsInstance(prob._cache.param_prog, ConeProg)
        self.assertEqual(prob._cache.param_prog.parameters, [])
        self.assertAlmostEqual(prob.value, 0.0)
        self.assertItemsAlmostEqual(x.value, np.ones(3), places=4)

    def test_backend_switch(self) -> None:
        """Switch a parameter-free solve to SciPy and back; each chain must match the request."""
        self.enterContext(unittest.mock.patch.dict(os.environ))
        os.environ.pop("CVXPY_DEFAULT_CANON_BACKEND", None)
        x = cp.Variable(3)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x - 1)), [x >= 0])
        prob.solve(solver=SOLVER)
        first = self._stuffing_backend(prob._cache.solving_chain)
        self.assertEqual(first, DIFFENGINE)  # the parameter-free default
        prob.solve(solver=SOLVER, canon_backend=s.SCIPY_CANON_BACKEND)
        self.assertEqual(self._stuffing_backend(prob._cache.solving_chain),
                         s.SCIPY_CANON_BACKEND)
        prob.solve(solver=SOLVER)
        self.assertEqual(self._stuffing_backend(prob._cache.solving_chain), first)

    def test_env_backend(self) -> None:
        """An environment override compiles a parameter-free solve with SciPy's tensor path."""
        x = cp.Variable(3)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x - 1)), [x >= 0])
        with unittest.mock.patch.dict(
                os.environ, {"CVXPY_DEFAULT_CANON_BACKEND": s.SCIPY_CANON_BACKEND}):
            prob.solve(solver=SOLVER)
        self.assertIsNone(self._stuffing_backend(prob._cache.solving_chain))
        self.assertIsInstance(prob._cache.param_prog, ParamConeProg)
        self.assertItemsAlmostEqual(x.value, np.ones(3), places=4)

    def test_nd_problem_explicit_diffengine_raises(self) -> None:
        x = cp.Variable((2, 2, 2))
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x)))
        with self.assertRaisesRegex(ValueError, "dimension greater than 2"):
            prob.get_problem_data(SOLVER, canon_backend=DIFFENGINE)


class TestDiffengineAtomCoverage(BaseTest):
    """Every affine atom states how the DIFFENGINE backend handles it."""

    # Not reachable by the converter for a reason the three checks below
    # cannot see.
    EXEMPT = {
        # Abstract base of the *_wrap atoms, each of which has a converter.
        "Wrap",
        # Not affine (neither convex nor concave), so a DCP problem only
        # contains it over constants, which the converter evaluates as a leaf
        # or CallbackParamFold folds.
        "cumprod",
        # Complex2Real removes these from complex arguments. A real or imag
        # left over a real argument has no graph_implementation, so no backend
        # can stuff it.
        "real",
        "imag",
    }

    def test_affine_atoms_declare_diffengine_support(self) -> None:
        """No affine atom can make an auto-selected DIFFENGINE raise.

        Affine atoms survive Dcp2Cone and reach the converter, and CVXPY selects
        DIFFENGINE whenever every atom reports _supports_diffengine(). Walk every
        concrete AffAtom subclass and require one of the following:
        - a converter (ATOM_CONVERTERS, or an atom convert_expr special-cases),
        - a Dcp2Cone canonicalizer that rewrites it away, or
        - an override of _supports_diffengine.
        A new atom with none of these would fail at solve time instead of
        falling back to a tensor backend.
        """
        import inspect

        from cvxpy.atoms.affine.affine_atom import AffAtom
        from cvxpy.reductions.dcp2cone.canonicalizers import CANON_METHODS
        from cvxpy.reductions.solvers.nlp_solvers.diff_engine.registry import (
            ATOM_CONVERTERS,
        )
        from cvxpy.utilities.canonical import Canonical

        def subclasses(cls):
            for sub in cls.__subclasses__():
                yield sub
                yield from subclasses(sub)

        undeclared = sorted(
            cls.__name__ for cls in set(subclasses(AffAtom))
            if not inspect.isabstract(cls)
            and cls.__name__ not in self.EXEMPT
            and cls.__name__ not in ATOM_CONVERTERS
            and cls.__name__ not in ("MulExpression", "multiply")
            and cls not in CANON_METHODS
            and cls._supports_diffengine is Canonical._supports_diffengine
        )
        self.assertEqual(undeclared, [])

    def test_extractor_returns_sparse_arrays(self) -> None:
        """DIFFENGINE problem data returns scipy sparse arrays, not legacy spmatrix."""
        x = cp.Variable(3)
        P0 = np.diag([2.0, 3.0, 4.0])
        constrained = cp.Problem(cp.Minimize(cp.quad_form(x, P0)), [x >= 0])
        data_con, _, _ = constrained.get_problem_data(cp.OSQP, canon_backend=DIFFENGINE)
        for key in (s.P, s.A, s.F):
            if key in data_con and data_con[key] is not None:
                self.assertIsInstance(data_con[key], sp.csc_array)
                self.assertNotIsInstance(data_con[key], sp.spmatrix)

        unconstrained = cp.Problem(cp.Minimize(cp.sum_squares(x - 1.0)))
        data_unc, _, _ = unconstrained.get_problem_data(SOLVER, canon_backend=DIFFENGINE)
        self.assertIsInstance(data_unc[s.A], sp.csc_array)
        self.assertNotIsInstance(data_unc[s.A], sp.spmatrix)
