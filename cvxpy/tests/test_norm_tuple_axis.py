"""
Copyright 2026 The CVXPY Authors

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

import numpy as np
import pytest

import cvxpy as cp

SOLVER = cp.CLARABEL


class TestNormIntegerAxisND:
    """Regression tests for N-D p=2 norms with an integer axis.

    Nonzero integer axes are lowered via a single batched SOC constraint object
    representing one solver cone per fiber (N-D SOCs along an inner axis cannot
    be lowered directly in ConicSolver.format_constraints).
    """

    def setup_method(self) -> None:
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(3, 4, 5))

    def test_norm2_axis1_3d_solves(self) -> None:
        X = cp.Variable((3, 4, 5))
        prob = cp.Problem(
            cp.Minimize(cp.sum(cp.norm(X, 2, axis=1) - cp.sum(X))),
            [X >= -1, X <= 1],
        )
        prob.solve(solver=SOLVER)
        assert prob.status == cp.OPTIMAL
        ref = np.linalg.norm(X.value, 2, axis=1)
        y = cp.norm(X, 2, axis=1)
        assert y.shape == (3, 5)
        assert np.allclose(y.value, ref, atol=1e-6)
        # Solver-level optimum: y.value and problem.value are recomputed
        # from the leaf values, so compare the solver's raw objective with
        # an independent NumPy evaluation of the broadcast objective at the
        # solution (fiber norms minus the total sum, subtracted per entry).
        expected_opt = (ref - X.value.sum()).sum()
        assert np.isclose(prob.solution.opt_val, expected_opt, atol=1e-6)

    @pytest.mark.parametrize("axis", [0, 1, 2, -1, -3])
    def test_norm2_axis_3d_matches_numpy(self, axis: int) -> None:
        y = cp.norm(cp.Constant(self.X), 2, axis=axis)
        expected = np.linalg.norm(self.X, 2, axis=axis)
        assert y.shape == expected.shape
        assert np.allclose(y.value, expected, atol=1e-10)

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_pnorm2_axis_3d_solves(self, axis: int) -> None:
        # Solve with a variable constrained to self.X so the N-D per-fiber
        # SOC canonicalization is actually exercised (a Constant-only
        # expression could be constant-folded and skip the lowering).
        X = cp.Variable(self.X.shape)
        y = cp.norm(X, 2, axis=axis)
        prob = cp.Problem(cp.Minimize(cp.sum(y)), [X == self.X])
        prob.solve(solver=SOLVER)
        assert prob.status == cp.OPTIMAL
        expected = np.linalg.norm(self.X, 2, axis=axis)
        assert y.shape == expected.shape
        assert np.allclose(y.value, expected, atol=1e-6)
        # Solver-level optimum against the independent NumPy reference: the
        # data is fixed, so wrong per-fiber SOCs cannot match by accident.
        assert np.isclose(prob.solution.opt_val, expected.sum(), atol=1e-6)

    def test_pnorm2_axis1_gradient(self) -> None:
        X = cp.Variable((3, 4, 5))
        y = cp.norm(X, 2, axis=1)
        X.value = self.X
        G = np.asarray(y.grad[X].todense())
        # CVXPY convention: grad[i, j] = d(y_flat_F[j]) / d(x_flat_F[i]).
        norms = np.linalg.norm(self.X, 2, axis=1)
        expected = np.zeros((60, 15))
        for i in range(3):
            for k in range(5):
                j = i + 3 * k            # y flat (F-order) index of (i, k)
                for r in range(4):
                    m = i + 3 * r + 12 * k  # x flat (F-order) index of (i, r, k)
                    expected[m, j] = self.X[i, r, k] / norms[i, k]
        assert np.allclose(G, expected, atol=1e-10)

    def test_norm2_axis1_3d_keepdims(self) -> None:
        X = cp.Variable((3, 4, 5))
        y = cp.norm(X, 2, axis=1, keepdims=True)
        prob = cp.Problem(cp.Minimize(cp.sum(y) - cp.sum(X)), [X >= 0, X <= 1])
        prob.solve(solver=SOLVER)
        assert prob.status == cp.OPTIMAL
        assert y.shape == (3, 1, 5)
        ref = np.linalg.norm(X.value, 2, axis=1, keepdims=True)
        assert np.allclose(y.value, ref, atol=1e-6)
        # Solver-level optimum: y.value and problem.value are recomputed from
        # the leaf values, so they stay correct even when the emitted
        # per-fiber SOCs are wrong; solution.opt_val reflects the actual
        # constraints. Each of the 15 fibers minimizes ||x||_2 - sum(x) over
        # [0, 1]^4 at x = ones(4) (norm 2, sum 4): 15 * (2 - 4) = -30.
        ones = np.ones(4)
        expected_opt = 15 * (np.linalg.norm(ones) - ones.sum())
        assert np.isclose(prob.solution.opt_val, expected_opt, atol=1e-6)

    def test_norm2_axis1_3d_keepdims_nonuniform_variable(self) -> None:
        """keepdims=True must emit one SOC per fiber, not reuse the k = 0 slice.

        With keepdims=True the atom shape still contains the reduced axis as
        a size-1 dimension ((3, 1, 5) here), so a cursor that advances only
        over non-reduced axes can misalign and pair input axis 2 with the
        size-1 axis, constraining every t[i, 0, k] to the k = 0 fiber.
        problem.value and y.value are recomputed from the leaf values and
        stay correct even when the emitted SOCs are wrong, so the SOLVER's
        optimal value (problem.solution.opt_val) is compared against NumPy.
        """
        A = np.random.default_rng(6).normal(size=(3, 4, 5))
        X = cp.Variable((3, 4, 5))
        y = cp.norm(X, 2, axis=1, keepdims=True)
        prob = cp.Problem(cp.Minimize(cp.sum(y)), [X == A])
        prob.solve(solver=SOLVER)
        assert prob.status == cp.OPTIMAL
        assert y.shape == (3, 1, 5)
        expected = np.linalg.norm(A, 2, axis=1, keepdims=True)
        # Solver-level optimum: sensitive to the emitted per-fiber SOCs.
        assert np.isclose(prob.solution.opt_val, expected.sum(), atol=1e-6)
        assert np.allclose(y.value, expected, atol=1e-6)
        # The data must vary across both non-reduced dimensions so that a
        # k = 0 fiber reuse cannot coincide with the true norms.
        norms = expected[:, 0, :]
        assert np.ptp(norms, axis=1).max() > 1e-3
        assert np.ptp(norms, axis=0).max() > 1e-3

    def test_perfiber_soc_structure(self) -> None:
        # Build the constraints through the real cp.norm canonicalization
        # path so they come from _pnorm_p2_canon, not hand-written SOCs.
        X = cp.Variable((3, 4, 5))
        prob = cp.Problem(
            cp.Minimize(cp.sum(cp.norm(X, 2, axis=1))), [X == self.X]
        )
        data, _, _ = prob.get_problem_data(cp.CLARABEL)
        assert data["dims"].soc == [5] * 15
        # Solver objective vs an independent NumPy reference: y.value and
        # problem.value are recomputed from the leaf values and stay correct
        # even if the emitted SOCs are wrong. self.X is nonuniform fixed
        # data, so mispaired fibers cannot pass by accident.
        prob.solve(solver=SOLVER)
        assert prob.status == cp.OPTIMAL
        expected = np.linalg.norm(self.X, 2, axis=1)
        assert np.isclose(prob.solution.opt_val, expected.sum(), atol=1e-6)

    @pytest.mark.parametrize("axis", [1, 2])
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_norm2_nd_inner_axis(self, axis: int, keepdims: bool) -> None:
        """Verify batched SOC canonicalization for 3-D 2-norms on nonzero axes.

        Uses a deterministic (2, 3, 4) array with distinct axis sizes and
        nonuniform fiber weights. Checks that _pnorm_p2_canon emits one batched
        SOC constraint object encoding one solver cone per fiber (with
        Fortran-ordered fiber columns), then solves with Clarabel on both SCIPY
        and COO backends and asserts prob.solution.opt_val matches the NumPy
        reference (since norm.value and prob.value are recomputed from leaf
        values and could pass even if the emitted SOC constraints were wrong).
        """
        from cvxpy.reductions.dcp2cone.canonicalizers.pnorm_canon import (
            _pnorm_p2_canon,
        )

        rng = np.random.default_rng(46)
        shape = (2, 3, 4)
        c = rng.standard_normal(shape)
        x = cp.Variable(shape)
        expected = np.linalg.norm(c, axis=axis, keepdims=keepdims)
        norm = cp.norm(x, 2, axis=axis, keepdims=keepdims)

        # Verify one batched SOC object with one solver cone per fiber.
        t, constraints = _pnorm_p2_canon(norm, [x])
        assert t.shape == expected.shape
        assert len(constraints) == 1
        soc = constraints[0]
        assert isinstance(soc, cp.SOC)
        assert soc.cone_sizes() == [shape[axis] + 1] * expected.size
        x.value = c
        expected_cols = np.moveaxis(c, axis, 0).reshape((shape[axis], expected.size), order="F")
        np.testing.assert_allclose(soc.args[1].value, expected_cols)

        # Verify solver-level optimum on both canonicalization backends.
        weights = np.arange(1.0, expected.size + 1.0).reshape(expected.shape, order="F")
        for backend in (cp.SCIPY_CANON_BACKEND, cp.COO_CANON_BACKEND):
            prob = cp.Problem(
                cp.Minimize(cp.sum(cp.multiply(weights, norm))),
                [x == c],
            )
            prob.solve(solver=SOLVER, canon_backend=backend)
            assert prob.status == cp.OPTIMAL
            np.testing.assert_allclose(prob.solution.opt_val, np.sum(weights * expected), rtol=1e-6)
            np.testing.assert_allclose(prob.value, np.sum(weights * expected), rtol=1e-6)
            np.testing.assert_allclose(norm.value, expected, rtol=1e-5, atol=1e-5)

    def test_norm2_nd_empty_tuple_canonicalization(self) -> None:
        """Verify the per-element fallback path when axis=() on a 3-D 2-norm.

        Checks that _pnorm_p2_canon preserves scalar SOC emission for each of
        the 24 elements of a (2, 3, 4) variable, then solves an epigraph
        problem with Clarabel for keepdims in {False, True} and asserts that
        the objective, epigraph values, and dual shape match elementwise |c|.
        """
        from cvxpy.reductions.dcp2cone.canonicalizers.pnorm_canon import (
            _pnorm_p2_canon,
        )

        x = cp.Variable((2, 3, 4))
        expr = cp.pnorm(x, 2, axis=())
        t, constraints = _pnorm_p2_canon(expr, [x])
        assert t.shape == x.shape
        assert len(constraints) == x.size

        # The epigraph solve exercises this route without calling the
        # unsupported NumPy norm evaluation on an empty tuple of axes.
        c = np.arange(24.0).reshape(x.shape) - 11.0
        for keepdims in (False, True):
            y = cp.Variable(x.shape)
            n = cp.pnorm(x, 2, axis=(), keepdims=keepdims)
            prob = cp.Problem(cp.Minimize(cp.sum(y)), [x == c, n <= y])
            prob.solve(solver=SOLVER, canon_backend=cp.SCIPY_CANON_BACKEND)
            assert prob.status == cp.OPTIMAL
            np.testing.assert_allclose(prob.value, np.abs(c).sum(), rtol=1e-6)
            np.testing.assert_allclose(y.value, np.abs(c), atol=1e-5)
            assert prob.constraints[1].dual_value.shape == x.shape

    def test_norm2_nd_zero_sized_fallback(self) -> None:
        """Verify fallback handling for zero-sized 3-D inputs along axis=1.

        With axis=1, shape (2, 0, 4) still produces 8 zero-valued norms (8 SOC
        constraints solved to 0), whereas shape (2, 3, 0) has no output entries
        and emits 0 constraints.
        """
        from cvxpy.reductions.dcp2cone.canonicalizers.pnorm_canon import (
            _pnorm_p2_canon,
        )

        x_empty_reduced = cp.Variable((2, 0, 4))
        norm_empty_reduced = cp.norm(x_empty_reduced, 2, axis=1)
        t_red, cons_red = _pnorm_p2_canon(norm_empty_reduced, [x_empty_reduced])
        assert t_red.shape == (2, 4)
        assert len(cons_red) == 8
        prob = cp.Problem(cp.Minimize(cp.sum(norm_empty_reduced)))
        prob.solve(solver=SOLVER, canon_backend=cp.SCIPY_CANON_BACKEND)
        assert prob.status == cp.OPTIMAL
        assert np.isclose(prob.solution.opt_val, 0.0, atol=1e-6)
        np.testing.assert_allclose(norm_empty_reduced.value, np.zeros((2, 4)), atol=1e-6)

        x_empty_out = cp.Variable((2, 3, 0))
        norm_empty_out = cp.norm(x_empty_out, 2, axis=1)
        t_out, cons_out = _pnorm_p2_canon(norm_empty_out, [x_empty_out])
        assert t_out.shape == (2, 0)
        assert len(cons_out) == 0

    @pytest.mark.parametrize("canon_backend", [cp.SCIPY_CANON_BACKEND, cp.COO_CANON_BACKEND])
    def test_norm2_nd_parameter_duals(self, canon_backend: str) -> None:
        """Verify DPP re-solving and dual recovery for batched 4-D 2-norms.

        Sets up a parameterized (2, 3, 2, 2) epigraph problem with nonuniform
        weights along axis=(1,) and keepdims=True, enforces DPP across two
        parameter shifts on both SCIPY and COO backends, and asserts that
        optimal objectives and constraint duals match the analytical weighted
        norms and unit-vector gradients.
        """
        shape = (2, 3, 2, 2)
        x = cp.Variable(shape)
        target = cp.Parameter(shape)
        norm = cp.pnorm(x, 2, axis=(1,), keepdims=True)
        epigraph = cp.Variable(norm.shape)
        weights = np.arange(1.0, norm.size + 1).reshape(norm.shape, order="F")
        prob = cp.Problem(
            cp.Minimize(cp.sum(cp.multiply(weights, epigraph))),
            [x == target, norm <= epigraph],
        )
        assert prob.is_dpp()
        for shift in (0.0, 2.0):
            c = np.arange(1.0, x.size + 1).reshape(shape, order="F") + shift
            target.value = c
            prob.solve(solver=SOLVER, enforce_dpp=True, canon_backend=canon_backend)
            expected = np.linalg.norm(c, axis=1, keepdims=True)
            assert prob.status == cp.OPTIMAL
            assert prob.constraints[0].dual_value.shape == shape
            assert prob.constraints[1].dual_value.shape == norm.shape
            np.testing.assert_allclose(prob.value, np.sum(weights * expected), rtol=1e-6)
            np.testing.assert_allclose(prob.constraints[1].dual_value, weights, rtol=1e-5)
            np.testing.assert_allclose(
                prob.constraints[0].dual_value,
                -weights * c / expected,
                rtol=1e-4,
            )


class TestNormOneElementTuple:
    """A one-element axis tuple must be equivalent to an integer axis."""

    def setup_method(self) -> None:
        rng = np.random.default_rng(1)
        self.X = rng.normal(size=(3, 4, 5))

    @pytest.mark.parametrize("p", [1, 2, np.inf])
    def test_one_element_tuple_equivalent_to_int(self, p) -> None:
        Xc = cp.Constant(self.X)
        y_int = cp.norm(Xc, p, axis=1)
        y_tup = cp.norm(Xc, p, axis=(1,))
        assert y_tup.shape == y_int.shape
        assert np.allclose(y_tup.value, y_int.value, atol=1e-10)
        expected = np.linalg.norm(self.X, p, axis=1)
        assert np.allclose(y_tup.value, expected, atol=1e-10)

    @pytest.mark.parametrize("p", [1, np.inf])
    def test_one_element_tuple_solves(self, p) -> None:
        X = cp.Variable((3, 4, 5))
        prob = cp.Problem(
            cp.Minimize(cp.sum(cp.norm(X, p, axis=(1,)))),
            [X >= 0, X <= 1],
        )
        prob.solve(solver=SOLVER)
        assert prob.status == cp.OPTIMAL
        expected = np.linalg.norm(X.value, p, axis=1).sum()
        assert np.isclose(prob.value, expected, atol=1e-6)

    @pytest.mark.parametrize(
        "atom, p",
        [(cp.norm1, 1), (cp.norm_inf, np.inf), (cp.pnorm, 2)],
        ids=["norm1", "norm_inf", "pnorm"],
    )
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_direct_atom_one_element_tuple(self, atom, p, keepdims: bool) -> None:
        # cp.norm() normalizes a one-element tuple to an integer before it
        # constructs the atom, so a cp.norm() test never reaches the direct
        # atom validators; call the public atoms themselves (norm1, norm_inf
        # and pnorm are all exported at the top level via
        # "from cvxpy.atoms import *" in cvxpy/__init__.py).
        y = atom(cp.Constant(self.X), axis=(1,), keepdims=keepdims)
        expected = np.linalg.norm(self.X, p, axis=1, keepdims=keepdims)
        assert y.shape == expected.shape
        assert np.allclose(y.value, expected, atol=1e-10)


class TestMatrixNormTupleAxis:
    """Two-element axis tuples: NumPy matrix-norm semantics per slice."""

    def setup_method(self) -> None:
        rng = np.random.default_rng(2)
        self.X = rng.normal(size=(3, 4, 5))

    def test_p2_is_spectral_not_frobenius(self) -> None:
        y = cp.norm(cp.Constant(self.X), 2, axis=(0, 2))
        expected = np.linalg.norm(self.X, 2, axis=(0, 2))
        fro = np.sqrt(
            (np.abs(self.X) ** 2).sum(axis=(0, 2))
        )
        assert y.shape == (4,)
        # Distinguishes spectral from Frobenius: they differ on generic data.
        assert not np.allclose(expected, fro)
        assert np.allclose(y.value, expected, atol=1e-10)

    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    def test_matrix_ord_tuple_matches_numpy(self, p) -> None:
        # Every supported matrix ord applied to each two-axis slice, compared
        # directly against np.linalg.norm (which defines the semantics).
        y = cp.norm(cp.Constant(self.X), p, axis=(0, 2))
        expected = np.linalg.norm(self.X, p, axis=(0, 2))
        assert y.shape == (4,)
        assert np.allclose(y.value, expected, atol=1e-10), p

    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    @pytest.mark.parametrize("axis", [(0, 2), (2, 0)])
    def test_axis_ordering_matches_numpy(self, p, axis) -> None:
        """Both tuple orders must match np.linalg.norm per slice.

        Order matters for ord=1/np.inf (reversing the axes transposes each
        matrix slice), while 2/"fro"/"nuc" are transpose-invariant. Each
        ordering is therefore compared against NumPy directly instead of
        asserting that the two orderings agree universally.
        """
        y = cp.norm(cp.Constant(self.X), p, axis=axis)
        ref = np.linalg.norm(self.X, p, axis=axis)
        assert y.shape == ref.shape, (p, axis)
        assert np.allclose(y.value, ref, atol=1e-10), (p, axis)

    def test_negative_axes(self) -> None:
        a = cp.norm(cp.Constant(self.X), 2, axis=(0, 2))
        b = cp.norm(cp.Constant(self.X), 2, axis=(-3, -1))
        assert np.allclose(a.value, b.value, atol=1e-10)

    def test_keepdims(self) -> None:
        y = cp.norm(cp.Constant(self.X), 2, axis=(0, 2), keepdims=True)
        assert y.shape == (1, 4, 1)
        expected = np.linalg.norm(self.X, 2, axis=(0, 2))
        assert np.allclose(np.ravel(y.value, order="C"), expected, atol=1e-10)

    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    @pytest.mark.parametrize("axis", [None, (0, 1)])
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_2d_matrix_norm_matches_numpy(
        self, p, axis, keepdims: bool
    ) -> None:
        # Nonempty 2-D matrix norms on both dispatch paths: axis=None must
        # behave exactly like the full two-axis tuple, including keepdims
        # (NumPy reduces both matrix axes to a (1, 1) result).
        A = np.arange(12., dtype=float).reshape(3, 4)
        y = cp.norm(cp.Constant(A), p, axis=axis, keepdims=keepdims)
        ref = np.linalg.norm(A, p, axis=axis, keepdims=keepdims)
        assert y.shape == np.shape(ref)
        assert np.allclose(np.ravel(y.value), np.ravel(ref), atol=1e-10)

    def test_4d_tuple_axis(self) -> None:
        # Two-axis tuples on 4-D input: the result is a 2-D array laid out
        # over the remaining axes (C order), matching NumPy.
        Xv = np.random.default_rng(3).normal(size=(2, 3, 4, 5))
        y = cp.norm(cp.Constant(Xv), 2, axis=(0, 2))
        assert y.shape == (3, 5)
        assert np.allclose(y.value, np.linalg.norm(Xv, 2, axis=(0, 2)), atol=1e-10)

    @pytest.mark.parametrize("keepdims", [False, True])
    def test_solve_p2_tuple_matches_numpy(self, keepdims: bool) -> None:
        # Pin X to nonuniform fixed data and compare the solver's raw
        # optimum with an independent NumPy reference: y.value is recomputed
        # from X.value, so it cannot detect wrong cone coefficients alone.
        X = cp.Variable((3, 4, 5))
        y = cp.norm(X, 2, axis=(0, 2), keepdims=keepdims)
        prob = cp.Problem(cp.Minimize(cp.sum(y)), [X == self.X])
        prob.solve(solver=SOLVER)
        assert prob.status == cp.OPTIMAL
        expected = np.linalg.norm(self.X, 2, axis=(0, 2))
        assert y.shape == ((1, 4, 1) if keepdims else (4,))
        assert np.allclose(np.ravel(y.value), expected, atol=1e-6)
        assert np.isclose(prob.solution.opt_val, expected.sum(), atol=1e-6)
        # The reference is spectral rather than Frobenius on this data, so
        # an incorrect cone type cannot match it by accident.
        fro = np.sqrt((np.abs(self.X) ** 2).sum(axis=(0, 2)))
        assert not np.allclose(expected, fro)

    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    def test_full_tuple_pairing_and_numpy(self, p) -> None:
        """A 2-tuple on a 2-D array is a scalar matrix norm (NumPy semantics).

        Every supported ord matches np.linalg.norm for axis=(0, 1); the
        reversed tuple (1, 0) transposes the matrix, so ord=1/np.inf differ
        while 2/"fro"/"nuc" are transpose-invariant.
        """
        Xv = np.arange(12, dtype=float).reshape(3, 4)
        Xc = cp.Constant(Xv)
        a = cp.norm(Xc, p, axis=(0, 1))
        ref = np.linalg.norm(Xv, ord=p)
        assert np.isclose(a.value, ref, atol=1e-10), (p, a.value, ref)
        b = cp.norm(Xc, p, axis=(1, 0))
        ref_b = np.linalg.norm(Xv, ord=p, axis=(1, 0))
        assert np.isclose(b.value, ref_b, atol=1e-10), (p, b.value, ref_b)
        if p in (2, "fro", "nuc"):
            assert np.isclose(a.value, b.value, atol=1e-10)

    def test_full_tuple_single_axis_fro_nuc_rejected(self) -> None:
        # A 1-tuple or int axis on 2-D: 'fro'/'nuc' still raise (single
        # axis has no matrix meaning). The keepdims=(1, 1) result of the
        # full tuple is covered by test_2d_matrix_norm_matches_numpy.
        Xc = cp.Constant(np.arange(12, dtype=float).reshape(3, 4))
        for p in ("fro", "nuc"):
            for axis in (0, 1, (0,), (1,)):
                with pytest.raises(ValueError):
                    cp.norm(Xc, p, axis=axis)

    @pytest.mark.parametrize("keepdims", [False, True])
    def test_solve_nuc_tuple_matches_numpy(self, keepdims: bool) -> None:
        # Same solver-level objective check as p=2, for the nuclear norm.
        X = cp.Variable((3, 4, 5))
        y = cp.norm(X, "nuc", axis=(0, 2), keepdims=keepdims)
        prob = cp.Problem(cp.Minimize(cp.sum(y)), [X == self.X])
        prob.solve(solver=SOLVER)
        assert prob.status == cp.OPTIMAL
        expected = np.linalg.norm(self.X, "nuc", axis=(0, 2))
        assert y.shape == ((1, 4, 1) if keepdims else (4,))
        assert np.allclose(np.ravel(y.value), expected, atol=1e-6)
        assert np.isclose(prob.solution.opt_val, expected.sum(), atol=1e-6)


class TestTupleAxisValidation:
    """Invalid axis tuples must raise informative errors."""

    def test_three_axes_rejected(self) -> None:
        X = cp.Constant(np.zeros((2, 3, 4)))
        with pytest.raises(NotImplementedError, match="two axis entries"):
            cp.norm(X, 2, axis=(0, 1, 2))

    def test_duplicate_axes_rejected(self) -> None:
        X = cp.Constant(np.zeros((2, 3, 4)))
        with pytest.raises(ValueError, match="duplicate entries"):
            cp.norm(X, 2, axis=(1, 1))

    def test_empty_tuple_rejected(self) -> None:
        X = cp.Constant(np.zeros((2, 3)))
        with pytest.raises(ValueError, match="empty"):
            cp.norm(X, 2, axis=())

    def test_pnorm_multi_axis_tuple_rejected(self) -> None:
        X = cp.Constant(np.zeros((2, 3, 4)))
        with pytest.raises(ValueError, match="pnorm"):
            cp.pnorm(X, 2, axis=(0, 2))

    def test_norm1_multi_axis_tuple_rejected(self) -> None:
        X = cp.Constant(np.zeros((2, 3, 4)))
        with pytest.raises(ValueError, match="norm1"):
            cp.norm1(X, axis=(0, 2))

    def test_norm_inf_multi_axis_tuple_rejected(self) -> None:
        X = cp.Constant(np.zeros((2, 3, 4)))
        with pytest.raises(ValueError, match="norm_inf"):
            cp.norm_inf(X, axis=(0, 2))


class TestUnsupportedMatrixNormOrder:
    """Unsupported matrix-norm orders must be rejected before the empty-input
    shortcut, where no per-slice _matrix_norm call would raise."""

    @pytest.mark.parametrize("p", [3, "invalid"])
    def test_empty_reduced_axis_rejects_order(self, p) -> None:
        X = cp.Constant(np.zeros((0, 4, 5)))
        with pytest.raises(RuntimeError, match="Unsupported matrix norm"):
            cp.norm(X, p, axis=(0, 2))

    @pytest.mark.parametrize("p", [3, "invalid"])
    def test_empty_remaining_axis_rejects_order(self, p) -> None:
        X = cp.Constant(np.zeros((3, 0, 5)))
        with pytest.raises(RuntimeError, match="Unsupported matrix norm"):
            cp.norm(X, p, axis=(0, 2))

    @pytest.mark.parametrize("p", [3, "invalid"])
    @pytest.mark.parametrize("axis", [None, (0, 1)])
    def test_nonempty_matrix_rejects_order(self, p, axis) -> None:
        # Exercises the _matrix_norm unsupported-order RuntimeError, which
        # had no test coverage.
        X = cp.Constant(np.ones((3, 4)))
        with pytest.raises(RuntimeError, match="Unsupported matrix norm"):
            cp.norm(X, p, axis=axis)


class TestEmptyAxes:
    """Empty-size inputs: NumPy defines every supported matrix norm of an
    empty array as 0, so cvxpy must return a zero constant of the
    NumPy-consistent output shape (also bypassing per-slice construction)."""

    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    def test_empty_remaining_axis(self, p) -> None:
        # No slices exist: the output itself is zero-size.
        Xv = np.zeros((3, 0, 5))
        y = cp.norm(cp.Constant(Xv), p, axis=(0, 2))
        ref = np.linalg.norm(Xv, p, axis=(0, 2))
        assert y.shape == ref.shape == (0,)
        assert np.asarray(y.value).size == 0

    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    def test_empty_remaining_axis_keepdims(self, p) -> None:
        y = cp.norm(cp.Constant(np.zeros((3, 0, 5))), p, axis=(0, 2), keepdims=True)
        ref = np.linalg.norm(np.zeros((3, 0, 5)), p, axis=(0, 2), keepdims=True)
        assert y.shape == ref.shape == (1, 0, 1)

    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    def test_empty_reduced_axes(self, p) -> None:
        # Slices exist but each is (0, 5); every norm is 0. The p='nuc' and
        # p=inf cases also guard against slice-value quirks resurfacing.
        y = cp.norm(cp.Constant(np.zeros((0, 4, 5))), p, axis=(0, 2))
        assert y.shape == (4,)
        assert np.allclose(np.asarray(y.value), np.zeros(4))

    @pytest.mark.parametrize("shape", [(0, 4), (4, 0)])
    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    @pytest.mark.parametrize("axis", [None, (0, 1)])
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_empty_matrix_norm_matches_numpy(
        self, shape, p, axis, keepdims: bool
    ) -> None:
        # Empty 2-D matrices take the early matrix-norm dispatch, which must
        # not bypass the empty-input policy: NumPy defines every supported
        # matrix norm of an empty array as 0 ((1, 1) with keepdims), and
        # axis=None must behave exactly like the full two-axis tuple.
        Xv = np.zeros(shape)
        y = cp.norm(cp.Constant(Xv), p, axis=axis, keepdims=keepdims)
        ref = np.linalg.norm(Xv, p, axis=axis, keepdims=keepdims)
        assert y.shape == np.shape(ref)
        assert np.allclose(np.ravel(y.value), np.ravel(ref))


class TestNDTupleAxisBeyond4D:
    """No artificial ndim ceiling: two-element tuple axes work on inputs
    above 4-D. N-D expressions and N-D reshape targets are supported under
    the current ALLOW_ND_EXPR configuration, so reducing two axes from a
    5-D input leaves a 3-D batch result, and a 6-D input reduced over two
    axes yields a 4-D result.
    """

    def setup_method(self) -> None:
        self.X = np.random.default_rng(4).normal(size=(2, 3, 4, 5, 6))
        self.axes = (1, 3)

    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    def test_5d_tuple_axis_matches_numpy(self, p) -> None:
        # Every supported matrix norm on every 2-axis slice of a 5-D input,
        # compared directly against NumPy (which defines the semantics).
        y = cp.norm(cp.Constant(self.X), p, axis=self.axes)
        ref = np.linalg.norm(self.X, p, axis=self.axes)
        assert y.shape == ref.shape == (2, 4, 6)
        assert np.allclose(y.value, ref, atol=1e-10), p

    def test_5d_keepdims_true(self) -> None:
        y = cp.norm(cp.Constant(self.X), 2, axis=self.axes, keepdims=True)
        ref = np.linalg.norm(self.X, 2, axis=self.axes, keepdims=True)
        assert y.shape == ref.shape == (2, 1, 4, 1, 6)
        assert np.allclose(
            np.ravel(y.value, order="C"),
            np.ravel(ref, order="C"),
            atol=1e-10,
        )

    @pytest.mark.parametrize("p", [1, 2, np.inf, "fro", "nuc"])
    @pytest.mark.parametrize("axis", [(1, 3), (3, 1)])
    def test_5d_reversed_tuple_order(self, p, axis) -> None:
        # Reversing the tuple transposes each matrix slice: ord=1 and
        # ord=np.inf are transpose-sensitive and must match NumPy per
        # ordering, while 2/"fro"/"nuc" are transpose-invariant.
        y = cp.norm(cp.Constant(self.X), p, axis=axis)
        ref = np.linalg.norm(self.X, p, axis=axis)
        assert y.shape == ref.shape, (p, axis)
        assert np.allclose(y.value, ref, atol=1e-10), (p, axis)

    def test_5d_variable_solve_exercises_canonicalization(self) -> None:
        # A Constant-only expression can be constant-folded, so solve with a
        # Variable constrained to self.X: this exercises the actual
        # canonicalization of the stacked per-slice matrix norms (hstack of
        # the per-slice entries, reshaped into the 3-D batch shape).
        X = cp.Variable(self.X.shape)
        y = cp.norm(X, 2, axis=self.axes)
        prob = cp.Problem(cp.Minimize(cp.sum(y)), [X == self.X])
        prob.solve(solver=SOLVER)
        assert prob.status == cp.OPTIMAL
        ref = np.linalg.norm(self.X, 2, axis=self.axes)
        assert y.shape == (2, 4, 6)
        assert np.allclose(y.value, ref, atol=1e-6)
        # Solver-level optimum vs the independent NumPy reference (fixed data).
        assert np.isclose(prob.solution.opt_val, ref.sum(), atol=1e-6)

    def test_6d_to_4d_result_shape(self) -> None:
        # A 6-D input with a two-element tuple reduces two axes; the result
        # keeps the remaining four axes, proving there is no artificial
        # ndim ceiling on inputs or results.
        Xv = np.random.default_rng(5).normal(size=(2, 3, 4, 5, 6, 7))
        y = cp.norm(cp.Constant(Xv), 2, axis=(1, 4))
        ref = np.linalg.norm(Xv, 2, axis=(1, 4))
        # Remaining axes (0, 2, 3, 5) with sizes (2, 4, 5, 7).
        assert y.shape == ref.shape == (2, 4, 5, 7)
        assert np.allclose(y.value, ref, atol=1e-10)
