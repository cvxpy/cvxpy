"""
Copyright 2013 Steven Diamond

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

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import cvxpy as cp
import cvxpy.lin_ops.lin_utils as lu
from cvxpy import Minimize, Problem
from cvxpy.expressions.constants import Constant, Parameter
from cvxpy.expressions.variable import Variable
from cvxpy.reductions.complex2real.canonicalizers.variable_canon import variable_canon
from cvxpy.reductions.complex2real.complex2real import Complex2Real
from cvxpy.reductions.solution import Solution
from cvxpy.reductions.solvers.defines import INSTALLED_MI_SOLVERS
from cvxpy.tests.base_test import BaseTest


class TestComplex2RealAccepts(BaseTest):
    def test_accepts_returns_bool(self) -> None:
        """Complex2Real.accepts() should return bool, not None."""
        reduction = Complex2Real()
        # Complex problem should be accepted
        x = Variable((2, 2), complex=True)
        prob = Problem(Minimize(cp.norm(x, 'fro')), [x == np.eye(2)])
        self.assertIs(reduction.accepts(prob), True)
        # Real problem should not be accepted
        y = Variable((2, 2))
        prob_real = Problem(Minimize(cp.norm(y, 'fro')), [y == np.eye(2)])
        self.assertIs(reduction.accepts(prob_real), False)
class TestComplex2RealAttributes(BaseTest):

    def test_hermitian_variable_canon_returns_real_and_imag(self) -> None:
        """Test Hermitian complex variable canonicalizes to real and imaginary matrix parts."""

        X = Variable((3, 3), hermitian=True)
        real2imag = {X.id: lu.get_id()}

        real, imag = variable_canon(X, None, None, real2imag)

        self.assertEqual(real.shape, (3, 3))
        self.assertEqual(imag.shape, (3, 3))
        self.assertTrue(real.attributes.get("symmetric"))
        self.assertFalse(real.attributes.get("complex"))
        self.assertFalse(real.attributes.get("hermitian"))

    def test_complex_diag_attribute_preservation(self) -> None:
        """Test diag attribute is preserved when splitting a general complex variable."""

        X = Variable((4, 4), complex=True, diag=True)
        real2imag = {X.id: lu.get_id()}

        real, imag = variable_canon(X, None, None, real2imag)

        self.assertTrue(real.attributes.get("diag"))
        self.assertTrue(imag.attributes.get("diag"))
        self.assertFalse(real.attributes.get("complex"))
        self.assertFalse(imag.attributes.get("complex"))

    def test_complex_psd_attribute_trace_problem(self) -> None:
        """Regression test for complex=True, PSD=True preserving PSD domain."""

        X = cp.Variable((2, 2), complex=True, PSD=True)
        prob = cp.Problem(
            cp.Maximize(cp.real(X[0, 1] + X[1, 0])),
            [cp.real(cp.trace(X)) == 1],
        )

        val = prob.solve(solver=cp.CLARABEL)

        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(val, 1.0, places=5)

    def test_complex_psd_attribute_matches_explicit_constraint(self) -> None:
        """complex=True, PSD=True should match X >> 0 on a bounded problem."""

        X_attr = cp.Variable((2, 2), complex=True, PSD=True)
        prob_attr = cp.Problem(
            cp.Maximize(cp.real(X_attr[0, 1] + X_attr[1, 0])),
            [cp.real(cp.trace(X_attr)) == 1],
        )

        X_constr = cp.Variable((2, 2), complex=True)
        prob_constr = cp.Problem(
            cp.Maximize(cp.real(X_constr[0, 1] + X_constr[1, 0])),
            [cp.real(cp.trace(X_constr)) == 1, X_constr >> 0],
        )

        val_attr = prob_attr.solve(solver=cp.CLARABEL)
        val_constr = prob_constr.solve(solver=cp.CLARABEL)

        self.assertEqual(prob_attr.status, cp.OPTIMAL)
        self.assertEqual(prob_constr.status, cp.OPTIMAL)
        self.assertAlmostEqual(val_attr, val_constr, places=5)
        self.assertAlmostEqual(val_attr, 1.0, places=5)

    def test_complex_nsd_attribute_trace_problem(self) -> None:
        """Regression test for complex=True, NSD=True preserving NSD domain."""
        X = cp.Variable((2, 2), complex=True, NSD=True)
        prob = cp.Problem(
            cp.Minimize(cp.real(X[0, 1] + X[1, 0])),
            [cp.real(cp.trace(X)) == -1],
        )

        val = prob.solve(solver=cp.CLARABEL)

        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(val, -1.0, places=5)

    def test_complex_psd_real_part_preserves_psd(self) -> None:
        """Test PSD attribute is preserved on the real split variable."""
        X = Variable((3, 3), complex=True, PSD=True)
        real2imag = {X.id: lu.get_id()}

        real, imag = variable_canon(X, None, None, real2imag)

        self.assertTrue(real.attributes.get("PSD"))
        self.assertFalse(imag.attributes.get("PSD") if hasattr(imag, "attributes") else False)

    def test_complex_sign_attributes_raise(self) -> None:
        """Complex variables cannot use real-valued sign attributes."""
        invalid_attrs = [
            {"nonneg": True},
            {"nonpos": True},
            {"pos": True},
            {"neg": True},
        ]

        for attrs in invalid_attrs:
            with self.assertRaises(ValueError):
                cp.Variable((2, 2), complex=True, **attrs)

    def test_imag_sign_attributes_raise(self) -> None:
        """Imaginary variables cannot use real-valued sign attributes."""
        invalid_attrs = [
            {"nonneg": True},
            {"nonpos": True},
            {"pos": True},
            {"neg": True},
        ]

        for attrs in invalid_attrs:
            with self.assertRaises(ValueError):
                cp.Variable((2, 2), imag=True, **attrs)

    def test_imag_diag_attribute_preservation(self) -> None:
        """Test diag attribute is preserved when splitting an imaginary variable."""
        X = Variable((4, 4), imag=True, diag=True)
        real2imag = {X.id: lu.get_id()}

        real, imag = variable_canon(X, None, None, real2imag)

        self.assertIsNone(real)
        self.assertTrue(imag.attributes.get("diag"))
        self.assertFalse(imag.attributes.get("imag"))

    def test_complex_sparsity_attribute_preservation(self) -> None:
        """Test sparsity attribute is preserved when splitting a general complex variable."""
        sparsity = ([0, 1], [1, 2])
        X = Variable((3, 3), complex=True, sparsity=sparsity)
        real2imag = {X.id: lu.get_id()}

        real, imag = variable_canon(X, None, None, real2imag)

        self.assertEqual(real.attributes.get("sparsity"), sparsity)
        self.assertEqual(imag.attributes.get("sparsity"), sparsity)
        self.assertFalse(real.attributes.get("complex"))
        self.assertFalse(imag.attributes.get("complex"))

    def test_imag_sparsity_attribute_preservation(self) -> None:
        """Test sparsity attribute is preserved when splitting an imaginary variable."""
        sparsity = ([0, 1], [1, 2])
        X = Variable((3, 3), imag=True, sparsity=sparsity)
        real2imag = {X.id: lu.get_id()}

        real, imag = variable_canon(X, None, None, real2imag)

        self.assertIsNone(real)
        self.assertEqual(imag.attributes.get("sparsity"), sparsity)
        self.assertFalse(imag.attributes.get("imag"))

    def test_hermitian_sparsity_attribute_rejected(self) -> None:
        """Hermitian and sparsity attributes are mutually exclusive."""
        with pytest.raises(ValueError, match="cannot have more than one"):
            cp.Variable((3, 3), hermitian=True, sparsity=([0], [1]))

    def test_hermitian_diag_attribute_rejected(self) -> None:
        """Hermitian and diagonal attributes are mutually exclusive."""
        with pytest.raises(ValueError, match="cannot have more than one"):
            cp.Variable((3, 3), hermitian=True, diag=True)

class TestComplex(BaseTest):
    """ Unit tests for the expression/expression module. """

    def test_variable(self) -> None:
        """Test the Variable class.
        """
        x = Variable(2, complex=False)
        y = Variable(2, complex=True)
        z = Variable(2, imag=True)

        assert not x.is_complex()
        assert not x.is_imag()
        assert y.is_complex()
        assert not y.is_imag()
        assert z.is_complex()
        assert z.is_imag()

        with self.assertRaises(Exception) as cm:
            x.value = np.array([1j, 0.])
        self.assertEqual(str(cm.exception), "Variable value must be real.")

        y.value = np.array([1., 0.])
        y.value = np.array([1j, 0.])

        with self.assertRaises(Exception) as cm:
            z.value = np.array([1., 0.])
        self.assertEqual(str(cm.exception), "Variable value must be imaginary.")

    def test_parameter(self) -> None:
        """Test the parameter class.
        """
        x = Parameter(2, complex=False)
        y = Parameter(2, complex=True)
        z = Parameter(2, imag=True)

        assert not x.is_complex()
        assert not x.is_imag()
        assert y.is_complex()
        assert not y.is_imag()
        assert z.is_complex()
        assert z.is_imag()

        with self.assertRaises(Exception) as cm:
            x.value = np.array([1j, 0.])
        self.assertEqual(str(cm.exception), "Parameter value must be real.")

        y.value = np.array([1., 0.])
        y.value = np.array([1j, 0.])

        with self.assertRaises(Exception) as cm:
            z.value = np.array([1., 0.])
        self.assertEqual(str(cm.exception), "Parameter value must be imaginary.")

    def test_scalar_complex_value(self) -> None:
        """Python complex scalars must be accepted as leaf values.

        Leaf.project used to call .astype on the raw value, which built-in
        complex does not have.
        """
        p = Parameter(complex=True)
        p.value = 2 + 3j
        self.assertEqual(p.value, 2 + 3j)
        z = Variable(complex=True)
        z.value = 2 + 3j
        self.assertEqual(z.value, 2 + 3j)

    def test_constant(self) -> None:
        """Test the parameter class.
        """
        x = Constant(2)
        y = Constant(2j+1)
        z = Constant(2j)

        assert not x.is_complex()
        assert not x.is_imag()
        assert y.is_complex()
        assert not y.is_imag()
        assert z.is_complex()
        assert z.is_imag()

    def test_objective(self) -> None:
        """Test objectives.
        """
        x = Variable(complex=True)
        with self.assertRaises(Exception) as cm:
            Minimize(x)
        self.assertEqual(str(cm.exception), "The 'minimize' objective must be real valued.")

        with self.assertRaises(Exception) as cm:
            cp.Maximize(x)
        self.assertEqual(str(cm.exception), "The 'maximize' objective must be real valued.")

    def test_arithmetic(self) -> None:
        """Test basic arithmetic expressions.
        """
        x = Variable(complex=True)
        y = Variable(imag=True)
        z = Variable()

        expr = x + z
        assert expr.is_complex()
        assert not expr.is_imag()

        expr = y + z
        assert expr.is_complex()
        assert not expr.is_imag()

        expr = y*z
        assert expr.is_complex()
        assert expr.is_imag()

        expr = y*y
        assert not expr.is_complex()
        assert not expr.is_imag()

        expr = y/2
        assert expr.is_complex()
        assert expr.is_imag()

        expr = y/1j
        assert not expr.is_complex()
        assert not expr.is_imag()

        A = np.ones((2, 2))
        expr = (A*A)*y
        assert expr.is_complex()
        assert expr.is_imag()

    def test_real(self) -> None:
        """Test real.
        """
        A = np.ones((2, 2))
        expr = Constant(A) + 1j*Constant(A)
        expr = cp.real(expr)
        assert expr.is_real()
        assert not expr.is_complex()
        assert not expr.is_imag()
        self.assertItemsAlmostEqual(expr.value, A)

        x = Variable(complex=True)
        expr = cp.imag(x) + cp.real(x)
        assert expr.is_real()

    def test_imag(self) -> None:
        """Test imag.
        """
        A = np.ones((2, 2))
        expr = Constant(A) + 2j*Constant(A)
        expr = cp.imag(expr)
        assert expr.is_real()
        assert not expr.is_complex()
        assert not expr.is_imag()
        self.assertItemsAlmostEqual(expr.value, 2*A)

    def test_imag_of_convex_complex_expression(self) -> None:
        x = cp.Variable()
        y = cp.Variable()
        prob = cp.Problem(cp.Minimize(cp.imag(cp.square(x) + 1j * y)), [x >= 1, y >= 2])
        self.assertAlmostEqual(prob.solve(solver=cp.CLARABEL), 2)

    def test_conj(self) -> None:
        """Test imag.
        """
        A = np.ones((2, 2))
        expr = Constant(A) + 1j*Constant(A)
        expr = cp.conj(expr)
        assert not expr.is_real()
        assert expr.is_complex()
        assert not expr.is_imag()
        self.assertItemsAlmostEqual(expr.value, A - 1j*A)

    def test_affine_atoms_canon(self) -> None:
        """Test canonicalization for affine atoms.
        """
        # Scalar.
        x = Variable()
        expr = cp.imag(x + 1j*x)
        prob = Problem(Minimize(expr), [x >= 0])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, 0)
        self.assertAlmostEqual(x.value, 0)

        x = Variable(imag=True)
        expr = 1j*x
        prob = Problem(Minimize(expr), [cp.imag(x) <= 1])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, -1)
        self.assertAlmostEqual(x.value, 1j)

        x = Variable(2)
        expr = x*1j
        prob = Problem(Minimize(expr[0]*1j + expr[1]*1j), [cp.real(x + 1j) >= 1])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, -np.inf)
        prob = Problem(Minimize(expr[0]*1j + expr[1]*1j), [cp.real(x + 1j) <= 1])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, -2)
        self.assertItemsAlmostEqual(x.value, [1, 1])
        prob = Problem(Minimize(expr[0]*1j + expr[1]*1j), [cp.real(x + 1j) >= 1, cp.conj(x) <= 0])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, np.inf)

        x = Variable((2, 2))
        y = Variable((3, 2), complex=True)
        expr = cp.vstack([x, y])
        prob = Problem(Minimize(cp.sum(cp.imag(cp.conj(expr)))),
                       [x == 0, cp.real(y) == 0, cp.imag(y) <= 1])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, -6)
        self.assertItemsAlmostEqual(y.value, 1j*np.ones((3, 2)))
        self.assertItemsAlmostEqual(x.value, np.zeros((2, 2)))

        x = Variable((2, 2))
        y = Variable((3, 2), complex=True)
        expr = cp.vstack([x, y])
        prob = Problem(Minimize(cp.sum(cp.imag(expr.T.conjugate()))),
                       [x == 0, cp.real(y) == 0, cp.imag(y) <= 1])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, -6)
        self.assertItemsAlmostEqual(y.value, 1j*np.ones((3, 2)))
        self.assertItemsAlmostEqual(x.value, np.zeros((2, 2)))

    def test_params(self) -> None:
        """Test with parameters.
        """
        p = cp.Parameter(imag=True, value=1j)
        x = Variable(2, complex=True)
        prob = Problem(cp.Maximize(cp.sum(cp.imag(x) + cp.real(x))), [cp.abs(p*x) <= 2])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, 4*np.sqrt(2))
        val = np.ones(2)*np.sqrt(2)
        self.assertItemsAlmostEqual(x.value, val + 1j*val)

    def test_complex_ndarray(self) -> None:
        """Test ndarray of type complex64 and complex128.
        """
        x = Variable()
        z = np.full(1, 1j, dtype=np.complex64)
        x.value = 0
        expr = x + z
        assert np.isclose(expr.value, z)

        z = np.full(1, 1j, dtype=np.complex128)
        expr = x + z
        assert np.isclose(expr.value, z)

    def test_missing_imag(self) -> None:
        """Test problems where imaginary is missing.
        """
        Z = Variable((2, 2), hermitian=True)
        constraints = [cp.trace(cp.real(Z)) == 1]
        obj = cp.Minimize(0)
        prob = cp.Problem(obj, constraints)
        prob.solve(solver="SCS")

        Z = Variable((2, 2), imag=True)
        obj = cp.Minimize(cp.trace(cp.real(Z)))
        prob = cp.Problem(obj, constraints)
        result = prob.solve(solver="SCS")
        self.assertAlmostEqual(result, 0)

    def test_abs(self) -> None:
        """Test with absolute value.
        """
        x = Variable(2, complex=True)
        prob = Problem(cp.Maximize(cp.sum(cp.imag(x) + cp.real(x))), [cp.abs(x) <= 2])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, 4*np.sqrt(2))
        val = np.ones(2)*np.sqrt(2)
        self.assertItemsAlmostEqual(x.value, val + 1j*val)

    def test_soc(self) -> None:
        """Test with SOC.
        """
        x = Variable(2, complex=True)
        t = Variable()
        prob = Problem(cp.Minimize(t), [cp.SOC(t, x), x == 2j])
        result = prob.solve(solver="SCS", eps=1e-6)
        self.assertAlmostEqual(result, 2*np.sqrt(2))
        self.assertItemsAlmostEqual(x.value, [2j, 2j])

    def test_pnorm(self) -> None:
        """Test complex with pnorm.
        """
        x = Variable((1, 2), complex=True)
        prob = Problem(cp.Maximize(cp.sum(cp.imag(x) + cp.real(x))), [cp.norm1(x) <= 2])
        result = prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(result, 2*np.sqrt(2))
        val = np.ones(2)*np.sqrt(2)/2
        # self.assertItemsAlmostEqual(x.value, val + 1j*val)

        x = Variable((2, 2), complex=True)
        prob = Problem(cp.Maximize(cp.sum(cp.imag(x) + cp.real(x))),
                       [cp.pnorm(x, p=2) <= np.sqrt(8)])
        result = prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(result, 8)
        val = np.ones((2, 2))
        self.assertItemsAlmostEqual(x.value, val + 1j*val)

    def test_matrix_norms(self) -> None:
        """Test matrix norms.
        """
        P = np.arange(8) - 2j*np.arange(8)
        P = np.reshape(P, (2, 4))
        sigma_max = np.linalg.norm(P, 2)
        X = Variable((2, 4), complex=True)
        prob = Problem(Minimize(cp.norm(X, 2)), [X == P])
        result = prob.solve(solver="SCS")
        self.assertAlmostEqual(result, sigma_max, places=1)

        norm_nuc = np.linalg.norm(P, 'nuc')
        X = Variable((2, 4), complex=True)
        prob = Problem(Minimize(cp.norm(X, 'nuc')), [X == P])
        result = prob.solve(solver=cp.SCS, eps=1e-4)
        self.assertAlmostEqual(result, norm_nuc, places=1)

    def test_log_det(self) -> None:
        """Test log det.
        """
        P = np.arange(9) - 2j*np.arange(9)
        P = np.reshape(P, (3, 3))
        P = np.conj(P.T).dot(P)/100 + np.eye(3)*.1
        logdet_value = cp.log_det(P).value
        X = Variable((3, 3), complex=True)
        objective = cp.log_det(X)
        prob = Problem(cp.Maximize(objective), [X == P])
        result = prob.solve(solver=cp.SCS, eps=1e-6)
        self.assertAlmostEqual(result, logdet_value, places=2)
        objective_value = objective.value
        _, ld = np.linalg.slogdet(P)
        self.assertAlmostEqual(objective_value, ld, places=3)

        # Test case for Issue 1816.
        #   The optimal solution is the identity matrix scaled by 3.
        #   NumPy's slogdet function returns a sign "s" with a tiny complex
        #   part which causes 1 == s to fail.
        cons = [X >> 0, cp.real(cp.trace(X)) <= 9]
        obj = cp.Maximize(cp.log_det(X))
        prob = cp.Problem(objective=obj, constraints=cons)
        prob.solve(solver=cp.SCS, eps=1e-6)
        self.assertAlmostEqual(obj.value, 3*np.log(3))

    def test_eigval_atoms(self) -> None:
        """Test eigenvalue atoms.
        """
        P = np.arange(9) - 2j*np.arange(9)
        P = np.reshape(P, (3, 3))
        P1 = np.conj(P.T).dot(P)/10 + np.eye(3)*.1
        P2 = np.array([[10, 1j, 0], [-1j, 10, 0], [0, 0, 1]])
        for P in [P1, P2]:
            value = cp.lambda_max(P).value
            X = Variable(P.shape, complex=True)
            prob = Problem(cp.Minimize(cp.lambda_max(X)), [X == P])
            result = prob.solve(solver=cp.SCS, eps=1e-6)
            self.assertAlmostEqual(result, value, places=2)

            eigs = np.linalg.eigvals(P).real
            value = cp.sum_largest(eigs, 2).value
            X = Variable(P.shape, complex=True)
            prob = Problem(cp.Minimize(cp.lambda_sum_largest(X, 2)), [X == P])
            result = prob.solve(solver=cp.SCS, eps=1e-8)
            self.assertAlmostEqual(result, value, places=3)
            self.assertItemsAlmostEqual(X.value, P, places=3)

            value = cp.sum_smallest(eigs, 2).value
            X = Variable(P.shape, complex=True)
            prob = Problem(cp.Maximize(cp.lambda_sum_smallest(X, 2)), [X == P])
            result = prob.solve(solver=cp.SCS, eps=1e-6)
            self.assertAlmostEqual(result, value, places=3)

    def test_lambda_sum_largest_real_arg(self) -> None:
        """lambda_sum_largest of a real matrix must survive Complex2Real unchanged.

        Complex2Real used to double k for real (symmetric) arguments whenever
        the problem contained any unrelated complex expression.
        """
        X = Variable((3, 3), symmetric=True)
        constraints = [cp.lambda_sum_largest(X, 2) <= 5, X >> 0, X << 10 * np.eye(3)]
        objective = cp.Maximize(cp.trace(X))
        ref = Problem(objective, constraints).solve(solver="CLARABEL")
        self.assertAlmostEqual(ref, 7.5, places=4)

        z = Variable(complex=True)
        result = Problem(objective, constraints + [cp.abs(z) <= 1]).solve(solver="CLARABEL")
        self.assertAlmostEqual(result, ref, places=4)
        self.assertLessEqual(cp.lambda_sum_largest(X, 2).value, 5 + 1e-4)

    def test_complex_quadratic_product(self) -> None:
        """Check that x.T @ P @ x matches NumPy without conjugating complex x."""
        x = Variable(2, complex=True)
        P = np.eye(2)
        expr = x.T @ P @ x
        x.value = np.array([1 + 1j, 2])

        np.testing.assert_allclose(expr.value, x.value.T @ P @ x.value)
        assert expr.is_complex()

    def test_imaginary_quadratic_product_dcp(self) -> None:
        """Minimizing x.T @ I @ x violates DCP since it is concave for imaginary x."""
        x = Variable(2, imag=True)
        problem = Problem(Minimize(x.T @ np.eye(2) @ x))

        assert not problem.is_dcp()

    def test_quad_form(self) -> None:
        """Test quad_form atom.
        """
        # Create a random positive definite Hermitian matrix for all tests.
        np.random.seed(42)
        P = np.random.randn(3, 3) - 1j*np.random.randn(3, 3)
        P = np.conj(P.T).dot(P)

        # Solve a problem with real variable
        b = np.arange(3)
        x = Variable(3, complex=False)
        value = cp.quad_form(b, P).value
        prob = Problem(cp.Minimize(cp.quad_form(x, P)), [x == b])
        result = prob.solve(solver="CLARABEL")
        self.assertAlmostEqual(result, value)

        # Solve a problem with complex variable
        b = np.arange(3) + 3j*(np.arange(3) + 10)
        x = Variable(3, complex=True)
        value = cp.quad_form(b, P).value
        prob = Problem(cp.Minimize(cp.quad_form(x, P)), [x == b])
        result = prob.solve(solver="CLARABEL")
        normalization = max(abs(result), abs(value))
        self.assertAlmostEqual(result / normalization, value / normalization, places=5)

        # Solve a problem with an imaginary variable
        b = 3j*(np.arange(3) + 10)
        x = Variable(3, imag=True)
        value = cp.quad_form(b, P).value
        expr = cp.quad_form(x, P)
        prob = Problem(cp.Minimize(expr), [x == b])
        result = prob.solve(solver="CLARABEL")
        normalization = max(abs(result), abs(value))
        self.assertAlmostEqual(result / normalization, value / normalization)

        P_nsd = -P
        x_nsd = cp.Variable(3, complex=True)
        expr_nsd = cp.quad_form(x_nsd, P_nsd)
        prob = cp.Problem(cp.Maximize(expr_nsd), [cp.norm(x_nsd) <= 1])
        prob.solve(solver="CLARABEL")
        self.assertEqual(prob.status, cp.OPTIMAL)

    def test_matrix_frac(self) -> None:
        """Test matrix_frac atom.
        """
        P = np.array([[10, 1j], [-1j, 10]])
        Y = Variable((2, 2), complex=True)
        b = np.arange(2)
        x = Variable(2, complex=False)
        value = cp.matrix_frac(b, P).value
        expr = cp.matrix_frac(x, Y)
        prob = Problem(cp.Minimize(expr), [x == b, Y == P])
        result = prob.solve(solver=cp.SCS, eps=1e-6, max_iters=7500, verbose=True)
        self.assertAlmostEqual(result, value, places=3)

        b = (np.arange(2) + 3j*(np.arange(2) + 10))
        x = Variable(2, complex=True)
        value = cp.matrix_frac(b, P).value
        expr = cp.matrix_frac(x, Y)
        prob = Problem(cp.Minimize(expr), [x == b, Y == P])
        result = prob.solve(solver=cp.SCS, eps=1e-6)
        self.assertAlmostEqual(result, value, places=3)

        b = (np.arange(2) + 10)/10j
        x = Variable(2, imag=True)
        value = cp.matrix_frac(b, P).value
        expr = cp.matrix_frac(x, Y)
        prob = Problem(cp.Minimize(expr), [x == b, Y == P])
        result = prob.solve(solver=cp.SCS, eps=1e-5, max_iters=7500)
        self.assertAlmostEqual(result, value, places=3)

    def test_convolve(self) -> None:
        """Test convolve atom with complex variables.

        Tests the factorization (x - j)(x + 1) = x^2 + (1-j)x - j
        by solving for both factors in the convolution.
        """
        # Test with both cp.conv and cp.convolve
        for conv_fn in [cp.conv, cp.convolve]:
            # Expected product: x^2 + (1-j)x - j = [-j, 1-j, 1]
            expected_product = np.array([-1j, 1 - 1j, 1])

            # Case 1: Solve for factor_b (real variable) given complex factor_a
            # factor_a * factor_b = expected_product, where factor_a = [-j, 1]
            factor_a = np.array([-1j, 1])
            factor_b_var = cp.Variable(2, complex=False)
            product1 = conv_fn(factor_a, factor_b_var)
            assert product1.is_complex()
            objective1 = cp.Minimize(cp.norm(product1 - expected_product))
            prob1 = cp.Problem(objective1)
            result1 = prob1.solve(solver="CLARABEL")
            self.assertAlmostEqual(result1, 0, places=5)
            self.assertItemsAlmostEqual(factor_b_var.value, [1, 1], places=5)

            # Case 2: Solve for factor_a (complex variable) given real factor_b
            # factor_b * factor_a = expected_product, where factor_b = [1, 1]
            factor_b = np.array([1, 1])
            factor_a_var = cp.Variable(2, complex=True)
            product2 = conv_fn(factor_b, factor_a_var)
            assert product2.is_complex()
            objective2 = cp.Minimize(cp.norm(product2 - expected_product))
            prob2 = cp.Problem(objective2)
            result2 = prob2.solve(solver="CLARABEL")
            self.assertAlmostEqual(result2, 0, places=5)
            self.assertItemsAlmostEqual(factor_a_var.value, [-1j, 1], places=5)

    def test_quad_over_lin(self) -> None:
        """Test quad_over_lin atom.
        """
        P = np.array([[10, 1j], [-1j, 10]])
        X = Variable((2, 2), complex=True)
        b = 1
        y = Variable(complex=False)

        value = cp.quad_over_lin(P, b).value
        expr = cp.quad_over_lin(X, y)
        prob = Problem(cp.Minimize(expr), [X == P, y == b])
        result = prob.solve(solver=cp.SCS, eps=1e-6, max_iters=7500, verbose=True)
        self.assertAlmostEqual(result, value, places=3)

        expr = cp.quad_over_lin(X - P, y)
        prob = Problem(cp.Minimize(expr), [y == b])
        result = prob.solve(solver=cp.SCS, eps=1e-6, max_iters=7500, verbose=True)
        self.assertAlmostEqual(result, 0, places=3)
        self.assertItemsAlmostEqual(X.value, P, places=3)

    def test_div_complex_divisor(self) -> None:
        """Test division by a complex constant or parameter: z/c = z*conj(c)/|c|^2.
        """
        # Complex scalar divisor: optimum 0 at z = 1+1j.
        z = Variable(complex=True)
        prob = Problem(cp.Minimize(cp.abs(z/(1+1j) - 1)))
        prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob.value, 0)
        self.assertAlmostEqual(z.value, 1+1j)

        # Pure imaginary divisor: optimum 0 at z = 1j.
        prob = Problem(cp.Minimize(cp.abs(z/1j - 1)))
        prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob.value, 0)
        self.assertAlmostEqual(z.value, 1j)

        # Real divisor regression: optimum 0 at z = 2+2j.
        prob = Problem(cp.Minimize(cp.abs(z/2 - (1+1j))))
        prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob.value, 0)
        self.assertAlmostEqual(z.value, 2+2j)

        # Real numerator, complex divisor: x/(1+1j) = x*(1-1j)/2, optimum 0 at x = 2.
        x = Variable()
        prob = Problem(cp.Minimize(cp.abs(x/(1+1j) - (1-1j))))
        prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob.value, 0)
        self.assertAlmostEqual(x.value, 2)

        # Elementwise complex array divisor: optimum 0 at z = [1+1j, 2j].
        d = np.array([1+1j, 2j])
        zv = Variable(2, complex=True)
        prob = Problem(cp.Minimize(cp.norm(zv/d - np.ones(2))))
        prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob.value, 0)
        self.assertItemsAlmostEqual(zv.value, d)

        # Complex Parameter divisor.
        c = Parameter(2, complex=True)
        c.value = d
        prob = Problem(cp.Minimize(cp.norm(zv/c - np.ones(2))))
        prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob.value, 0)
        self.assertItemsAlmostEqual(zv.value, d)

    def test_hermitian(self) -> None:
        """Test Hermitian variables.
        """
        X = Variable((2, 2), hermitian=True)
        prob = Problem(cp.Minimize(cp.imag(X[1, 0])),
                       [X[0, 0] == 2, X[1, 1] == 3, X[0, 1] == 1+1j])
        prob.solve(solver="SCS")
        self.assertItemsAlmostEqual(X.value, [2, 1-1j, 1+1j, 3])

    def test_psd(self) -> None:
        """Test Hermitian variables.
        """
        X = Variable((2, 2), hermitian=True)
        prob = Problem(cp.Minimize(cp.imag(X[1, 0])),
                       [X >> 0, X[0, 0] == -1])
        prob.solve(solver="SCS")
        assert prob.status is cp.INFEASIBLE

    def test_hermitian_psd_dual(self) -> None:
        """Test the dual of a PSD constraint on a Hermitian matrix.

        Regression test: the dual recovered from the real dilation was
        half its correct value.
        """
        C = np.array([[2, 1-1j], [1+1j, 3]])
        A = np.array([[1, 0.5j], [-0.5j, 1]])
        X = Variable((2, 2), hermitian=True)
        con = X >> A
        prob = Problem(cp.Minimize(cp.real(cp.trace(C @ X))), [con])
        prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob.value, 4)
        # KKT conditions give dual variable Y == C exactly.
        Y = con.dual_value
        self.assertItemsAlmostEqual(Y, C)
        # Strong duality: optimal value equals Re(<Y, A>).
        self.assertAlmostEqual(prob.value, np.real(np.trace(Y.conj().T @ A)))

    def test_hermitian_psd_dual_kkt(self) -> None:
        """End-to-end KKT checks for Hermitian PSD dual recovery.

        Because the real dilation Y = [[A, -B], [B, A]] admits block-asymmetric
        dual solutions D = [[D11, D12], [D21, D22]] (D11 != D22 or D21 != -D12),
        solvers may return asymmetric real duals on these problems; deterministic
        asymmetry coverage is in test_complex2real_invert_psd_asymmetric_dual.
        """
        # 1. Zero imaginary part in a complex expression: real dilation is block-diagonal
        #    diag(X - I, X - I) >> 0, so D11 and D22 may split I unevenly while D11 + D22 == I.
        X = Variable((2, 2), symmetric=True)
        con_zero_im = cp.hermitian_wrap(X + 0j * np.eye(2)) >> np.eye(2)
        prob_zero_im = Problem(cp.Minimize(cp.trace(X)), [con_zero_im])
        prob_zero_im.solve(solver=cp.CLARABEL)
        self.assertEqual(prob_zero_im.status, cp.OPTIMAL)
        Z0 = con_zero_im.dual_value
        self.assertItemsAlmostEqual(Z0, Z0.conj().T, places=6)
        self.assertItemsAlmostEqual(Z0, np.eye(2), places=6)

        # 2. Real-parameterized Hermitian LMI QP (both unscaled and congruence-scaled):
        #    verify Hermitian symmetry, PSD-ness, complementarity, and KKT stationarity.
        rng = np.random.default_rng(0)
        n, d = 5, 3
        M = rng.standard_normal((n, n))
        H = M.T @ M + 0.1 * np.eye(n)
        g = rng.standard_normal(n)
        A_mats = []
        for _ in range(n):
            raw = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
            A_mats.append(0.5 * (raw + raw.conj().T))
        dirs = np.column_stack([mat.reshape(-1) for mat in A_mats])
        X0 = 0.05 * np.eye(d, dtype=complex)
        T = np.eye(d) + 0.5 * (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))

        for scale_T in (None, T):
            u = Variable(n)
            if scale_T is None:
                c0, d_cur = X0, dirs
            else:
                scaled_x0 = scale_T @ X0 @ scale_T.conj().T
                c0 = 0.5 * (scaled_x0 + scaled_x0.conj().T)
                d_cur = np.kron(scale_T, scale_T.conj()) @ dirs
            expr = c0 + cp.reshape(d_cur @ u, (d, d), order="C")
            con = cp.hermitian_wrap(expr) >> 0
            prob = Problem(cp.Minimize(g @ u + 0.5 * cp.quad_form(u, cp.psd_wrap(H))), [con])
            prob.solve(solver=cp.CLARABEL)
            self.assertEqual(prob.status, cp.OPTIMAL)
            Z = con.dual_value
            assert Z is not None
            # Hermitian and PSD
            self.assertLess(np.max(np.abs(Z - Z.conj().T)), 1e-10)
            self.assertGreater(np.linalg.eigvalsh(0.5 * (Z + Z.conj().T)).min(), -1e-7)
            # Map back if congruence-scaled
            Z_orig = Z if scale_T is None else scale_T.conj().T @ Z @ scale_T
            X_star = X0 + (dirs @ u.value).reshape(d, d)
            grad_star = g + H @ u.value
            adj_Z = np.real(dirs.conj().T @ Z_orig.reshape(-1))
            self.assertLess(np.linalg.norm(grad_star - adj_Z, ord=np.inf), 1e-7)
            self.assertLess(abs(np.real(np.trace(X_star @ Z_orig))), 1e-7)

    def test_complex2real_invert_psd_asymmetric_dual(self) -> None:
        """Deterministic unit test of Complex2Real.invert on a block-asymmetric PSD dual.

        For Y = [[A, -B], [B, A]] >> 0 and any real symmetric dual
        D = [[D11, D12], [D21, D22]] >> 0, the exact adjoint is
        Z = (D11 + D22) + 1j * (D21 - D12), even when D11 != D22 and D21 != -D12.
        """
        rng = np.random.default_rng(0)
        H_var = Variable((3, 3), hermitian=True)
        con_h = H_var >> 0
        prob_h = Problem(cp.Minimize(cp.real(cp.trace(H_var))), [con_h])
        c2r = Complex2Real()
        real_prob, inv_data = c2r.apply(prob_h)
        real_primal = {v.id: np.zeros(v.shape) for v in real_prob.variables()}
        V = rng.standard_normal((6, 2))
        D_asym = V @ V.T
        # Explicitly verify that D_asym violates both block-symmetry assumptions.
        self.assertGreater(np.max(np.abs(D_asym[:3, :3] - D_asym[3:, 3:])), 0.1)
        self.assertGreater(np.max(np.abs(D_asym[3:, :3] + D_asym[:3, 3:])), 0.1)

        sol_asym = c2r.invert(
            Solution(cp.OPTIMAL, 0.0, real_primal, {con_h.id: D_asym}, {}),
            inv_data,
        )
        Z_asym = sol_asym.dual_vars[con_h.id]
        Z_expected = (D_asym[:3, :3] + D_asym[3:, 3:]) + 1j * (D_asym[3:, :3] - D_asym[:3, 3:])
        self.assertItemsAlmostEqual(Z_asym, Z_expected, places=12)
        self.assertLess(np.max(np.abs(Z_asym - Z_asym.conj().T)), 1e-12)
        self.assertGreater(np.linalg.eigvalsh(0.5 * (Z_asym + Z_asym.conj().T)).min(), -1e-12)
        # Verify adjoint identity <D, Y> == Re(<Z, X>) on a random Hermitian X = A + iB.
        raw_x = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        X_test = 0.5 * (raw_x + raw_x.conj().T)
        Y_test = np.block([[X_test.real, -X_test.imag], [X_test.imag, X_test.real]])
        self.assertAlmostEqual(
            float(np.sum(D_asym * Y_test)),
            float(np.real(np.trace(Z_asym.conj().T @ X_test))),
            places=12,
        )

        # Undilated (n, n) dual and None dual should pass through unchanged.
        D_real = np.eye(3)
        sol_undilated = c2r.invert(
            Solution(cp.OPTIMAL, 0.0, real_primal, {con_h.id: D_real}, {}),
            inv_data,
        )
        self.assertItemsAlmostEqual(sol_undilated.dual_vars[con_h.id], D_real, places=12)
        sol_none = c2r.invert(
            Solution(cp.OPTIMAL, 0.0, real_primal, {con_h.id: None}, {}),
            inv_data,
        )
        self.assertIsNone(sol_none.dual_vars[con_h.id])

    def test_hermitian_psd_dual_purely_imaginary(self) -> None:
        """Test PSD dual recovery when the constrained Hermitian matrix is purely imaginary."""
        B = Variable((2, 2))
        target = np.array([[0.0, 1.0], [0.0, 0.0]])
        for con in (
            cp.PSD(1j * cp.skew_symmetric_wrap(B - B.T)),
            cp.hermitian_wrap(1j * (B - B.T)) >> 0,
        ):
            prob = Problem(cp.Minimize(0.5 * cp.sum_squares(B - target)), [con])
            prob.solve(solver=cp.CLARABEL)
            self.assertEqual(prob.status, cp.OPTIMAL)
            Z = con.dual_value
            assert Z is not None
            self.assertEqual(Z.shape, (2, 2))
            self.assertLess(np.max(np.abs(Z - Z.conj().T)), 1e-10)
            self.assertGreater(np.linalg.eigvalsh(0.5 * (Z + Z.conj().T)).min(), -1e-7)
            # For Hermitian Z = R + i*I (I^T = -I),
            # Re(<Z, i*(B - B^T)>) = tr(I^T * (B - B^T)) = tr((I^T - I) * B) = 2 * tr(I^T * B),
            # so KKT stationarity of 0.5*||B - target||_F^2 - Re(<Z, i*(B - B^T)>) gives
            # B - target == 2 * Im(Z).
            grad_B = B.value - target
            adj_B = 2.0 * Z.imag
            self.assertLess(np.linalg.norm(grad_B - adj_B, ord=np.inf), 1e-6)
            X_star = 1j * (B.value - B.value.T)
            self.assertLess(abs(np.real(np.trace(X_star @ Z))), 1e-7)

    def test_promote(self) -> None:
        """Test promotion of complex variables.
        """
        v = Variable(complex=True)
        obj = cp.Maximize(cp.real(cp.sum(v * np.ones((2, 2)))))
        con = [cp.norm(v) <= 1]
        prob = cp.Problem(obj, con)
        result = prob.solve(solver="CLARABEL")
        self.assertAlmostEqual(result, 4.0)

    def test_sparse(self) -> None:
        """Test problem with complex sparse matrix.
        """
        # define sparse matrix [[0, 1j],[-1j,0]]
        row = np.array([0, 1])
        col = np.array([1, 0])
        data = np.array([1j, -1j])
        A = sp.csr_array((data, (row, col)), shape=(2, 2))

        # Feasibility with sparse matrix
        rho = cp.Variable((2, 2), complex=True)
        Id = np.identity(2)
        obj = cp.Maximize(0)
        cons = [A @ rho == Id]
        prob = cp.Problem(obj, cons)
        prob.solve(solver="SCS")
        rho_sparse = rho.value
        # infeasible here, which is wrong!

        # Feasibility with numpy array: just replace A with A.toarray()
        rho = cp.Variable((2, 2), complex=True)
        Id = np.identity(2)
        obj = cp.Maximize(0)
        cons = [A.toarray() @ rho == Id]
        prob = cp.Problem(obj, cons)
        prob.solve(solver="SCS")
        self.assertItemsAlmostEqual(rho.value, rho_sparse)

    def test_special_idx(self) -> None:
        """Test with special index.
        """
        c = [0, 1]
        n = len(c)
        # Create optimization variables.
        f = cp.Variable((n, n), hermitian=True)
        # Create constraints.
        constraints = [f >> 0]
        for k in range(1, n):
            indices = [(i * n) + i - (n - k) for i in range(n - k, n)]
            constraints += [cp.sum(cp.vec(f, order='F')[indices]) == c[n - k]]
        # Form objective.
        obj = cp.Maximize(c[0] - cp.real(cp.trace(f)))
        # Form and solve problem.
        prob = cp.Problem(obj, constraints)
        prob.solve(solver="SCS")

    def test_validation(self) -> None:
        """Test that complex arguments are rejected.
        """
        x = Variable(complex=True)
        with self.assertRaises(Exception) as cm:
            (x >= 0)
        self.assertEqual(str(cm.exception), "Inequality constraints cannot be complex.")

        with self.assertRaises(Exception) as cm:
            cp.quad_over_lin(x, x)
        self.assertEqual(str(cm.exception),
                         "The second argument to quad_over_lin cannot be complex.")

        with self.assertRaises(Exception) as cm:
            cp.sum_largest(x, 2)
        self.assertEqual(str(cm.exception), "Arguments to sum_largest cannot be complex.")

        with self.assertRaises(Exception) as cm:
            cp.dotsort(x, 2)
        self.assertEqual(str(cm.exception), "Arguments to dotsort cannot be complex.")

        with self.assertRaises(Exception) as cm:
            cp.dotsort(cp.Variable(2), np.array([1+2j]))
        self.assertEqual(str(cm.exception), "Arguments to dotsort cannot be complex.")

        x = Variable(2, complex=True)
        for atom in [cp.geo_mean, cp.log_sum_exp, cp.max,
                     cp.entr, cp.exp, cp.huber,
                     cp.log, cp.log1p, cp.logistic]:
            with self.assertRaises(Exception) as cm:
                atom(x)
            self.assertIn("cannot be complex", str(cm.exception))

        x = Variable(2, complex=True)
        for atom in [cp.maximum, cp.kl_div]:
            with self.assertRaises(Exception) as cm:
                atom(x, x)
            self.assertIn("cannot be complex", str(cm.exception))

        x = Variable(2, complex=True)
        for atom in [cp.inv_pos, cp.sqrt, lambda x: cp.power(x, .2)]:
            with self.assertRaises(Exception) as cm:
                atom(x)
            self.assertIn("cannot be complex", str(cm.exception))

        x = Variable(2, complex=True)
        for atom in [cp.harmonic_mean, lambda x: cp.pnorm(x, .2)]:
            with self.assertRaises(Exception) as cm:
                atom(x)
            self.assertEqual(str(cm.exception), "pnorm(x, p) cannot have x complex for p < 1.")

    def test_diag(self) -> None:
        """Test diag of mat, and of vector.
        """
        X = cp.Variable((2, 2), complex=True)
        obj = cp.Maximize(cp.trace(cp.real(X)))
        cons = [cp.diag(X) == 1]
        prob = cp.Problem(obj, cons)
        result = prob.solve(solver="SCS")
        self.assertAlmostEqual(result, 2)

        x = cp.Variable(2, complex=True)
        X = cp.diag(x)
        obj = cp.Maximize(cp.trace(cp.real(X)))
        cons = [cp.diag(X) == 1]
        prob = cp.Problem(obj, cons)
        result = prob.solve(solver="SCS")
        self.assertAlmostEqual(result, 2)

    def test_diag_vec_hermitian(self) -> None:
        """diag(complex_vector) is not Hermitian unless entries are real."""
        v_complex = cp.Variable(3, complex=True)
        D_complex = cp.diag(v_complex)
        assert not D_complex.is_hermitian()

        v_real = cp.Variable(3)
        D_real = cp.diag(v_real)
        assert D_real.is_hermitian()

    def test_complex_qp(self) -> None:
        """Test a QP with a complex variable.
        """
        A0 = np.array([0+1j, 2-1j])
        A1 = np.array([[2, -1+1j], [4-3j, -3+2j]])
        Z = cp.Variable(complex=True)
        X = cp.Variable(2)
        B = np.array([2+1j, -2j])

        objective = cp.Minimize(cp.sum_squares(A0*Z + A1@X - B))
        prob = cp.Problem(objective)
        prob.solve(solver="SCS")
        self.assertEqual(prob.status, cp.OPTIMAL)

        constraints = [X >= 0]
        prob = cp.Problem(objective, constraints)
        prob.solve(solver="SCS")
        self.assertEqual(prob.status, cp.OPTIMAL)
        assert constraints[0].dual_value is not None

    def test_quad_psd(self) -> None:
        """Test PSD checking from #1491.
        """
        x = cp.Variable(2, complex=True)
        P1 = np.eye(2)
        P2 = np.array([[1+0j, 0+0j],
                       [0-0j, 1+0j]])
        print("P1 is real:", cp.quad_form(x, P1).curvature)
        print("P2 is complex:", cp.quad_form(x, P2).curvature)
        assert cp.quad_form(x, P2).is_dcp()

    @pytest.mark.skipif(
        "HIGHS" not in INSTALLED_MI_SOLVERS,
        reason='HiGHS solver is not installed.'
    )
    def test_bool(self) -> None:
        # The purpose of this test is to make sure
        # that we don't try to recover dual variables
        # unless they're actually present.
        #
        # Added as part of fixing GitHub issue 1133.
        bool_var = cp.Variable(boolean=True)
        complex_var = cp.Variable(complex=True)

        constraints = [
            cp.real(complex_var) <= bool_var,
        ]

        obj = cp.Maximize(cp.real(complex_var))
        prob = cp.Problem(obj, constraints)
        prob.solve(solver=cp.HIGHS)
        self.assertAlmostEqual(prob.value, 1, places=4)

    def test_partial_trace(self) -> None:
        """
        Test a problem with partial_trace.
        rho_ABC = rho_A \\otimes rho_B \\otimes rho_C.
        Here \\otimes signifies Kronecker product.
        Each rho_i is normalized, i.e. Tr(rho_i) = 1.
        """
        # Set random state.
        np.random.seed(1)

        # Generate test case.
        rho_A = np.random.random((4, 4)) + 1j*np.random.random((4, 4))
        rho_A /= np.trace(rho_A)
        rho_B = np.random.random((3, 3)) + 1j*np.random.random((3, 3))
        rho_B /= np.trace(rho_B)
        rho_C = np.random.random((2, 2)) + 1j*np.random.random((2, 2))
        rho_C /= np.trace(rho_C)
        rho_AB = np.kron(rho_A, rho_B)
        rho_AC = np.kron(rho_A, rho_C)

        # Construct a cvxpy Variable with value equal to rho_A \otimes rho_B \otimes rho_C.
        rho_ABC_val = np.kron(rho_AB, rho_C)
        rho_ABC = cp.Variable(shape=rho_ABC_val.shape, complex=True)
        cons = [
            rho_ABC_val == rho_ABC,
            rho_AB == cp.partial_trace(rho_ABC, [4, 3, 2], axis=2),
            rho_AC == cp.partial_trace(rho_ABC, [4, 3, 2], axis=1),
        ]
        prob = cp.Problem(cp.Minimize(0), cons)
        prob.solve()

        print(rho_ABC_val)
        assert np.allclose(rho_ABC.value, rho_ABC_val)

    def test_partial_transpose(self) -> None:
        """
        Test a problem with partial_transpose.
        rho_ABC = rho_A \\otimes rho_B \\otimes rho_C.
        Here \\otimes signifies Kronecker product.
        Each rho_i is normalized, i.e. Tr(rho_i) = 1.
        """
        # Set random state.
        np.random.seed(1)

        # Generate three test cases
        rho_A = np.random.random((6, 6)) + 1j*np.random.random((6, 6))
        rho_A /= np.trace(rho_A)
        rho_B = np.random.random((4, 4)) + 1j*np.random.random((4, 4))
        rho_B /= np.trace(rho_B)
        rho_C = np.random.random((2, 2)) + 1j*np.random.random((2, 2))
        rho_C /= np.trace(rho_C)

        rho_TC = np.kron(np.kron(rho_A, rho_B), rho_C.T)
        rho_TB = np.kron(np.kron(rho_A, rho_B.T), rho_C)

        # Construct a cvxpy Variable with value equal to rho_A \otimes rho_B \otimes rho_C.
        rho_ABC_val = np.kron(np.kron(rho_A, rho_B), rho_C)
        rho_ABC = cp.Variable(shape=rho_ABC_val.shape, complex=True)
        cons = [
            rho_ABC_val == rho_ABC,
            rho_TC == cp.partial_transpose(rho_ABC, (6, 4, 2), axis=2),
            rho_TB == cp.partial_transpose(rho_ABC, (6, 4, 2), axis=1),
        ]
        prob = cp.Problem(cp.Minimize(0), cons)
        prob.solve()

        assert np.allclose(rho_ABC.value, rho_ABC_val)

    def test_duals(self) -> None:
        np.random.seed(0)
        u_real = np.random.rand(3)
        u_imag = np.random.rand(3)
        u = u_real + 1j * u_imag

        y = cp.Variable(shape=(3,))
        helper_objective = cp.Minimize(cp.norm(y - u_real))

        ####################################
        #
        #   Compute reference values
        #
        ####################################
        con_a = cp.PowCone3D(y[0], y[1], y[2], [0.25])
        helper_prob_a = cp.Problem(helper_objective, [con_a])
        helper_prob_a.solve()
        expect_dual_a = con_a.dual_value

        con_b = cp.ExpCone(y[0], y[1], y[2])
        helper_prob_b = cp.Problem(helper_objective, [con_b])
        helper_prob_b.solve()
        expect_dual_b = con_b.dual_value

        con_c = cp.SOC(y[2], y[:2])
        helper_prob_c = cp.Problem(helper_objective, [con_c])
        helper_prob_c.solve()
        expect_dual_c = con_c.dual_value

        ####################################
        #
        #   Run tests
        #
        ####################################
        x = cp.Variable(shape=(3,), complex=True)
        actual_objective = cp.Minimize(cp.norm(x - u))
        coupling_con = cp.real(x) == y

        con_a_test = con_a.copy()
        prob_a = cp.Problem(actual_objective, [coupling_con, con_a_test])
        prob_a.solve()
        actual_dual_a = con_a_test.dual_value
        self.assertItemsAlmostEqual(actual_dual_a, expect_dual_a, places=2)

        con_b_test = con_b.copy()
        prob_b = cp.Problem(actual_objective, [coupling_con, con_b_test])
        prob_b.solve()
        actual_dual_b = con_b_test.dual_value
        self.assertItemsAlmostEqual(actual_dual_b, expect_dual_b, places=2)

        con_c_test = con_c.copy()
        prob_c = cp.Problem(actual_objective, [coupling_con, con_c_test])
        prob_c.solve()
        actual_dual_c = con_c_test.dual_value
        self.assertItemsAlmostEqual(actual_dual_c[0], expect_dual_c[0], places=2)
        self.assertItemsAlmostEqual(actual_dual_c[1], expect_dual_c[1], places=2)

    def test_illegal_complex_args(self) -> None:
        x = cp.Variable(shape=(3,), complex=True)
        with self.assertRaises(ValueError):
            cp.ExpCone(x[0], x[1], x[2])
        with self.assertRaises(ValueError):
            cp.PowCone3D(x[0], x[1], x[2], [0.5])
        with self.assertRaises(ValueError):
            cp.PowConeND(x[0], x[:2], [0.5, 0.5])
        with self.assertRaises(ValueError):
            cp.RelEntrConeQuad(x[0], x[1], x[2], 1, 1)
        with self.assertRaises(ValueError):
            cp.NonNeg(x)
        with self.assertRaises(ValueError):
            cp.NonPos(x)

    def test_complex_bounds_rejected(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "Cannot combine bounds with complex or imaginary attributes",
        ):
            Variable((2, 2), complex=True, bounds=[0, 1])

    def test_imag_bounds_rejected(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "Cannot combine bounds with complex or imaginary attributes",
        ):
            Variable((2, 2), imag=True, bounds=[0, 1])

    def test_complex2real_mapping_helpers_for_general_and_hermitian_leaves(self) -> None:
        general = cp.Variable(2, complex=True)
        hermitian = cp.Variable((2, 2), hermitian=True)
        param = cp.Parameter(2, complex=True)
        hparam = cp.Parameter((2, 2), hermitian=True)
        param.value = np.array([1 + 2j, 3 + 4j])
        hparam.value = np.array([[1, 2 + 5j], [2 - 5j, 3]])
        problem = cp.Problem(
            cp.Minimize(cp.sum_squares(cp.real(general - param))),
            [hermitian == hparam],
        )
        reduction = Complex2Real()

        self.assertEqual(reduction.var_id_map, {})
        self.assertEqual(reduction.param_id_map, {})
        np.testing.assert_allclose(
            reduction.var_backward({general.id: np.array([1 + 2j, 3 + 4j])})[general.id],
            [1 + 2j, 3 + 4j],
        )
        np.testing.assert_allclose(
            reduction.var_forward({general.id: np.array([1.0, 2.0])})[general.id],
            [1.0, 2.0],
        )
        np.testing.assert_allclose(
            reduction.param_backward({param.id: np.array([1.0, 2.0])})[param.id],
            [1.0, 2.0],
        )
        np.testing.assert_allclose(
            reduction.param_forward({param.id: np.array([1.0, 2.0])})[param.id],
            [1.0, 2.0],
        )

        reduction.apply(problem)
        reduction.update_parameters(problem)
        self.assertIn(general.id, reduction.var_id_map)
        self.assertIn(hermitian.id, reduction.var_id_map)
        self.assertIn(param.id, reduction.param_id_map)
        self.assertIn(hparam.id, reduction.param_id_map)

        real_general, imag_general = reduction.canon_methods._variables[general]
        real_hermitian, imag_hermitian = reduction.canon_methods._variables[hermitian]
        real_param, imag_param = reduction.canon_methods._parameters[param]
        real_hparam, imag_hparam = reduction.canon_methods._parameters[hparam]

        np.testing.assert_allclose(real_param.value, [1, 3])
        np.testing.assert_allclose(imag_param.value, [2, 4])
        np.testing.assert_allclose(real_hparam.value, [[1, 2], [2, 3]])
        np.testing.assert_allclose(imag_hparam.value, [5])

        backward = reduction.var_backward({
            general.id: np.array([1 + 2j, 3 + 4j]),
            hermitian.id: np.array([[1, 2 + 5j], [2 - 5j, 3]]),
        })
        np.testing.assert_allclose(backward[real_general.id], [1, 3])
        np.testing.assert_allclose(backward[imag_general.id], [2, 4])
        np.testing.assert_allclose(backward[real_hermitian.id], [[1, 2], [2, 3]])
        np.testing.assert_allclose(backward[imag_hermitian.id], [5])

        forward = reduction.var_forward({
            real_general.id: np.array([1, 3]),
            imag_general.id: np.array([2, 4]),
            real_hermitian.id: np.array([[1, 2], [2, 3]]),
            imag_hermitian.id: np.array([5]),
        })
        np.testing.assert_allclose(forward[general.id], [1 + 2j, 3 + 4j])
        np.testing.assert_allclose(forward[hermitian.id], [[1, 2 + 5j], [2 - 5j, 3]])

        param_backward = reduction.param_backward({
            real_param.id: np.array([1, 3]),
            imag_param.id: np.array([2, 4]),
            real_hparam.id: np.array([[1, 2], [2, 3]]),
            imag_hparam.id: np.array([5]),
        })
        np.testing.assert_allclose(param_backward[param.id], [1 + 2j, 3 + 4j])
        np.testing.assert_allclose(param_backward[hparam.id], [[1, 2 + 5j], [2 - 5j, 3]])

        param_forward = reduction.param_forward({
            param.id: np.array([1 + 2j, 3 + 4j]),
            hparam.id: np.array([[1, 2 + 5j], [2 - 5j, 3]]),
        })
        np.testing.assert_allclose(param_forward[real_param.id], [1, 3])
        np.testing.assert_allclose(param_forward[imag_param.id], [2, 4])
        np.testing.assert_allclose(param_forward[real_hparam.id], [[1, 2], [2, 3]])
        np.testing.assert_allclose(param_forward[imag_hparam.id], [5])

    def test_complex2real_invert_primal_cases(self) -> None:
        x = cp.Variable(2, complex=True)
        H = cp.Variable((2, 2), hermitian=True)
        problem = cp.Problem(cp.Minimize(cp.sum_squares(cp.real(x))), [H >> 0])
        reduction = Complex2Real()
        _, inverse_data = reduction.apply(problem)
        real_x, imag_x = reduction.canon_methods._variables[x]
        real_H, imag_H = reduction.canon_methods._variables[H]

        solution = Solution(
            cp.OPTIMAL,
            0.0,
            {
                real_x.id: np.array([1, 3]),
                imag_x.id: np.array([2, 4]),
                real_H.id: np.array([[1, 2], [2, 3]]),
                imag_H.id: np.array([5]),
            },
            {},
            {},
        )
        inverted = reduction.invert(solution, inverse_data)
        np.testing.assert_allclose(inverted.primal_vars[x.id], [1 + 2j, 3 + 4j])
        np.testing.assert_allclose(inverted.primal_vars[H.id], [[1, 2 + 5j], [2 - 5j, 3]])


class TestComplexQuadOverLin:
    _BACKENDS = (cp.CPP_CANON_BACKEND, cp.SCIPY_CANON_BACKEND, cp.COO_CANON_BACKEND)
    _V1 = np.array([1.0 - 2j, 3.0 + 4j, -0.5 + 1.5j])
    _Z2 = np.array([[1.0 + 1j, 2.0 + 1j, 3.0 + 1j], [4.0 + 1j, 0.5 + 1j, 2.5 + 1j]])
    _Z3 = (
        np.random.default_rng(42).standard_normal((2, 3, 4))
        + 1j * np.random.default_rng(43).standard_normal((2, 3, 4))
    )

    def _assert_conic_and_qp(
        self,
        val: np.ndarray,
        axis: int | tuple[int, ...] | None,
        keepdims: bool,
        backend: str | None,
        divisor: float = 2.0,
    ) -> None:
        expected = np.sum(np.abs(val) ** 2, axis=axis, keepdims=keepdims) / divisor

        Z = cp.Variable(val.shape, complex=True)
        expr = cp.quad_over_lin(Z, divisor, axis=axis, keepdims=keepdims)
        assert expr.shape == np.asarray(expected).shape
        t = cp.Variable(expr.shape)
        conic = cp.Problem(cp.Minimize(cp.sum(t)), [Z == val, expr <= t])
        conic.solve(solver=cp.CLARABEL, canon_backend=backend)
        assert conic.status == cp.OPTIMAL
        np.testing.assert_allclose(t.value, expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(expr.value, expected, rtol=1e-5, atol=1e-5)

        Z_qp = cp.Variable(val.shape, complex=True)
        expr_qp = cp.quad_over_lin(Z_qp, divisor, axis=axis, keepdims=keepdims)
        obj_expr = expr_qp if expr_qp.ndim == 0 else cp.sum(expr_qp)
        qp = cp.Problem(cp.Minimize(obj_expr), [Z_qp == val])
        qp.solve(solver=cp.CLARABEL, canon_backend=backend)
        assert qp.status == cp.OPTIMAL
        assert np.isclose(qp.value, float(np.sum(expected)), atol=1e-5)
        np.testing.assert_allclose(expr_qp.value, expected, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("keepdims", [False, True])
    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_quad_over_lin_scalar(self, keepdims: bool, backend: str) -> None:
        self._assert_conic_and_qp(np.array(3 + 4j), None, keepdims, backend)

    def test_quad_over_lin_pure_imaginary_scaled_real(self) -> None:
        y, t = cp.Variable(), cp.Variable()
        conic = cp.Problem(cp.Minimize(t), [y == -3.0, cp.quad_over_lin(1j * y, 2.0) <= t])
        conic.solve(solver=cp.CLARABEL)
        assert conic.status == cp.OPTIMAL
        assert np.isclose(t.value, 4.5, atol=1e-5)

        r = cp.Variable(3)
        r_val = np.array([1.0, 2.0, 3.0])
        qp = cp.Problem(cp.Minimize(cp.quad_over_lin(1j * r, 2.0)), [r == r_val])
        qp.solve(solver=cp.CLARABEL)
        assert qp.status == cp.OPTIMAL
        assert np.isclose(qp.value, 7.0, atol=1e-5)

    def test_quad_over_lin_pure_imaginary_var(self) -> None:
        z0 = cp.Variable(imag=True)
        p0 = cp.Problem(cp.Minimize(cp.quad_over_lin(z0, 2.0)), [z0 == -3j])
        p0.solve(solver=cp.CLARABEL)
        assert p0.status == cp.OPTIMAL
        assert np.isclose(p0.value, 4.5, atol=1e-5)

        Z = cp.Variable((2, 3), imag=True)
        Z_val = 1j * self._Z2.real
        t = cp.Variable(2)
        p2 = cp.Problem(cp.Minimize(cp.sum(t)), [Z == Z_val, cp.quad_over_lin(Z, 2.0, axis=1) <= t])
        p2.solve(solver=cp.CLARABEL)
        assert p2.status == cp.OPTIMAL
        np.testing.assert_allclose(t.value, np.sum(np.abs(Z_val) ** 2, axis=1) / 2.0, atol=1e-5)

    def test_quad_over_lin_pure_real_in_complex_problem(self) -> None:
        X, X_val = cp.Variable((2, 3)), self._Z2.real
        z, t = cp.Variable(complex=True), cp.Variable(2)
        prob = cp.Problem(
            cp.Minimize(cp.sum(t) + cp.abs(z)),
            [X == X_val, z == 1 + 1j, cp.quad_over_lin(X, 2.0, axis=1) <= t],
        )
        prob.solve(solver=cp.CLARABEL)
        assert prob.status == cp.OPTIMAL
        np.testing.assert_allclose(t.value, np.sum(X_val ** 2, axis=1) / 2.0, atol=1e-5)

    @pytest.mark.parametrize("axis", [None, 0, -1, ()], ids=str)
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_quad_over_lin_1d(self, axis, keepdims: bool) -> None:
        self._assert_conic_and_qp(self._V1, axis, keepdims, cp.CPP_CANON_BACKEND)

    @pytest.mark.parametrize("axis", [None, 0, 1, -1, (0, 1), ()], ids=str)
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_quad_over_lin_2d(self, axis, keepdims: bool) -> None:
        self._assert_conic_and_qp(self._Z2, axis, keepdims, cp.CPP_CANON_BACKEND)

    @pytest.mark.parametrize("axis", [None, 0, 2, -1, (0, 2), (-3, -1), (0, 1, 2), ()], ids=str)
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_quad_over_lin_3d(self, axis, keepdims: bool) -> None:
        self._assert_conic_and_qp(self._Z3, axis, keepdims, cp.SCIPY_CANON_BACKEND, divisor=2.5)

    def test_quad_over_lin_3d_keepdims_supports_axis2_reduction(self) -> None:
        Z = cp.Variable((2, 3, 4), complex=True)
        q = cp.quad_over_lin(Z, 2.0, axis=None, keepdims=True)
        assert q.shape == (1, 1, 1)
        axis2_sum = cp.sum(q, axis=2)[0, 0]
        prob = cp.Problem(cp.Minimize(axis2_sum), [Z == self._Z3])
        prob.solve(solver=cp.CLARABEL, canon_backend=cp.SCIPY_CANON_BACKEND)
        assert prob.status == cp.OPTIMAL
        assert np.isclose(prob.value, np.sum(np.abs(self._Z3) ** 2) / 2.0, atol=1e-5)

    @pytest.mark.parametrize("backend", [cp.SCIPY_CANON_BACKEND, cp.COO_CANON_BACKEND])
    def test_quad_over_lin_2d_non_cpp_backends(self, backend: str) -> None:
        self._assert_conic_and_qp(self._Z2, 1, True, backend)

    def test_quad_over_lin_3d_coo_backend(self) -> None:
        self._assert_conic_and_qp(self._Z3, (0, 2), True, cp.COO_CANON_BACKEND, divisor=2.5)

    def test_quad_over_lin_default_backend_no_cpp_fallback_warning(self) -> None:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            self._assert_conic_and_qp(self._Z2, 1, True, None)
        assert [w for w in recorded if "CPP" in str(w.message)] == []

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_quad_over_lin_variable_divisor(self, backend: str) -> None:
        Z = cp.Variable((2, 3), complex=True)
        y, t = cp.Variable(pos=True), cp.Variable(2)
        prob = cp.Problem(
            cp.Minimize(cp.sum(t) + y),
            [Z == self._Z2, cp.quad_over_lin(Z, y, axis=1) <= t],
        )
        prob.solve(solver=cp.CLARABEL, canon_backend=backend)
        assert prob.status == cp.OPTIMAL
        y_star = float(np.linalg.norm(self._Z2))
        assert np.isclose(prob.value, 2.0 * y_star, atol=1e-5)
        assert np.isclose(y.value, y_star, rtol=1e-3)
        expected_t = np.sum(np.abs(self._Z2) ** 2, axis=1) / y.value
        np.testing.assert_allclose(t.value, expected_t, rtol=1e-5, atol=1e-5)

    def test_quad_over_lin_sum_squares_keepdims(self) -> None:
        Z, t = cp.Variable((2, 3), complex=True), cp.Variable((1, 3))
        prob = cp.Problem(
            cp.Minimize(cp.sum(t)),
            [Z == self._Z2, cp.sum_squares(Z, axis=0, keepdims=True) <= t],
        )
        prob.solve(solver=cp.CLARABEL)
        assert prob.status == cp.OPTIMAL
        expected = np.sum(np.abs(self._Z2) ** 2, axis=0, keepdims=True)
        np.testing.assert_allclose(t.value, expected, atol=1e-5)

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_quad_over_lin_dpp_numerator_2d(self, backend: str) -> None:
        Z = cp.Variable((2, 3), complex=True)
        P = cp.Parameter((2, 3), complex=True)
        t = cp.Variable(2)
        prob = cp.Problem(
            cp.Minimize(cp.sum(t) + 0.1 * cp.sum(cp.real(Z)) + 0.2 * cp.sum(cp.imag(Z))),
            [cp.quad_over_lin(Z - P, 2.0, axis=-1) <= t],
        )
        assert prob.is_dcp(dpp=True)

        for P_val in (self._Z2, self._Z2 * (0.5 - 1j)):
            P.value = P_val
            prob.solve(solver=cp.CLARABEL, canon_backend=backend, enforce_dpp=True)
            assert prob.status == cp.OPTIMAL
            expected_z = P_val - (0.1 + 0.2j)
            np.testing.assert_allclose(Z.value, expected_z, rtol=1e-5, atol=1e-5)
            expected_t = np.sum(np.abs(expected_z - P_val) ** 2, axis=-1) / 2.0
            np.testing.assert_allclose(t.value, expected_t, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("axis,keepdims,t_shape", [
        ((0, 2), False, (3,)),
        ((-3, -1), True, (1, 3, 1)),
    ])
    @pytest.mark.parametrize("backend", [cp.SCIPY_CANON_BACKEND, cp.COO_CANON_BACKEND])
    def test_quad_over_lin_dpp_numerator_3d_var_divisor(
        self, axis, keepdims: bool, t_shape: tuple[int, ...], backend: str
    ) -> None:
        P = cp.Parameter((2, 3, 4), complex=True)
        Z = cp.Variable((2, 3, 4), complex=True)
        y, t = cp.Variable(pos=True), cp.Variable(t_shape)
        prob = cp.Problem(
            cp.Minimize(cp.sum(t) + y),
            [cp.real(Z) >= 0, cp.quad_over_lin(Z - P, y, axis=axis, keepdims=keepdims) <= t],
        )
        assert prob.is_dcp(dpp=True)

        for P_val in (self._Z3, -self._Z3):
            P.value = P_val
            prob.solve(solver=cp.CLARABEL, canon_backend=backend, enforce_dpp=True)
            assert prob.status == cp.OPTIMAL
            resid = np.minimum(P_val.real, 0.0)
            y_star = float(np.linalg.norm(resid))
            assert np.isclose(prob.value, 2.0 * y_star, atol=1e-5)
            assert np.isclose(y.value, y_star, rtol=1e-3)
            expected_t = np.sum(resid ** 2, axis=axis, keepdims=keepdims) / y.value
            np.testing.assert_allclose(t.value, expected_t, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_quad_over_lin_param_divisor(self, backend: str) -> None:
        p_div = cp.Parameter(pos=True)
        Z, t = cp.Variable((2, 3), complex=True), cp.Variable(2)
        prob = cp.Problem(
            cp.Minimize(cp.sum(t)),
            [Z == self._Z2, cp.quad_over_lin(Z, p_div, axis=1) <= t],
        )
        assert prob.is_dcp(dpp=False)
        assert not prob.is_dcp(dpp=True)

        for div_val in (2.0, 5.0):
            p_div.value = div_val
            prob.solve(solver=cp.CLARABEL, canon_backend=backend, ignore_dpp=True)
            assert prob.status == cp.OPTIMAL
            expected = np.sum(np.abs(self._Z2) ** 2, axis=1) / div_val
            np.testing.assert_allclose(t.value, expected, atol=1e-5)
