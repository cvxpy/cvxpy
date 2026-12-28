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

import unittest
import warnings
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest
import scipy
import scipy.sparse as sp
import scipy.special
import scipy.stats
from numpy import linalg as LA

import cvxpy as cp
import cvxpy.settings as s
from cvxpy import Minimize, Problem
from cvxpy.atoms.affine.sum import Sum
from cvxpy.atoms.affine.upper_tri import upper_tri_to_full
from cvxpy.atoms.errormsg import SECOND_ARG_SHOULD_NOT_BE_EXPRESSION_ERROR_MESSAGE
from cvxpy.expressions.constants import Constant, Parameter
from cvxpy.expressions.variable import Variable
from cvxpy.reductions.eliminate_pwl.canonicalizers.norm1_canon import norm1_canon
from cvxpy.reductions.solvers.defines import INSTALLED_MI_SOLVERS
from cvxpy.tests.base_test import BaseTest
from cvxpy.transforms.partial_optimize import partial_optimize


class TestAtoms(BaseTest):
    """ Unit tests for the atoms module. """

    def setUp(self) -> None:
        self.a = Variable(name='a')

        self.x = Variable(2, name='x')
        self.y = Variable(2, name='y')

        self.A = Variable((2, 2), name='A')
        self.B = Variable((2, 2), name='B')
        self.C = Variable((3, 2), name='C')

    def test_add_expr_copy(self) -> None:
        """Test the copy function for AddExpresion class.
        """
        atom = self.x + self.y
        copy = atom.copy()
        self.assertTrue(type(copy) is type(atom))
        # A new object is constructed, so copy.args == atom.args but copy.args
        # is not atom.args.
        self.assertEqual(copy.args, atom.args)
        self.assertFalse(copy.args is atom.args)
        self.assertEqual(copy.get_data(), atom.get_data())
        # Test copy with new args
        copy = atom.copy(args=[self.A, self.B])
        self.assertTrue(type(copy) is type(atom))
        self.assertTrue(copy.args[0] is self.A)
        self.assertTrue(copy.args[1] is self.B)
        self.assertEqual(copy.get_data(), atom.get_data())

    def test_norm_inf(self) -> None:
        """Test the norm_inf class.
        """
        exp = self.x+self.y
        atom = cp.norm_inf(exp)
        # self.assertEqual(atom.name(), "norm_inf(x + y)")
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONVEX)
        assert atom.is_convex()
        assert (-atom).is_concave()
        self.assertEqual(cp.norm_inf(atom).curvature, s.CONVEX)
        self.assertEqual(cp.norm_inf(-atom).curvature, s.CONVEX)

    def test_norm1(self) -> None:
        """Test the norm1 class.
        """
        exp = self.x+self.y
        atom = cp.norm1(exp)
        # self.assertEqual(atom.name(), "norm1(x + y)")
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(cp.norm1(atom).curvature, s.CONVEX)
        self.assertEqual(cp.norm1(-atom).curvature, s.CONVEX)

    def test_norm1_keepdims_canonicalization(self) -> None:
        """Test that norm1 keeps keepdims=True when it is canonicalized.
        """
        # Without keepdims the canonicalized norm has shape (3,), the
        # constraint broadcasts against the (3, 1) t to (3, 3), and every
        # entry of t is pushed up to the largest row norm.
        X_val = np.array([[1.0, -2.0], [3.0, 0.0], [-0.5, 0.5]])
        X = Variable((3, 2))
        t = Variable((3, 1))
        expr = cp.norm(X, 1, axis=1, keepdims=True)
        self.assertEqual(expr.shape, (3, 1))
        canonical_expr, _ = norm1_canon(expr, expr.args)
        self.assertEqual(canonical_expr.shape, (3, 1))
        prob = cp.Problem(cp.Minimize(cp.sum(t)), [X == X_val, expr <= t])
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertItemsAlmostEqual(t.value, np.linalg.norm(X_val, 1, axis=1, keepdims=True))

    def test_axis_atom_copy_keeps_keepdims(self) -> None:
        """Rebuilding an axis atom with copy() keeps keepdims.

        Reductions such as Complex2Real, EvalParams, and CvxAttr2Constr
        rebuild atoms through copy(), which passes get_data() back to the
        constructor. Each atom here reduces a (3, 2) argument along axis 1
        with keepdims=True, so its shape is (3, 1). The copy, with a fresh
        argument, must have that shape too.
        """
        X = Variable((3, 2), pos=True)
        Y = Variable((3, 2), pos=True)
        atoms = {
            "sum": cp.sum(X, axis=1, keepdims=True),
            "max": cp.max(X, axis=1, keepdims=True),
            "min": cp.min(X, axis=1, keepdims=True),
            "prod": cp.prod(X, axis=1, keepdims=True),
            "log_sum_exp": cp.log_sum_exp(X, axis=1, keepdims=True),
            "norm1": cp.norm(X, 1, axis=1, keepdims=True),
            "norm2": cp.norm(X, 2, axis=1, keepdims=True),
            "norm_inf": cp.norm(X, "inf", axis=1, keepdims=True),
            "sum_largest": cp.sum_largest(X, 1, axis=1, keepdims=True),
            "geo_mean": cp.geo_mean(X, axis=1, keepdims=True),
            "quad_over_lin": cp.quad_over_lin(X, 1, axis=1, keepdims=True),
        }
        for name, atom in atoms.items():
            with self.subTest(atom=name):
                self.assertEqual(atom.shape, (3, 1))
                copy = atom.copy([Y] + list(atom.args[1:]))
                self.assertEqual(copy.shape, (3, 1))

    def test_norm_keepdims_survives_reductions_that_copy(self) -> None:
        """norm1 and norm_inf with keepdims=True solve correctly after a copy.

        The constraint norm(X, p, axis=1, keepdims=True) <= t has a (3, 1)
        t. If a reduction's copy dropped keepdims, the norm would become (3,)
        and broadcast against t to (3, 3). Every entry of t would then rise
        to the largest row norm while the solver still reported optimal. Two
        reductions copy the atom: Complex2Real for a complex argument, and
        EvalParams for a parameter solved with ignore_dpp=True. For each,
        t must equal the row norms.
        """
        X_val = np.array([[1.0, -2.0], [3.0, 0.5], [0.25, 4.0]])
        for p in (1, np.inf):
            expected = np.linalg.norm(X_val, p, axis=1, keepdims=True)
            with self.subTest(p=p, reduction="Complex2Real"):
                X = Variable((3, 2), complex=True)
                t = Variable((3, 1))
                prob = cp.Problem(cp.Minimize(cp.sum(t)),
                                  [cp.norm(X, p, axis=1, keepdims=True) <= t, X == X_val])
                prob.solve(solver=cp.CLARABEL)
                self.assertItemsAlmostEqual(t.value, expected, places=4)
            with self.subTest(p=p, reduction="EvalParams"):
                P = cp.Parameter((3, 2), value=X_val)
                X = Variable((3, 2))
                t = Variable((3, 1))
                prob = cp.Problem(cp.Minimize(cp.sum(t)),
                                  [cp.norm(X + P, p, axis=1, keepdims=True) <= t, X == 0])
                prob.solve(solver=cp.CLARABEL, ignore_dpp=True)
                self.assertItemsAlmostEqual(t.value, expected, places=4)

    def test_list_input(self) -> None:
        """Test that list input is rejected.
        """
        with self.assertRaises(Exception) as cm:
            cp.max([cp.Variable(), 1])
        self.assertTrue(str(cm.exception) in (
            "The input must be a single CVXPY Expression, not a list. "
            "Combine Expressions using atoms such as bmat, hstack, and vstack."))

        with self.assertRaises(Exception) as cm:
            cp.norm([1, cp.Variable()])
        self.assertTrue(str(cm.exception) in (
            "The input must be a single CVXPY Expression, not a list. "
            "Combine Expressions using atoms such as bmat, hstack, and vstack."))

        x = cp.Variable()
        y = cp.Variable()
        with self.assertRaises(Exception) as cm:
            cp.norm([x, y]) <= 1
        self.assertTrue(str(cm.exception) in (
            "The input must be a single CVXPY Expression, not a list. "
            "Combine Expressions using atoms such as bmat, hstack, and vstack."))

    def test_norm_exceptions(self) -> None:
        """Test that norm exceptions are raised as expected.
        """
        x = cp.Variable(2)
        with self.assertRaises(Exception) as cm:
            cp.norm(x, 'nuc')
        self.assertTrue(str(cm.exception) in (
            "Unsupported norm option nuc for non-matrix."))

        # Matrix norms are not supported for a single axis.
        X = cp.Variable((3, 4))
        for p in ('fro', 'nuc', 'Fro'):
            for axis in (0, 1, (0,), (1,)):
                with self.assertRaises(ValueError) as cm:
                    cp.norm(X, p, axis=axis)
                assert "not supported for the" in str(cm.exception)

        # Three or more axes are not supported.
        with self.assertRaises(NotImplementedError) as cm:
            cp.norm(X, 'nuc', axis=(0, 1, 2))
        assert "more than two axis entries" in str(cm.exception)

        # Norms without an axis retain NumPy-compatible behavior.
        A = np.arange(12., dtype=float).reshape(3, 4)
        assert np.isclose(cp.norm(cp.Constant(A), 'fro').value,
                          np.linalg.norm(A, 'fro'))
        assert np.isclose(cp.norm(cp.Constant(A), 'nuc').value,
                          np.linalg.norm(A, 'nuc'))

        # A full two-axis tuple computes the Frobenius matrix norm.
        assert np.isclose(
            cp.norm(cp.Constant(A), 'fro', axis=(0, 1)).value,
            np.linalg.norm(A, 'fro')
        )

    def test_quad_form(self) -> None:
        """Test quad_form atom.
        """
        P = Parameter((2, 2), symmetric=True)
        expr = cp.quad_form(self.x, P)
        assert not expr.is_dcp()

    def test_power(self) -> None:
        """Test the power class.
        """
        for shape in [(1, 1), (3, 1), (2, 3)]:
            x = Variable(shape)
            y = Variable(shape)
            exp = x + y

            for p in 0, 1, 2, 3, 2.7, .67, -1, -2.3, Fraction(4, 5):
                atom = cp.power(exp, p)

                self.assertEqual(atom.shape, shape)

                if p > 1 or p < 0:
                    self.assertEqual(atom.curvature, s.CONVEX)
                elif p == 1:
                    self.assertEqual(atom.curvature, s.AFFINE)
                elif p == 0:
                    self.assertEqual(atom.curvature, s.CONSTANT)
                else:
                    self.assertEqual(atom.curvature, s.CONCAVE)

                if p != 1:
                    self.assertEqual(atom.sign, s.NONNEG)

                # Test copy with args=None
                copy = atom.copy()
                self.assertTrue(type(copy) is type(atom))
                # A new object is constructed, so copy.args == atom.args but copy.args
                # is not atom.args.
                self.assertEqual(copy.args, atom.args)
                self.assertFalse(copy.args is atom.args)
                self.assertEqual(copy.get_data(), atom.get_data())
                # Test copy with new args
                copy = atom.copy(args=[self.y])
                self.assertTrue(type(copy) is type(atom))
                self.assertTrue(copy.args[0] is self.y)
                self.assertEqual(copy.get_data(), atom.get_data())

        assert cp.power(-1, 2).value == 1

    def test_power_curvature_follows_rational_approximation(self) -> None:
        """Curvature and sign follow p_used, not the input exponent.

        ``power`` approximates ``p`` by a rational with denominator at most
        ``max_denom``. An exponent that approximates to exactly 1 must behave
        like ``power(x, 1)``, matching is_incr/is_decr, which already use
        ``p_used``.
        """
        x = Variable()

        # 1.0001 approximates to p_used == 1, so it is affine like power(x, 1).
        near_one = cp.power(x, 1.0001)
        self.assertEqual(near_one.p_used, 1)
        self.assertEqual(near_one.curvature, s.AFFINE)
        self.assertEqual(near_one.curvature, cp.power(x, 1).curvature)
        self.assertEqual(near_one.sign, cp.power(x, 1).sign)

        # 1.001 does not, so it stays convex and nonnegative.
        approx = cp.power(x, 1.001)
        self.assertEqual(approx.p_used, Fraction(1001, 1000))
        self.assertEqual(approx.curvature, s.CONVEX)
        self.assertEqual(approx.sign, s.NONNEG)

        # A parametrized exponent has no approximation and stays unknown.
        param = cp.power(x, Parameter())
        self.assertIsNone(param.p_used)
        self.assertEqual(param.curvature, s.UNKNOWN)

    # Test the xexp class
    def test_xexp(self) -> None:
        # Test for positive x
        x = Variable(pos=True)
        atom = cp.xexp(x)
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(atom.sign, s.NONNEG)

        # Test for negative x
        x = Variable(neg=True)
        atom = cp.xexp(x)
        self.assertNotEqual(atom.curvature, s.CONCAVE)
        self.assertEqual(atom.sign, s.NONPOS)

    # Test the geo_mean class.
    def test_geo_mean(self) -> None:
        atom = cp.geo_mean(self.x)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONCAVE)
        self.assertEqual(atom.sign, s.NONNEG)
        # Test copy with args=None
        copy = atom.copy()
        self.assertTrue(type(copy) is type(atom))
        # A new object is constructed, so copy.args == atom.args but copy.args
        # is not atom.args.
        self.assertEqual(copy.args, atom.args)
        self.assertFalse(copy.args is atom.args)
        self.assertEqual(copy.get_data(), atom.get_data())
        # Test copy with new args
        copy = atom.copy(args=[self.y])
        self.assertTrue(type(copy) is type(atom))
        self.assertTrue(copy.args[0] is self.y)
        self.assertEqual(copy.get_data(), atom.get_data())

        # Error message when geo_mean used incorrectly.
        with pytest.raises(
                TypeError,
                match=SECOND_ARG_SHOULD_NOT_BE_EXPRESSION_ERROR_MESSAGE
            ):
            cp.geo_mean(self.x, self.y)

    def test_geo_mean_shapes(self) -> None:
        """Any shape is accepted, and the entries are taken in column-major order."""
        M = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        atom = cp.geo_mean(cp.Constant(M))
        self.assertEqual(atom.shape, tuple())
        self.assertSequenceEqual(atom.w, [Fraction(1, 6)] * 6)
        self.assertAlmostEqual(atom.value, float(np.prod(M) ** (1 / M.size)))

        # Column-major, as elsewhere in CVXPY: the weights line up with
        # M.ravel(order='F').
        weighted = cp.geo_mean(cp.Constant(M), [2, 0, 0, 0, 0, 1])
        flat = M.ravel(order='F')
        self.assertAlmostEqual(weighted.value, float((flat[0] ** 2 * flat[5]) ** (1 / 3)))

        # More than two dimensions.
        T = np.arange(1, 25, dtype=float).reshape(2, 3, 4)
        self.assertAlmostEqual(
            cp.geo_mean(cp.Constant(T)).value, float(np.prod(T) ** (1 / T.size))
        )

    def test_geo_mean_shares_one_set_of_constraints(self) -> None:
        """Every output is covered by the same constraints, not one set each."""
        from cvxpy.reductions.dcp2cone.canonicalizers.geo_mean_canon import (
            geo_mean_approx_canon,
        )

        counts = []
        for cols in (2, 20, 200):
            x = cp.Variable((3, cols), nonneg=True)
            expr = cp.geo_mean(x, axis=0)
            _, constraints = geo_mean_approx_canon(expr, expr.args)
            counts.append(len(constraints))
        assert len(set(counts)) == 1, counts

    def test_geo_mean_row_vector(self) -> None:
        """A row vector reaches the solver, as the docstring has always promised."""
        for shape in [(4,), (4, 1), (1, 4), (2, 2)]:
            x = cp.Variable(shape, nonneg=True)
            n = int(np.prod(shape))
            prob = cp.Problem(cp.Maximize(cp.geo_mean(x)), [cp.sum(x) <= n])
            prob.solve(solver=cp.SCS, eps=1e-6)
            self.assertAlmostEqual(prob.value, 1.0, places=4)

    # Test the harmonic_mean class.
    def test_harmonic_mean(self) -> None:
        atom = cp.harmonic_mean(self.x)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONCAVE)
        self.assertEqual(atom.sign, s.NONNEG)

    def test_harmonic_mean_negative_entries_fail_fast(self) -> None:
        """Arguments known to have negative entries raise at construction
        instead of silently evaluating to -inf.
        """
        x = Variable(2)
        bad_args = [
            [-1.0, 2.0],  # numeric data with mixed sign
            Constant([-1.0, -2.0]),
            Constant([1.0, 2.0]) - 3.0,  # a compound constant expression
            -cp.abs(x),  # a provably nonpositive expression
        ]
        for i, bad_arg in enumerate(bad_args):
            with self.subTest(case=i):
                with self.assertRaises(ValueError):
                    cp.harmonic_mean(bad_arg)
        with self.assertRaises(ValueError) as cm:
            cp.harmonic_mean([-1.0, 2.0])
        self.assertEqual(
            str(cm.exception),
            "harmonic_mean is only defined for arguments with positive entries, "
            "but the argument is known to have negative entries.")

    def test_harmonic_mean_valid_arguments(self) -> None:
        """Nonnegative and unknown-sign arguments keep working.

        Zero entries give the limiting harmonic mean of zero, unknown-sign
        arguments get their nonnegativity enforced as a domain constraint,
        and a parameter's current value must not trigger the check.
        """
        # A bare variable: the atom stays concave; the solver enforces the
        # domain constraint x >= 0.
        atom = cp.harmonic_mean(self.x)
        self.assertEqual(atom.curvature, s.CONCAVE)
        # Zero entries evaluate to the limiting harmonic mean of zero.
        self.assertEqual(cp.harmonic_mean([0.0, 0.0]).value, 0.0)
        # Positive numeric data evaluates to the true harmonic mean.
        self.assertAlmostEqual(cp.harmonic_mean([1.0, 2.0]).value, 4.0 / 3.0)
        # A parameter is exempt from value checks because its value is
        # mutable, even when it currently holds negative entries. Outside
        # a DPP scope, a parameter-only expression reads as constant.
        param = Parameter(2)
        param.value = [-1.0, 2.0]
        atom = cp.harmonic_mean(param)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONSTANT)

    # Test the pnorm class.
    def test_pnorm(self) -> None:
        atom = cp.pnorm(self.x, p=1.5)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(atom.sign, s.NONNEG)

        atom = cp.pnorm(self.x, p=1)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(atom.sign, s.NONNEG)

        atom = cp.pnorm(self.x, p=2)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(atom.sign, s.NONNEG)
        expr = cp.norm(self.A, 2, axis=0)
        self.assertEqual(expr.shape, (2,))
        expr = cp.norm(self.A, 2, axis=0, keepdims=True)
        self.assertEqual(expr.shape, (1, 2))
        expr = cp.norm(self.A, 2, axis=1, keepdims=True)
        self.assertEqual(expr.shape, (2, 1))

        atom = cp.pnorm(self.x, p='inf')
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(atom.sign, s.NONNEG)

        atom = cp.pnorm(self.x, p='Inf')
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(atom.sign, s.NONNEG)

        atom = cp.pnorm(self.x, p=np.inf)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(atom.sign, s.NONNEG)

        atom = cp.pnorm(self.x, p=.5)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONCAVE)
        self.assertEqual(atom.sign, s.NONNEG)

        atom = cp.pnorm(self.x, p=.7)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONCAVE)
        self.assertEqual(atom.sign, s.NONNEG)

        atom = cp.pnorm(self.x, p=-.1)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONCAVE)
        self.assertEqual(atom.sign, s.NONNEG)

        atom = cp.pnorm(self.x, p=-1)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONCAVE)
        self.assertEqual(atom.sign, s.NONNEG)

        atom = cp.pnorm(self.x, p=-1.3)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONCAVE)
        self.assertEqual(atom.sign, s.NONNEG)

        # Test copy with args=None
        copy = atom.copy()
        self.assertTrue(type(copy) is type(atom))
        # A new object is constructed, so copy.args == atom.args but copy.args
        # is not atom.args.
        self.assertEqual(copy.args, atom.args)
        self.assertFalse(copy.args is atom.args)
        self.assertEqual(copy.get_data(), atom.get_data())
        # Test copy with new args
        copy = atom.copy(args=[self.y])
        self.assertTrue(type(copy) is type(atom))
        self.assertTrue(copy.args[0] is self.y)
        self.assertEqual(copy.get_data(), atom.get_data())

    def test_matrix_norms(self) -> None:
        """
        Matrix 1-norm, 2-norm (sigma_max), infinity-norm,
            Frobenius norm, and nuclear-norm.
        """
        for p in [1, 2, np.inf, 'fro', 'nuc']:
            for var in [self.A, self.C]:
                atom = cp.norm(var, p)
                self.assertEqual(atom.shape, tuple())
                self.assertEqual(atom.curvature, s.CONVEX)
                self.assertEqual(atom.sign, s.NONNEG)
                var.value = np.random.randn(*var.shape)
                self.assertAlmostEqual(atom.value, np.linalg.norm(var.value, ord=p))
        pass

    def test_quad_over_lin(self) -> None:
        # Test quad_over_lin DCP.
        atom = cp.quad_over_lin(cp.square(self.x), self.a)
        self.assertEqual(atom.curvature, s.CONVEX)
        atom = cp.quad_over_lin(-cp.square(self.x), self.a)
        self.assertEqual(atom.curvature, s.CONVEX)
        atom = cp.quad_over_lin(cp.sqrt(self.x), self.a)
        self.assertEqual(atom.curvature, s.UNKNOWN)
        assert not atom.is_dcp()

        # Test quad_over_lin shape validation.
        with self.assertRaises(Exception) as cm:
            cp.quad_over_lin(self.x, self.x)
        self.assertEqual(str(cm.exception),
                         "The second argument to quad_over_lin must be a scalar.")

        # Test quad_over_lin numeric value computation.
        # The denominator should be converted to a scalar via .item().
        x_val = np.array([3.0, 4.0])
        y_val = np.array([2.0])  # (1,) shaped numpy array
        atom = cp.quad_over_lin(Constant(x_val), Constant(y_val))
        expected = (3.0**2 + 4.0**2) / 2.0  # = 12.5
        self.assertAlmostEqual(atom.value, expected)
        # Verify the result is a scalar (not an array).
        self.assertEqual(np.ndim(atom.value), 0)

    def test_elemwise_arg_count(self) -> None:
        """Test arg count for max and min variants.
        """
        error_message = r"__init__\(\) missing 1 required positional argument: 'arg2'"
        with pytest.raises(TypeError, match=error_message):
            cp.maximum(1)

        with pytest.raises(TypeError, match=error_message):
            cp.minimum(1)

    def test_matrix_frac(self) -> None:
        """Test for the matrix_frac atom.
        """
        atom = cp.matrix_frac(self.x, self.A)
        self.assertEqual(atom.shape, tuple())
        self.assertEqual(atom.curvature, s.CONVEX)
        # Test matrix_frac shape validation.
        with self.assertRaises(Exception) as cm:
            cp.matrix_frac(self.x, self.C)
        self.assertEqual(str(cm.exception),
                         "The second argument to matrix_frac must be a square matrix.")

        with self.assertRaises(Exception) as cm:
            cp.matrix_frac(Variable(3), self.A)
        self.assertEqual(str(cm.exception),
                         "The arguments to matrix_frac have incompatible dimensions.")

    def test_max(self) -> None:
        """Test max.
        """
        # One arg, test sign.
        self.assertEqual(cp.max(1).sign, s.NONNEG)
        self.assertEqual(cp.max(-2).sign, s.NONPOS)
        self.assertEqual(cp.max(Variable()).sign, s.UNKNOWN)
        self.assertEqual(cp.max(0).sign, s.ZERO)

        # Test with axis argument.
        self.assertEqual(cp.max(Variable(2), axis=0, keepdims=True).shape, (1,))
        self.assertEqual(cp.max(Variable((2, 3)), axis=0, keepdims=True).shape, (1, 3))
        self.assertEqual(cp.max(Variable((2, 3)), axis=1).shape, (2,))

        # Invalid axis.
        with self.assertRaises(Exception) as cm:
            cp.max(self.x, axis=4)
        self.assertEqual(str(cm.exception), "axis 4 is out of bounds for array of dimension 1")
        with self.assertRaises(Exception) as cm:
            cp.max(Variable(2), axis=1).shape
        self.assertEqual(str(cm.exception), "axis 1 is out of bounds for array of dimension 1")
        with self.assertRaises(ValueError) as cm:
            cp.max(self.x, self.x)  # a common erroneous use-case
        self.assertEqual(str(cm.exception), cp.max.__EXPR_AXIS_ERROR__)

    def test_min(self) -> None:
        """Test min.
        """
        # One arg, test sign.
        self.assertEqual(cp.min(1).sign, s.NONNEG)
        self.assertEqual(cp.min(-2).sign, s.NONPOS)
        self.assertEqual(cp.min(Variable()).sign, s.UNKNOWN)
        self.assertEqual(cp.min(0).sign, s.ZERO)

        # Test with axis argument.
        self.assertEqual(cp.min(Variable(2), axis=0).shape, tuple())
        self.assertEqual(cp.min(Variable((2, 3)), axis=0).shape, (3,))
        self.assertEqual(cp.min(Variable((2, 3)), axis=1).shape, (2,))

        # Invalid axis.
        with self.assertRaises(Exception) as cm:
            cp.min(self.x, axis=4)
        self.assertEqual(str(cm.exception), "axis 4 is out of bounds for array of dimension 1")
        with self.assertRaises(Exception) as cm:
            cp.min(Variable(2), axis=1).shape
        self.assertEqual(str(cm.exception), "axis 1 is out of bounds for array of dimension 1")
        with self.assertRaises(ValueError) as cm:
            cp.min(self.x, self.x)  # a common erroneous use-case
        self.assertEqual(str(cm.exception), cp.min.__EXPR_AXIS_ERROR__)

        # Test canonicalization with keepdims=True
        # https://github.com/cvxpy/cvxpy/pull/2419
        X = cp.Variable((2, 3))
        X_val = np.arange(6).reshape((2, 3))
        c = np.ones((1, 3))
        expr = cp.min(X, axis=0, keepdims=True)
        obj = cp.Maximize(cp.sum(expr + c))
        prob = cp.Problem(obj, [X == X_val])
        prob.solve()

    # Test sign logic for maximum.
    def test_maximum_sign(self) -> None:
        # Two args.
        self.assertEqual(cp.maximum(1, 2).sign, s.NONNEG)
        self.assertEqual(cp.maximum(1, Variable()).sign, s.NONNEG)
        self.assertEqual(cp.maximum(1, -2).sign, s.NONNEG)
        self.assertEqual(cp.maximum(1, 0).sign, s.NONNEG)

        self.assertEqual(cp.maximum(Variable(), 0).sign, s.NONNEG)
        self.assertEqual(cp.maximum(Variable(), Variable()).sign, s.UNKNOWN)
        self.assertEqual(cp.maximum(Variable(), -2).sign, s.UNKNOWN)

        self.assertEqual(cp.maximum(0, 0).sign, s.ZERO)
        self.assertEqual(cp.maximum(0, -2).sign, s.ZERO)

        self.assertEqual(cp.maximum(-3, -2).sign, s.NONPOS)

        # Many args.
        self.assertEqual(cp.maximum(-2, Variable(), 0, -1, Variable(), 1).sign,
                         s.NONNEG)

        # Promotion.
        self.assertEqual(cp.maximum(1, Variable(2)).sign,
                         s.NONNEG)
        self.assertEqual(cp.maximum(1, Variable(2)).shape,
                         (2,))

    # Test sign logic for minimum.
    def test_minimum_sign(self) -> None:
        # Two args.
        self.assertEqual(cp.minimum(1, 2).sign, s.NONNEG)
        self.assertEqual(cp.minimum(1, Variable()).sign, s.UNKNOWN)
        self.assertEqual(cp.minimum(1, -2).sign, s.NONPOS)
        self.assertEqual(cp.minimum(1, 0).sign, s.ZERO)

        self.assertEqual(cp.minimum(Variable(), 0).sign, s.NONPOS)
        self.assertEqual(cp.minimum(Variable(), Variable()).sign, s.UNKNOWN)
        self.assertEqual(cp.minimum(Variable(), -2).sign, s.NONPOS)

        self.assertEqual(cp.minimum(0, 0).sign, s.ZERO)
        self.assertEqual(cp.minimum(0, -2).sign, s.NONPOS)

        self.assertEqual(cp.minimum(-3, -2).sign, s.NONPOS)

        # Many args.
        self.assertEqual(cp.minimum(-2, Variable(), 0, -1, Variable(), 1).sign,
                         s.NONPOS)

        # Promotion.
        self.assertEqual(cp.minimum(-1, Variable(2)).sign,
                         s.NONPOS)
        self.assertEqual(cp.minimum(-1, Variable(2)).shape,
                         (2,))

    def test_sum(self) -> None:
        """Test the sum atom.
        """
        self.assertEqual(cp.sum(1).sign, s.NONNEG)
        self.assertEqual(cp.sum(Constant([1, -1])).sign, s.UNKNOWN)
        self.assertEqual(cp.sum(Constant([1, -1])).curvature, s.CONSTANT)
        self.assertEqual(cp.sum(Variable(2)).sign, s.UNKNOWN)
        self.assertEqual(cp.sum(Variable(2)).shape, tuple())
        self.assertEqual(cp.sum(Variable(2)).curvature, s.AFFINE)
        self.assertEqual(cp.sum(Variable((2, 1)), keepdims=True).shape, (1, 1))

        # Iterables and Generators
        self.assertEqual(cp.sum([Variable(1) for _ in range(3)]).shape, (1,))
        self.assertEqual(cp.sum([Variable(2) for _ in range(3)]).shape, (2,))
        self.assertEqual(cp.sum(Variable(1) for _ in range(3)).shape, (1,))
        self.assertEqual(cp.sum(Variable(2) for _ in range(3)).shape, (2,))
        self.assertEqual(cp.sum(range(3)).shape, tuple())

        # Mixed curvature.
        mat = np.array([[1, -1]])
        self.assertEqual(cp.sum(mat @ cp.square(Variable(2))).curvature, s.UNKNOWN)

        # Test with axis argument.
        self.assertEqual(cp.sum(Variable(2), axis=0).shape, tuple())
        self.assertEqual(cp.sum(Variable((2, 3)), axis=0, keepdims=True).shape, (1, 3))
        self.assertEqual(cp.sum(Variable((2, 3)), axis=0, keepdims=False).shape, (3,))
        self.assertEqual(cp.sum(Variable((2, 3)), axis=1).shape, (2,))

        # Invalid axis - now raises ValueError with context
        with self.assertRaises(ValueError):
            cp.sum(self.x, axis=4)
        with self.assertRaises(ValueError):
            cp.sum(Variable(2), axis=1).shape

        A = sp.eye_array(3)
        self.assertEqual(cp.sum(A).value, 3)

        A = sp.eye_array(3)
        self.assertItemsAlmostEqual(cp.sum(A, axis=0).value, [1, 1, 1])

    def test_sparse_sum_keepdims(self) -> None:
        """Sparse row, column, and full sums keep the same dimensions as dense sums."""
        values = np.array([[1., 0., 2.], [0., 4., 0.]])
        sparse = sp.csc_array(values)
        for axis in (0, 1, None):
            with self.subTest(axis=axis):
                expr = cp.sum(sparse, axis=axis, keepdims=True)
                expected = values.sum(axis=axis, keepdims=True)
                self.assertEqual(expr.shape, expected.shape)
                actual = expr.value
                self.assertEqual(np.shape(actual), expected.shape)
                np.testing.assert_array_equal(actual, expected)

    def test_multiply(self) -> None:
        """Test the multiply atom.
        """
        self.assertEqual(cp.multiply([1, -1], self.x).sign, s.UNKNOWN)
        self.assertEqual(cp.multiply([1, -1], self.x).curvature, s.AFFINE)
        self.assertEqual(cp.multiply([1, -1], self.x).shape, (2,))
        pos_param = Parameter(2, nonneg=True)
        neg_param = Parameter(2, nonpos=True)
        self.assertEqual(cp.multiply(pos_param, pos_param).sign, s.NONNEG)
        self.assertEqual(cp.multiply(pos_param, neg_param).sign, s.NONPOS)
        self.assertEqual(cp.multiply(neg_param, neg_param).sign, s.NONNEG)

        self.assertEqual(cp.multiply(neg_param, cp.square(self.x)).curvature, s.CONCAVE)

        # Test promotion.
        self.assertEqual(cp.multiply([1, -1], 1).shape, (2,))
        self.assertEqual(cp.multiply(1, self.C).shape, self.C.shape)

        self.assertEqual(cp.multiply(self.x, [1, -1]).sign, s.UNKNOWN)
        self.assertEqual(cp.multiply(self.x, [1, -1]).curvature, s.AFFINE)
        self.assertEqual(cp.multiply(self.x, [1, -1]).shape, (2,))

    def test_multiply_hermitian(self) -> None:
        """Test that Hermitian property is preserved in multiplication."""

        # Test real scalar multiplication
        X = cp.Variable((3, 3), hermitian=True)
        self.assertTrue((1 * X).is_hermitian())
        self.assertTrue((X * 2.5).is_hermitian())
        self.assertTrue((-1 * X).is_hermitian())

        # Test Hadamard product of two Hermitians
        Y = cp.Variable((3, 3), hermitian=True)
        self.assertTrue(cp.multiply(X, Y).is_hermitian())

    # Test the vstack class.
    def test_vstack(self) -> None:
        atom = cp.vstack([self.x, self.y, self.x])
        self.assertEqual(atom.name(), "Vstack(x, y, x)")
        self.assertEqual(atom.shape, (3, 2))

        atom = cp.vstack([self.A, self.C, self.B])
        self.assertEqual(atom.name(), "Vstack(A, C, B)")
        self.assertEqual(atom.shape, (7, 2))

        entries = []
        for i in range(self.x.shape[0]):
            entries.append(self.x[i])
        atom = cp.vstack(entries)
        self.assertEqual(atom.shape, (2, 1))

        with self.assertRaises(ValueError):
            cp.vstack([self.C, 1])

        with self.assertRaises(ValueError):
            cp.vstack([self.x, Variable(3)])

        with self.assertRaises(TypeError):
            cp.vstack()

        # Test scalars with variables of shape (1,)
        expr = cp.vstack([2, Variable((1,))])
        self.assertEqual(expr.shape, (2, 1))

    def test_hstack(self) -> None:
        atom = cp.hstack([self.x, self.y, self.x])
        self.assertEqual(atom.name(), "Hstack(x, y, x)")
        self.assertEqual(atom.shape, (6,))

        atom = cp.hstack([self.A, self.B])
        self.assertEqual(atom.name(), "Hstack(A, B)")
        self.assertEqual(atom.shape, (2, 4))

        # Extracting columns produces 1D arrays, so hstack concatenates to (4,)
        entries = []
        for i in range(self.A.shape[1]):
            entries.append(self.A[:, i])
        atom = cp.hstack(entries)
        self.assertEqual(atom.shape, (4,))

        with self.assertRaises(ValueError):
            cp.hstack([self.C, self.A])

        with self.assertRaises(ValueError):
            cp.hstack([self.A, self.x])

        with self.assertRaises(ValueError):
            cp.hstack([Variable((2, 3, 4)), Variable((2, 3))])

        with self.assertRaises(TypeError):
            cp.hstack()

        expr = cp.hstack([2, Variable((1,))])
        self.assertEqual(expr.shape, (2,))

    def test_hstack_nd_solve(self) -> None:
        """hstack must follow NumPy semantics for ndim >= 3."""
        backends = [None, cp.SCIPY_CANON_BACKEND, cp.COO_CANON_BACKEND]
        shapes = [(2, 3, 4), (2, 3, 2, 2)]
        for backend in backends:
            for shape in shapes:
                with self.subTest(backend=backend, shape=shape):
                    left = np.arange(np.prod(shape), dtype=float).reshape(shape)
                    right = left + 100.0
                    constant_shape = (shape[0], 1) + shape[2:]
                    constant = np.arange(
                        np.prod(constant_shape), dtype=float
                    ).reshape(constant_shape) - 50.0
                    target = np.hstack([left, constant, right])

                    x = cp.Variable(shape)
                    y = cp.Variable(shape)
                    expr = cp.hstack([x, constant, y])

                    self.assertEqual(expr.shape, target.shape)
                    prob = cp.Problem(
                        cp.Minimize(cp.sum_squares(expr - target))
                    )
                    prob.solve(solver=cp.CLARABEL, canon_backend=backend)

                    self.assertAlmostEqual(prob.value, 0.0, places=6)
                    self.assertItemsAlmostEqual(x.value, left)
                    self.assertItemsAlmostEqual(y.value, right)
                    self.assertItemsAlmostEqual(expr.value, target)

    def test_hstack_nd_value(self) -> None:
        """Shape and numeric value must match NumPy hstack."""
        for shape in [(2, 3, 4), (2, 3, 2, 2)]:
            with self.subTest(shape=shape):
                left = np.arange(np.prod(shape), dtype=float).reshape(shape)
                right = left + 100.0
                expected = np.hstack([left, right])

                expr = cp.hstack([left, right])

                self.assertEqual(expr.shape, expected.shape)
                self.assertItemsAlmostEqual(expr.value, expected)

    def test_hstack_nd_issue_3576(self) -> None:
        """Regression test for the original repro in issue #3576."""
        A = np.arange(24.).reshape(2, 3, 4)
        X = cp.Variable((2, 3, 4))
        prob = cp.Problem(
            cp.Minimize(cp.sum_squares(cp.hstack([X, A]) - np.hstack([A, A])))
        )

        prob.solve(solver=cp.CLARABEL)

        self.assertAlmostEqual(prob.value, 0.0, places=6)
        self.assertItemsAlmostEqual(X.value, A)

    def test_concatenate(self):
        atom = cp.concatenate([self.x, self.y], axis=0)
        self.assertEqual(atom.name(), "Concatenate(x, y, 0)")
        self.assertEqual(atom.shape, (4,))  # (2 vectors are concatenated on axis 0)

        with self.assertRaises(ValueError):
            # NumPy raises AxisError for invalid axis, converted to ValueError
            cp.concatenate([self.x, self.y], axis=1)

        atom = cp.concatenate([self.A, self.C], axis=None)
        self.assertEqual(atom.shape, (10,))

        atom = cp.concatenate([self.A, self.C], axis=0)
        self.assertEqual(atom.shape, (5, 2))

        with self.assertRaises(ValueError):
            # A is (2,2) and C is (3,2) - can't concatenate on axis 1
            cp.concatenate([self.A, self.C], axis=1)

        atom = cp.concatenate([self.A, self.B], axis=1)
        self.assertEqual(atom.shape, (2, 4))

        atom = cp.concatenate([self.A, self.B], axis=0)
        self.assertEqual(atom.shape, (4, 2))

        atom = cp.concatenate([self.A, self.B], axis=None)
        self.assertEqual(atom.shape, (8,))

        with self.assertRaises(ValueError):
            cp.concatenate([self.a, self.A], axis=0)
        # Expected ValueError due to zero-dimensional arrays cannot be concatenated

        with self.assertRaises(ValueError):
            cp.concatenate([self.A, self.C], axis=2)
        # Expected ValueError due to axis 2 being out of bounds for 2D arrays

        with self.assertRaises(ValueError):
            cp.concatenate([self.C, self.x], axis=1)
        # Expected ValueError due to mismatched number of dimensions between arrays

    def test_concatenate_axis_none_solve(self) -> None:
        # With axis=None every argument is flattened in 'C' order, as in np.concatenate.
        X = Variable((2, 3))
        Y = Variable((2, 2, 2))
        P = Parameter((2, 2), value=np.array([[10.0, 11.0], [12.0, 13.0]]))
        A = np.arange(6.0).reshape(2, 3)
        B = np.arange(8.0).reshape(2, 2, 2)
        expr = cp.concatenate([X, P, Y], axis=None)
        target = np.concatenate([A, P.value, B], axis=None)
        for backend in [cp.SCIPY_CANON_BACKEND, cp.COO_CANON_BACKEND]:
            prob = Problem(Minimize(0), [expr == target])
            prob.solve(solver=cp.CLARABEL, canon_backend=backend)
            self.assertEqual(prob.status, cp.OPTIMAL)
            self.assertItemsAlmostEqual(X.value, A)
            self.assertItemsAlmostEqual(Y.value, B)

        # DGP problems go through the same linear operator.
        Z = Variable((2, 2), pos=True)
        t = np.array([1.0, 2.0, 3.0, 4.0])
        z = cp.concatenate([Z], axis=None)
        prob = Problem(Minimize(cp.sum(cp.multiply(z, 1 / t) + cp.multiply(t, z ** -1))))
        prob.solve(gp=True, solver=cp.CLARABEL)
        self.assertItemsAlmostEqual(Z.value, t.reshape(2, 2), places=3)

    def test_reshape(self) -> None:
        """Test the reshape class.
        """
        expr = cp.reshape(self.A, (4, 1), order='F')
        self.assertEqual(expr.sign, s.UNKNOWN)
        self.assertEqual(expr.curvature, s.AFFINE)
        self.assertEqual(expr.shape, (4, 1))

        expr = cp.reshape(expr, (2, 2), order='F')
        self.assertEqual(expr.shape, (2, 2))

        expr = cp.reshape(cp.square(self.x), (1, 2), order='F')
        self.assertEqual(expr.sign, s.NONNEG)
        self.assertEqual(expr.curvature, s.CONVEX)
        self.assertEqual(expr.shape, (1, 2))

        with self.assertRaises(Exception) as cm:
            cp.reshape(self.C, (5, 4), order='F')
        self.assertEqual(str(cm.exception),
                         "Invalid reshape dimensions (5, 4).")

        # Test C-style reshape.
        a = np.arange(10)
        A_np = np.reshape(a, (5, 2), order='C')
        A_cp = cp.reshape(a, (5, 2), order='C')
        self.assertItemsAlmostEqual(A_np, A_cp.value)

        X = cp.Variable((5, 2))
        prob = cp.Problem(cp.Minimize(0), [X == A_cp])
        prob.solve(solver=cp.SCS)
        self.assertItemsAlmostEqual(A_np, X.value)

        a_np = np.reshape(A_np, 10, order='C')
        a_cp = cp.reshape(A_cp, 10, order='C')

        self.assertItemsAlmostEqual(a_np, a_cp.value)

        x = cp.Variable(10)
        prob = cp.Problem(cp.Minimize(0), [x == a_cp])
        prob.solve(solver=cp.SCS)
        self.assertItemsAlmostEqual(a_np, x.value)

        # Test more complex C-style reshape: matrix to another matrix
        b = np.array([
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, 10, 11],
        ])
        b_reshaped = b.reshape((2, 6), order='C')
        X = cp.Variable(b.shape)
        X_reshaped = cp.reshape(X, (2, 6), order='C')
        prob = cp.Problem(cp.Minimize(0), [X_reshaped == b_reshaped])
        prob.solve(solver=cp.SCS)
        self.assertItemsAlmostEqual(b_reshaped, X_reshaped.value)
        self.assertItemsAlmostEqual(b, X.value)

    def test_reshape_negative_one(self) -> None:
        """
        Test the reshape class with -1 in the shape.
        """

        expr = cp.Variable((2, 3))
        numpy_expr = np.ones((2, 3))
        shapes = [(-1, 1), (1, -1), (-1, 2), -1, (-1,)]
        expected_shapes = [(6, 1), (1, 6), (3, 2), (6,), (6,)]

        for shape, expected_shape in zip(shapes, expected_shapes):
            expr_reshaped = cp.reshape(expr, shape, order='F')
            self.assertEqual(expr_reshaped.shape, expected_shape)

            numpy_expr_reshaped = np.reshape(numpy_expr, shape)
            self.assertEqual(numpy_expr_reshaped.shape, expected_shape)

        with pytest.raises(ValueError, match="Cannot reshape expression"):
            cp.reshape(expr, (8, -1), order='F')

        with pytest.raises(AssertionError, match="Only one"):
            cp.reshape(expr, (-1, -1), order='F')

        with pytest.raises(ValueError, match="Invalid reshape dimensions"):
            cp.reshape(expr, (-1, 0), order='F')

        with pytest.raises(AssertionError, match="Specified dimension must be nonnegative"):
            cp.reshape(expr, (-1, -2), order='F')

        A = np.array([[1, 2, 3], [4, 5, 6]])
        A_reshaped = cp.reshape(A, -1, order='C')
        assert np.allclose(A_reshaped.value, A.reshape(-1, order='C'))
        A_reshaped = cp.reshape(A, -1, order='F')
        assert np.allclose(A_reshaped.value, A.reshape(-1, order='F'))

        # Regression test: -1 inference must work for N-D (N > 2) shapes.
        # Before the fix, _infer_shape used a 2D-only idiom that produced wrong
        # dimensions and crashed for all three -1 positions in 3D+ shapes.
        nd_expr = cp.Variable((2, 3, 4))
        nd_numpy = np.arange(24).reshape((2, 3, 4))
        for shape in [(-1, 3, 4), (2, -1, 4), (2, 3, -1)]:
            r = cp.reshape(nd_expr, shape, order='F')
            assert r.shape == (2, 3, 4), f"Expected (2, 3, 4), got {r.shape} for shape={shape}"
            r_const = cp.reshape(nd_numpy, shape, order='F')
            expected = np.reshape(nd_numpy, shape, order='F')
            assert np.allclose(r_const.value, expected), f"Numeric mismatch for shape={shape}"

    def test_squeeze(self) -> None:
        A = np.random.rand(2, 1, 3, 1, 1, 4)
        A_squeezed_np = np.squeeze(A)
        A_squeezed_cp = cp.squeeze(A)
        assert np.allclose(A_squeezed_np, A_squeezed_cp.value)

        axes = [None, 1, (1, -2)]
        for axis in axes:
            A_squeezed_np = np.squeeze(A, axis=axis)
            A_squeezed_cp = cp.squeeze(A, axis=axis)
            assert np.allclose(A_squeezed_np, A_squeezed_cp.value)

        axes = [-1, (0, 1, 3)]
        for axis in axes:
            with pytest.raises(ValueError, match="Cannot squeeze"):
                cp.squeeze(A, axis=axis)


    def test_vec(self) -> None:
        """Test the vec atom.
        """
        expr = cp.vec(self.C, order='F')
        self.assertEqual(expr.sign, s.UNKNOWN)
        self.assertEqual(expr.curvature, s.AFFINE)
        self.assertEqual(expr.shape, (6,))

        expr = cp.vec(self.x, order='F')
        self.assertEqual(expr.shape, (2,))

        expr = cp.vec(cp.square(self.a), order='F')
        self.assertEqual(expr.sign, s.NONNEG)
        self.assertEqual(expr.curvature, s.CONVEX)
        self.assertEqual(expr.shape, (1,))

    def test_diag(self) -> None:
        """Test the diag atom.
        """
        expr = cp.diag(self.x)
        self.assertEqual(expr.sign, s.UNKNOWN)
        self.assertEqual(expr.curvature, s.AFFINE)
        self.assertEqual(expr.shape, (2, 2))

        expr = cp.diag(self.A)
        self.assertEqual(expr.sign, s.UNKNOWN)
        self.assertEqual(expr.curvature, s.AFFINE)
        self.assertEqual(expr.shape, (2,))

        expr = cp.diag(self.x.T)
        self.assertEqual(expr.sign, s.UNKNOWN)
        self.assertEqual(expr.curvature, s.AFFINE)
        self.assertEqual(expr.shape, (2, 2))

        psd_matrix = np.array([[1, -1], [-1, 1]])
        expr = cp.diag(psd_matrix)
        self.assertEqual(expr.sign, s.NONNEG)
        self.assertEqual(expr.curvature, s.CONSTANT)
        self.assertEqual(expr.shape, (2,))

        with self.assertRaises(Exception) as cm:
            cp.diag(self.C)
        self.assertEqual(str(cm.exception),
                         "Argument to diag must be a 1-d array or 2-d square array.")

        # Test that diag is PSD
        w = np.array([1.0, 2.0])
        expr = cp.diag(w)
        self.assertTrue(expr.is_psd())
        expr = cp.diag(-w)
        self.assertTrue(expr.is_nsd())
        expr = cp.diag(np.array([1, -1]))
        self.assertFalse(expr.is_psd())
        self.assertFalse(expr.is_nsd())

    def test_diag_offset(self) -> None:
        """Test matrix to vector on scalar matrices"""
        test_matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        test_vector = np.array([1, 2, 3])
        offsets = [0, 1, -1, 2]
        for offset in offsets:
            a_cp = cp.diag(test_matrix, k=offset)
            a_np = np.diag(test_matrix, k=offset)
            A_cp = cp.diag(test_vector, k=offset)
            A_np = np.diag(test_vector, k=offset)
            self.assertItemsAlmostEqual(a_cp.value, a_np)
            self.assertItemsAlmostEqual(A_cp.value, A_np)

        X = cp.diag(Variable(5), 1)
        self.assertEqual(X.size, 36)

    def test_trace(self) -> None:
        """Test the trace atom.
        """
        expr = cp.trace(self.A)
        self.assertEqual(expr.sign, s.UNKNOWN)
        self.assertEqual(expr.curvature, s.AFFINE)
        self.assertEqual(expr.shape, tuple())

        with self.assertRaises(Exception) as cm:
            cp.trace(self.C)
        self.assertEqual(str(cm.exception),
                         "Argument to trace must have ndim >= 2 with equal last two dimensions.")

        # The shortcut can broadcast these factors even though their product is nonsquare.
        with self.assertRaisesRegex(ValueError, "Argument to trace must"):
            cp.trace(cp.Variable((1, 3)) @ cp.Variable((3, 2)))

    def test_trace_sign_psd(self) -> None:
        """Test sign of trace for psd/nsd inputs.
        """
        X_psd = cp.Variable((2, 2), PSD=True)
        X_nsd = cp.Variable((2, 2), NSD=True)

        psd_trace = cp.trace(X_psd)
        nsd_trace = cp.trace(X_nsd)

        assert psd_trace.is_nonneg()
        assert nsd_trace.is_nonpos()

    def test_Trace(self) -> None:
        """Test the trace(A) gets canonicalized to Trace(A) as expected
        """
        A = cp.Variable((4,4))
        t = cp.trace(A)

        # Ensure that trace(A) resolves as expected to Trace(A)
        assert isinstance(t, cp.Trace)

    def test_trace_AB(self) -> None:
        """Test that trace(A @ B) = sum(A * B.T), correct for non-symmetric matrices.
        """
        A = cp.Variable((4, 5))
        B = cp.Variable((5, 4))
        t = cp.trace(A @ B)

        # Structural check: trace(A@B) is a scalar Sum of an element-wise multiply.
        assert isinstance(t, Sum)
        assert t.shape == ()

        # Numerical correctness for non-symmetric real matrices (core bug check).
        # The old vdot(A, B) = sum(conj(A)*B) computed trace(A^H @ B), which
        # differs from trace(A @ B) for non-Hermitian A.
        A_val = np.array([[1., 2., 3.], [4., 5., 6.]])
        B_val = np.array([[7., 8.], [9., 10.], [11., 12.]])
        A2 = cp.Variable((2, 3))
        B2 = cp.Variable((3, 2))
        A2.value = A_val
        B2.value = B_val
        self.assertAlmostEqual(cp.trace(A2 @ B2).value, np.trace(A_val @ B_val))

        # Non-square factors: trace(A @ B) where A is 3x4 and B is 4x3.
        A_val2 = np.arange(1., 13.).reshape(3, 4)
        B_val2 = np.arange(1., 13.).reshape(4, 3) * 0.5
        A3 = cp.Variable((3, 4))
        B3 = cp.Variable((4, 3))
        A3.value = A_val2
        B3.value = B_val2
        self.assertAlmostEqual(cp.trace(A3 @ B3).value, np.trace(A_val2 @ B_val2))

        # Complex non-Hermitian matrices.
        A_c = np.array([[1+2j, 3.], [4., 5-1j]])
        B_c = np.array([[2-1j, 0.], [1., 3+2j]])
        A4 = cp.Variable((2, 2), complex=True)
        B4 = cp.Variable((2, 2), complex=True)
        A4.value = A_c
        B4.value = B_c
        self.assertAlmostEqual(cp.trace(A4 @ B4).value, np.trace(A_c @ B_c))

        # Solve-level check: minimize trace(C @ X) with asymmetric C.
        # The optimal value must match the numpy reference on the returned solution.
        C = np.array([[1., 3.], [2., 4.]])   # asymmetric cost matrix
        X = cp.Variable((2, 2), nonneg=True)
        prob = cp.Problem(cp.Minimize(cp.trace(C @ X)), [cp.sum(X) == 1])
        prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob.value, np.trace(C @ X.value), places=4)

    def test_trace_batched_product(self) -> None:
        # Rectangular complex factors broadcast to two batch axes.
        a = (1 + 2j) * np.arange(1., 13.).reshape(2, 1, 2, 3)
        b = (1 - 1j) * np.arange(1., 19.).reshape(1, 3, 3, 2)
        A = cp.Variable(a.shape, complex=True, value=a)
        B = cp.Variable(b.shape, complex=True, value=b)
        result = cp.trace(A @ B)
        self.assertEqual(result.shape, (2, 3))
        np.testing.assert_allclose(result.value, np.linalg.trace(a @ b))

    def test_trace_scalar_real_products(self) -> None:
        """Real scalar-shaped products should canonicalize without real()."""
        X = cp.Variable((1, 1))
        constant = np.array([[2.]])

        matmul_trace = cp.trace(constant @ X)
        self.assertIsInstance(matmul_trace, Sum)
        matmul_trace.canonical_form

        elementwise_trace = cp.trace(cp.multiply(constant, X))
        self.assertIsInstance(elementwise_trace, cp.Trace)
        elementwise_trace.canonical_form

    def test_trace_AB_hermitian_complex(self) -> None:
        """Complex Hermitian products should retain their real trace property."""
        X = cp.Variable((2, 2), hermitian=True)
        constant = np.array([[2., 1 + 1j], [1 - 1j, 3.]])
        trace_expr = cp.trace(cp.multiply(constant, X))

        self.assertIsInstance(trace_expr, cp.Trace)
        self.assertTrue(trace_expr.is_real())

    def test_trace_elementwise_multiply(self) -> None:
        """Trace of an elementwise product must only sum its diagonal."""
        A = np.array([[1., 2.], [3., 4.]])
        B = np.array([[5., 6.], [7., 8.]])
        trace_expr = cp.trace(cp.multiply(A, B))

        self.assertIsInstance(trace_expr, cp.Trace)
        self.assertAlmostEqual(trace_expr.value, np.trace(A * B))

    def test_trace_complex2real(self) -> None:
        X = cp.Variable((2, 2), complex=True)
        problem = cp.Problem(cp.Minimize(cp.norm(cp.trace(X))), [X==2])
        result = problem.solve()
        self.assertAlmostEqual(result, 4)

    def test_trace_dgp2dcp(self) -> None:
        """Test trace works as expected in dgp2dcp canonicalization
        """
        X = cp.Variable((2,2), pos=True)
        problem = cp.Problem(cp.Minimize(cp.trace(X)), [X==2])
        result = problem.solve(gp=True)
        self.assertAlmostEqual(result, 4)

    def test_log1p(self) -> None:
        """Test the log1p atom.
        """
        expr = cp.log1p(1)
        self.assertEqual(expr.sign, s.NONNEG)
        self.assertEqual(expr.curvature, s.CONSTANT)
        self.assertEqual(expr.shape, tuple())
        expr = cp.log1p(-0.5)
        self.assertEqual(expr.sign, s.NONPOS)

    def test_entr(self) -> None:
        """Test the entr atom, including sparse constants.

        entr was the only elementwise atom missing numpy_numeric, so sparse
        inputs reached scipy's xlogy undensified and raised a TypeError.
        """
        dense = np.array([[0.5, 0.0], [0.0, 2.0]])
        expected = np.array([[0.5 * np.log(2), 0.0], [0.0, -2 * np.log(2)]])
        self.assertItemsAlmostEqual(cp.entr(cp.Constant(dense)).value, expected)
        sparse = sp.csc_array(dense)
        self.assertItemsAlmostEqual(cp.entr(cp.Constant(sparse)).value, expected)

    def test_elementwise_is_symmetric(self) -> None:
        """is_symmetric must not crash for scalar or 1-D elementwise atoms."""
        self.assertTrue(cp.abs(cp.Variable()).is_symmetric())
        self.assertFalse(cp.abs(cp.Variable(3)).is_symmetric())
        self.assertTrue(cp.abs(cp.Variable((2, 2), symmetric=True)).is_symmetric())
        self.assertFalse(cp.abs(cp.Variable((2, 2))).is_symmetric())
        self.assertFalse(cp.abs(cp.Variable((2, 3))).is_symmetric())

    def test_upper_tri(self) -> None:
        with self.assertRaises(Exception) as cm:
            cp.upper_tri(self.C)
        self.assertEqual(
            str(cm.exception),
            "Argument to upper_tri must have ndim >= 2"
            " with equal last two dimensions."
        )

    def test_vec_to_upper_tri(self) -> None:
        x = Variable(shape=(3,))
        X = cp.vec_to_upper_tri(x)
        x.value = np.array([1, 2, 3])
        actual = X.value
        expect = np.array([[1, 2], [0, 3]])
        assert np.allclose(actual, expect)
        y = Variable(shape=(1,))
        y.value = np.array([4])
        Y = cp.vec_to_upper_tri(y, strict=True)
        actual = Y.value
        expect = np.array([[0, 4], [0, 0]])
        assert np.allclose(actual, expect)
        A_expect = np.array([[0, 11, 12, 13],
                             [0, 0, 16, 17],
                             [0, 0, 0, 21],
                             [0, 0, 0, 0]])
        a = np.array([11, 12, 13, 16, 17, 21])
        A_actual = cp.vec_to_upper_tri(a, strict=True).value
        assert np.allclose(A_actual, A_expect)

        with pytest.raises(ValueError, match="must be a triangular number"):
            cp.vec_to_upper_tri(cp.Variable(shape=(4)))

        with pytest.raises(ValueError, match="must be a triangular number"):
            cp.vec_to_upper_tri(cp.Variable(shape=(4)), strict=True)

        with pytest.raises(ValueError, match="must be a vector"):
            cp.vec_to_upper_tri(cp.Variable(shape=(2, 2)))

        # works with row vectors
        assert np.allclose(
            cp.vec_to_upper_tri(np.arange(6)).value,
            cp.vec_to_upper_tri(np.arange(6).reshape(1, 6)).value
        )

        # works with scalars
        assert np.allclose(cp.vec_to_upper_tri(1, strict=True).value, np.array([[0, 1], [0, 0]]))

    def test_upper_tri_to_full(self) -> None:
        for n in range(3, 8):
            A = upper_tri_to_full(n)
            v = np.arange(n * (n+1) // 2)
            M = (A @ v).reshape((n, n), order='F')
            assert np.allclose(M, M.T)

    def test_huber(self) -> None:
        # Valid.
        cp.huber(self.x, 1)

        with self.assertRaises(Exception) as cm:
            cp.huber(self.x, -1)
        self.assertEqual(str(cm.exception),
                         "M must be a non-negative scalar constant or Parameter.")

        with self.assertRaises(Exception) as cm:
            cp.huber(self.x, [1, 1])
        self.assertEqual(str(cm.exception),
                         "M must be a non-negative scalar constant or Parameter.")

        # M parameter.
        M = Parameter(nonneg=True)
        # Valid.
        cp.huber(self.x, M)
        M.value = 1
        self.assertAlmostEqual(cp.huber(2, M).value, 3)
        # Invalid.
        M = Parameter(nonpos=True)
        with self.assertRaises(Exception) as cm:
            cp.huber(self.x, M)
        self.assertEqual(str(cm.exception),
                         "M must be a non-negative scalar constant or Parameter.")

        # Test copy with args=None
        atom = cp.huber(self.x, 2)
        copy = atom.copy()
        self.assertTrue(type(copy) is type(atom))
        # A new object is constructed, so copy.args == atom.args but copy.args
        # is not atom.args.
        self.assertEqual(copy.args, atom.args)
        self.assertFalse(copy.args is atom.args)
        # As get_data() returns a Constant, we have to check the value
        self.assertEqual(copy.get_data()[0].value, atom.get_data()[0].value)
        # Test copy with new args
        copy = atom.copy(args=[self.y])
        self.assertTrue(type(copy) is type(atom))
        self.assertTrue(copy.args[0] is self.y)
        self.assertEqual(copy.get_data()[0].value, atom.get_data()[0].value)

        # Test usage of M as parameter
        M = Parameter(nonneg=True)
        expr = cp.huber(1.0, M)
        M.value = 1
        self.assertAlmostEqual(expr.value, 1.0)
        M.value = 0.5
        self.assertAlmostEqual(expr.value, 0.75)
        M.value = 0.25
        self.assertAlmostEqual(expr.value, 0.4375)
        M.value = 1
        self.assertAlmostEqual(expr.value, 1.0)

        # Test M as affine expression of parameter
        expr = cp.huber(1.0, 0.25 * M + 0.25)
        M.value = 1
        self.assertAlmostEqual(expr.value, 0.75)
        M.value = 0.5
        self.assertAlmostEqual(expr.value, 0.609375)
        M.value = 1
        self.assertAlmostEqual(expr.value, 0.75)
        # Test with DPP
        x = cp.Variable()
        M = cp.Parameter(nonneg=True)
        problem = cp.Problem(cp.Minimize(x**2 + cp.huber(3*x-5, 2 * M + 0.15)), [x >= 0.5])

        M.value = 0.425
        result = problem.solve()
        self.assertAlmostEqual(result, 2.5)
        self.assertAlmostEqual(x.value, 1.5)

        M.value = 0.0
        result = problem.solve()
        self.assertAlmostEqual(result, 1.2775)
        self.assertAlmostEqual(x.value, 0.5)

        M.value = 0.425
        result = problem.solve()
        self.assertAlmostEqual(result, 2.5)
        self.assertAlmostEqual(x.value, 1.5)

    def test_huber_perspective(self) -> None:
        """Tests for the three-argument perspective Huber atom (HuberPerspectiveAtom)."""
        # -- t <= 0 → Inf --
        self.assertTrue(np.isinf(cp.huber(1.0, M=1, t=0).value))
        self.assertTrue(np.isinf(cp.huber(1.0, M=1, t=-1).value))

        # -- Inner region: |x/t| <= M → x^2/t --
        self.assertAlmostEqual(cp.huber(0.5, M=1, t=2).value, 0.125)   # 0.25/2
        self.assertAlmostEqual(cp.huber(0.5, M=1, t=3).value, 1.0/12)  # 0.25/3

        # -- Boundary: |x/t| == M → M^2 * t (both branches agree) --
        # x=2, M=1, t=2: inner → 4/2=2; outer → 2*1*2 - 1*2=2
        self.assertAlmostEqual(cp.huber(2.0, M=1, t=2).value, 2.0)
        # x=3, M=1, t=3: inner → 9/3=3; outer → 2*1*3 - 1*3=3
        self.assertAlmostEqual(cp.huber(3.0, M=1, t=3).value, 3.0)

        # -- Outer region: |x/t| > M → 2M|x| - M^2*t --
        # x=3, M=1, t=2: |3/2|=1.5>1 → 2*1*3 - 1*2 = 4
        self.assertAlmostEqual(cp.huber(3.0, M=1, t=2).value, 4.0)

        # -- Symmetry --
        self.assertAlmostEqual(cp.huber(-0.5, M=1, t=2).value, 0.125)
        self.assertAlmostEqual(cp.huber(-3.0, M=1, t=2).value, 4.0)

        # -- Reduction to standard Huber when t=1 --
        for x_val, M_val in [(0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (3.0, 2.0)]:
            self.assertAlmostEqual(
                cp.huber(x_val, M=M_val, t=1).value,
                cp.huber(x_val, M=M_val).value,
            )

        # -- Scaling property: huber(α*x, M, α*t) == α * huber(x, M, t) --
        for alpha in [0.5, 2.0, 3.0]:
            x_val, M_val, t_val = 1.5, 1.0, 2.0
            self.assertAlmostEqual(
                cp.huber(alpha * x_val, M=M_val, t=alpha * t_val).value,
                alpha * cp.huber(x_val, M=M_val, t=t_val).value,
            )

        # -- Vector input: [inner, boundary, outer] with M=1, t=2 --
        # |x/t|: 0.25, 1.0, 1.5 → inner, boundary, outer
        self.assertItemsAlmostEqual(
            cp.huber(np.array([0.5, 2.0, 3.0]), M=1, t=2).value,
            [0.125, 2.0, 4.0],
        )

        # -- 2-D matrix input --
        # M=1, t=2: 0.5→0.125 (inner), 3.0→4.0 (outer), 2.0→2.0 (boundary), 1.0→0.5 (inner)
        self.assertItemsAlmostEqual(
            cp.huber(np.array([[0.5, 3.0], [2.0, 1.0]]), M=1, t=2).value,
            np.array([[0.125, 4.0], [2.0, 0.5]]),
        )

        # -- Sparse constant input --
        dense = np.array([[0.5, 0.0], [0.0, 3.0]])
        expected = np.array([[0.125, 0.0], [0.0, 4.0]])
        self.assertItemsAlmostEqual(cp.huber(cp.Constant(dense), M=1, t=2).value, expected)
        sparse = sp.csc_array(dense)
        self.assertItemsAlmostEqual(cp.huber(cp.Constant(sparse), M=1, t=2).value, expected)

        # -- t as Parameter --
        t_param = cp.Parameter(pos=True)
        t_param.value = 2.0
        self.assertAlmostEqual(cp.huber(0.5, M=1, t=t_param).value, 0.125)
        t_param.value = 3.0
        self.assertAlmostEqual(cp.huber(0.5, M=1, t=t_param).value, 1.0/12)

        # -- validate_arguments rejects invalid configurations --
        y = cp.Variable()
        with self.assertRaises(ValueError) as cm:
            cp.huber(y, M=-1, t=2)
        self.assertEqual(str(cm.exception),
                         "M must be a non-negative scalar constant or Parameter.")
        with self.assertRaises(ValueError) as cm:
            cp.huber(y, M=1, t=cp.Variable(3, nonneg=True))
        self.assertIn("t must be a scalar expression", str(cm.exception))
        # t must be affine or concave; a convex (non-affine) t is rejected
        with self.assertRaises(ValueError) as cm:
            cp.huber(y, M=1, t=cp.square(cp.Variable()))
        self.assertIn("concave or affine", str(cm.exception))

        # -- _grad: gradient w.r.t. x and t --
        # d/dt [t*huber(x/t, M)] = -min(|x/t|, M)^2, verified by finite differences.
        atom = cp.huber(y, M=1, t=cp.Variable(pos=True))
        g = atom._grad([np.array(0.5), 2.0])
        self.assertAlmostEqual(g[0].toarray().item(), 0.5)
        self.assertAlmostEqual(g[1].toarray().item(), -0.0625)
        g = atom._grad([np.array(3.0), 2.0])
        self.assertAlmostEqual(g[0].toarray().item(), 2.0)
        self.assertAlmostEqual(g[1].toarray().item(), -1.0)
        g = atom._grad([np.array(-3.0), 2.0])
        self.assertAlmostEqual(g[0].toarray().item(), -2.0)
        self.assertAlmostEqual(g[1].toarray().item(), -1.0)
        yv = cp.Variable(3)
        atom_v = cp.huber(yv, M=1, t=cp.Variable(pos=True))
        g = atom_v._grad([np.array([0.5, 3.0, -3.0]), 2.0])
        self.assertItemsAlmostEqual(g[0].toarray(), np.diag([0.5, 2.0, -2.0]))
        self.assertItemsAlmostEqual(g[1].toarray(), [-0.0625, -1.0, -1.0])
        g = atom._grad([np.array(0.5), 0.0])
        self.assertIsNone(g[0])
        self.assertIsNone(g[1])
        # Chain rule through Atom.grad: d/dt sum_i t*huber(2*x_i/t) at the kink |2x/t| = M.
        xv, tv = cp.Variable(2), cp.Variable(pos=True)
        xv.value, tv.value = np.array([1.0, -1.0]), 2.0
        expr = cp.sum(cp.huber(2 * xv, M=1, t=tv))
        self.assertItemsAlmostEqual(expr.grad[xv].toarray(), [4.0, -4.0])
        self.assertAlmostEqual(expr.grad[tv], -2.0)

        # -- Copy --
        atom = cp.huber(self.x, M=2, t=3)
        copy = atom.copy()
        self.assertIs(type(copy), type(atom))
        self.assertEqual(len(copy.args), len(atom.args))
        self.assertEqual(copy.get_data()[0].value, atom.get_data()[0].value)

        # -- DPP with perspective form: M and t as Parameters re-solve correctly --
        x = cp.Variable()
        M_p = cp.Parameter(nonneg=True, value=1.0)
        t_p = cp.Parameter(pos=True, value=1.0)
        prob = cp.Problem(cp.Minimize(x**2 + cp.huber(2*x - 3, M=M_p, t=t_p)), [x >= 0.5])
        self.assertTrue(prob.is_dpp())
        self.assertAlmostEqual(prob.solve(solver=cp.CLARABEL), 1.80, places=4)
        self.assertAlmostEqual(float(x.value), 1.2, places=4)
        t_p.value = 2.0
        self.assertAlmostEqual(prob.solve(solver=cp.CLARABEL), 1.50, places=4)
        self.assertAlmostEqual(float(x.value), 1.0, places=4)

    def test_huber_dcp(self) -> None:
        """DCP curvature, sign, and monotonicity properties for Huber atoms."""
        x = cp.Variable()

        # -- HuberAtom --
        atom2 = cp.huber(x, M=1)
        self.assertTrue(atom2.is_convex())
        self.assertFalse(atom2.is_concave())
        self.assertTrue(atom2.is_nonneg())
        self.assertTrue(atom2.is_quadratic())
        self.assertTrue(atom2.has_quadratic_term())

        # Monotonicity: non-decreasing for x >= 0, non-increasing for x <= 0
        self.assertTrue(cp.huber(cp.Variable(nonneg=True), 1).is_incr(0))
        self.assertFalse(cp.huber(cp.Variable(nonneg=True), 1).is_decr(0))
        self.assertTrue(cp.huber(cp.Variable(nonpos=True), 1).is_decr(0))
        self.assertFalse(cp.huber(cp.Variable(nonpos=True), 1).is_incr(0))

        # -- HuberPerspectiveAtom --
        t_const = 2.0
        t_var = cp.Variable(nonneg=True)
        atom3 = cp.huber(x, M=1, t=t_const)
        self.assertTrue(atom3.is_convex())
        self.assertFalse(atom3.is_concave())
        self.assertTrue(atom3.is_nonneg())

        # is_quadratic / has_quadratic_term: True iff t is constant
        self.assertTrue(atom3.is_quadratic())
        self.assertTrue(atom3.has_quadratic_term())
        self.assertFalse(cp.huber(x, M=1, t=t_var).is_quadratic())
        self.assertFalse(cp.huber(x, M=1, t=t_var).has_quadratic_term())

        # Monotonicity in x and t
        self.assertTrue(cp.huber(cp.Variable(nonneg=True), 1, t=t_const).is_incr(0))
        self.assertFalse(cp.huber(cp.Variable(nonneg=True), 1, t=t_const).is_decr(0))
        self.assertTrue(cp.huber(cp.Variable(nonpos=True), 1, t=t_const).is_decr(0))
        self.assertFalse(atom3.is_incr(1))  # non-increasing in t
        self.assertTrue(atom3.is_decr(1))

    def test_huber_variable_t(self) -> None:
        """Solve tests for huber with t as a Variable (concomitant scale estimation).

        Verification: solve the perspective problem to get (x*, t*), then at the
        returned t* re-solve with the 2-arg HuberAtom — an independent
        canonicalization. Both paths must agree on x* and objective value.
        """
        # -- Scalar x --
        x = cp.Variable()
        t = cp.Variable(nonneg=True)
        prob = cp.Problem(cp.Minimize(cp.huber(x - 2.0, M=1, t=t) + t), [t >= 0.1])
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL)

        # reference problem
        t_star = float(t.value)
        x_ref = cp.Variable()
        ref_prob = cp.Problem(cp.Minimize(
            t_star * cp.huber((x_ref - 2.0) / t_star, M=1) + t_star
        ))
        ref_prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(float(x.value), float(x_ref.value), places=3)
        self.assertAlmostEqual(prob.value, ref_prob.value, places=3)

        # -- Vector x --
        target = np.array([0.0, 1.0, 2.0])
        xv = cp.Variable(3)
        t = cp.Variable(nonneg=True)
        prob = cp.Problem(
            cp.Minimize(cp.sum(cp.huber(xv - target, M=1, t=t)) + 3 * t),
            [t >= 0.01]
        )
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL)

        # reference problem
        t_star = float(t.value)
        xv_ref = cp.Variable(3)
        ref_prob = cp.Problem(cp.Minimize(
            t_star * cp.sum(cp.huber((xv_ref - target) / t_star, M=1)) + 3 * t_star
        ))
        ref_prob.solve(solver=cp.CLARABEL)
        self.assertItemsAlmostEqual(xv.value, xv_ref.value, places=3)
        self.assertAlmostEqual(prob.value, ref_prob.value, places=3)

        # -- 2-D matrix x: exercises the reshape path in the canonicalization --
        X_tgt = np.array([[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]])
        Xv = cp.Variable((2, 3))
        t = cp.Variable(nonneg=True)
        prob = cp.Problem(
            cp.Minimize(cp.sum(cp.huber(Xv - X_tgt, M=1, t=t)) + 6 * t),
            [t >= 0.01]
        )
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL)

        # reference problem
        t_star = float(t.value)
        Xv_ref = cp.Variable((2, 3))
        ref_prob = cp.Problem(cp.Minimize(
            t_star * cp.sum(cp.huber((Xv_ref - X_tgt) / t_star, M=1)) + 6 * t_star
        ))
        ref_prob.solve(solver=cp.CLARABEL)
        self.assertItemsAlmostEqual(Xv.value.ravel(), Xv_ref.value.ravel(), places=3)
        self.assertAlmostEqual(prob.value, ref_prob.value, places=3)

        # -- Concomitant M-estimation: robust location + scale on contaminated data --
        # 22 obs from N(5, 1) plus 3 gross outliers. M=1.345 → 95% Gaussian efficiency.
        rng = np.random.default_rng(0)
        y = np.concatenate([rng.standard_normal(22) + 5.0, [50.0, -40.0, 30.0]])
        mu = cp.Variable()
        sigma = cp.Variable(nonneg=True)
        n = len(y)
        prob = cp.Problem(
            cp.Minimize(cp.sum(cp.huber(y - mu, M=1.345, t=sigma)) + n * sigma),
            [sigma >= 0.01]
        )
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL)

        # reference problem
        sigma_star = float(sigma.value)
        mu_ref = cp.Variable()
        ref_prob = cp.Problem(cp.Minimize(
            sigma_star * cp.sum(cp.huber((y - mu_ref) / sigma_star, M=1.345)) + n * sigma_star
        ))
        ref_prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(float(mu.value), float(mu_ref.value), places=3)
        self.assertAlmostEqual(prob.value, ref_prob.value, places=3)
        # Sanity: robust mu is close to the true mean (5.0) despite three big outliers
        self.assertLess(abs(float(mu.value) - 5.0), 0.5)

    def test_sum_largest(self) -> None:
        """Test the sum_largest atom and related atoms.
        """
        with self.assertRaises(Exception) as cm:
            cp.sum_largest(self.x, -1)
        self.assertEqual(str(cm.exception),
                         "Second argument must be a positive number.")

        with self.assertRaises(Exception) as cm:
            cp.lambda_sum_largest(self.x, 2.4)
        self.assertEqual(str(cm.exception),
                         "First argument must be a square matrix.")

        with self.assertRaises(ValueError) as cm:
            cp.lambda_sum_largest([[1, 2], [3, 4]], 2).value
        self.assertEqual(str(cm.exception),
                         "Input matrix was not Hermitian/symmetric.")

        # Test copy with args=None
        atom = cp.sum_largest(self.x, 2)
        copy = atom.copy()
        self.assertTrue(type(copy) is type(atom))
        # A new object is constructed, so copy.args == atom.args but copy.args
        # is not atom.args.
        self.assertEqual(copy.args, atom.args)
        self.assertFalse(copy.args is atom.args)
        self.assertEqual(copy.get_data(), atom.get_data())
        # Test copy with new args
        copy = atom.copy(args=[self.y])
        self.assertTrue(type(copy) is type(atom))
        self.assertTrue(copy.args[0] is self.y)
        self.assertEqual(copy.get_data(), atom.get_data())
        # Test copy with lambda_sum_largest, which is in fact an AddExpression
        atom = cp.lambda_sum_largest(Variable((2, 2)), 2)
        copy = atom.copy()
        self.assertTrue(type(copy) is type(atom))

        # Test lambda_sum_largest with float k
        A = np.array([[2.0, 0.0], [0.0, 1.0]])  # Eigenvalues: [2, 1]
        expr = cp.lambda_sum_largest(A, 1.5)
        expected = 2.0 + 0.5 * 1.0  # Largest + 0.5 * second largest
        self.assertAlmostEqual(expr.value, expected)

        # Test lambda_sum_smallest with float k
        expr = cp.lambda_sum_smallest(A, 1.3)
        expected = 1.0 + 0.3 * 2.0  # Smallest + 0.3 * second smallest
        self.assertAlmostEqual(expr.value, expected)

        # Check that sum_largest is PWL so can be canonicalized as a QP.
        atom = cp.sum_largest(self.x, 2)
        assert atom.is_pwl()

        # New in 1.6.0: sum_largest now uses np.argpartition instead of np.argsort
        v = np.random.randn(10000)
        x = Constant(v)
        for i in [5, 50, 100, 250, 500, 1000]:
            expr = cp.sum_largest(x, i)
            prev_idx = np.argsort(-v)[:i]
            self.assertAlmostEqual(expr.value, v[prev_idx].sum())

        # Test with float k values
        v = np.array([5.0, 3.0, 8.0, 1.0, 6.0])
        x = Constant(v)
        # k=2.5 should give sum of 2 largest (8 + 6 = 14) + 0.5 * 3rd largest (0.5 * 5 = 2.5) = 16.5
        expr = cp.sum_largest(x, 2.5)
        expected = 8.0 + 6.0 + 0.5 * 5.0
        self.assertAlmostEqual(expr.value, expected)

        # k=1.7 should give largest (8) + 0.7 * 2nd largest (0.7 * 6 = 4.2) = 12.2
        expr = cp.sum_largest(x, 1.7)
        expected = 8.0 + 0.7 * 6.0
        self.assertAlmostEqual(expr.value, expected)

        # k=0.3 should give 0.3 * largest (0.3 * 8 = 2.4)
        expr = cp.sum_largest(x, 0.3)
        expected = 0.3 * 8.0
        self.assertAlmostEqual(expr.value, expected)

    def test_sum_largest_axis(self) -> None:
        """Test sum_largest with axis parameter."""
        rng = np.random.default_rng(42)

        # --- 2D numeric tests ---
        X = rng.standard_normal((3, 4))
        c = Constant(X)

        # axis=0: reduce over rows, output shape (4,)
        expr0 = cp.sum_largest(c, 2, axis=0)
        self.assertEqual(expr0.shape, (4,))
        expected0 = np.sort(X, axis=0)[-2:].sum(axis=0)
        self.assertItemsAlmostEqual(expr0.value, expected0)

        # axis=1: reduce over cols, output shape (3,)
        expr1 = cp.sum_largest(c, 2, axis=1)
        self.assertEqual(expr1.shape, (3,))
        expected1 = np.sort(X, axis=1)[:, -2:].sum(axis=1)
        self.assertItemsAlmostEqual(expr1.value, expected1)

        # axis=None: scalar (same as no axis)
        expr_none = cp.sum_largest(c, 2, axis=None)
        self.assertEqual(expr_none.shape, ())
        flat = X.flatten()
        expected_none = np.sort(flat)[-2:].sum()
        self.assertAlmostEqual(expr_none.value, expected_none)

        # keepdims=True
        expr_kd = cp.sum_largest(c, 2, axis=0, keepdims=True)
        self.assertEqual(expr_kd.shape, (1, 4))
        self.assertItemsAlmostEqual(expr_kd.value, expected0.reshape(1, 4))

        # fractional k with axis
        expr_frac = cp.sum_largest(c, 1.5, axis=0)
        self.assertEqual(expr_frac.shape, (4,))
        for j in range(4):
            col = X[:, j]
            sorted_col = np.sort(col)[::-1]
            expected_val = sorted_col[0] + 0.5 * sorted_col[1]
            self.assertAlmostEqual(expr_frac.value[j], expected_val)

        # --- 3D with tuple axis ---
        Y = rng.standard_normal((2, 3, 4))
        c3 = Constant(Y)
        expr_tuple = cp.sum_largest(c3, 3, axis=(0, 2))
        self.assertEqual(expr_tuple.shape, (3,))
        for j in range(3):
            fiber = Y[:, j, :].flatten()
            expected_val = np.sort(fiber)[-3:].sum()
            self.assertAlmostEqual(expr_tuple.value[j], expected_val)

        # --- DCP properties ---
        x = cp.Variable((3, 4))
        atom = cp.sum_largest(x, 2, axis=0)
        self.assertTrue(atom.is_convex())
        self.assertFalse(atom.is_concave())
        self.assertTrue(atom.is_pwl())

        # --- Copy ---
        copy = atom.copy()
        self.assertTrue(type(copy) is type(atom))
        self.assertEqual(copy.get_data(), atom.get_data())
        copy2 = atom.copy(args=[cp.Variable((3, 4))])
        self.assertEqual(copy2.get_data(), atom.get_data())

        # --- Solve ---
        x = cp.Variable((3, 4))
        prob = cp.Problem(cp.Minimize(cp.sum(cp.sum_largest(x, 2, axis=0))),
                          [x == X])
        prob.solve(solver=cp.CLARABEL)
        self.assertItemsAlmostEqual(
            cp.sum_largest(x, 2, axis=0).value, expected0, places=4
        )

        # sum_smallest with axis
        expr_sm = cp.sum_smallest(c, 2, axis=1)
        self.assertEqual(expr_sm.shape, (3,))
        expected_sm = np.sort(X, axis=1)[:, :2].sum(axis=1)
        self.assertItemsAlmostEqual(expr_sm.value, expected_sm)

    def test_lambda_sum_largest_nd(self) -> None:
        """Test lambda_sum_largest and lambda_sum_smallest with nd (batch) input."""
        # 3D constant input
        A1 = np.array([[2.0, 0.0], [0.0, 1.0]])  # eigs: [1, 2]
        A2 = np.array([[3.0, 0.0], [0.0, 4.0]])  # eigs: [3, 4]
        A3d = np.array([A1, A2])  # shape (2, 2, 2)

        # lambda_sum_largest shape and value
        expr = cp.lambda_sum_largest(A3d, 1)
        self.assertEqual(expr.shape, (2,))
        np.testing.assert_allclose(expr.value, [2.0, 4.0])

        expr = cp.lambda_sum_largest(A3d, 2)
        np.testing.assert_allclose(expr.value, [3.0, 7.0])

        expr = cp.lambda_sum_largest(A3d, 1.5)
        np.testing.assert_allclose(expr.value, [2.0 + 0.5 * 1.0, 4.0 + 0.5 * 3.0])

        # lambda_sum_smallest shape and value (gets nd for free)
        expr = cp.lambda_sum_smallest(A3d, 1)
        self.assertEqual(expr.shape, (2,))
        np.testing.assert_allclose(expr.value, [1.0, 3.0])

        expr = cp.lambda_sum_smallest(A3d, 2)
        np.testing.assert_allclose(expr.value, [3.0, 7.0])

        # lambda_max nd
        expr = cp.lambda_max(A3d)
        self.assertEqual(expr.shape, (2,))
        np.testing.assert_allclose(expr.value, [2.0, 4.0])

    def test_lambda_sum_largest_nd_solve(self) -> None:
        """Test solving optimization problems with nd lambda_sum_largest."""
        n = 2
        X = cp.Variable((n, n), symmetric=True)
        Y = cp.Variable((n, n), symmetric=True)

        batch = cp.vstack([
            cp.reshape(X, (1, n, n), order='C'),
            cp.reshape(Y, (1, n, n), order='C'),
        ])

        # Minimize sum of lambda_max over batch
        prob = cp.Problem(
            cp.Minimize(cp.sum(cp.lambda_max(batch))),
            [X >> np.eye(n), Y >> 2 * np.eye(n)]
        )
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL)
        np.testing.assert_allclose(prob.value, 3.0, atol=1e-5)

        # Minimize sum of lambda_sum_largest(batch, 2)
        prob = cp.Problem(
            cp.Minimize(cp.sum(cp.lambda_sum_largest(batch, 2))),
            [X >> np.eye(n), Y >> 2 * np.eye(n)]
        )
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL)
        # sum of all eigenvalues = trace: trace(I) + trace(2I) = 2 + 4 = 6
        np.testing.assert_allclose(prob.value, 6.0, atol=1e-5)

    def test_sum_smallest(self) -> None:
        """Test the sum_smallest atom and related atoms.
        """
        with self.assertRaises(Exception) as cm:
            cp.sum_smallest(self.x, -1)
        self.assertEqual(str(cm.exception),
                         "Second argument must be a positive number.")

        # Check that sum_smallest is PWL so can be canonicalized as a QP.
        atom = cp.sum_smallest(self.x, 2)
        assert atom.is_pwl()

        # Test with float k values
        v = np.array([5.0, 3.0, 8.0, 1.0, 6.0])
        x = Constant(v)
        # k=2.5 should give sum of 2 smallest (1 + 3 = 4) + 0.5 * 3rd smallest (0.5 * 5 = 2.5) = 6.5
        expr = cp.sum_smallest(x, 2.5)
        expected = 1.0 + 3.0 + 0.5 * 5.0
        self.assertAlmostEqual(expr.value, expected)

        # k=1.7 should give smallest (1) + 0.7 * 2nd smallest (0.7 * 3 = 2.1) = 3.1
        expr = cp.sum_smallest(x, 1.7)
        expected = 1.0 + 0.7 * 3.0
        self.assertAlmostEqual(expr.value, expected)

    def test_cvar(self) -> None:
        """Test the cvar atom and its use in a linear program."""
        # Check that CVaR is correctly computed
        np.random.seed(1)

        # Generate problem data
        m = 100  # Size of random vector
        x = np.random.randn(m)  # Random vector
        betas = [0.1, 0.5, 0.9, 0.95, 0.99] # Probability levels

        for beta in betas:
            # Evaluate using cvar atom
            cvar_atom = cp.cvar(x, beta)
            cvar_value = cvar_atom.value

            # Evaluate CVaR using alternative formulation
            alpha = cp.Variable()
            objective = alpha + 1/((1-beta)*m) * cp.sum(cp.pos(x - alpha))
            prob_alt = cp.Problem(cp.Minimize(objective))
            cvar_alt_value = prob_alt.solve()

            # Check that the results are equal (within numerical tolerance)
            self.assertAlmostEqual(cvar_value, cvar_alt_value)

        # Check LP with CVaR constraint
        # Problem parameters
        n = 5  # Number of decision variables
        m = 100  # Number of scenarios
        beta = 0.9  # CVaR probability level

        # Generate random problem data
        c = np.random.randn(n)  # Cost coefficients
        A = np.random.randn(m, n)  # Scenario matrix
        kappa = 1.0  # CVaR constraint right-hand side

        # Define decision variables
        x = cp.Variable(n)

        # Define objective
        objective = cp.Minimize(c @ x)

        # Define constraints
        constraints = [
            x >= 0,  # Non-negativity constraint
            cp.cvar(A @ x, beta) <= kappa  # CVaR constraint
        ]

        # Create and solve the problem
        prob = cp.Problem(objective, constraints)
        optimal_value = prob.solve()

        # Check that the problem solved successfully
        self.assertEqual(prob.status, cp.OPTIMAL)

        # Check that the optimal value is finite
        self.assertTrue(np.isfinite(optimal_value))

        # Check that the CVaR constraint is satisfied
        cvar_value = cp.cvar(A @ x.value, beta).value
        self.assertTrue(cvar_value <= kappa)

    def test_sum_largest_argument_with_value(self) -> None:
        """sum_largest and cvar canonicalize when their argument already has a value,
        e.g. after an earlier solve.
        """
        rng = np.random.default_rng(0)
        R = rng.standard_normal((20, 3))
        w = cp.Variable(3)
        w.value = np.ones(3) / 3
        # k = (1 - 0.9) * 20 is not an integer.
        prob = cp.Problem(cp.Minimize(cp.cvar(R @ w, 0.9)), [cp.sum(w) == 1, w >= 0])
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, cp.cvar(R @ w.value, 0.9).value, places=5)

        A = np.arange(6.0).reshape((2, 3))
        X = cp.Variable((2, 3))
        X.value = A
        prob = cp.Problem(cp.Minimize(cp.sum_largest(X, 2)), [X >= A])
        prob.solve(solver=cp.CLARABEL)
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, 9.0, places=5)

    def test_cvar_axis(self) -> None:
        """cvar reduces along an axis the way the other stats atoms do."""
        rng = np.random.default_rng(0)
        a = rng.standard_normal((5, 4, 3))

        # The output shape follows the same reduction rule as the other atoms.
        for axis in [0, 1, 2, (0, 1), (1, 2), (0, 2), None]:
            for keepdims in [True, False]:
                expr = cp.cvar(a, 0.9, axis=axis, keepdims=keepdims)
                assert expr.shape == np.mean(a, axis=axis, keepdims=keepdims).shape

        # Reducing over one axis agrees with the atom applied to each slice.
        m = rng.standard_normal((6, 4))
        for beta in [0.0, 0.5, 0.9]:
            assert np.allclose(cp.cvar(m, beta, axis=0).value,
                               [cp.cvar(m[:, j], beta).value for j in range(m.shape[1])])
            assert np.allclose(cp.cvar(m, beta, axis=1).value,
                               [cp.cvar(m[i, :], beta).value for i in range(m.shape[0])])

        # A tuple of axes pools the samples of every axis it names.
        pooled = cp.cvar(a, 0.9, axis=(0, 2)).value
        assert np.allclose(pooled,
                           [cp.cvar(a[:, j, :].flatten(), 0.9).value for j in range(a.shape[1])])

        # Negative axes count from the end.
        assert np.allclose(cp.cvar(a, 0.9, axis=-1).value, cp.cvar(a, 0.9, axis=2).value)

        # Without an axis the whole array is one distribution.
        assert np.isclose(cp.cvar(a, 0.9).value, cp.cvar(a.flatten(), 0.9).value)

        # beta = 0 keeps every sample, so cvar is the mean.
        for axis in [0, 1, (0, 2), None]:
            assert np.allclose(cp.cvar(a, 0.0, axis=axis).value, np.mean(a, axis=axis))

        # The axis form canonicalizes and solves.
        X = cp.Variable((6, 4))
        prob = cp.Problem(cp.Minimize(cp.sum(cp.cvar(X, 0.75, axis=0))), [X >= 1])
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, 4.0)

        with self.assertRaises(ValueError):
            cp.cvar(a, 1.0, axis=0)

    def test_index(self) -> None:
        """Test the copy function for index.
        """
        # Test copy with args=None
        shape = (5, 4)
        A = Variable(shape)
        atom = A[0:2, 0:1]
        copy = atom.copy()
        self.assertTrue(type(copy) is type(atom))
        # A new object is constructed, so copy.args == atom.args but copy.args
        # is not atom.args.
        self.assertEqual(copy.args, atom.args)
        self.assertFalse(copy.args is atom.args)
        self.assertEqual(copy.get_data(), atom.get_data())
        # Test copy with new args
        B = Variable((4, 5))
        copy = atom.copy(args=[B])
        self.assertTrue(type(copy) is type(atom))
        self.assertTrue(copy.args[0] is B)
        self.assertEqual(copy.get_data(), atom.get_data())

    def test_bmat(self) -> None:
        """Test the bmat atom.
        """
        v_np = np.ones((3, 1))
        expr = np.vstack([np.hstack([v_np, v_np]),
                          np.hstack([np.zeros((2, 1)),
                                     np.array([[1, 2]]).T])])
        self.assertEqual(expr.shape, (5, 2))
        const = np.vstack([np.hstack([v_np, v_np]),
                           np.hstack([np.zeros((2, 1)),
                                      np.array([[1, 2]]).T])])
        self.assertItemsAlmostEqual(expr, const)

    def test_bmat_promotes_scalars(self) -> None:
        """bmat should promote scalars and 1-D blocks like numpy.block.

        Regression test for https://github.com/cvxpy/cvxpy/issues/2328.
        """
        # Mixing a scalar, a vector, and a matrix (e.g. an LMI) used to raise.
        U = np.array([[10.0], [20.0]])
        expr = cp.bmat([[4, U.T], [U, np.identity(2)]])
        ref = np.block([[4, U.T], [U, np.identity(2)]])
        self.assertEqual(expr.shape, (3, 3))
        self.assertItemsAlmostEqual(expr.value, ref)

        # A scalar and a 1-D vector on the same row.
        expr = cp.bmat([[1, np.array([5.0, 6.0])]])
        self.assertEqual(expr.shape, (1, 3))
        self.assertItemsAlmostEqual(expr.value, np.array([[1.0, 5.0, 6.0]]))

        # Works with Variables and stays affine.
        x = cp.Variable((2, 1))
        expr = cp.bmat([[4, x.T], [x, np.identity(2)]])
        self.assertEqual(expr.shape, (3, 3))
        self.assertTrue(expr.is_affine())

        # A scalar Variable is promoted just like a scalar constant.
        s = cp.Variable()
        expr = cp.bmat([[s, x.T], [x, np.identity(2)]])
        self.assertEqual(expr.shape, (3, 3))
        self.assertTrue(expr.is_affine())
        s.value = 7.0
        x.value = np.array([[10.0], [20.0]])
        ref = np.block([[7.0, x.value.T], [x.value, np.identity(2)]])
        self.assertItemsAlmostEqual(expr.value, ref)

    def test_block_bare_expression(self) -> None:
        """Test block with a bare expression."""
        x = cp.Variable((2, 3))

        expr = cp.block(x)

        self.assertEqual(expr.shape, (2, 3))
        self.assertTrue(expr.is_affine())

    def test_block_flat_list(self) -> None:
        """Test block concatenates a flat list along the last axis."""
        x = cp.Variable((2, 2))
        y = cp.Variable((2, 3))

        expr = cp.block([x, y])

        self.assertEqual(expr.shape, (2, 5))
        self.assertTrue(expr.is_affine())

    def test_block_nested_2d(self) -> None:
        """Test arbitrary nesting depth and 2-D concatenation axes."""
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
        B = np.array([[5.0], [6.0]])
        C = np.array([[7.0, 8.0]])
        D = np.array([[9.0]])

        expr = cp.block([[A, B], [C, D]])
        ref = np.block([[A, B], [C, D]])

        self.assertEqual(expr.shape, ref.shape)
        self.assertItemsAlmostEqual(expr.value, ref)

    def test_block_nested_nd(self) -> None:
        """Test arbitrary nesting depth and N-D concatenation axes."""
        arrays = [
            [
                [np.array([[[1.0]]]), np.array([[[2.0]]])],
                [np.array([[[3.0]]]), np.array([[[4.0]]])],
            ],
            [
                [np.array([[[5.0]]]), np.array([[[6.0]]])],
                [np.array([[[7.0]]]), np.array([[[8.0]]])],
            ],
        ]

        expr = cp.block(arrays)
        ref = np.block(arrays)

        self.assertEqual(expr.shape, ref.shape)
        self.assertItemsAlmostEqual(expr.value, ref)

    def test_block_nd(self) -> None:
        """Test block supports N-dimensional inputs."""
        A = np.ones((2, 3, 4))
        B = 2 * np.ones((2, 3, 5))

        expr = cp.block([A, B])
        ref = np.block([A, B])

        self.assertEqual(expr.shape, ref.shape)
        self.assertItemsAlmostEqual(expr.value, ref)

    def test_block_promotes_scalars(self) -> None:
        """Test block promotes scalars and 1-D inputs like numpy.block."""
        expr = cp.block([[1, np.array([2.0, 3.0])]])
        ref = np.block([[1, np.array([2.0, 3.0])]])

        self.assertEqual(expr.shape, ref.shape)
        self.assertItemsAlmostEqual(expr.value, ref)

    def test_block_empty_list(self) -> None:
        """Test block rejects empty lists."""
        with self.assertRaises(ValueError):
            cp.block([])

        with self.assertRaises(ValueError):
            cp.block([[]])

    def test_block_mismatched_depth(self) -> None:
        """Test block rejects mismatched list depths."""
        with self.assertRaises(ValueError):
            cp.block([[1, 2], 3])

    def test_conv(self) -> None:
        """Test the conv atom.
        """
        a = np.ones((3, 1))
        b = Parameter(2, nonneg=True)
        expr = cp.conv(a, b)
        assert expr.is_nonneg()
        self.assertEqual(expr.shape, (4, 1))
        b = Parameter(2, nonpos=True)
        expr = cp.conv(a, b)
        assert expr.is_nonpos()
        with self.assertRaises(Exception) as cm:
            cp.conv(self.x, -1)
        self.assertEqual(str(cm.exception),
                         "The first argument to conv must be constant.")
        with self.assertRaises(Exception) as cm:
            cp.conv([[0, 1], [0, 1]], self.x)
        self.assertEqual(str(cm.exception),
                         "The arguments to conv must resolve to a 1-d array")

        # Test with parameter input.
        # https://github.com/cvxpy/cvxpy/issues/2218
        x = cp.Variable()
        p = cp.Parameter()
        problem = cp.Problem(cp.Minimize(cp.conv(p, x)), [0 <= x, x <= 1])

        p.value = -1.0
        result = problem.solve()
        self.assertAlmostEqual(result, -1)
        self.assertAlmostEqual(x.value, 1)

        problem = cp.Problem(cp.Minimize(cp.conv(p, x)), [0 <= x, x <= 1])
        with pytest.raises(cp.DPPError):
            problem.solve(enforce_dpp=True)

    def test_cumsum(self) -> None:
        for axis in [0, 1]:
            x = cp.Variable((4, 3))
            expr = cp.cumsum(x, axis=axis)
            x_val = np.arange(12).reshape((4, 3))

            target = np.cumsum(x_val, axis=axis)
            prob = cp.Problem(cp.Minimize(cp.sum(expr)), [x == x_val])
            prob.solve()

            assert np.allclose(expr.value, target)

    def test_cumprod(self) -> None:
        for axis in [0, 1]:
            x = cp.Variable((4, 3), pos=True)
            expr = cp.cumprod(x, axis=axis)
            # constant needs to be elementwise positive
            x_val = (np.arange(12)+1).reshape((4, 3))

            target = np.cumprod(x_val, axis=axis)
            prob = cp.Problem(cp.Minimize(cp.sum(expr)), [x == x_val])
            prob.solve(gp=True)

            assert np.allclose(expr.value, target)

    def test_cumprod_monotonicity(self) -> None:
        assert not cp.cumprod(self.x).is_incr(0)
        assert not cp.cumprod(self.x).is_decr(0)

        x = cp.Variable(2, pos=True)
        expr = cp.cumprod(x + 1)
        assert expr.is_incr(0)
        assert not expr.is_decr(0)
        assert expr.is_log_log_convex()

    def test_kron_expr(self) -> None:
        """Test the kron atom.
        """
        a = np.ones((3, 2))
        b = Parameter((2, 1), nonneg=True)
        expr = cp.kron(a, b)
        assert expr.is_nonneg()
        self.assertEqual(expr.shape, (6, 2))
        b = Parameter((2, 1), nonpos=True)
        expr = cp.kron(a, b)
        assert expr.is_nonpos()
        with self.assertRaises(Exception) as cm:
            cp.kron(self.x, self.x)
        self.assertEqual(str(cm.exception),
                         "At least one argument to kron must be constant.")

    def test_convolve(self) -> None:
        """Test the convolve atom.
        """
        a = np.ones((3,))
        b = Parameter(2, nonneg=True)
        expr = cp.convolve(a, b)
        assert expr.is_nonneg()
        self.assertEqual(expr.shape, (4,))
        b = Parameter(2, nonpos=True)
        expr = cp.convolve(a, b)
        assert expr.is_nonpos()
        with self.assertRaises(Exception) as cm:
            cp.convolve(self.x, -1)
        self.assertEqual(str(cm.exception),
                         "The first argument to conv must be constant.")
        with pytest.raises(ValueError, match="scalar or 1D"):
            cp.convolve([[0, 1], [0, 1]], self.x)

        # Test with parameter input.
        # https://github.com/cvxpy/cvxpy/issues/2218
        x = cp.Variable()
        p = cp.Parameter()
        problem = cp.Problem(cp.Minimize(cp.convolve(p, x)), [0 <= x, x <= 1])

        p.value = -1.0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # non-DPP warning
            result = problem.solve()
        self.assertAlmostEqual(result, -1)
        self.assertAlmostEqual(x.value, 1)

        problem = cp.Problem(cp.Minimize(cp.convolve(p, x)), [0 <= x, x <= 1])
        with pytest.raises(cp.DPPError):
            problem.solve(enforce_dpp=True)

    def test_ptp(self) -> None:
        """Test the ptp atom.
        """
        a = np.array([[10., -10., 3.0], [6., 0., -1.5]])
        expr = cp.ptp(a)
        assert expr.is_nonneg()
        assert expr.shape == ()
        assert np.isclose(expr.value, 20.)

        expr = cp.ptp(a, axis=0)
        assert expr.is_nonneg()
        assert expr.shape == (3,)
        assert np.allclose(expr.value, np.array([4, 10, 4.5]))

        expr = cp.ptp(a, axis=1)
        assert expr.is_nonneg()
        expr.shape == (2,)
        assert np.allclose(expr.value, np.array([20., 7.5]))

        expr = cp.ptp(a, 0, True)
        assert expr.is_nonneg()
        assert expr.shape == (1, 3)
        assert np.allclose(expr.value, np.array([[4, 10, 4.5]]))

        expr = cp.ptp(a, 1, True)
        assert expr.is_nonneg()
        assert expr.shape == (2, 1)
        assert np.allclose(expr.value, np.array([[20.], [7.5]]))

        x = cp.Variable(10)
        expr = cp.ptp(x)
        assert expr.curvature == 'CONVEX'

    def test_stats(self) -> None:
        """Test the mean, std, var atoms.
        """
        a = np.arange(24., dtype=float).reshape(2, 3, 4)
        expr_mean = cp.mean(a)
        expr_var = cp.var(a)
        expr_std = cp.std(a)
        assert expr_mean.is_nonneg()
        assert expr_var.is_nonneg()
        assert expr_std.is_nonneg()

        assert np.isclose(a.mean(), expr_mean.value)
        assert np.isclose(a.var(), expr_var.value)
        assert np.isclose(a.std(), expr_std.value)

        for ddof in [0, 1]:
            expr_var = cp.var(a, ddof=ddof)
            expr_std = cp.std(a, ddof=ddof)

            assert np.isclose(a.var(ddof=ddof), expr_var.value)
            assert np.isclose(a.std(ddof=ddof), expr_std.value)

        for axis in [0, 1, 2, (0, 1), (1, 2), (0, 2), None]:
            for keepdims in [True, False]:
                expr_mean = cp.mean(a, axis=axis, keepdims=keepdims)
                expr_var = cp.var(a, axis=axis, keepdims=keepdims)

                assert expr_mean.shape == a.mean(axis=axis, keepdims=keepdims).shape
                assert expr_var.shape == a.var(axis=axis, keepdims=keepdims).shape

                assert np.allclose(a.mean(axis=axis, keepdims=keepdims), expr_mean.value)
                assert np.allclose(a.var(axis=axis, keepdims=keepdims), expr_var.value)

        for axis in [0, 1, 2, (0, 1), (1, 2), (0, 2), (0,), (0, 1, 2), (-3, -1)]:
            for keepdims in [True, False]:
                for ddof in [0, 1]:
                    expr_std = cp.std(a, axis=axis, keepdims=keepdims, ddof=ddof)
                    want = a.std(axis=axis, keepdims=keepdims, ddof=ddof)

                    assert expr_std.shape == want.shape
                    assert np.allclose(want, expr_std.value)

        # A tuple of axes stays DCP and solves.
        X = cp.Variable((2, 3, 4))
        prob = cp.Problem(cp.Minimize(cp.sum(cp.std(X, axis=(0, 2)))), [X >= 1])
        assert prob.is_dcp()
        prob.solve()
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, 0.0, places=6)

    def test_partial_optimize_dcp(self) -> None:
        """Test DCP properties of partial optimize.
        """
        # Evaluate the 1-norm in the usual way (i.e., in epigraph form).
        dims = 3
        x, t = Variable(dims), Variable(dims)
        p2 = Problem(cp.Minimize(cp.sum(t)), [-t <= x, x <= t])
        g = partial_optimize(p2, [t], [x])
        self.assertEqual(g.curvature, s.CONVEX)

        p2 = Problem(cp.Maximize(cp.sum(t)), [-t <= x, x <= t])
        g = partial_optimize(p2, [t], [x])
        self.assertEqual(g.curvature, s.CONCAVE)

        p2 = Problem(cp.Maximize(cp.square(t[0])), [-t <= x, x <= t])
        g = partial_optimize(p2, [t], [x])
        self.assertEqual(g.is_convex(), False)
        self.assertEqual(g.is_concave(), False)

    def test_partial_optimize_eval_1norm(self) -> None:
        """Test the partial_optimize atom.
        """
        # Evaluate the 1-norm in the usual way (i.e., in epigraph form).
        dims = 3
        x, t = Variable(dims), Variable(dims)
        xval = [-5]*dims
        p1 = Problem(cp.Minimize(cp.sum(t)), [-t <= xval, xval <= t])
        p1.solve()

        # Minimize the 1-norm via partial_optimize.
        p2 = Problem(cp.Minimize(cp.sum(t)), [-t <= x, x <= t])
        g = partial_optimize(p2, [t], [x])
        p3 = Problem(cp.Minimize(g), [x == xval])
        p3.solve()
        self.assertAlmostEqual(p1.value, p3.value)

        # Minimize the 1-norm using maximize.
        p2 = Problem(cp.Maximize(cp.sum(-t)), [-t <= x, x <= t])
        g = partial_optimize(p2, opt_vars=[t])
        p3 = Problem(cp.Maximize(g), [x == xval])
        p3.solve()
        self.assertAlmostEqual(p1.value, -p3.value)

        # Try leaving out args.

        # Minimize the 1-norm via partial_optimize.
        p2 = Problem(cp.Minimize(cp.sum(t)), [-t <= x, x <= t])
        g = partial_optimize(p2, opt_vars=[t])
        p3 = Problem(cp.Minimize(g), [x == xval])
        p3.solve()
        self.assertAlmostEqual(p1.value, p3.value)

        # Minimize the 1-norm via partial_optimize.
        g = partial_optimize(p2, dont_opt_vars=[x])
        p3 = Problem(cp.Minimize(g), [x == xval])
        p3.solve()
        self.assertAlmostEqual(p1.value, p3.value)

        with self.assertRaises(Exception) as cm:
            g = partial_optimize(p2)
        self.assertEqual(str(cm.exception),
                         "partial_optimize called with neither opt_vars nor dont_opt_vars.")

        with self.assertRaises(Exception) as cm:
            g = partial_optimize(p2, [], [x])
        self.assertEqual(str(cm.exception),
                         ("If opt_vars and new_opt_vars are both specified, "
                          "they must contain all variables in the problem.")
                         )

    def test_partial_optimize_min_1norm(self) -> None:
        # Minimize the 1-norm in the usual way
        dims = 3
        x, t = Variable(dims), Variable(dims)
        p1 = Problem(Minimize(cp.sum(t)), [-t <= x, x <= t])

        # Minimize the 1-norm via partial_optimize
        g = partial_optimize(p1, [t], [x])
        p2 = Problem(Minimize(g))
        p2.solve()

        p1.solve()
        self.assertAlmostEqual(p1.value, p2.value)

    def test_partial_optimize_simple_problem(self) -> None:
        x, y = Variable(1), Variable(1)

        # Solve the (simple) two-stage problem by "combining" the two stages
        # (i.e., by solving a single linear program)
        p1 = Problem(Minimize(x+y), [x+y >= 3, y >= 4, x >= 5])
        p1.solve(solver=cp.CLARABEL)

        # Solve the two-stage problem via partial_optimize
        p2 = Problem(Minimize(y), [x+y >= 3, y >= 4])
        g = partial_optimize(p2, [y], [x])
        p3 = Problem(Minimize(x+g), [x >= 5])
        p3.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(p1.value, p3.value)

    @unittest.skipUnless("HIGHS" in INSTALLED_MI_SOLVERS, 'HiGHS solver is not installed.')
    def test_partial_optimize_special_var(self) -> None:
        x, y = Variable(boolean=True), Variable(integer=True)

        # Solve the (simple) two-stage problem by "combining" the two stages
        # (i.e., by solving a single linear program)
        p1 = Problem(Minimize(x+y), [x+y >= 3, y >= 4, x >= 5])
        p1.solve(solver=cp.HIGHS)

        # Solve the two-stage problem via partial_optimize
        p2 = Problem(Minimize(y), [x+y >= 3, y >= 4])
        g = partial_optimize(p2, [y], [x])
        p3 = Problem(Minimize(x+g), [x >= 5])
        p3.solve(solver=cp.HIGHS)
        self.assertAlmostEqual(p1.value, p3.value)

    def test_partial_optimize_special_constr(self) -> None:
        x, y = Variable(1), Variable(1)

        # Solve the (simple) two-stage problem by "combining" the two stages
        # (i.e., by solving a single linear program)
        p1 = Problem(Minimize(x + cp.exp(y)), [x+y >= 3, y >= 4, x >= 5])
        p1.solve(solver=cp.SCS, eps=1e-9)

        # Solve the two-stage problem via partial_optimize
        p2 = Problem(Minimize(cp.exp(y)), [x+y >= 3, y >= 4])
        g = partial_optimize(p2, [y], [x], solver=cp.SCS, eps=1e-9)
        p3 = Problem(Minimize(x+g), [x >= 5])
        p3.solve(solver=cp.SCS, eps=1e-9)
        self.assertAlmostEqual(p1.value, p3.value, places=4)

    def test_partial_optimize_params(self) -> None:
        """Test partial optimize with parameters.
        """
        x, y = Variable(1), Variable(1)
        gamma = Parameter()

        # Solve the (simple) two-stage problem by "combining" the two stages
        # (i.e., by solving a single linear program)
        p1 = Problem(Minimize(x+y), [x+y >= gamma, y >= 4, x >= 5])
        gamma.value = 3
        p1.solve(solver=cp.SCS, eps=1e-6)

        # Solve the two-stage problem via partial_optimize
        p2 = Problem(Minimize(y), [x+y >= gamma, y >= 4])
        g = partial_optimize(p2, [y], [x], solver=cp.SCS, eps=1e-6)
        p3 = Problem(Minimize(x+g), [x >= 5])
        p3.solve(solver=cp.SCS, eps=1e-6)
        self.assertAlmostEqual(p1.value, p3.value)

    def test_partial_optimize_numeric_fn(self) -> None:
        x, y = Variable(), Variable()
        xval = 4

        # Solve the (simple) two-stage problem by "combining" the two stages
        # (i.e., by solving a single linear program)
        p1 = Problem(Minimize(y), [xval+y >= 3])
        p1.solve(solver=cp.SCS, eps=1e-6)

        # Solve the two-stage problem via partial_optimize
        constr = [y >= -100]
        p2 = Problem(Minimize(y), [x+y >= 3] + constr)
        g = partial_optimize(p2, [y], [x], solver=cp.SCS, eps=1e-6)
        x.value = xval
        y.value = 42
        constr[0].dual_variables[0].value = 42
        result = g.value
        self.assertAlmostEqual(result, p1.value)
        self.assertAlmostEqual(y.value, 42)
        self.assertAlmostEqual(constr[0].dual_value, 42)

        # No variables optimized over.
        p2 = Problem(Minimize(y), [x+y >= 3])
        g = partial_optimize(p2, [], [x, y], solver=cp.SCS, eps=1e-6)
        x.value = xval
        y.value = 42
        p2.constraints[0].dual_variables[0].value = 42
        result = g.value
        self.assertAlmostEqual(result, y.value)
        self.assertAlmostEqual(y.value, 42)
        self.assertAlmostEqual(p2.constraints[0].dual_value, 42)

    def test_partial_optimize_tree_copy(self) -> None:
        """Copy a 1-norm from x to y and check its value and gradient at y = (-3, 4)."""
        x, y, t = Variable(2), Variable(2), Variable(2)
        problem = Problem(Minimize(cp.sum(t)), [-t <= x, x <= t])
        f = partial_optimize(problem, opt_vars=[t], solver=cp.CLARABEL)
        g = f.tree_copy({id(x): y})

        x.value = [1, 1]
        y.value = [-3, 4]
        self.assertAlmostEqual(g.value, 7)
        np.testing.assert_allclose(g.grad[y].toarray(), [[-1], [1]], atol=1e-6)
        self.assertAlmostEqual(f.value, 2)

    def test_partial_optimize_stacked(self) -> None:
        """Minimize the 1-norm in the usual way
        """
        dims = 3
        x = Variable(dims, name='x')
        t = Variable(dims, name='t')
        p1 = Problem(Minimize(cp.sum(t)), [-t <= x, x <= t])

        # Minimize the 1-norm via partial_optimize
        g = partial_optimize(p1, [t], [x])
        g2 = partial_optimize(Problem(Minimize(g)), [x], )
        p2 = Problem(Minimize(g2))
        p2.solve()

        p1.solve()
        self.assertAlmostEqual(p1.value, p2.value)

    def test_nonnegative_variable(self) -> None:
        """Test the NonNegative Variable class.
        """
        x = Variable(nonneg=True)
        p = Problem(Minimize(5+x), [x >= 3])
        p.solve(solver=cp.SCS, eps=1e-5)
        self.assertAlmostEqual(p.value, 8)
        self.assertAlmostEqual(x.value, 3)

    def test_mixed_norm(self) -> None:
        """Test mixed norm.
        """
        y = Variable((5, 5))
        obj = Minimize(cp.mixed_norm(y, "inf", 1))
        prob = Problem(obj, [y == np.ones((5, 5))])
        result = prob.solve(solver=cp.SCS)
        self.assertAlmostEqual(result, 5)

    def test_mat_norms(self) -> None:
        """Test that norm1 and normInf match definition for matrices.
        """
        A = np.array([[1, 2], [3, 4]])
        X = Variable((2, 2))
        obj = Minimize(cp.norm(X, 1))
        prob = cp.Problem(obj, [X == A])
        result = prob.solve(solver=cp.SCS)
        self.assertAlmostEqual(result, cp.norm(A, 1).value, places=3)

        obj = Minimize(cp.norm(X, np.inf))
        prob = cp.Problem(obj, [X == A])
        result = prob.solve(solver=cp.SCS)
        self.assertAlmostEqual(result, cp.norm(A, np.inf).value, places=3)

    def test_indicator(self) -> None:
        x = cp.Variable()
        constraints = [0 <= x, x <= 1]
        expr = cp.transforms.indicator(constraints)
        x.value = .5
        self.assertEqual(expr.value, 0.0)
        x.value = 2
        self.assertEqual(expr.value, np.inf)

    def test_log_det(self) -> None:
        # test malformed input
        with self.assertRaises(ValueError) as cm:
            cp.log_det([[1, 2], [3, 4]]).value
        self.assertEqual(str(cm.exception),
                         "Input matrix was not Hermitian/symmetric.")

    def test_lambda_max(self) -> None:
        with self.assertRaises(ValueError) as cm:
            cp.lambda_max([[1, 2], [3, 4]]).value
        self.assertEqual(str(cm.exception),
                         "Input matrix was not Hermitian/symmetric.")

    def test_diff(self) -> None:
        """Test the diff atom.
        """
        A = cp.Variable((20, 10))
        B = np.zeros((20, 10))
        self.assertEqual(cp.diff(A, axis=0).shape,
                         np.diff(B, axis=0).shape)
        self.assertEqual(cp.diff(A, axis=1).shape,
                         np.diff(B, axis=1).shape)

        # Issue #1834

        x1 = np.array([[1, 2, 3, 4, 5]])
        x2 = cp.Variable((1, 5), value=x1)

        expr = cp.diff(x1, axis=1)
        self.assertItemsAlmostEqual(expr.value, np.diff(x1, axis=1))
        expr = cp.diff(x2, axis=1)
        self.assertItemsAlmostEqual(expr.value, np.diff(x1, axis=1))

        with pytest.raises(ValueError, match="< k elements"):
            cp.diff(x1, axis=0).value

        # Test ND arrays
        C = cp.Variable((4, 5, 6))
        D = np.zeros((4, 5, 6))

        # Test shape for all axes
        for axis in range(3):
            self.assertEqual(cp.diff(C, axis=axis).shape,
                             np.diff(D, axis=axis).shape)

        # Test with values
        np.random.seed(42)
        vals_3d = np.random.randn(4, 5, 6)
        C_val = cp.Variable((4, 5, 6), value=vals_3d)
        for axis in range(3):
            expr = cp.diff(C_val, axis=axis)
            self.assertItemsAlmostEqual(expr.value, np.diff(vals_3d, axis=axis))

        # Test higher-order diff on ND
        for k in [1, 2]:
            for axis in range(3):
                self.assertEqual(cp.diff(C, k=k, axis=axis).shape,
                                 np.diff(D, n=k, axis=axis).shape)

        # Test negative axis
        for axis in [-1, -2, -3]:
            self.assertEqual(cp.diff(C, axis=axis).shape,
                             np.diff(D, axis=axis).shape)
            expr = cp.diff(C_val, axis=axis)
            self.assertItemsAlmostEqual(expr.value, np.diff(vals_3d, axis=axis))

        # Test invalid axis
        with pytest.raises((ValueError, np.exceptions.AxisError)):
            cp.diff(C, axis=3)
        with pytest.raises((ValueError, np.exceptions.AxisError)):
            cp.diff(C, axis=-4)

    def test_log_normcdf(self) -> None:
        self.assertEqual(cp.log_normcdf(self.x).sign, s.NONPOS)
        self.assertEqual(cp.log_normcdf(self.x).curvature, s.CONCAVE)

        for x in range(-4, 5):
            self.assertAlmostEqual(
                np.log(scipy.stats.norm.cdf(x)),
                cp.log_normcdf(x).value,
                places=None,
                delta=1e-2,
            )

        y = Variable((2, 2))
        obj = Minimize(cp.sum(-cp.log_normcdf(y)))
        prob = Problem(obj, [y == 2])
        result = prob.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(
            -result, 4 * np.log(scipy.stats.norm.cdf(2)), places=None, delta=1e-2
        )

    def test_vdot(self) -> None:
        """Test scalar product.
        """
        p = np.ones((4,))
        v = cp.Variable((4,))

        obj = cp.Minimize(cp.vdot(v, p))
        prob = cp.Problem(obj, [v >= 1])
        prob.solve(solver=cp.SCS)
        assert np.allclose(v.value, p)

        obj = cp.Minimize(cp.scalar_product(v, p))
        prob = cp.Problem(obj, [v >= 1])
        prob.solve(solver=cp.SCS)
        assert np.allclose(v.value, p)

        # With a parameter.
        p = cp.Parameter((4,))
        v = cp.Variable((4,))

        p.value = np.ones((4,))
        obj = cp.Minimize(cp.vdot(v, p))
        prob = cp.Problem(obj, [v >= 1])
        prob.solve(solver=cp.SCS)
        assert np.allclose(v.value, p.value)

        obj = cp.Minimize(cp.scalar_product(v, p))
        prob = cp.Problem(obj, [v >= 1])
        prob.solve(solver=cp.SCS)
        assert np.allclose(v.value, p.value)

    def test_outer(self) -> None:
        """Test the outer atom.
        """
        a = np.ones((3,))
        b = Variable((2,))
        expr = cp.outer(a, b)
        self.assertEqual(expr.shape, (3, 2))

        # Test with parameter
        c = Parameter((2,))
        expr = cp.outer(c, a)
        self.assertEqual(expr.shape, (2, 3))

        d = np.ones((4,))
        expr = cp.outer(a, d)
        true_val = np.outer(a, d)
        assert np.allclose(expr.value, true_val, atol=1e-1)

        # Test with scalars
        assert np.allclose(np.outer(3, 2), cp.outer(3, 2).value)
        assert np.allclose(np.outer(3, d), cp.outer(3, d).value)

        # Test with matrices
        A = np.arange(4).reshape((2, 2))

        with pytest.raises(ValueError, match="x must be a 1-d array"):
            cp.outer(A, d)
        with pytest.raises(ValueError, match="y must be a 1-d array"):
            cp.outer(d, A)

        # allow 2D inputs once row-major flattening is the default
        assert np.allclose(cp.vec(np.array([[1, 2], [3, 4]]), order='F').value,
                           np.array([1, 3, 2, 4]))

    def test_conj(self) -> None:
        """Test conj.
        """
        v = cp.Variable((4,))
        obj = cp.Minimize(cp.sum(v))
        prob = cp.Problem(obj, [cp.conj(v) >= 1])
        prob.solve(solver=cp.SCS)
        assert np.allclose(v.value, np.ones((4,)))

    def test_loggamma(self) -> None:
        """Test the approximation of log-gamma.
        """
        # Test evaluation.
        A = np.arange(1, 10)
        A = np.reshape(A, (3, 3))
        true_val = scipy.special.loggamma(A)
        assert np.allclose(cp.loggamma(A).value, true_val, atol=1e-1)

        # Test solving a problem.
        X = cp.Variable((3, 3))
        cost = cp.sum(cp.loggamma(X))
        prob = cp.Problem(cp.Minimize(cost),
                          [X == A])
        result = prob.solve(solver=cp.SCS)
        assert np.isclose(result, true_val.sum(), atol=1e0)

    def test_partial_trace(self) -> None:
        """
        Test partial_trace atom.
        rho_ABC = rho_A \\otimes rho_B \\otimes rho_C.
        Here \\otimes signifies Kronecker product.
        Each rho_i is normalized, i.e. Tr(rho_i) = 1.
        """
        # Set random state.
        np.random.seed(1)

        # Generate five test cases
        rho_A = np.random.random((4, 4)) + 1j*np.random.random((4, 4))
        rho_A /= np.trace(rho_A)
        rho_B = np.random.random((3, 3)) + 1j*np.random.random((3, 3))
        rho_B /= np.trace(rho_B)
        rho_C = np.random.random((2, 2)) + 1j*np.random.random((2, 2))
        rho_C /= np.trace(rho_C)
        rho_AB = np.kron(rho_A, rho_B)
        rho_AC = np.kron(rho_A, rho_C)

        # Construct a cvxpy Variable with value equal to rho_A \otimes rho_B \otimes rho_C.
        temp = np.kron(rho_AB, rho_C)
        rho_ABC = cp.Variable(shape=temp.shape, complex=True)
        rho_ABC.value = temp

        # Try to recover simpler tensors products by taking partial traces of
        # more complicated tensors.
        rho_AB_test = cp.partial_trace(rho_ABC, [4, 3, 2], axis=2)
        rho_AC_test = cp.partial_trace(rho_ABC, [4, 3, 2], axis=1)
        rho_A_test = cp.partial_trace(rho_AB_test, [4, 3], axis=1)
        rho_B_test = cp.partial_trace(rho_AB_test, [4, 3], axis=0)
        rho_C_test = cp.partial_trace(rho_AC_test, [4, 2], axis=0)

        # See if the outputs of partial_trace are correct
        assert np.allclose(rho_AB_test.value, rho_AB)
        assert np.allclose(rho_AC_test.value, rho_AC)
        assert np.allclose(rho_A_test.value, rho_A)
        assert np.allclose(rho_B_test.value, rho_B)
        assert np.allclose(rho_C_test.value, rho_C)

    def test_partial_trace_exceptions(self) -> None:
        """Test exceptions raised by partial trace.
        """
        X = cp.Variable((4, 3))
        with self.assertRaises(ValueError) as cm:
            cp.partial_trace(X, dims=[2, 3], axis=0)
        self.assertEqual(str(cm.exception),
                         "partial_trace only supports 2-d square arrays.")

        X = cp.Variable((6, 6))
        with self.assertRaises(ValueError) as cm:
            cp.partial_trace(X, dims=[2, 4], axis=0)
        self.assertEqual(str(cm.exception),
                         "Dimension of system doesn't correspond to dimension of subsystems.")

    def test_partial_transpose(self) -> None:
        """
        Test out the partial_transpose atom.
        rho_ABC = rho_A \\otimes rho_B \\otimes rho_C.
        Here \\otimes signifies Kronecker product.
        Each rho_i is normalized, i.e. Tr(rho_i) = 1.
        """
        # Set random state.
        np.random.seed(1)

        # Generate three test cases
        rho_A = np.random.random((8, 8)) + 1j*np.random.random((8, 8))
        rho_A /= np.trace(rho_A)
        rho_B = np.random.random((6, 6)) + 1j*np.random.random((6, 6))
        rho_B /= np.trace(rho_B)
        rho_C = np.random.random((4, 4)) + 1j*np.random.random((4, 4))
        rho_C /= np.trace(rho_C)

        rho_TC = np.kron(np.kron(rho_A, rho_B), rho_C.T)
        rho_TB = np.kron(np.kron(rho_A, rho_B.T), rho_C)
        rho_TA = np.kron(np.kron(rho_A.T, rho_B), rho_C)

        # Construct a cvxpy Variable with value equal to rho_A \otimes rho_B \otimes rho_C.
        temp = np.kron(np.kron(rho_A, rho_B), rho_C)
        rho_ABC = cp.Variable(shape=temp.shape, complex=True)
        rho_ABC.value = temp

        # Try to recover simpler tensors products by taking partial transposes of
        # more complicated tensors.
        rho_TC_test = cp.partial_transpose(rho_ABC, [8, 6, 4], axis=2)
        rho_TB_test = cp.partial_transpose(rho_ABC, [8, 6, 4], axis=1)
        rho_TA_test = cp.partial_transpose(rho_ABC, [8, 6, 4], axis=0)

        # See if the outputs of partial_transpose are correct
        assert np.allclose(rho_TC_test.value, rho_TC)
        assert np.allclose(rho_TB_test.value, rho_TB)
        assert np.allclose(rho_TA_test.value, rho_TA)

    def test_partial_transpose_exceptions(self) -> None:
        """Test exceptions raised by partial trace.
        """
        X = cp.Variable((4, 3))
        with self.assertRaises(ValueError) as cm:
            cp.partial_transpose(X, dims=[2, 3], axis=0)
        self.assertEqual(str(cm.exception),
                         "partial_transpose only supports 2-d square arrays.")

        X = cp.Variable((6, 6))
        with self.assertRaises(ValueError) as cm:
            cp.partial_transpose(X, dims=[2, 4], axis=0)
        self.assertEqual(str(cm.exception),
                         "Dimension of system doesn't correspond to dimension of subsystems.")

    def test_partial_trace_dcp_attributes(self) -> None:
        """Test that partial_trace propagates DCP attributes correctly.
        """
        # PSD input -> PSD output (partial trace preserves PSD)
        X_psd = cp.Variable((4, 4), PSD=True)
        pt_psd = cp.partial_trace(X_psd, (2, 2))
        self.assertTrue(pt_psd.is_psd())
        self.assertTrue(pt_psd.is_hermitian())
        self.assertTrue(pt_psd.is_symmetric())

        # Symmetric input -> Symmetric output
        X_sym = cp.Variable((4, 4), symmetric=True)
        pt_sym = cp.partial_trace(X_sym, (2, 2))
        self.assertTrue(pt_sym.is_symmetric())
        self.assertTrue(pt_sym.is_hermitian())

        # Hermitian input -> Hermitian output
        X_herm = cp.Variable((4, 4), hermitian=True)
        pt_herm = cp.partial_trace(X_herm, (2, 2))
        self.assertTrue(pt_herm.is_hermitian())
        self.assertFalse(pt_herm.is_symmetric())

        # Plain input -> no special attributes
        X_plain = cp.Variable((4, 4))
        pt_plain = cp.partial_trace(X_plain, (2, 2))
        self.assertFalse(pt_plain.is_psd())
        self.assertFalse(pt_plain.is_hermitian())

        # PSD complex input -> PSD output (Hermitian, not necessarily symmetric)
        X_psd_c = cp.Variable((4, 4), PSD=True, complex=True)
        pt_psd_c = cp.partial_trace(X_psd_c, (2, 2))
        self.assertTrue(pt_psd_c.is_psd())
        self.assertTrue(pt_psd_c.is_hermitian())
        self.assertFalse(pt_psd_c.is_symmetric())

    def test_partial_transpose_dcp_attributes(self) -> None:
        """Test that partial_transpose propagates DCP attributes correctly.
        """
        # Symmetric input -> Symmetric output
        X_sym = cp.Variable((4, 4), symmetric=True)
        pp_sym = cp.partial_transpose(X_sym, (2, 2))
        self.assertTrue(pp_sym.is_symmetric())
        self.assertTrue(pp_sym.is_hermitian())

        # Hermitian input -> Hermitian output
        X_herm = cp.Variable((4, 4), hermitian=True)
        pp_herm = cp.partial_transpose(X_herm, (2, 2))
        self.assertTrue(pp_herm.is_hermitian())

        # PSD input -> NOT PSD output (partial transpose does NOT preserve PSD!)
        X_psd = cp.Variable((4, 4), PSD=True)
        pp_psd = cp.partial_transpose(X_psd, (2, 2))
        self.assertFalse(pp_psd.is_psd())
        self.assertTrue(pp_psd.is_hermitian())

        # Plain input -> no special attributes
        X_plain = cp.Variable((4, 4))
        pp_plain = cp.partial_transpose(X_plain, (2, 2))
        self.assertFalse(pp_plain.is_hermitian())
        self.assertFalse(pp_plain.is_symmetric())

        # Complex hermitian input -> Hermitian output
        X_herm_c = cp.Variable((4, 4), hermitian=True, complex=True)
        pp_herm_c = cp.partial_transpose(X_herm_c, (2, 2))
        self.assertTrue(pp_herm_c.is_hermitian())

    def test_log_sum_exp(self) -> None:
        """Test log_sum_exp sign.
        """
        # Test for non-negative x
        x = Variable(nonneg=True)
        atom = cp.log_sum_exp(x)
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(atom.sign, s.NONNEG)

        # Test for non-positive x
        x = Variable(nonpos=True)
        atom = cp.log_sum_exp(x)
        self.assertEqual(atom.curvature, s.CONVEX)
        self.assertEqual(atom.sign, s.UNKNOWN)

    def test_flatten(self) -> None:
        """Test flatten and vec."""
        # Constant argument.
        A = np.arange(10)
        reshaped = np.reshape(A, (2, 5), order='F')
        expr = cp.vec(reshaped, order='F')
        self.assertItemsAlmostEqual(expr.value, A)
        expr = cp.Constant(reshaped).flatten(order='F')
        self.assertItemsAlmostEqual(expr.value, A)

        reshaped = np.reshape(A, (2, 5), order='C')
        expr = cp.vec(reshaped, order='C')
        self.assertItemsAlmostEqual(expr.value, A)
        expr = cp.Constant(reshaped).flatten(order='C')
        self.assertItemsAlmostEqual(expr.value, A)

        # Variable argument.
        x = Variable((2, 5))
        reshaped = np.reshape(A, (2, 5), order='F')
        expr = cp.vec(x, order='F')
        cp.Problem(cp.Minimize(0), [expr == A]).solve()
        self.assertItemsAlmostEqual(x.value, reshaped)
        expr = cp.Constant(A).flatten(order='F')
        cp.Problem(cp.Minimize(0), [expr == A]).solve()
        self.assertItemsAlmostEqual(x.value, reshaped)

        reshaped = np.reshape(A, (2, 5), order='C')
        expr = cp.vec(x, order='C')
        cp.Problem(cp.Minimize(0), [expr == A]).solve()
        self.assertItemsAlmostEqual(x.value, reshaped)
        expr = cp.Constant(A).flatten(order='C')
        cp.Problem(cp.Minimize(0), [expr == A]).solve()
        self.assertItemsAlmostEqual(x.value, reshaped)

    def test_tr_inv(self) -> None:
        """Test tr_inv atom. """
        T = 5
        # Solves the following SDP problem:
        #           minimize    trace(inv(X))
        #               s.t.    X is PSD
        #                       trace(X)==1

        # Create a symmetric matrix variable.
        X = cp.Variable((T, T), symmetric=True)

        # Define and solve the CVXPY problem.
        # X should be a PSD
        constraints = [X >> 0]
        constraints += [
            cp.trace(X) == 1
        ]
        prob = cp.Problem(cp.Minimize(cp.tr_inv(X)), constraints)
        prob.solve()
        # Check result. The best value is T^2.
        self.assertAlmostEqual(prob.value, T**2)
        X_actual = X.value
        X_expect = np.eye(T) / T
        self.assertItemsAlmostEqual(X_actual, X_expect, places=4)
        # Second SDP problem, given a row full-rank matrix M:
        #           minimize    trace(inv(M * X * M.T))
        #               s.t.    X is PSD
        #                       -1 <= X[i][j] <= 1 for all i,j
        constraints = [X >> 0]
        # n should not be greater than T,
        # because the input should be positive definite.
        n = 4
        M = np.random.randn(n, T)
        constraints += [
            X >= -1,
            X <= 1,
        ]
        prob = cp.Problem(cp.Minimize(cp.tr_inv(M @ X @ M.T)), constraints)
        MM = M @ M.T
        naiveRes = np.sum(LA.eigvalsh(MM) ** -1)
        prob.solve(verbose=True)
        # The optimized result should be smaller than the naive result,
        # where X of the naive result is I.
        self.assertTrue(prob.value < naiveRes)

    def test_sum_tuple_axis_constraint(self) -> None:
        """Test that cp.sum with tuple axis correctly enforces constraints."""
        rng = np.random.default_rng(42)
        n = 5
        P = cp.Variable((n, n), nonneg=True)
        weights = rng.standard_normal((n, n))

        # Solve with tuple axis
        prob_tuple = cp.Problem(
            cp.Minimize(cp.sum(P)),
            [cp.sum(P) == 1,
             cp.sum(cp.multiply(P, weights), axis=(1,)) <= 0]
        )
        prob_tuple.solve(solver=cp.CLARABEL)
        self.assertEqual(prob_tuple.status, cp.OPTIMAL)

        # Verify constraint is actually satisfied
        row_sums = np.sum(np.multiply(P.value, weights), axis=1)
        assert np.all(row_sums <= 1e-6), f"Constraint violated: {row_sums}"

        # Solve with int axis — should give same result
        prob_int = cp.Problem(
            cp.Minimize(cp.sum(P)),
            [cp.sum(P) == 1,
             cp.sum(cp.multiply(P, weights), axis=1) <= 0]
        )
        prob_int.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob_tuple.value, prob_int.value, places=4)

    def test_sum_tuple_axis_equivalence(self) -> None:
        """Test that tuple axis produces same results as int axis."""
        x = cp.Variable((3, 4))
        c = np.random.RandomState(0).randn(3, 4)

        # Test axis=(0,) vs axis=0
        prob0_tuple = cp.Problem(cp.Minimize(cp.sum(cp.sum(x, axis=(0,)))),
                                 [x == c])
        prob0_int = cp.Problem(cp.Minimize(cp.sum(cp.sum(x, axis=0))),
                               [x == c])
        prob0_tuple.solve(solver=cp.CLARABEL)
        prob0_int.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob0_tuple.value, prob0_int.value, places=5)

        # Test axis=(1,) vs axis=1
        prob1_tuple = cp.Problem(cp.Minimize(cp.sum(cp.sum(x, axis=(1,)))),
                                 [x == c])
        prob1_int = cp.Problem(cp.Minimize(cp.sum(cp.sum(x, axis=1))),
                               [x == c])
        prob1_tuple.solve(solver=cp.CLARABEL)
        prob1_int.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob1_tuple.value, prob1_int.value, places=5)

        # Test axis=(0,1) vs axis=None
        prob_both = cp.Problem(cp.Minimize(cp.sum(x, axis=(0, 1))),
                               [x == c])
        prob_none = cp.Problem(cp.Minimize(cp.sum(x)),
                               [x == c])
        prob_both.solve(solver=cp.CLARABEL)
        prob_none.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob_both.value, prob_none.value, places=5)

        # Also test numeric evaluation
        x.value = c
        self.assertItemsAlmostEqual(
            cp.sum(x, axis=(0,)).value, cp.sum(x, axis=0).value
        )
        self.assertItemsAlmostEqual(
            cp.sum(x, axis=(1,)).value, cp.sum(x, axis=1).value
        )
        self.assertAlmostEqual(
            cp.sum(x, axis=(0, 1)).value, cp.sum(x).value
        )

    def test_sum_negative_tuple_axis(self) -> None:
        """Test that negative axes in tuples work correctly."""
        x = cp.Variable((3, 4))
        c = np.random.RandomState(1).randn(3, 4)

        # axis=(-1,) should be equivalent to axis=1
        prob_neg = cp.Problem(cp.Minimize(cp.sum(cp.sum(x, axis=(-1,)))),
                              [x == c])
        prob_pos = cp.Problem(cp.Minimize(cp.sum(cp.sum(x, axis=1))),
                              [x == c])
        prob_neg.solve(solver=cp.CLARABEL)
        prob_pos.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob_neg.value, prob_pos.value, places=5)

        # axis=(-2,) should be equivalent to axis=0
        prob_neg2 = cp.Problem(cp.Minimize(cp.sum(cp.sum(x, axis=(-2,)))),
                               [x == c])
        prob_pos2 = cp.Problem(cp.Minimize(cp.sum(cp.sum(x, axis=0))),
                               [x == c])
        prob_neg2.solve(solver=cp.CLARABEL)
        prob_pos2.solve(solver=cp.CLARABEL)
        self.assertAlmostEqual(prob_neg2.value, prob_pos2.value, places=5)

    def test_max_nd_axis(self) -> None:
        """Test cp.max on 3D arrays with various axis arguments."""
        rng = np.random.default_rng(42)
        shape = (2, 3, 4)
        c = rng.standard_normal(shape)
        x = cp.Variable(shape)

        for axis in [0, 1, 2, (0,), (0, 2), -1, (0, -1)]:
            expected = np.max(c, axis=axis)
            prob = cp.Problem(cp.Minimize(cp.sum(cp.max(x, axis=axis))),
                              [x == c])
            prob.solve(solver=cp.CLARABEL)
            self.assertItemsAlmostEqual(
                cp.max(x, axis=axis).value, expected, places=4
            )

    def test_norm_inf_nd_axis(self) -> None:
        """Test norm_inf on 3D arrays with int axis arguments."""
        rng = np.random.default_rng(43)
        shape = (2, 3, 4)
        c = rng.standard_normal(shape)
        x = cp.Variable(shape)

        for axis in [0, 1, 2]:
            expected = np.max(np.abs(c), axis=axis)
            prob = cp.Problem(cp.Minimize(cp.sum(cp.norm_inf(x, axis=axis))),
                              [x == c])
            prob.solve(solver=cp.CLARABEL)
            self.assertItemsAlmostEqual(
                cp.norm_inf(x, axis=axis).value, expected, places=4
            )

    def test_norm2_nd_inner_axis(self) -> None:
        """Verify batched SOC canonicalization for 3-D 2-norms on nonzero axes.

        Uses a deterministic (2, 3, 4) array with distinct axis sizes and
        nonuniform fiber weights across axis in {1, 2} and keepdims in
        {False, True}. Checks directly that _pnorm_p2_canon emits a single
        batched SOC with the expected cone sizes and Fortran-ordered fiber
        columns, then solves with Clarabel on both SCIPY and COO backends and
        asserts prob.solution.opt_val matches the NumPy reference (since
        norm.value and prob.value are recomputed from leaf values and could
        pass even if the emitted SOC constraints were wrong).
        """
        from cvxpy.reductions.dcp2cone.canonicalizers.pnorm_canon import (
            _pnorm_p2_canon,
        )

        rng = np.random.default_rng(46)
        shape = (2, 3, 4)
        c = rng.standard_normal(shape)

        for axis in [1, 2]:
            for keepdims in [False, True]:
                with self.subTest(axis=axis, keepdims=keepdims):
                    x = cp.Variable(shape)
                    expected = np.linalg.norm(c, axis=axis, keepdims=keepdims)
                    norm = cp.norm(x, 2, axis=axis, keepdims=keepdims)

                    # Verify batched SOC structure, cone sizes, and column mapping.
                    t, constraints = _pnorm_p2_canon(norm, [x])
                    self.assertEqual(t.shape, expected.shape)
                    self.assertEqual(len(constraints), 1)
                    soc = constraints[0]
                    self.assertIsInstance(soc, cp.SOC)
                    self.assertEqual(
                        soc.cone_sizes(), [shape[axis] + 1] * expected.size
                    )
                    x.value = c
                    expected_cols = np.moveaxis(c, axis, 0).reshape(
                        (shape[axis], expected.size), order="F"
                    )
                    np.testing.assert_allclose(soc.args[1].value, expected_cols)

                    # Verify solver-level optimum (not just leaf-recomputed
                    # norm.value / prob.value) on both canonicalization backends.
                    weights = np.arange(1.0, expected.size + 1.0).reshape(
                        expected.shape, order="F"
                    )
                    for backend in (cp.SCIPY_CANON_BACKEND, cp.COO_CANON_BACKEND):
                        prob = cp.Problem(
                            cp.Minimize(cp.sum(cp.multiply(weights, norm))),
                            [x == c],
                        )
                        prob.solve(solver=cp.CLARABEL, canon_backend=backend)
                        self.assertEqual(prob.status, cp.OPTIMAL)
                        np.testing.assert_allclose(
                            prob.solution.opt_val,
                            np.sum(weights * expected),
                            rtol=1e-6,
                        )
                        np.testing.assert_allclose(
                            prob.value, np.sum(weights * expected), rtol=1e-6
                        )
                        np.testing.assert_allclose(
                            norm.value, expected, rtol=1e-5, atol=1e-5
                        )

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
        self.assertEqual(t.shape, x.shape)
        self.assertEqual(len(constraints), x.size)

        # The epigraph solve exercises this route without calling the
        # unsupported NumPy norm evaluation on an empty tuple of axes.
        c = np.arange(24.).reshape(x.shape) - 11.
        for keepdims in (False, True):
            y = cp.Variable(x.shape)
            n = cp.pnorm(x, 2, axis=(), keepdims=keepdims)
            prob = cp.Problem(cp.Minimize(cp.sum(y)), [x == c, n <= y])
            prob.solve(solver=cp.CLARABEL, canon_backend=cp.SCIPY_CANON_BACKEND)
            self.assertEqual(prob.status, cp.OPTIMAL)
            np.testing.assert_allclose(prob.value, np.abs(c).sum(), rtol=1e-6)
            np.testing.assert_allclose(y.value, np.abs(c), atol=1e-5)
            self.assertEqual(prob.constraints[1].dual_value.shape, x.shape)

    def test_norm2_nd_parameter_duals(self) -> None:
        """Verify DPP re-solving and dual recovery for batched 4-D 2-norms.

        Sets up a parameterized (2, 3, 2, 2) epigraph problem with nonuniform
        weights along axis=(1,) and keepdims=True, enforces DPP across two
        parameter shifts, and asserts that optimal objectives and constraint
        duals match the analytical weighted norms and unit-vector gradients.
        """
        shape = (2, 3, 2, 2)
        x = cp.Variable(shape)
        target = cp.Parameter(shape)
        norm = cp.pnorm(x, 2, axis=(1,), keepdims=True)
        epigraph = cp.Variable(norm.shape)
        weights = np.arange(1., norm.size + 1).reshape(norm.shape, order="F")
        prob = cp.Problem(cp.Minimize(cp.sum(cp.multiply(weights, epigraph))),
                          [x == target, norm <= epigraph])
        self.assertTrue(prob.is_dpp())
        for shift in (0., 2.):
            c = np.arange(1., x.size + 1).reshape(shape, order="F") + shift
            target.value = c
            prob.solve(solver=cp.CLARABEL, enforce_dpp=True,
                       canon_backend=cp.SCIPY_CANON_BACKEND)
            expected = np.linalg.norm(c, axis=1, keepdims=True)
            self.assertEqual(prob.status, cp.OPTIMAL)
            self.assertEqual(prob.constraints[0].dual_value.shape, shape)
            self.assertEqual(prob.constraints[1].dual_value.shape, norm.shape)
            np.testing.assert_allclose(prob.value, np.sum(weights * expected),
                                       rtol=1e-6)
            np.testing.assert_allclose(prob.constraints[1].dual_value, weights,
                                       rtol=1e-5)
            np.testing.assert_allclose(prob.constraints[0].dual_value,
                                       -weights * c / expected, rtol=1e-4)

    def test_log_sum_exp_nd_axis(self) -> None:
        """Test log_sum_exp on 3D arrays with various axis arguments."""
        rng = np.random.default_rng(44)
        shape = (2, 3, 4)
        c = rng.standard_normal(shape)
        x = cp.Variable(shape)

        for axis in [0, 1, 2, (0, 2)]:
            expected = scipy.special.logsumexp(c, axis=axis)
            prob = cp.Problem(cp.Minimize(cp.sum(cp.log_sum_exp(x, axis=axis))),
                              [x == c])
            prob.solve(solver=cp.CLARABEL)
            self.assertItemsAlmostEqual(
                cp.log_sum_exp(x, axis=axis).value, expected, places=3
            )

    def test_cummax_nd_axis(self) -> None:
        """Test cummax on 3D arrays with axis=2."""
        rng = np.random.default_rng(45)
        shape = (2, 3, 4)
        c = rng.standard_normal(shape)
        x = cp.Variable(shape)

        expected = np.maximum.accumulate(c, axis=2)
        prob = cp.Problem(cp.Minimize(cp.sum(cp.cummax(x, axis=2))),
                          [x == c])
        prob.solve(solver=cp.CLARABEL)
        self.assertItemsAlmostEqual(
            cp.cummax(x, axis=2).value, expected, places=4
        )

    def test_log_det_outside_positive_domain(self):
        """Positive determinant does not imply positive definiteness."""
        for complex_input in [False, True]:
            for eigenvalues in [[-1., -1.], [-3., -2., 1.], [-4., -3., -2., -1.],
                                [-2., 1.], [0., 1.], [0., 0.]]:
                with self.subTest(complex_input=complex_input, eigenvalues=eigenvalues):
                    n = len(eigenvalues)
                    rng = np.random.default_rng(129)
                    basis = rng.normal(size=(n, n))
                    if complex_input:
                        basis = basis + 1j * rng.normal(size=(n, n))
                    unitary, _ = np.linalg.qr(basis)
                    # Keep singular cases exact rather than depending on roundoff in a rotation.
                    value = (unitary @ np.diag(eigenvalues) @ unitary.conj().T
                             if all(eigenvalues) else np.diag(eigenvalues))
                    parameter = cp.Parameter((n, n), hermitian=True, value=value)
                    variable = cp.Variable((n, n), hermitian=True)
                    variable.value = value
                    for expression in [cp.log_det(value), cp.log_det(parameter),
                                       cp.log_det(variable)]:
                        with self.subTest(argument=type(expression.args[0]).__name__):
                            self.assertEqual(expression.value, -np.inf)
                    problem = cp.Problem(cp.Maximize(cp.log_det(value)))
                    self.assertEqual(problem.solve(solver=cp.CLARABEL), -np.inf)

    def test_log_det_positive_domain_scaling(self):
        """Use a log-domain factorization, without forming the determinant."""
        for complex_input in [False, True]:
            for scale in [1e-250, 1., 1e250]:
                with self.subTest(complex_input=complex_input, scale=scale):
                    basis = np.array([[2., 1.], [0., 3.]])
                    if complex_input:
                        basis = basis + 1j * np.array([[0., 1.], [2., 0.]])
                    value = scale * (basis @ basis.conj().T)
                    expected = np.linalg.slogdet(value)[1]
                    self.assertAlmostEqual(cp.log_det(value).value, expected, places=10)

    def test_log_det_parameter_domain_updates(self):
        """A new parameter value must not reuse an earlier domain result."""
        parameter = cp.Parameter((2, 2), symmetric=True)
        atom = cp.log_det(parameter)
        for value, expected in [(np.eye(2), 0.), (-np.eye(2), -np.inf),
                                (2 * np.eye(2), 2 * np.log(2.))]:
            parameter.value = value
            self.assertAlmostEqual(atom.value, expected)

    def test_log_det_sign(self) -> None:
        """log_det can be negative, e.g. log(det(0.5*I)) < 0."""
        X = Variable((2, 2), symmetric=True)
        atom = cp.log_det(X)
        self.assertFalse(atom.is_nonneg())
        X.value = 0.5 * np.eye(2)
        self.assertTrue(atom.value < 0)

    def test_sign_shape(self) -> None:
        """cp.sign should preserve the shape of its argument."""
        atom = cp.sign(self.x)
        self.assertEqual(atom.shape, (2,))
        self.assertEqual(cp.sign(self.A).shape, (2, 2))

    def test_lambda_max_value_none_parameter(self) -> None:
        """lambda_max.value should return None when parameter has no value."""
        P = Parameter((3, 3), symmetric=True)
        atom = cp.lambda_max(P)
        self.assertIsNone(atom.value)
        P.value = np.eye(3)
        self.assertAlmostEqual(atom.value, 1.0)

    def test_spectral_atoms_value_none_variable(self) -> None:
        """value should return None when argument is an unset Variable."""
        X = cp.Variable((3, 3), symmetric=True)
        self.assertIsNone(cp.lambda_max(X).value)
        self.assertIsNone(cp.lambda_sum_largest(X, 2).value)
        self.assertIsNone(cp.log_det(X).value)
        self.assertIsNone(cp.tr_inv(X).value)

    def test_length_all_zeros(self) -> None:
        """length of an all-zero vector should return 0."""
        atom = cp.length(self.x)
        self.x.value = np.zeros(2)
        self.assertEqual(atom.value, 0)

    def test_one_minus_pos_grad(self) -> None:
        """one_minus_pos._grad should return a list of sparse matrices."""
        from cvxpy.atoms.one_minus_pos import one_minus_pos
        atom = one_minus_pos(self.x)
        grad = atom._grad([np.array([0.5, 0.3])])
        self.assertIsInstance(grad, list)
        self.assertEqual(len(grad), 1)
        np.testing.assert_array_equal(grad[0].toarray(), -np.eye(2))

    def test_imag_hermitian_not_symmetric(self) -> None:
        """imag(Hermitian) is skew-symmetric, not symmetric."""
        H = Variable((3, 3), hermitian=True)
        self.assertFalse(cp.imag(H).is_symmetric())

    def test_imag_symmetric_is_symmetric(self) -> None:
        """imag(symmetric real matrix) is symmetric (zero matrix)."""
        S = Variable((3, 3), symmetric=True)
        self.assertTrue(cp.imag(S).is_symmetric())

    def test_real_hermitian_is_symmetric(self) -> None:
        """real(Hermitian) is symmetric."""
        H = Variable((3, 3), hermitian=True)
        self.assertTrue(cp.real(H).is_symmetric())

    def test_real_symmetric_is_symmetric(self) -> None:
        """real(symmetric) is symmetric."""
        S = Variable((3, 3), symmetric=True)
        self.assertTrue(cp.real(S).is_symmetric())

    def test_sum_scalar_axes(self):
        scalar = cp.Parameter(value=2.0)
        for axis in (None, 0, -1, np.int64(0), np.int64(-1), ()):
            for keepdims in (False, True):
                with self.subTest(axis=axis, keepdims=keepdims):
                    expected = np.sum(scalar.value, axis=axis, keepdims=keepdims)
                    expr = cp.sum(scalar, axis=axis, keepdims=keepdims)
                    self.assertEqual(expr.shape, expected.shape)
                    self.assertEqual(expr.value, expected)
                    self.assertTrue(expr.is_dpp())
        for axis in (1, -2, (0,), (-1,), (0, -1), 0.0, False):
            with self.subTest(axis=axis):
                with self.assertRaisesRegex(ValueError, "Invalid arguments for cp.sum"):
                    cp.sum(scalar, axis=axis)

    def test_sum_shape_without_allocation(self):
        x = cp.Variable((2, 3, 4))
        with patch("numpy.empty", side_effect=AssertionError("Shape inference allocated")):
            with np.errstate(all="raise"):
                self.assertEqual(cp.sum(x, axis=(0, -1)).shape, (3,))
                self.assertEqual(cp.sum(x, axis=(), keepdims=True).shape, x.shape)

    def test_sum_shape_inference(self):
        """
        Test shape inference for cp.sum with exact tuple formula,
        verifying match with NumPy's axis and keepdims semantics.
        """
        x = cp.Variable((2, 3, 4))

        # 1. Default (axis=None)
        assert cp.sum(x).shape == ()
        assert cp.sum(x, keepdims=True).shape == (1, 1, 1)

        # 2. Single integer axis
        assert cp.sum(x, axis=0).shape == (3, 4)
        assert cp.sum(x, axis=1).shape == (2, 4)
        assert cp.sum(x, axis=-1).shape == (2, 3)  # Negative indexing

        # 3. Single integer axis with keepdims=True
        assert cp.sum(x, axis=0, keepdims=True).shape == (1, 3, 4)
        assert cp.sum(x, axis=1, keepdims=True).shape == (2, 1, 4)
        assert cp.sum(x, axis=-1, keepdims=True).shape == (2, 3, 1)

        # 4. Tuple of axes
        assert cp.sum(x, axis=(0, 2)).shape == (3,)
        assert cp.sum(x, axis=(0, -1)).shape == (3,)  # Mixed positive/negative
        assert cp.sum(x, axis=(0, 1, 2)).shape == ()

        # 5. Tuple of axes with keepdims=True
        assert cp.sum(x, axis=(0, 2), keepdims=True).shape == (1, 3, 1)
        assert cp.sum(x, axis=(0, 1, 2), keepdims=True).shape == (1, 1, 1)

        # 6. Scalar variables
        scalar = cp.Variable()
        assert cp.sum(scalar).shape == ()
        assert cp.sum(scalar, keepdims=True).shape == ()

        # 7. Error cases (caught by normalize_axis_tuple)
        with pytest.raises(ValueError):
            cp.sum(x, axis=3)  # Out of bounds (positive)

        with pytest.raises(ValueError):
            cp.sum(x, axis=-4) # Out of bounds (negative)

        with pytest.raises(ValueError):
            cp.sum(x, axis=(0, 0))  # Duplicate axes

class TestDotsort(BaseTest):
    """ Unit tests for the dotsort atom. """

    def setUp(self) -> None:
        self.x = cp.Variable(5)

    def test_sum_k_largest_equivalence(self):
        x_val = np.array([1, 3, 2, -5, 0])
        w = np.array([1, 1, 1, 0])
        expr = cp.dotsort(self.x, w)
        assert expr.is_convex()
        assert expr.is_incr(0)
        prob = cp.Problem(cp.Minimize(expr), [self.x == x_val])
        prob.solve()
        self.assertAlmostEqual(prob.objective.value, np.sum(np.sort(x_val)[-3:]))

    def test_sum_k_smallest_equivalence(self):
        x_val = np.array([1, 3, 2, -5, 0])
        w = np.array([-1, -1, -1, 0])
        expr = -cp.dotsort(self.x, w)
        assert expr.is_concave()
        assert expr.is_decr(0)
        prob = cp.Problem(cp.Maximize(expr), [self.x == x_val])
        prob.solve()
        self.assertAlmostEqual(prob.objective.value, np.sum(np.sort(x_val)[:3]))

    def test_1D(self):
        x_val = np.array([1, 3, 2, -5, 0])
        w = np.array([-1, 5, 2, 0, 5])
        expr = cp.dotsort(self.x, w)
        assert expr.is_convex()
        assert not expr.is_incr(0)
        assert not expr.is_decr(0)

        prob = cp.Problem(cp.Minimize(expr), [self.x == x_val])
        prob.solve()
        self.assertAlmostEqual(prob.objective.value, np.sort(x_val) @ np.sort(w))

    def test_2D(self):
        # X, W are matrix valued
        x = cp.Variable((5, 5))
        x_val = np.arange(25).reshape((5, 5))
        w = np.arange(4).reshape((2, 2))
        w_padded = np.zeros_like(x_val)
        w_padded[:w.shape[0], :w.shape[1]] = w
        expr = cp.dotsort(x, w)
        assert expr.is_convex()
        assert expr.is_incr(0)

        prob = cp.Problem(cp.Minimize(expr), [x == x_val])
        prob.solve()
        self.assertAlmostEqual(prob.objective.value,
                               np.sort(x_val.flatten()) @ np.sort(w_padded.flatten()))

    def test_0D(self):
        # scalar w
        x_val = np.array([1, 3, 2, -5, 0])
        w = 1
        expr = cp.dotsort(self.x, w)
        assert expr.is_convex()
        assert expr.is_incr(0)
        prob = cp.Problem(cp.Minimize(expr), [self.x == x_val])
        prob.solve()
        self.assertAlmostEqual(prob.objective.value, np.sum(np.sort(x_val)[-1:]))

        # scalar x, w
        x = cp.Variable()
        x_val = np.array([1])
        w = 1
        expr = cp.dotsort(x, w)
        assert expr.is_convex()
        assert expr.is_incr(0)
        prob = cp.Problem(cp.Minimize(expr), [x == x_val])
        prob.solve()
        self.assertAlmostEqual(prob.objective.value, np.sum(np.sort(x_val)[-1:]))

    def test_constant(self):
        x = np.arange(25)
        x_val = np.arange(25).reshape((5, 5))
        w = np.arange(4).reshape((2, 2))
        w_padded = np.zeros_like(x_val)
        w_padded[:w.shape[0], :w.shape[1]] = w
        expr = cp.dotsort(x, w)
        assert expr.is_convex()
        assert expr.is_incr(0)

        prob = cp.Problem(cp.Minimize(expr), [])
        prob.solve()
        self.assertAlmostEqual(prob.objective.value,
                               np.sort(x_val.flatten()) @ np.sort(w_padded.flatten()))

    def test_parameter(self):
        x_val = np.array([1, 3, 2, -5, 0])

        assert cp.dotsort(self.x, cp.Parameter(2, pos=True)).is_incr(0)
        assert cp.dotsort(self.x, cp.Parameter(2, nonneg=True)).is_incr(0)
        assert not cp.dotsort(self.x, cp.Parameter(2, neg=True)).is_incr(0)
        assert cp.dotsort(self.x, cp.Parameter(2, neg=True)).is_decr(0)

        w_p = cp.Parameter(2, value=[1, 0])
        expr = cp.dotsort(self.x, w_p)
        assert not expr.is_incr(0)
        assert not expr.is_decr(0)

        prob = cp.Problem(cp.Minimize(expr), [self.x == x_val])
        prob.solve(enforce_dpp=True)
        self.assertAlmostEqual(prob.objective.value,
                               np.sort(x_val) @ np.sort(np.array([1, 0, 0, 0, 0])))
        w_p.value = [-1, -1]
        prob.solve(enforce_dpp=True)
        self.assertAlmostEqual(prob.objective.value,
                               np.sort(x_val) @ np.sort(np.array([-1, -1, 0, 0, 0])))

        # Test parameter affine
        w_p = cp.Parameter(2, value=[1, 0])
        parameter_affine_expression = 2 * w_p
        expr = cp.dotsort(self.x, parameter_affine_expression)
        prob = cp.Problem(cp.Minimize(expr), [self.x == x_val])
        prob.solve(enforce_dpp=True)
        self.assertAlmostEqual(prob.objective.value,
                               np.sort(x_val) @ np.sort(np.array([2, 0, 0, 0, 0])))
        w_p.value = [-1, -1]
        prob.solve(enforce_dpp=True)
        self.assertAlmostEqual(prob.objective.value,
                               np.sort(x_val) @ np.sort(np.array([-2, -2, 0, 0, 0])))

        # Test constant + non-parameter affine
        x_const = np.array([1, 2, 3])
        p = cp.Parameter(value=2)
        p_squared = p ** 2
        expr = cp.dotsort(x_const, p_squared)
        problem = cp.Problem(cp.Minimize(expr))
        problem.solve(enforce_dpp=True)
        self.assertAlmostEqual(expr.value, 2 ** 2 * 3)
        p.value = -1
        problem.solve(enforce_dpp=True)
        self.assertAlmostEqual(expr.value, (-1) ** 2 * 3)

        # Test non-parameter affine w/ with implicit casting to constant
        with pytest.warns(UserWarning,
                          match='You are solving a parameterized problem that is not DPP.'):
            x_val = np.array([1, 2, 3, 4, 5])
            p = cp.Parameter(value=2)
            p_squared = p ** 2
            expr = cp.dotsort(self.x, p_squared)
            problem = cp.Problem(cp.Minimize(expr), [self.x == x_val])
            problem.solve()
            self.assertAlmostEqual(expr.value, 2 ** 2 * 5)
            p.value = -1
            problem.solve()
            self.assertAlmostEqual(expr.value, (-1) ** 2 * 5)

    def test_list(self):
        r = np.array([2, 1, 0, -1, -1])
        w = [1.2, 1.1]
        expr = cp.dotsort(self.x, w)
        prob = cp.Problem(cp.Maximize(r @ self.x), [0 <= self.x, expr <= 1, cp.sum(self.x) == 1])
        prob.solve()
        self.assertAlmostEqual(expr.value, 1)
        self.assertAlmostEqual(self.x.value[:2] @ w, 1)

    def test_composition(self):
        r = np.array([2, 1, 0, -1, -1])
        w = [0.7, 0.8]
        expr = cp.dotsort(cp.exp(self.x), w)
        prob = cp.Problem(cp.Maximize(r @ self.x), [0 <= self.x, expr <= 2, cp.sum(self.x) == 1])
        prob.solve()
        self.assertAlmostEqual(expr.value, 2)
        self.assertAlmostEqual(np.sort(np.exp(self.x.value))[-2:] @ np.sort(w), 2)

    def test_copy(self):
        # Test copy
        w = np.array([1, 2])
        atom = cp.dotsort(self.x, w)
        copy = atom.copy()
        self.assertTrue(type(copy) is type(atom))
        # A new object is constructed, so copy.args == atom.args but copy.args
        # is not atom.args.
        self.assertEqual(copy.args, atom.args)
        self.assertFalse(copy.args is atom.args)
        self.assertTrue(copy.args[0] is atom.args[0])
        self.assertTrue(copy.args[1] is atom.args[1])

        # Test copy with new args
        copy = atom.copy(args=[self.x, w])
        self.assertFalse(copy.args is atom.args)
        self.assertTrue(copy.args[0] is atom.args[0])
        self.assertFalse(copy.args[1] is atom.args[1])

    def test_non_fixed_x(self):
        r = np.array([2, 1, 0, -1, -1])
        w = np.array([1.2, 1.1])
        expr = cp.dotsort(self.x, w)
        prob = cp.Problem(cp.Maximize(r @ self.x), [0 <= self.x, expr <= 1, cp.sum(self.x) == 1])
        prob.solve()
        self.assertAlmostEqual(expr.value, 1)
        self.assertAlmostEqual(self.x.value[:2] @ w, 1)

        # Test non-fixed x - unordered w
        r = np.array([2, 1, 0, -1, -1])
        w = np.array([1.2, 1.1, 1.3])
        expr = cp.dotsort(self.x, w)
        prob = cp.Problem(cp.Maximize(r @ self.x), [0 <= self.x, expr <= 1, cp.sum(self.x) == 1])
        prob.solve()
        self.assertAlmostEqual(expr.value, 1)
        self.assertAlmostEqual(np.sort(self.x.value)[-3:] @ np.sort(w), 1)

    def test_exceptions(self):
        # len(w) > len(x)
        with self.assertRaises(Exception) as cm:
            cp.dotsort(self.x, [1, 2, 3, 4, 5, 8])
        self.assertEqual(str(cm.exception),
                         "The size of W must be less or equal to the size of X.")

        # two variable expressions
        with self.assertRaises(Exception) as cm:
            cp.dotsort(self.x, cp.Variable(3))
        self.assertEqual(str(cm.exception),
                         "The W argument must be constant.")

        # swapped arguments
        with self.assertRaises(Exception) as cm:
            cp.dotsort([1, 2, 3], self.x)
        self.assertEqual(str(cm.exception),
                         "The W argument must be constant.")

        # non-dcp composition
        with self.assertRaises(Exception) as cm:
            cp.Problem(cp.Minimize(cp.dotsort(cp.abs(self.x), [-1, 1]))).solve()
        assert "Problem does not follow DCP rules" in str(cm.exception)

        # # non-dpp composition
        p = cp.Parameter(value=2)
        p_squared = p ** 2
        with self.assertRaises(Exception) as cm:
            cp.Problem(cp.Minimize(cp.dotsort(self.x, p_squared))).solve(enforce_dpp=True)
        assert "You are solving a parameterized problem that is not DPP" in str(cm.exception)


@pytest.mark.parametrize("values, k, axis", [
    (np.array([1., 2.]), 3, None),
    (np.array([[-4., 1., 3.], [2., -5., 7.]]), 2.5, 0),
])
@pytest.mark.parametrize("initialize", [False, True])
def test_sum_largest_oversized_k(values, k, axis, initialize) -> None:
    """Taking more entries than a slice contains sums the whole slice."""
    x = cp.Variable(values.shape)
    if initialize:
        x.value = values
    largest = cp.sum_largest(x, k, axis=axis)
    t = cp.Variable(largest.shape)
    problem = cp.Problem(cp.Minimize(cp.sum(t)), [x == values, largest <= t])
    problem.solve(solver=cp.CLARABEL)

    assert problem.status == cp.OPTIMAL
    np.testing.assert_allclose(t.value, values.sum(axis=axis), atol=1e-6)


GEO_MEAN_AXES = [None, 0, 1, 2, -1, -2, -3, (0, 1), (1, 2), (0, 2), (0, 1, 2)]


@pytest.mark.parametrize("axis", GEO_MEAN_AXES)
@pytest.mark.parametrize("keepdims", [False, True])
def test_geo_mean_axis(axis, keepdims) -> None:
    """Every axis reduces, and the shape follows cp.mean."""
    T = np.arange(1.0, 25.0).reshape(2, 3, 4)
    const = cp.Constant(T)

    got = cp.geo_mean(const, axis=axis, keepdims=keepdims)
    assert got.shape == cp.mean(const, axis=axis, keepdims=keepdims).shape

    expected = np.exp(np.mean(np.log(T), axis=axis))
    if keepdims:
        reduced = tuple(range(T.ndim)) if axis is None else np.atleast_1d(axis)
        expected = np.expand_dims(expected, tuple(np.atleast_1d(reduced)))
    assert np.allclose(np.array(got.value), expected)


@pytest.mark.parametrize("axis", [3, -4])
def test_geo_mean_axis_out_of_bounds(axis) -> None:
    """An axis the expression does not have is refused."""
    T = cp.Constant(np.arange(1.0, 25.0).reshape(2, 3, 4))
    with pytest.raises((ValueError, IndexError)):
        cp.geo_mean(T, axis=axis)


def test_geo_mean_axis_with_weights() -> None:
    """Weights apply to each slice along the reduced axis."""
    M = np.arange(1.0, 7.0).reshape(2, 3)
    got = cp.geo_mean(cp.Constant(M), [3, 1], axis=0)
    assert np.allclose(np.array(got.value), (M[0] ** 3 * M[1]) ** (1 / 4))


@pytest.mark.parametrize("approx", [False, True])
def test_geo_mean_zero_weight_patterns(approx) -> None:
    """Maximize the sum of two geometric means with different zero-weight positions.

    Solve with Clarabel at x <= [1, 4, 9] so the two means achieve sqrt(1 * 9) = 3
    and sqrt(4 * 9) = 6 (total 9); a cache collision collapses them to 3 + 3 = 6.
    """
    x = cp.Variable(3, nonneg=True)
    first = cp.geo_mean(x, [1, 0, 1], approx=approx)
    second = cp.geo_mean(x, [0, 1, 1], approx=approx)
    problem = cp.Problem(cp.Maximize(first + second), [x <= [1, 4, 9]])
    problem.solve(solver=cp.CLARABEL)
    np.testing.assert_allclose(problem.value, 9.0, atol=1e-4)


@pytest.mark.parametrize("approx", [False, True])
def test_geo_mean_copy_with_zero_weights(approx) -> None:
    """Copy a weighted row-wise mean and verify its values and argument validation."""
    x, y = cp.Variable((2, 3)), cp.Variable((2, 3))
    weights = [Fraction(1, 3), 0, Fraction(2, 3)]
    mean = cp.geo_mean(x, weights, approx=approx, axis=1, keepdims=True)
    copied = mean.copy(args=[y])
    rebuilt = type(mean)(y, *mean.get_data())
    y.value = np.array([[1, -10, 8], [8, -20, 27]])

    for expr in (copied, rebuilt):
        assert expr.args[0] is y
        assert expr.w == mean.w
        np.testing.assert_allclose(expr.value, [[4], [18]])

    assert mean.copy(id_objects={id(mean): copied}) is copied
    with pytest.raises(ValueError, match="x and p must have the same number of elements"):
        mean.copy(args=[cp.Variable((2, 2))])


@pytest.mark.parametrize("approx", [False, True])
@pytest.mark.parametrize("weights", [[1, -1, 1], [0, 0, 0]])
def test_geo_mean_rejects_invalid_weights(approx, weights) -> None:
    """Check that constructing either mean rejects negative and all-zero weights."""
    with pytest.raises(ValueError, match="powers must be nonnegative and not all zero"):
        cp.geo_mean(cp.Variable(3), weights, approx=approx)
