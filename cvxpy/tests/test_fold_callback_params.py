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

import numpy as np

import cvxpy as cp
from cvxpy.expressions.constants.callback_param import CallbackParam
from cvxpy.reductions.fold_callback_params import CallbackParamFold, _fold_expr
from cvxpy.tests.base_test import BaseTest
from cvxpy.transforms.partial_optimize import partial_optimize


class TestCallbackParamFold(BaseTest):
    """The fold replaces exactly the non-affine variable-free parametric
    subtrees, at their maximal (outermost) node, with refreshable
    CallbackParam leaves."""

    def test_maximal_subtree_single_leaf(self) -> None:
        """A variable-free composite exp(square(t) + 1) folds to ONE
        CallbackParam (not one per nested non-affine node), whose value
        re-evaluates the composite at the current t."""
        t = cp.Parameter(pos=True)
        folded = _fold_expr(cp.exp(cp.square(t) + 1.0))
        self.assertIsInstance(folded, CallbackParam)
        for val in (2.0, 3.0):
            t.value = val
            self.assertAlmostEqual(float(folded.value), np.exp(val ** 2 + 1.0))

    def test_affine_and_leaf_subtrees_stay_symbolic(self) -> None:
        """A bare Parameter and a parameter-affine expression are returned as
        the same objects: they stay symbolic for the canonicalization."""
        p = cp.Parameter(2)
        self.assertIs(_fold_expr(p), p)
        affine = 2.0 * p + np.ones(2)
        self.assertIs(_fold_expr(affine), affine)

    def test_variable_branches_untouched_identity_preserved(self) -> None:
        """Folding descends past variables; an expression with nothing to
        fold is returned as the SAME object (cache-key stability)."""
        t = cp.Parameter()
        x = cp.Variable()
        expr = x + cp.square(t)
        folded = _fold_expr(expr)
        self.assertIsNot(folded, expr)
        self.assertIsInstance(folded.args[1], CallbackParam)

        no_params = x + cp.square(cp.Constant(2.0))
        self.assertIs(_fold_expr(no_params), no_params)

    def test_sign_is_propagated(self) -> None:
        """The folded leaf carries the subtree's sign, so DCP analysis of the
        enclosing expression is unchanged."""
        t = cp.Parameter()
        folded = _fold_expr(cp.square(t))
        self.assertTrue(folded.is_nonneg())
        folded_neg = _fold_expr(-cp.square(t))
        self.assertTrue(folded_neg.is_nonpos())

    def test_problem_apply_rebuilds_constraints(self) -> None:
        """Applying the reduction to x <= power(t, 2) rebuilds the constraint
        around one CallbackParam, which reads t's current value."""
        t = cp.Parameter()
        x = cp.Variable()
        prob = cp.Problem(cp.Minimize(-x), [x <= cp.power(t, 2)])
        new_prob, _ = CallbackParamFold().apply(prob)
        (con,) = new_prob.constraints
        params = new_prob.parameters()
        self.assertEqual(len(params), 1)
        self.assertIsInstance(params[0], CallbackParam)
        t.value = 3.0
        self.assertAlmostEqual(float(con.args[1].value), 9.0)

    def test_problem_apply_folds_objective(self) -> None:
        """A non-affine parametric term in the objective folds too.

        The problem is Maximize(x + square(t)). The objective folds to a
        refreshable CallbackParam, and the objective's sense is kept. The
        constraint has nothing to fold, so it comes back as the same object.
        """
        t = cp.Parameter()
        x = cp.Variable()
        con = x <= 1
        prob = cp.Problem(cp.Maximize(x + cp.square(t)), [con])
        new_prob, _ = CallbackParamFold().apply(prob)

        self.assertIsInstance(new_prob.objective, cp.Maximize)
        self.assertIs(new_prob.constraints[0], con)
        folded = new_prob.objective.expr.args[1]
        self.assertIsInstance(folded, CallbackParam)
        for val in (2.0, -3.0):
            t.value = val
            self.assertAlmostEqual(float(folded.value), val ** 2)

    def test_matrix_attributes_propagated(self) -> None:
        """Folded square matrices preserve PSD, NSD, symmetric, and hermitian."""
        p = cp.Parameter(pos=True, value=2.0)
        psd = cp.Parameter((2, 2), PSD=True, value=np.array([[2.0, 0.3], [0.3, 1.5]]))
        nsd = cp.Parameter((2, 2), NSD=True, value=-np.array([[2.0, 0.3], [0.3, 1.5]]))
        sym = cp.Parameter((2, 2), symmetric=True, value=np.array([[1.0, 0.5], [0.5, -1.0]]))
        herm = cp.Parameter((2, 2), hermitian=True, value=np.array([[1.0, 1j], [-1j, 2.0]]))
        z = cp.Parameter(complex=True, value=1.0 + 2.0j)
        im = cp.Parameter(imag=True, value=3.0j)

        folded_psd = _fold_expr(p * psd)
        self.assertIsInstance(folded_psd, CallbackParam)
        self.assertTrue(folded_psd.is_psd())
        self.assertTrue(folded_psd.is_symmetric())
        self.assertItemsAlmostEqual(folded_psd.value, 2.0 * psd.value)

        folded_nsd = _fold_expr(p * nsd)
        self.assertIsInstance(folded_nsd, CallbackParam)
        self.assertTrue(folded_nsd.is_nsd())
        self.assertTrue(folded_nsd.is_symmetric())

        folded_sym = _fold_expr(p * sym)
        self.assertIsInstance(folded_sym, CallbackParam)
        self.assertTrue(folded_sym.is_symmetric())
        self.assertFalse(folded_sym.is_psd())
        self.assertFalse(folded_sym.is_nsd())

        folded_herm = _fold_expr(p * herm)
        self.assertIsInstance(folded_herm, CallbackParam)
        self.assertTrue(folded_herm.is_hermitian())
        self.assertTrue(folded_herm.is_complex())

        folded_complex = _fold_expr(p * z)
        self.assertIsInstance(folded_complex, CallbackParam)
        self.assertTrue(folded_complex.is_complex())
        self.assertFalse(folded_complex.is_imag())

        folded_imag = _fold_expr(p * im)
        self.assertIsInstance(folded_imag, CallbackParam)
        self.assertTrue(folded_imag.is_imag())

    def test_indicator_folds_inner_constraints(self) -> None:
        """indicator.args holds Constraints; fold inside them without collapsing
        the indicator itself (even when variable-free)."""
        p = cp.Parameter(nonneg=True, value=2.0)
        x = cp.Variable()

        mixed = cp.transforms.indicator([x >= 1, cp.power(p, 2) <= 10])
        folded_mixed = _fold_expr(mixed)
        self.assertIsInstance(folded_mixed, cp.transforms.indicator)
        self.assertIs(folded_mixed.args[0], mixed.args[0])
        self.assertIsInstance(folded_mixed.args[1].args[0], CallbackParam)
        self.assertAlmostEqual(float(folded_mixed.args[1].args[0].value), 4.0)

        var_free = cp.transforms.indicator([cp.power(p, 2) <= 10])
        folded_vf = _fold_expr(var_free)
        self.assertIsInstance(folded_vf, cp.transforms.indicator)
        self.assertIsInstance(folded_vf.args[0].args[0], CallbackParam)

        # Already parameter-affine indicator preserves identity.
        affine_ind = cp.transforms.indicator([p <= 10])
        self.assertIs(_fold_expr(affine_ind), affine_ind)

    def test_partial_problem_folds_inner_problem(self) -> None:
        """PartialProblem wraps an inner Problem; fold both its objective
        and its constraints without failing on the constraints list."""
        p = cp.Parameter(nonneg=True, value=2.0)
        x = cp.Variable()
        y = cp.Variable()
        inner = cp.Problem(
            cp.Minimize(-y + cp.square(p)),
            [y <= x, y <= cp.power(p, 2)],
        )
        po = partial_optimize(inner, opt_vars=[y], dont_opt_vars=[x])
        prob = cp.Problem(cp.Minimize(po), [x <= 10])
        folded_prob, _ = CallbackParamFold().apply(prob)

        inner_folded = folded_prob.objective.expr.args[0]
        self.assertIsInstance(inner_folded.objective.expr.args[1], CallbackParam)
        self.assertIsInstance(inner_folded.constraints[1].args[1], CallbackParam)
        p.value = 3.0
        self.assertAlmostEqual(float(inner_folded.objective.expr.args[1].value), 9.0)
        self.assertAlmostEqual(float(inner_folded.constraints[1].args[1].value), 9.0)

        # Already parameter-affine inner problem preserves identity.
        inner_aff = cp.Problem(cp.Minimize(-y + p), [y <= x, y <= p])
        po_aff = partial_optimize(inner_aff, opt_vars=[y], dont_opt_vars=[x])
        self.assertIs(_fold_expr(po_aff), po_aff)

    def test_constraint_label_preserved(self) -> None:
        """Rebuilding a folded constraint preserves its label."""
        p = cp.Parameter(nonneg=True, value=2.0)
        x = cp.Variable()
        con = (x >= cp.power(p, 2)).set_label("lower_bound")
        prob = cp.Problem(cp.Minimize(x), [con])
        folded_prob, _ = CallbackParamFold().apply(prob)
        self.assertEqual(folded_prob.constraints[0].label, "lower_bound")
