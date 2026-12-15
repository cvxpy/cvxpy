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
import scipy.sparse as sp

import cvxpy as cp
from cvxpy.reductions.parameter_transforms import (
    ParameterTransform,
    ParameterTransformKind,
    evaluate_parameter_transforms,
)
from cvxpy.tests.base_test import BaseTest

K = ParameterTransformKind


class TestParamTransforms(BaseTest):

    def assert_fast_path_matches_fresh_compile(self, problem, solver, gp=False) -> None:
        """The DPP fast path's problem data equals a fresh compilation's.

        ``problem`` has been compiled before and has new parameter values, so
        ``get_problem_data`` takes the fast path, which updates the compiled
        parameters through the reductions' ``parameter_transforms``. A new
        ``Problem`` with the same objective and constraints compiles from
        the current values instead, through each reduction's ``apply``.
        """
        cached, _, _ = problem.get_problem_data(solver, gp=gp)
        fresh, _, _ = cp.Problem(problem.objective, problem.constraints).get_problem_data(
            solver, gp=gp)
        for key in (cp.settings.P, cp.settings.C, cp.settings.A, cp.settings.B):
            if key not in fresh:
                continue
            expected, actual = fresh[key], cached[key]
            if sp.issparse(expected):
                expected, actual = expected.toarray(), actual.toarray()
            self.assertItemsAlmostEqual(actual, expected)

    def test_dcp_transforms(self) -> None:
        """The Gather, Real and Imag transforms reproduce a fresh compilation.

        The problem has a parameter of every structure ``CvxAttr2Constr``
        gathers (diagonal, symmetric, PSD, sparse) and every kind of complex
        parameter ``Complex2Real`` splits (dense, Hermitian, sparse,
        diagonal). After compiling once, every parameter gets a new random
        value, and the fast path's problem data must match a fresh
        compilation's.
        """
        rng = np.random.default_rng(1)
        x, y = cp.Variable((3, 3)), cp.Variable(3)
        Pd = cp.Parameter((3, 3), diag=True, value=np.diag([1., 2., 3.]))
        Ps = cp.Parameter((3, 3), symmetric=True, value=np.eye(3))
        Pp = cp.Parameter((3, 3), PSD=True, value=np.eye(3))
        Psp = cp.Parameter((3, 3), sparsity=([0, 2], [0, 1]))
        Psp.value_sparse = sp.coo_array(([2.0, 3.0], ([0, 2], [0, 1])), shape=(3, 3))
        pc = cp.Parameter(2, complex=True, value=np.array([1 + 2j, 3 - 1j]))
        H = cp.Parameter((3, 3), hermitian=True, value=np.eye(3))
        Pcs = cp.Parameter((2, 2), complex=True, sparsity=([0, 1], [1, 0]))
        Pcs.value_sparse = sp.coo_array(([1 + 1j, 2 - 1j], ([0, 1], [1, 0])), shape=(2, 2))
        Pcd = cp.Parameter((2, 2), complex=True, diag=True, value=np.diag([1j, 2 + 1j]))
        xc, Z, V = cp.Variable(2), cp.Variable((3, 3), symmetric=True), cp.Variable((2, 2))
        problem = cp.Problem(
            cp.Minimize(cp.sum_squares(x) + cp.trace(Pd @ x) + cp.sum(cp.multiply(Ps, x))
                        + cp.trace(Pp @ x) + cp.sum(Psp @ y)
                        + cp.sum_squares(xc) + cp.real(cp.conj(pc) @ xc)
                        + cp.real(cp.trace(H @ Z)) + cp.sum_squares(V)
                        + cp.real(cp.sum(cp.multiply(Pcs, V)))
                        + cp.real(cp.sum(cp.multiply(Pcd, V)))),
            [y >= -1, x <= 2, xc >= -5, Z >> 0, cp.trace(Z) == 1])
        _, chain, _ = problem.get_problem_data(cp.CLARABEL)
        self.assertEqual({t.kind for t in chain.parameter_transforms},
                         {K.GATHER, K.REAL, K.IMAG})

        A = rng.standard_normal((3, 3))
        Pd.value = np.diag(rng.standard_normal(3))
        Ps.value = A + A.T
        Pp.value = A @ A.T
        Psp.value_sparse = sp.coo_array((rng.standard_normal(2), ([0, 2], [0, 1])),
                                        shape=(3, 3))
        pc.value = rng.standard_normal(2) + 1j * rng.standard_normal(2)
        B = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        H.value = B + B.conj().T
        Pcs.value_sparse = sp.coo_array(
            (rng.standard_normal(2) + 1j * rng.standard_normal(2), ([0, 1], [1, 0])),
            shape=(2, 2))
        Pcd.value = np.diag(rng.standard_normal(2) + 1j * rng.standard_normal(2))
        self.assert_fast_path_matches_fresh_compile(problem, cp.CLARABEL)

    def test_gp_transforms(self) -> None:
        """The Log transform reproduces a fresh compilation.

        Compiles a geometric program in a vector and a matrix parameter,
        assigns new positive values, and requires the fast path's problem
        data to match a fresh compilation's.
        """
        x = cp.Variable(2, pos=True)
        a = cp.Parameter(2, pos=True, value=np.array([1.0, 2.0]))
        D = cp.Parameter((2, 2), pos=True, value=np.array([[1.0, 2.0], [3.0, 4.0]]))
        problem = cp.Problem(cp.Minimize(cp.sum(cp.multiply(a, x)) + cp.sum(D @ cp.inv_pos(x))),
                             [cp.prod(x) >= 1])
        _, chain, _ = problem.get_problem_data(cp.CLARABEL, gp=True)
        self.assertEqual({t.kind for t in chain.parameter_transforms}, {K.LOG})

        a.value = np.array([3.0, 0.5])
        D.value = np.array([[2.0, 1.0], [0.5, 5.0]])
        self.assert_fast_path_matches_fresh_compile(problem, cp.CLARABEL, gp=True)

    def test_chained_transforms_re_solve(self) -> None:
        """Re-solving after Complex2Real -> CvxAttr2Constr transforms matches a fresh solve.

        The hermitian parameter's imaginary part passes through an
        intermediate ID without a ``Parameter``; the complex sparse parameter
        is split into sparse real and imaginary parameters, which are then
        gathered.
        """
        rng = np.random.default_rng(3)
        H = cp.Parameter((3, 3), hermitian=True)
        Pcs = cp.Parameter((2, 2), complex=True, sparsity=([0, 1], [1, 0]))
        V, Z = cp.Variable((2, 2)), cp.Variable((3, 3), symmetric=True)
        problem = cp.Problem(
            cp.Minimize(cp.sum_squares(V) + cp.real(cp.sum(cp.multiply(Pcs, V)))
                        + cp.real(cp.trace(H @ Z))),
            [Z >> 0, cp.trace(Z) == 1])
        for _ in range(3):
            B = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
            H.value = B + B.conj().T
            Pcs.value_sparse = sp.coo_array(
                (rng.standard_normal(2) + 1j * rng.standard_normal(2), ([0, 1], [1, 0])),
                shape=(2, 2))
            problem.solve(solver=cp.CLARABEL)
            V_cached = V.value
            fresh = cp.Problem(problem.objective, problem.constraints)
            fresh.solve(solver=cp.CLARABEL)
            self.assertAlmostEqual(problem.value, fresh.value, places=5)
            self.assertItemsAlmostEqual(V_cached, V.value, places=5)

    def test_evaluate_intermediate_and_unset(self) -> None:
        """``evaluate_parameter_transforms`` chains through intermediate IDs and
        propagates unset values.

        ID 2 is the imaginary part of source 1 and is gathered into 3; source
        4 is unset, so its target 5 is ``None``.
        """
        transforms = [ParameterTransform(1, 2, K.IMAG),
                      ParameterTransform(2, 3, K.GATHER, np.array([2, 1])),
                      ParameterTransform(4, 5, K.LOG)]
        values = evaluate_parameter_transforms(transforms, {1: np.array([1j, 2 + 3j, -4j]),
                                                        4: None})
        self.assertItemsAlmostEqual(values[2], [1, 3, -4])
        self.assertItemsAlmostEqual(values[3], [-4, 3])
        self.assertIsNone(values[5])
