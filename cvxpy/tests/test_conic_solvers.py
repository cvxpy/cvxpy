"""
Copyright 2019, the CVXPY developers.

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

import contextlib
import math
import os
import re
import string
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
import scipy.stats as st

import cvxpy as cp
import cvxpy.tests.solver_test_helpers as sths
from cvxpy.constraints import SOC
from cvxpy.problems.problem_form import ProblemForm
from cvxpy.reductions.solvers.conic_solvers.conic_solver import ConicSolver
from cvxpy.reductions.solvers.conic_solvers.cuopt_conif import CUOPT
from cvxpy.reductions.solvers.conic_solvers.cvxopt_conif import compress_matrix
from cvxpy.reductions.solvers.conic_solvers.scs_conif import SCS
from cvxpy.reductions.solvers.defines import (
    INSTALLED_MI_SOLVERS,
    INSTALLED_SOLVERS,
)
from cvxpy.tests.base_test import BaseTest
from cvxpy.tests.solver_test_helpers import (
    StandardTestECPs,
    StandardTestInfeasibleProblems,
    StandardTestLPs,
    StandardTestMixedCPs,
    StandardTestPCPs,
    StandardTestQPs,
    StandardTestSDPs,
    StandardTestSOCPs,
)
from cvxpy.transforms.partial_optimize import partial_optimize
from cvxpy.utilities.versioning import Version


@unittest.skipUnless('ECOS' in INSTALLED_SOLVERS, 'ECOS is not installed.')
class TestECOS(BaseTest):

    def setUp(self) -> None:
        self.a = cp.Variable(name='a')
        self.b = cp.Variable(name='b')
        self.c = cp.Variable(name='c')

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')
        self.z = cp.Variable(2, name='z')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_ecos_options(self) -> None:
        """Test that all the ECOS solver options work.
        """
        # Test ecos
        # feastol, abstol, reltol, feastol_inacc,
        # abstol_inacc, and reltol_inacc for tolerance values
        # max_iters for the maximum number of iterations,
        EPS = 1e-4
        prob = cp.Problem(cp.Minimize(cp.norm(self.x, 1) + 1.0), [self.x == 0])
        for i in range(2):
            prob.solve(solver=cp.ECOS, feastol=EPS, abstol=EPS, reltol=EPS,
                       feastol_inacc=EPS, abstol_inacc=EPS, reltol_inacc=EPS,
                       max_iters=20, verbose=True, warm_start=True)
        self.assertAlmostEqual(prob.value, 1.0)
        self.assertItemsAlmostEqual(self.x.value, [0, 0])

    def test_ecos_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='ECOS')

    def test_ecos_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='ECOS')

    def test_ecos_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='ECOS')

    def test_ecos_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='ECOS')

    def test_ecos_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='ECOS')

    def test_ecos_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='ECOS')

    def test_ecos_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='ECOS')

    def test_ecos_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='ECOS')

    def test_ecos_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='ECOS')

    def test_ecos_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='ECOS')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='ECOS')

    def test_ecos_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='ECOS')

    def test_ecos_exp_soc_1(self) -> None:
        StandardTestMixedCPs.test_exp_soc_1(solver='ECOS')


@pytest.mark.parametrize("version", ["3.2.11", "3.3.0", "3.3.1"])
@pytest.mark.parametrize("indirect", [False, True])
def test_scs_linear_solver_options(version, indirect):
    with mock.patch("scs.__version__", version):
        options = SCS.parse_solver_options({"use_indirect": indirect})
    if Version(version) < Version("3.3.0"):
        assert options["use_indirect"] == indirect
        assert "linear_solver" not in options
    else:
        assert "use_indirect" not in options
        assert options["linear_solver"] == ("cpu_indirect" if indirect else "qdldl")


class TestSCS(BaseTest):

    """ Unit tests for SCS. """
    def setUp(self) -> None:
        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(2, name='y')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    # Overridden method to assume lower accuracy.
    def assertItemsAlmostEqual(self, a, b, places: int = 2) -> None:
        super(TestSCS, self).assertItemsAlmostEqual(a, b, places=places)

    # Overridden method to assume lower accuracy.
    def assertAlmostEqual(self, a, b, places: int = 2) -> None:
        super(TestSCS, self).assertAlmostEqual(a, b, places=places)

    def test_scs_retry(self) -> None:
        """Test that SCS retry doesn't trigger a crash.
        """
        n_sec = 20
        np.random.seed(315)
        mu = np.random.random(n_sec)
        random_mat = np.random.rand(n_sec, n_sec)
        C = np.dot(random_mat, random_mat.transpose())

        x = cp.Variable(n_sec)
        prob = cp.Problem(cp.Minimize(cp.QuadForm(x, C)),
                          [cp.sum(x) == 1,
                           0 <= x,
                           x <= 1,
                           x @ mu >= np.max(mu) - 1e-6])
        prob.solve(cp.SCS)
        assert prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}

    def test_scs_options(self) -> None:
        """Test that all the SCS solver options work.
        """
        # Test SCS
        # MAX_ITERS, EPS, ALPHA, UNDET_TOL, VERBOSE, and NORMALIZE.
        # If opts is missing, then the algorithm uses default settings.
        # USE_INDIRECT = True
        EPS = 1e-4
        x = cp.Variable(2, name='x')
        prob = cp.Problem(cp.Minimize(cp.norm(x, 1) + 1.0), [x == 0])
        for indirect in (False, True):
            for _ in range(2):
                prob.solve(solver=cp.SCS, max_iters=50, eps=EPS, alpha=1.2,
                           verbose=True, normalize=True, use_indirect=indirect)
            self.assertAlmostEqual(prob.value, 1.0, places=2)
            self.assertItemsAlmostEqual(x.value, [0, 0], places=2)

    def test_scs_explicit_linear_solver(self) -> None:
        with mock.patch("scs.__version__", "3.3.1"):
            self.assertEqual(SCS.parse_solver_options({"linear_solver": "auto"})[
                "linear_solver"], "auto")
            with self.assertRaisesRegex(ValueError, "Specify only one"):
                SCS.parse_solver_options({"use_indirect": True, "linear_solver": "qdldl"})

    def test_log_problem(self) -> None:
        # Log in objective.
        obj = cp.Maximize(cp.sum(cp.log(self.x)))
        constr = [self.x <= [1, math.e]]
        p = cp.Problem(obj, constr)
        result = p.solve(solver=cp.SCS)
        self.assertAlmostEqual(result, 1)
        self.assertItemsAlmostEqual(self.x.value, [1, math.e])

        # Log in constraint.
        obj = cp.Minimize(sum(self.x))
        constr = [cp.log(self.x) >= 0, self.x <= [1, 1]]
        p = cp.Problem(obj, constr)
        result = p.solve(solver=cp.SCS)
        self.assertAlmostEqual(result, 2)
        self.assertItemsAlmostEqual(self.x.value, [1, 1])

        # Index into log.
        obj = cp.Maximize(cp.log(self.x)[1])
        constr = [self.x <= [1, math.e]]
        p = cp.Problem(obj, constr)
        result = p.solve(solver=cp.SCS)

    def test_sigma_max(self) -> None:
        """Test sigma_max.
        """
        const = cp.Constant([[1, 2, 3], [4, 5, 6]])
        constr = [self.C == const]
        prob = cp.Problem(cp.Minimize(cp.norm(self.C, 2)), constr)
        result = prob.solve(solver=cp.SCS)
        self.assertAlmostEqual(result, cp.norm(const, 2).value)
        self.assertItemsAlmostEqual(self.C.value, const.value)

    def test_sdp_var(self) -> None:
        """Test sdp var.
        """
        const = cp.Constant([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        X = cp.Variable((3, 3), PSD=True)
        prob = cp.Problem(cp.Minimize(0), [X == const])
        prob.solve(solver=cp.SCS)
        self.assertEqual(prob.status, cp.INFEASIBLE)

    def test_complex_matrices(self) -> None:
        """Test complex matrices.
        """
        # Complex-valued matrix
        np.random.seed(0)
        K = np.array(np.random.rand(2, 2) + 1j * np.random.rand(2, 2))  # example matrix
        n1 = la.svdvals(K).sum()  # trace norm of K

        # Dual Problem
        X = cp.Variable((2, 2), complex=True)
        Y = cp.Variable((2, 2), complex=True)
        # X, Y >= 0 so trace is real
        objective = cp.Minimize(
            cp.real(0.5 * cp.trace(X) + 0.5 * cp.trace(Y))
        )
        constraints = [
            cp.bmat([[X, -K.conj().T], [-K, Y]]) >> 0,
            X >> 0,
            Y >> 0,
        ]
        problem = cp.Problem(objective, constraints)

        sol_scs = problem.solve(solver='SCS')
        self.assertEqual(constraints[0].dual_value.shape, (4, 4))
        self.assertEqual(constraints[1].dual_value.shape, (2, 2))
        self.assertEqual(constraints[2].dual_value.shape, (2, 2))
        self.assertAlmostEqual(sol_scs, n1)

    def test_entr(self) -> None:
        """Test a problem with entr.
        """
        for n in [5, 10, 25]:
            print(n)
            x = cp.Variable(n)
            obj = cp.Maximize(cp.sum(cp.entr(x)))
            p = cp.Problem(obj, [cp.sum(x) == 1])
            p.solve(solver=cp.SCS)
            self.assertItemsAlmostEqual(x.value, n*[1./n])

    def test_exp(self) -> None:
        """Test a problem with exp.
        """
        for n in [5, 10, 25]:
            print(n)
            x = cp.Variable(n)
            obj = cp.Minimize(cp.sum(cp.exp(x)))
            p = cp.Problem(obj, [cp.sum(x) == 1])
            p.solve(solver=cp.SCS)
            self.assertItemsAlmostEqual(x.value, n*[1./n])

    def test_log(self) -> None:
        """Test a problem with log.
        """
        for n in [5, 10, 25]:
            print(n)
            x = cp.Variable(n)
            obj = cp.Maximize(cp.sum(cp.log(x)))
            p = cp.Problem(obj, [cp.sum(x) == 1])
            p.solve(solver=cp.SCS)
            self.assertItemsAlmostEqual(x.value, n*[1./n])

    def test_solve_problem_twice(self) -> None:
        """Test a problem with log.
        """
        n = 5
        x = cp.Variable(n)
        obj = cp.Maximize(cp.sum(cp.log(x)))
        p = cp.Problem(obj, [cp.sum(x) == 1])
        p.solve(solver=cp.SCS)
        first_value = x.value
        self.assertItemsAlmostEqual(first_value, n*[1./n])

        p.solve(solver=cp.SCS)
        second_value = x.value
        self.assertItemsAlmostEqual(first_value, second_value)

    def test_warm_start(self) -> None:
        """Test warm starting.
        """
        x = cp.Variable(10)
        obj = cp.Minimize(cp.sum(cp.exp(x)))
        prob = cp.Problem(obj, [cp.sum(x) == 1])
        result = prob.solve(solver=cp.SCS)
        time = prob.solver_stats.solve_time
        result2 = prob.solve(solver=cp.SCS, warm_start=True)
        time2 = prob.solver_stats.solve_time
        self.assertAlmostEqual(result2, result, places=2)
        print(time > time2)

    def test_warm_start_diffcp(self) -> None:
        """Test warm starting in diffcvx.
        """
        try:
            import diffcp
            diffcp  # for flake8
        except ModuleNotFoundError:
            self.skipTest("diffcp not installed.")
        x = cp.Variable(10)
        obj = cp.Minimize(cp.sum(cp.exp(x)))
        prob = cp.Problem(obj, [cp.sum(x) == 1])
        result = prob.solve(solver=cp.DIFFCP)
        result2 = prob.solve(solver=cp.DIFFCP, warm_start=True)
        self.assertAlmostEqual(result2, result, places=2)

    def test_psd_constraint(self) -> None:
        """Test PSD constraint.
        """
        s = cp.Variable((2, 2))
        obj = cp.Maximize(cp.minimum(s[0, 1], 10))
        const = [s >> 0, cp.diag(s) == np.ones(2)]
        prob = cp.Problem(obj, const)
        r = prob.solve(solver=cp.SCS)
        s = s.value
        print(const[0].residual)
        print("value", r)
        print("s", s)
        print("eigs", np.linalg.eig(s + s.T)[0])
        eigs = np.linalg.eig(s + s.T)[0]
        self.assertEqual(np.all(eigs >= 0), True)

    def test_quad_obj(self) -> None:
        """Test SCS canonicalization with a quadratic objective.
        """
        x = cp.Variable(2)
        expr = cp.sum_squares(x)
        constr = [x >= 1]
        prob = cp.Problem(cp.Minimize(expr), constr)
        data = prob.get_problem_data(solver=cp.SCS)
        self.assertItemsAlmostEqual(data[0]["P"].toarray(), 2*np.eye(2))
        solution1 = prob.solve(solver=cp.SCS)

        # When use_quad_obj = False, the quadratic objective is
        # canonicalized to a SOC constraint.
        prob = cp.Problem(cp.Minimize(expr), constr)
        solver_opts = {"use_quad_obj": False}
        data = prob.get_problem_data(solver=cp.SCS, solver_opts=solver_opts)
        assert "P" not in data[0]
        solution2 = prob.solve(solver=cp.SCS, **solver_opts)

        assert np.isclose(solution1, solution2)

        # Check that there is no P for non-quadratic objectives.
        expr = cp.norm(x, 1)
        prob = cp.Problem(cp.Minimize(expr), constr)
        data = prob.get_problem_data(solver=cp.SCS)
        assert "P" not in data[0]

    def test_quad_obj_with_power(self) -> None:
        """Test a mixed quadratic/power objective.
        """
        x = cp.Variable()
        prob = cp.Problem(cp.Minimize(cp.power(x, 1.6, approx=True) + x**2), [x >= 1])
        prob.solve(solver=cp.SCS, use_quad_obj=True)
        self.assertAlmostEqual(prob.value, 2)
        self.assertAlmostEqual(x.value, 1)

        # Check problem data.
        data = prob.get_problem_data(solver=cp.SCS, solver_opts={"use_quad_obj": True})
        # Quadratic objective and SOC contraints.
        assert "P" in data[0]
        assert data[0]["dims"].soc

    def test_scs_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='SCS')

    def test_scs_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='SCS')

    def test_scs_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='SCS', eps=1e-6)

    def test_scs_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='SCS', eps=1e-6)

    def test_scs_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='SCS')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='SCS')

    def test_scs_sdp_1min(self) -> None:
        StandardTestSDPs.test_sdp_1min(solver='SCS')

    def test_scs_sdp_2(self) -> None:
        StandardTestSDPs.test_sdp_2(solver='SCS', eps=1e-5)

    def test_scs_sdp_batched(self) -> None:
        StandardTestSDPs.test_sdp_batched(solver='SCS', eps=1e-5)

    def test_scs_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='SCS', eps=1e-5)

    def test_scs_exp_soc_1(self) -> None:
        StandardTestMixedCPs.test_exp_soc_1(solver='SCS', eps=1e-5)

    def test_scs_sdp_pcp_1(self):
        StandardTestMixedCPs.test_sdp_pcp_1(solver='SCS')

    def test_scs_pcp_1(self) -> None:
        StandardTestPCPs.test_pcp_1(solver='SCS')

    def test_scs_pcp_2(self) -> None:
        StandardTestPCPs.test_pcp_2(solver='SCS')

    def test_scs_pcp_3(self) -> None:
        StandardTestPCPs.test_pcp_3(solver='SCS', eps=1e-12)

    def test_infeasible_lp_ineq_constraints(self):
        StandardTestInfeasibleProblems.test_lp_ineq_constraints(solver="SCS")

    def test_infeasible_lp_eq_constraints(self):
        StandardTestInfeasibleProblems.test_lp_eq_constraints(solver="SCS")

    def test_infeasible_soc(self):
        StandardTestInfeasibleProblems.test_soc(solver="SCS")

    def test_infeasible_power_cone_3d(self):
        StandardTestInfeasibleProblems.test_power_cone_3d(solver="SCS")

    def test_infeasible_power_cone_nd(self):
        StandardTestInfeasibleProblems.test_power_cone_nd(solver="SCS")

    def test_infeasible_exp_cone(self):
        StandardTestInfeasibleProblems.test_exp_cone(solver="SCS")

    def test_infeasible_psd_cone(self):
        StandardTestInfeasibleProblems.test_psd_cone(solver="SCS")

    def test_infeasible_soc_exp_mixed(self):
        StandardTestInfeasibleProblems.test_soc_exp_mixed(solver="SCS")


@unittest.skipUnless('CLARABEL' in INSTALLED_SOLVERS, 'CLARABEL is not installed.')
class TestClarabel(BaseTest):

    """ Unit tests for Clarabel. """
    def setUp(self) -> None:

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_clarabel_parameter_update(self) -> None:
        StandardTestQPs.test_qp_parameter_update(solver=cp.CLARABEL)


    def test_clarabel_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver=cp.CLARABEL)

    def test_clarabel_nonstandard_name(self) -> None:
        # Test that solver name with non-standard capitalization works.
        StandardTestLPs.test_lp_0(solver="Clarabel")

    def test_clarabel_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='CLARABEL')

    def test_clarabel_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='CLARABEL')

    def test_clarabel_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='CLARABEL')

    def test_clarabel_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='CLARABEL')

    def test_clarabel_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='CLARABEL')

    def test_clarabel_qp_0(self) -> None:
        StandardTestQPs.test_qp_0(solver='CLARABEL')

    def test_clarabel_qp_0_linear_obj(self) -> None:
        StandardTestQPs.test_qp_0(solver='CLARABEL', use_quad_obj=False)

    def test_clarabel_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='CLARABEL')

    def test_clarabel_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='CLARABEL')

    def test_clarabel_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='CLARABEL')

    def test_clarabel_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='CLARABEL')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='CLARABEL')

    def test_clarabel_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='CLARABEL')

    def test_clarabel_exp_soc_1(self) -> None:
        StandardTestMixedCPs.test_exp_soc_1(solver='CLARABEL')

    def test_clarabel_pcp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='CLARABEL')

    def test_clarabel_pcp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='CLARABEL')

    def test_clarabel_pcp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='CLARABEL')

    def test_clarabel_sdp_1min(self) -> None:
        StandardTestSDPs.test_sdp_1min(solver='CLARABEL')

    def test_clarabel_sdp_2(self) -> None:
        # produces a different optimizer than
        # the one expected by the standard test
        places = 3
        sth = sths.sdp_2()
        sth.solve('CLARABEL')
        sth.verify_objective(places)
        sth.check_primal_feasibility(places)
        # sth.verify_primal_values(places) # skip
        sth.check_complementarity(places)
        sth.check_dual_domains(places)

    def test_clarabel_sdp_batched(self) -> None:
        StandardTestSDPs.test_sdp_batched(solver='CLARABEL')

    def test_infeasible_lp_ineq_constraints(self):
        StandardTestInfeasibleProblems.test_lp_ineq_constraints(solver="CLARABEL")

    def test_infeasible_lp_eq_constraints(self):
        StandardTestInfeasibleProblems.test_lp_eq_constraints(solver="CLARABEL")

    def test_infeasible_soc(self):
        StandardTestInfeasibleProblems.test_soc(solver="CLARABEL")

    def test_infeasible_power_cone_3d(self):
        StandardTestInfeasibleProblems.test_power_cone_3d(solver="CLARABEL")

    def test_infeasible_power_cone_nd(self):
        StandardTestInfeasibleProblems.test_power_cone_nd(solver="CLARABEL")

    def test_infeasible_exp_cone(self):
        StandardTestInfeasibleProblems.test_exp_cone(solver="CLARABEL")

    def test_infeasible_psd_cone(self):
        StandardTestInfeasibleProblems.test_psd_cone(solver="CLARABEL")

    def test_infeasible_soc_exp_mixed(self):
        StandardTestInfeasibleProblems.test_soc_exp_mixed(solver="CLARABEL")


class TestCuClarabelFullP(BaseTest):
    """Regression test for #3544 that runs without a GPU."""

    def test_solve_via_data_sends_full_P_to_gpu(self) -> None:
        """CuClarabel reads a device-resident P as the full matrix, so it must not get triu(P).

        CPU Clarabel symmetrises whatever triangle it gets, so solving on the CPU can't show
        the bug. Instead we stub out cupy and juliacall and check the P that gets uploaded.
        """
        from cvxpy.reductions.solvers.conic_solvers.cuclarabel_conif import CUCLARABEL

        rng = np.random.default_rng(0)
        n = 4
        A = rng.standard_normal((n, n))
        P = A @ A.T + 0.1 * np.eye(n)
        x = cp.Variable(n)
        prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(P))), [x >= -1])
        data, _, _ = prob.get_problem_data(cp.CLARABEL)

        to_gpu = mock.MagicMock()
        stubs = {
            "cupy": mock.MagicMock(),
            "cupyx": mock.MagicMock(),
            "cupyx.scipy": mock.MagicMock(),
            "cupyx.scipy.sparse": mock.MagicMock(csr_matrix=to_gpu),
            "juliacall": mock.MagicMock(),
        }
        with mock.patch.dict(sys.modules, stubs):
            CUCLARABEL().solve_via_data(data, False, False, {})

        P_gpu = to_gpu.call_args_list[0].args[0]  # P is uploaded first, then A
        self.assertItemsAlmostEqual(P_gpu.toarray(), P)


class TestCuClarabelVerbose(BaseTest):
    """Regression test for #3059 that runs without a GPU."""

    def test_solve_via_data_passes_verbose_to_clarabel(self) -> None:
        """CuClarabel printed its log even with verbose=False.

        We stub out cupy and juliacall, solve with verbose off and on, and check that
        the flag reaches Julia and that the Clarabel.Settings call reads it.
        """
        from cvxpy.reductions.solvers.conic_solvers.cuclarabel_conif import CUCLARABEL

        x = cp.Variable(2)
        prob = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 1])
        data, _, _ = prob.get_problem_data(cp.CLARABEL)

        for verbose in (False, True):
            juliacall = mock.MagicMock()
            stubs = {
                "cupy": mock.MagicMock(),
                "cupyx": mock.MagicMock(),
                "cupyx.scipy": mock.MagicMock(),
                "cupyx.scipy.sparse": mock.MagicMock(),
                "juliacall": juliacall,
            }
            with mock.patch.dict(sys.modules, stubs):
                CUCLARABEL().solve_via_data(data, False, verbose, {})

            kwargs = juliacall.Main.Clarabel.Settings.call_args.kwargs
            self.assertIs(kwargs["verbose"], verbose)

    def test_solve_via_data_forwards_solver_opts(self) -> None:
        """solver_opts reach Clarabel.Settings by name; use_quad_obj does not."""
        from cvxpy.reductions.solvers.conic_solvers.cuclarabel_conif import CUCLARABEL

        x = cp.Variable(2)
        prob = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 1])
        data, _, _ = prob.get_problem_data(cp.CLARABEL)

        juliacall = mock.MagicMock()
        juliacall.Main.Symbol.side_effect = lambda name: f":{name}"
        stubs = {
            "cupy": mock.MagicMock(),
            "cupyx": mock.MagicMock(),
            "cupyx.scipy": mock.MagicMock(),
            "cupyx.scipy.sparse": mock.MagicMock(),
            "juliacall": juliacall,
        }
        opts = {"max_iter": 50, "tol_gap_abs": 1e-6, "use_quad_obj": True}
        with mock.patch.dict(sys.modules, stubs):
            CUCLARABEL().solve_via_data(data, False, False, opts)

        self.assertEqual(juliacall.Main.Clarabel.Settings.call_args.kwargs,
                         {"max_iter": 50, "tol_gap_abs": 1e-6,
                          "direct_solve_method": ":cudss", "verbose": False})


@unittest.skipUnless('CUCLARABEL' in INSTALLED_SOLVERS, 'CLARABEL is not installed.')
class TestCuClarabel(BaseTest):

    """ Unit tests for Clarabel. """
    def test_cuclarabel_max_iter(self) -> None:
        x = cp.Variable(4)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x - 1) + cp.norm1(x)), [cp.sum(x) == 2])
        prob.solve(solver=cp.CUCLARABEL, max_iter=1)
        self.assertLessEqual(prob.solver_stats.num_iters, 1)

    def test_cuclarabel_extra_stats(self) -> None:
        """The Clarabel solution is exposed, so the duality gap and residuals can be read."""
        x = cp.Variable(4)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x - 1) + cp.norm1(x)), [cp.sum(x) == 2])
        prob.solve(solver=cp.CUCLARABEL)
        solution = prob.solver_stats.extra_stats["solution"]
        self.assertEqual(solution.iterations, prob.solver_stats.num_iters)
        self.assertAlmostEqual(solution.obj_val, solution.obj_val_dual, places=3)
        self.assertLess(solution.r_prim, 1e-6)
        self.assertLess(solution.r_dual, 1e-6)

    def test_cuclarabel_qp_nondiagonal_P(self) -> None:
        """A dense (non-diagonal) P must match CLARABEL; a triu-only P on GPU does not."""
        rng = np.random.default_rng(0)
        n = 8
        A = rng.standard_normal((n, n))
        P = A @ A.T + 0.1 * np.eye(n)
        q = rng.standard_normal(n)
        x = cp.Variable(n)
        prob = cp.Problem(
            cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(P)) + q @ x), [x >= -1, x <= 1]
        )
        prob.solve(solver=cp.CLARABEL)
        x_ref, v_ref = x.value.copy(), prob.value
        prob.solve(solver=cp.CUCLARABEL)
        self.assertItemsAlmostEqual(x.value, x_ref, places=4)
        self.assertAlmostEqual(prob.value, v_ref, places=4)

    def setUp(self) -> None:

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_clarabel_parameter_update(self) -> None:
        """Test warm start.
        """
        x = cp.Variable(2)
        P = cp.Parameter(nonneg=True),
        A = cp.Parameter(4)
        b = cp.Parameter(2, nonneg=True)
        q = cp.Parameter(2)

        def update_parameters(P, A, b, q):
            P[0].value = np.random.rand()
            A.value = np.random.randn(4)
            b.value = np.random.rand(2)
            q.value = np.random.randn(2)

        prob = cp.Problem(
                cp.Minimize(P[0]*cp.square(x[0]) + cp.quad_form(x, np.ones([2, 2])) + q.T @ x),
                [A[0] * x[0] + A[1] * x[1] == b[0],
                 A[2] * x[0] + A[3] * x[1] <= b[1]]
            )

        update_parameters(P, A, b, q)
        result1 = prob.solve(solver=cp.CLARABEL, warm_start=False)
        result2 = prob.solve(solver=cp.CLARABEL, warm_start=True)
        self.assertAlmostEqual(result1, result2)

        update_parameters(P, A, b, q)
        result1 = prob.solve(solver=cp.CLARABEL, warm_start=True)
        result2 = prob.solve(solver=cp.CLARABEL, warm_start=False)
        self.assertAlmostEqual(result1, result2)

        # consecutive solves, no data update
        result1 = prob.solve(solver=cp.CLARABEL, warm_start=False)
        self.assertAlmostEqual(result1, result2)


    def test_clarabel_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver=cp.CUCLARABEL)

    def test_clarabel_nonstandard_name(self) -> None:
        # Test that solver name with non-standard capitalization works.
        StandardTestLPs.test_lp_0(solver="CuClarabel")

    def test_clarabel_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='CUCLARABEL')

    def test_clarabel_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='CUCLARABEL')

    def test_clarabel_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='CUCLARABEL')

    def test_clarabel_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='CUCLARABEL')

    def test_clarabel_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='CUCLARABEL')

    def test_clarabel_qp_0(self) -> None:
        StandardTestQPs.test_qp_0(solver='CUCLARABEL')

    def test_clarabel_qp_0_linear_obj(self) -> None:
        StandardTestQPs.test_qp_0(solver='CUCLARABEL', use_quad_obj=False)

    def test_clarabel_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='CUCLARABEL')

    def test_clarabel_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='CUCLARABEL')

    def test_clarabel_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='CUCLARABEL')

    def test_clarabel_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='CUCLARABEL')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='CUCLARABEL')

    def test_clarabel_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='CUCLARABEL')

    def test_clarabel_exp_soc_1(self) -> None:
        StandardTestMixedCPs.test_exp_soc_1(solver='CUCLARABEL')

    def test_clarabel_pcp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='CUCLARABEL')

    def test_clarabel_pcp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='CUCLARABEL')

    def test_clarabel_pcp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='CUCLARABEL')


@unittest.skipUnless('PDCS' in INSTALLED_SOLVERS, 'PDCS is not installed.')
class TestPDCS(BaseTest):

    """ Unit tests for PDCS. """
    def setUp(self) -> None:

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_pdcs_parameter_update(self) -> None:
        """Test warm start.
        """
        x = cp.Variable(2)
        P = cp.Parameter(nonneg=True),
        A = cp.Parameter(4)
        b = cp.Parameter(2, nonneg=True)
        q = cp.Parameter(2)

        def update_parameters(P, A, b, q):
            P[0].value = np.random.rand()
            A.value = np.random.randn(4)
            b.value = np.random.rand(2)
            q.value = np.random.randn(2)

        prob = cp.Problem(
                cp.Minimize(P[0]*cp.square(x[0]) + cp.quad_form(x, np.ones([2, 2])) + q.T @ x),
                [A[0] * x[0] + A[1] * x[1] == b[0],
                 A[2] * x[0] + A[3] * x[1] <= b[1]]
            )

        update_parameters(P, A, b, q)
        result1 = prob.solve(solver=cp.PDCS, warm_start=False)
        result2 = prob.solve(solver=cp.PDCS, warm_start=True)
        self.assertAlmostEqual(result1, result2)

        update_parameters(P, A, b, q)
        result1 = prob.solve(solver=cp.PDCS, warm_start=True)
        result2 = prob.solve(solver=cp.PDCS, warm_start=False)
        self.assertAlmostEqual(result1, result2)

        # consecutive solves, no data update
        result1 = prob.solve(solver=cp.PDCS, warm_start=False)
        self.assertAlmostEqual(result1, result2)

    def test_pdcs_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='PDCS')

    def test_pdcs_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='PDCS')

    def test_pdcs_exp_soc_1(self) -> None:
        print("test_pdcs_exp_soc_1")
        StandardTestMixedCPs.test_exp_soc_1(solver='PDCS')

    def test_pdcs_pcp_0(self) -> None:
        print("test_pdcs_pcp_0")
        StandardTestSOCPs.test_socp_0(solver='PDCS')

    def test_pdcs_socp_1(self) -> None:
        print("test_pdcs_socp_1")
        StandardTestSOCPs.test_socp_1(solver='PDCS')

    def test_pdcs_socp_2(self) -> None:
        print("test_pdcs_socp_2")
        StandardTestSOCPs.test_socp_2(solver='PDCS')


@unittest.skipUnless('MOREAU' in INSTALLED_SOLVERS, 'MOREAU is not installed.')
class TestMoreau(BaseTest):

    """ Unit tests for Moreau. """
    def setUp(self) -> None:

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_moreau_parameter_update(self) -> None:
        StandardTestQPs.test_qp_parameter_update(solver=cp.MOREAU)

    def test_moreau_compiled_solver_updates(self) -> None:
        x = cp.Variable()
        p, q, a, b = cp.Parameter(nonneg=True), cp.Parameter(), cp.Parameter(), cp.Parameter()
        problem = cp.Problem(cp.Minimize(p * cp.square(x) / 2 + q * x), [x >= 0, a * x <= b])
        previous = None
        for pv, qv, av, bv, max_iter, expected, reuse in (
            (2., -4., 1., 1., 200, 1., False),
            (2., -6., 1., 2., 200, 2., True),  # Only q and b change.
            (4., -6., 2., 2., 200, 1., True),  # P and A values change.
            (4., -6., 2., 2., 100, 1., False),  # Settings change.
            (4., -6., 2., 0., 100, 0., False),  # b sparsity changes.
        ):
            p.value, q.value, a.value, b.value = pv, qv, av, bv
            problem.solve(solver=cp.MOREAU, device="cpu", max_iter=max_iter)
            self.assertEqual(problem.status, cp.OPTIMAL)
            self.assertAlmostEqual(x.value, expected, places=4)
            current = problem._solver_cache[cp.MOREAU]["solver"]
            self.assertEqual(current is previous, reuse)
            previous = current

    def test_moreau_infeasible_clears_warm_start(self) -> None:
        x = cp.Variable()
        bound = cp.Parameter(value=1.)
        problem = cp.Problem(cp.Minimize(-x), [x >= 0, x <= bound])
        problem.solve(solver=cp.MOREAU, device="cpu")
        self.assertIn(cp.MOREAU, problem._solver_cache)
        bound.value = -1.
        problem.solve(solver=cp.MOREAU, device="cpu", warm_start=False)
        self.assertEqual(problem.status, cp.INFEASIBLE)
        self.assertNotIn(cp.MOREAU, problem._solver_cache)

    def test_moreau_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver=cp.MOREAU)

    def test_moreau_nonstandard_name(self) -> None:
        # Test that solver name with non-standard capitalization works.
        StandardTestLPs.test_lp_0(solver="MOREAU")

    def test_moreau_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='MOREAU')

    def test_moreau_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='MOREAU')

    def test_moreau_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='MOREAU')

    def test_moreau_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='MOREAU')

    def test_moreau_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='MOREAU')

    def test_moreau_qp_0(self) -> None:
        StandardTestQPs.test_qp_0(solver='MOREAU')

    def test_moreau_qp_0_linear_obj(self) -> None:
        StandardTestQPs.test_qp_0(solver='MOREAU', use_quad_obj=False)

    def test_moreau_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='MOREAU')

    def test_moreau_socp_1(self) -> None:
        ipm_settings = {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
        StandardTestSOCPs.test_socp_1(solver='MOREAU', ipm_settings=ipm_settings)

    def test_moreau_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='MOREAU')

    def test_moreau_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='MOREAU')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='MOREAU')

    def test_moreau_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='MOREAU')

    def test_moreau_exp_soc_1(self) -> None:
        StandardTestMixedCPs.test_exp_soc_1(solver='MOREAU')

    def test_moreau_pcp_1(self) -> None:
        ipm_settings = {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
        StandardTestPCPs.test_pcp_1(solver='MOREAU', ipm_settings=ipm_settings)

    def test_moreau_pcp_2(self) -> None:
        ipm_settings = {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
        StandardTestPCPs.test_pcp_2(solver='MOREAU', ipm_settings=ipm_settings)

    def test_moreau_variable_soc_dims(self) -> None:
        """Moreau accepts SOCs of dimension greater than three."""
        x = cp.Variable(5)
        t = cp.Variable()
        # SOC constraint: ||x|| <= t, which is a dim-6 SOC
        prob = cp.Problem(cp.Minimize(t), [cp.SOC(t, x), x == 1])
        prob.solve(solver=cp.MOREAU)
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, np.sqrt(5), places=4)

        data, _, _ = prob.get_problem_data(solver=cp.MOREAU)
        self.assertEqual([len(c.indices) for c in data['dir_cones'] if c.kind == 'soc'], [6])

    def test_moreau_sdp_1min(self) -> None:
        StandardTestSDPs.test_sdp_1min(solver=cp.MOREAU)

    def test_moreau_sdp_1max(self) -> None:
        StandardTestSDPs.test_sdp_1max(solver=cp.MOREAU)

    def test_moreau_sdp_2(self) -> None:
        # The optimizer is nonunique; check optimality and feasibility.
        sth = sths.sdp_2()
        sth.solve(cp.MOREAU)
        sth.verify_objective(3)
        sth.check_primal_feasibility(3)
        sth.check_complementarity(3)
        sth.check_dual_domains(3)

    def test_moreau_sdp_batched(self) -> None:
        StandardTestSDPs.test_sdp_batched(solver=cp.MOREAU)

    def test_moreau_quadratic_direct_cone_dual(self) -> None:
        x = cp.Variable(2)
        constraint = x >= 0
        P = np.diag([4., 0.25])
        problem = cp.Problem(cp.Minimize(cp.quad_form(x, P) / 2 - 4 * x[0] + 2 * x[1]),
                             [constraint])
        previous = None
        for warm_start in (False, True, False):
            problem.solve(solver=cp.MOREAU, device="cpu", warm_start=warm_start)
            current = problem._solver_cache[cp.MOREAU]["solver"]
            self.assertEqual(current is previous, warm_start)
            previous = current
            self.assertEqual(problem.solver_stats.num_iters == 0, warm_start)
            self.assertItemsAlmostEqual(x.value, [1, 0], places=4)
            self.assertItemsAlmostEqual(constraint.dual_value, [0, 2], places=4)

    def test_moreau_quadratic_psd_scaling(self) -> None:
        X = cp.Variable((2, 2), symmetric=True)
        target = np.array([[1., 2.], [2., 1.]])
        constraint = X >> 0
        problem = cp.Problem(
            cp.Minimize(cp.sum_squares(X) - 2 * cp.sum(cp.multiply(target, X))),
            [constraint],
        )
        previous = None
        for warm_start in (False, True, False):
            value = problem.solve(solver=cp.MOREAU, device="cpu", warm_start=warm_start)
            current = problem._solver_cache[cp.MOREAU]["solver"]
            self.assertEqual(current is previous, warm_start)
            previous = current
            self.assertEqual(problem.solver_stats.num_iters == 0, warm_start)
            self.assertAlmostEqual(value, -9., places=4)
            self.assertItemsAlmostEqual(X.value, np.full((2, 2), 1.5), places=4)
            self.assertItemsAlmostEqual(constraint.dual_value, np.array([[1, -1], [-1, 1]]),
                                        places=4)

    def test_moreau_mixed_slack_cone_order_with_direct_cone(self) -> None:
        """PSD, EXP, and POW3D remain correctly ordered beside a direct cone."""
        x = cp.Variable(nonneg=True)
        X = cp.Variable((2, 2), symmetric=True)
        e = cp.Variable(3)
        p = cp.Variable(3)
        constraints = [
            X == 0,
            e == 0,
            p == 0,
            X + np.eye(2) >> 0,
            cp.constraints.ExpCone(e[0], e[1] + 1, e[2] + 2),
            cp.constraints.PowCone3D(p[0] + 1, p[1] + 1, p[2] + 0.25, 0.4),
        ]
        prob = cp.Problem(cp.Minimize(0.5 * cp.square(x) - x), constraints)

        data, _, _ = prob.get_problem_data(solver=cp.MOREAU)
        dims = data[ConicSolver.DIMS]
        self.assertEqual(dims.psd, [2])
        self.assertEqual(dims.exp, 1)
        self.assertItemsAlmostEqual(dims.p3d, [0.4])
        self.assertIn('nonneg', [cone.kind for cone in data['dir_cones']])

        value = prob.solve(
            solver=cp.MOREAU,
            ipm_settings={"equilibrate_enable": False},
        )
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(value, -0.5, places=6)
        self.assertAlmostEqual(x.value, 1.0, places=6)

def is_mosek_available():
    """Check if MOSEK is installed and a license is available."""
    if 'MOSEK' not in INSTALLED_SOLVERS:
        return False
    try:
        x = cp.Variable()
        cp.Problem(cp.Minimize(x), [x >= 0]).solve(solver=cp.MOSEK)
        return True
    except Exception:
        return False


@unittest.skipUnless(is_mosek_available(), 'MOSEK is not installed or license is not available.')
class TestMosek(unittest.TestCase):

    def test_mosek_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='MOSEK')

    def test_mosek_lp_1(self) -> None:
        # default settings
        StandardTestLPs.test_lp_1(solver='MOSEK')
        # require a basic feasible solution
        StandardTestLPs.test_lp_1(solver='MOSEK', places=6, bfs=True)

    def test_mosek_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='MOSEK')

    def test_mosek_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='MOSEK')

    def test_mosek_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='MOSEK')

    def test_mosek_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='MOSEK')

    @pytest.mark.xfail(
        reason="MOSEK does not support native variable bounds yet "
               "(BOUNDED_VARIABLES is False); bounds are desugared to constraints.",
        strict=True,
    )
    def test_mosek_lp_bound_attr(self) -> None:
        StandardTestLPs.test_lp_bound_attr(solver='MOSEK')

    def test_mosek_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='MOSEK')

    def test_mosek_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='MOSEK')

    def test_mosek_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='MOSEK')

    def test_mosek_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='MOSEK')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='MOSEK')

    def test_mosek_sdp_1(self) -> None:
        # minimization
        StandardTestSDPs.test_sdp_1min(solver='MOSEK')
        # maximization
        StandardTestSDPs.test_sdp_1max(solver='MOSEK')

    def test_mosek_sdp_2(self) -> None:
        StandardTestSDPs.test_sdp_2(solver='MOSEK')

    def test_mosek_sdp_batched(self) -> None:
        StandardTestSDPs.test_sdp_batched(solver='MOSEK')

    def test_mosek_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='MOSEK')

    def test_mosek_exp_soc_1(self) -> None:
        StandardTestMixedCPs.test_exp_soc_1(solver='MOSEK')

    def test_mosek_pcp_1(self) -> None:
        StandardTestPCPs.test_pcp_1(solver='MOSEK', places=2)

    def test_mosek_pcp_2(self) -> None:
        StandardTestPCPs.test_pcp_2(solver='MOSEK')

    def test_mosek_pcp_3(self) -> None:
        StandardTestPCPs.test_pcp_3(solver='MOSEK')

    def test_mosek_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver='MOSEK')

    def test_mosek_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver='MOSEK')

    def test_mosek_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver='MOSEK')

    def test_mosek_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver='MOSEK')

    def test_mosek_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver='MOSEK')

    def test_mosek_mi_socp_1(self) -> None:
        StandardTestSOCPs.test_mi_socp_1(solver='MOSEK', places=3)

    def test_mosek_mi_socp_2(self) -> None:
        StandardTestSOCPs.test_mi_socp_2(solver='MOSEK')

    def test_mosek_mi_pcp_0(self) -> None:
        StandardTestPCPs.test_mi_pcp_0(solver='MOSEK')

    def test_mosek_params(self) -> None:
        import mosek
        n = 10
        m = 4
        np.random.seed(0)
        A = np.random.randn(m, n)
        x = np.random.randn(n)
        y = A.dot(x)

        # Solve a simple basis pursuit problem for testing purposes.
        z = cp.Variable(n)
        objective = cp.Minimize(cp.norm1(z))
        constraints = [A @ z == y]
        problem = cp.Problem(objective, constraints)

        invalid_mosek_params = {
            "MSK_IPAR_NUM_THREADS": "11.3"
        }
        with self.assertRaises(mosek.Error):
            problem.solve(solver=cp.MOSEK, mosek_params=invalid_mosek_params)

        with self.assertRaises(ValueError):
            problem.solve(solver=cp.MOSEK, invalid_kwarg=None)

        mosek_params = {
            mosek.dparam.basis_tol_x: 1e-8,
            "MSK_IPAR_INTPNT_MAX_ITERATIONS": 20,
            "MSK_IPAR_NUM_THREADS": "17",
            "MSK_IPAR_PRESOLVE_USE": "MSK_PRESOLVE_MODE_OFF",
            "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-9,
            "MSK_DPAR_INTPNT_CO_TOL_PFEAS": "1e-9"
        }
        with pytest.warns():
            problem.solve(solver=cp.MOSEK, mosek_params=mosek_params)

    def test_mosek_simplex(self) -> None:
        n = 10
        m = 4
        np.random.seed(0)
        A = np.random.randn(m, n)
        x = np.random.randn(n)
        y = A.dot(x)

        # Solve a simple basis pursuit problem for testing purposes.
        z = cp.Variable(n)
        objective = cp.Minimize(cp.norm1(z))
        constraints = [A @ z == y]
        problem = cp.Problem(objective, constraints)
        problem.solve(
            solver=cp.MOSEK,
            mosek_params={"MSK_IPAR_OPTIMIZER": "MSK_OPTIMIZER_DUAL_SIMPLEX"}
        )

    def test_mosek_iis(self) -> None:
        """Test IIS feature in Mosek."""
        # Simple infeasible problem.
        n = 2
        x = cp.Variable(n)
        objective = cp.Minimize(cp.sum(x))
        constraints = [x[0] >= 1, x[0] <= -1, x[1] >= 3]
        problem = cp.Problem(objective, constraints)
        problem.solve(solver=cp.MOSEK)
        iis = problem.solver_stats.extra_stats["IIS"]
        assert iis[constraints[0].id] > 0
        assert iis[constraints[1].id] > 0
        assert iis[constraints[2].id] == 0

        # More complicated infeasible problem.
        n = 3
        m = 2
        X = cp.Variable((m, n))
        y = cp.Variable()
        objective = cp.Minimize(cp.sum(X))
        constraints = [y == 2, X >= 3, X[0, 0] + y <= -5]
        problem = cp.Problem(objective, constraints)
        problem.solve(solver=cp.MOSEK)
        iis = problem.solver_stats.extra_stats["IIS"]
        assert abs(iis[constraints[0].id]) > 0
        dual1 = np.reshape(iis[constraints[1].id], X.shape, order="C")
        assert dual1[0, 0] > 0
        assert dual1[0, 1] == 0
        assert np.all(dual1[1, :] == 0)
        assert iis[constraints[2].id] > 0

    def test_mosek_sdp_power(self) -> None:
        """Test the problem in issue #2128"""
        StandardTestMixedCPs.test_sdp_pcp_1(solver='MOSEK')


    def test_power_portfolio(self) -> None:
        """Test the portfolio problem in issue #2042"""
        T, N = 200, 10

        rs = np.random.RandomState(123)
        mean = np.zeros(N) + 1/1000
        cov = rs.rand(N, N) * 1.5 - 0.5
        cov = cov @ cov.T/1000 + np.diag(rs.rand(N) * 0.7 + 0.3)/1000

        Y = st.multivariate_normal.rvs(
            mean=mean,
            cov=cov,
            size=T,
            random_state=rs
        )

        w = cp.Variable((N, 1))
        t = cp.Variable((1, 1))
        z = cp.Variable((1, 1))
        omega = cp.Variable((T, 1))
        psi = cp.Variable((T, 1))
        nu = cp.Variable((T, 1))
        epsilon = cp.Variable((T, 1))
        k = cp.Variable((1, 1))
        b = np.ones((1, N))/N

        X = Y @ w

        h = 0.2
        ones = np.ones((T, 1))
        constraints = [
            cp.constraints.power.PowCone3D(z * (1+h)/(2*h) * ones, psi * (1+h)/h, epsilon, 1/(1+h)),
            cp.constraints.power.PowCone3D(omega/(1-h), nu/h, -z/(2*h) * ones, (1-h)),
            -X - t + epsilon + omega <= 0,
            w >= 0,
            z >= 0,
            ]

        obj = t + z + cp.sum(psi + nu)

        constraints += [cp.sum(w) == k,
                        k >= 0,
                        b @ cp.log(w) >= 1,
                        ]
        objective = cp.Minimize(obj)
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.MOSEK)
        assert prob.status is cp.OPTIMAL

    def test_mosek_accept_unknown(self) -> None:
        mosek_param = {
            "MSK_IPAR_INTPNT_MAX_ITERATIONS": 0
        }
        sth = sths.lp_5()
        sth.solve(solver=cp.MOSEK, accept_unknown=True, mosek_params=mosek_param)
        assert sth.prob.status in {cp.OPTIMAL_INACCURATE, cp.OPTIMAL}

        with pytest.raises(cp.error.SolverError, match="Solver 'MOSEK' failed"):
            sth.solve(solver=cp.MOSEK, mosek_params=mosek_param)

    def test_mosek_number_iters(self) -> None:
        sth = sths.lp_5()
        sth.solve(solver=cp.MOSEK)
        assert sth.prob.solver_stats.num_iters >= 0
        assert sth.prob.solver_stats.extra_stats["mio_intpnt_iter"] == 0
        assert sth.prob.solver_stats.extra_stats["mio_simplex_iter"] == 0

    def test_eps_keyword(self) -> None:
        """Test that the eps keyword is accepted"""
        x = cp.Variable()
        prob = cp.Problem(cp.Minimize(x), [x >= 0])
        # This should not raise an exception
        prob.solve(solver=cp.MOSEK, eps=1e-8, mosek_params={'MSK_DPAR_INTPNT_CO_TOL_DFEAS': 1e-6})
        assert prob.status is cp.OPTIMAL

        # This exception being raised shows that the eps value is being passed to MOSEK
        import mosek
        with pytest.raises(mosek.Error, match="The parameter value 0.1 is too large"):
            prob.solve(solver=cp.MOSEK,
                       eps=1e-1,
                       mosek_params={'MSK_DPAR_INTPNT_CO_TOL_DFEAS': 1e-6})


        # If parameters are defined explicitly, eps will not overwrite -> no exception
        from cvxpy.reductions.solvers.conic_solvers.mosek_conif import MOSEK
        all_params = MOSEK.tolerance_params()
        prob.solve(solver=cp.MOSEK, eps=1e-1, mosek_params={p: 1e-6 for p in all_params})
        assert prob.status is cp.OPTIMAL

        # Fails when used with enums
        with pytest.raises(AssertionError, match="not compatible"):
            prob.solve(solver=cp.MOSEK,
                       eps=1e-1,
                       mosek_params={mosek.dparam.intpnt_co_tol_dfeas: 1e-6})


@unittest.skipUnless('CVXOPT' in INSTALLED_SOLVERS, 'CVXOPT is not installed.')
class TestCVXOPT(BaseTest):

    def setUp(self) -> None:
        self.a = cp.Variable(name='a')
        self.b = cp.Variable(name='b')
        self.c = cp.Variable(name='c')

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')
        self.z = cp.Variable(2, name='z')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_cvxopt_options(self) -> None:
        """Test that all the CVXOPT solver options work.
        """
        # 'maxiters'
        # maximum number of iterations (default: 100).
        # 'abstol'
        # absolute accuracy (default: 1e-7).
        # 'reltol'
        # relative accuracy (default: 1e-6).
        # 'feastol'
        # tolerance for feasibility conditions (default: 1e-7).
        # 'refinement'
        # number of iterative refinement steps when solving KKT equations
        # (default: 0 if the problem has no second-order cone
        #  or matrix inequality constraints; 1 otherwise).
        EPS = 1e-7
        prob = cp.Problem(cp.Minimize(cp.norm(self.x, 1) + 1.0), [self.x == 0])
        prob.solve(solver=cp.CVXOPT, feastol=EPS, abstol=EPS, reltol=EPS,
                   max_iters=20, verbose=True, kktsolver='chol', refinement=2)
        self.assertAlmostEqual(prob.value, 1.0)
        self.assertItemsAlmostEqual(self.x.value, [0, 0])

        msg = 'This setup-factor function was called.'

        def setup_dummy_factor(c, G, h, dims, A, b):
            # see cvxpy/reductions/solvers/kktsolver.py for an actual implementation
            # of a setup-factor function.
            raise NotImplementedError(msg)

        with self.assertRaises(NotImplementedError) as nix:
            prob.solve(solver='CVXOPT', kktsolver=setup_dummy_factor)
        self.assertEqual(msg, str(nix.exception))

    def test_cvxopt_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='CVXOPT')

    def test_cvxopt_solver_stats(self) -> None:
        problem = cp.Problem(cp.Minimize(cp.norm(self.x)), [self.x >= 1])
        problem.solve(solver=cp.CVXOPT)

        stats = problem.solver_stats
        self.assertEqual(stats.solver_name, cp.CVXOPT)
        self.assertIsNotNone(stats.num_iters)
        self.assertGreater(stats.num_iters, 0)
        self.assertEqual(stats.num_iters, stats.extra_stats["iterations"])
        self.assertEqual(stats.extra_stats["status"], "optimal")
        self.assertIn("gap", stats.extra_stats)
        self.assertIn("primal infeasibility", stats.extra_stats)
        self.assertAlmostEqual(stats.extra_stats["primal objective"], problem.value, places=5)

    def test_cvxopt_infeasible_solver_stats(self) -> None:
        problem = cp.Problem(cp.Minimize(cp.sum(self.x)), [self.x >= 1, self.x <= 0])
        problem.solve(solver=cp.CVXOPT, kktsolver="robust")

        self.assertEqual(problem.status, cp.INFEASIBLE)
        stats = problem.solver_stats
        self.assertIsNotNone(stats.num_iters)
        self.assertEqual(stats.num_iters, stats.extra_stats["iterations"])
        self.assertEqual(stats.extra_stats["status"], "primal infeasible")
        self.assertIn("residual as primal infeasibility certificate", stats.extra_stats)

    def test_cvxopt_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='CVXOPT')

    def test_cvxopt_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='CVXOPT')

    def test_cvxopt_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='CVXOPT')

    def test_cvxopt_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='CVXOPT')

    def test_cvxopt_lp_5(self) -> None:
        from cvxpy.reductions.solvers.kktsolver import setup_ldl_factor
        StandardTestLPs.test_lp_5(solver='CVXOPT', kktsolver=setup_ldl_factor)
        StandardTestLPs.test_lp_5(solver='CVXOPT', kktsolver='chol')

    def test_cvxopt_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='CVXOPT')

    def test_cvxopt_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='CVXOPT')

    def test_cvxopt_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='CVXOPT')

    def test_cvxopt_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='CVXOPT')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='CVXOPT')

    def test_cvxopt_sdp_1(self) -> None:
        # minimization
        StandardTestSDPs.test_sdp_1min(solver='CVXOPT')
        # maximization
        StandardTestSDPs.test_sdp_1max(solver='CVXOPT')

    def test_cvxopt_sdp_2(self) -> None:
        StandardTestSDPs.test_sdp_2(solver='CVXOPT')

    def test_cvxopt_presolve_utility(self) -> None:
        A = sp.csr_matrix(
            [
                [1.0, 2.0, 0.0],
                [2.0, 4.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 0.0, 2.0],
                [2.0, 0.0, 2.0],
            ]
        )
        b = np.array([3.0, 6.0, 0.0, 2.0, 3.0, 4.0])

        A_compr, b_compr, P, rows_kept = compress_matrix(A, b)
        assert rows_kept == [0, 3, 4]

        np.testing.assert_allclose(A_compr.toarray(), A[[0, 3, 4], :].toarray())
        np.testing.assert_allclose(b_compr, b[[0, 3, 4]])
        np.testing.assert_allclose((P @ A_compr).toarray(), A.toarray())
        np.testing.assert_allclose(P @ b_compr, b)

        A_empty = sp.csr_matrix([[0.0, 0.0], [1.0, 0.0]])
        b_empty = np.array([0.0, 1.0])
        A_compr, b_compr, P, _ = compress_matrix(A_empty, b_empty)
        np.testing.assert_allclose(A_compr.toarray(), [[1.0, 0.0]])
        np.testing.assert_allclose(b_compr, [1.0])
        np.testing.assert_allclose((P @ A_compr).toarray(), [[0.0, 0.0], [1.0, 0.0]])

        # x <= 1 and -x <= -1 are opposite half-spaces, so neither row is redundant.
        A = sp.csr_matrix([[1.0, 0.0], [-1.0, 0.0]])
        b = np.array([1.0, -1.0])
        A_compr, b_compr, _, _ = compress_matrix(A, b)
        np.testing.assert_allclose(A_compr.toarray(), A.toarray())
        np.testing.assert_allclose(b_compr, b)
        return

    def test_cvxopt_presolve_opposite_inequalities(self) -> None:
        """Presolve must not drop a row that is a negative multiple of another.

        The redundant equalities trigger inequality compression, which used
        to merge z >= 1 (stored as -z <= -1) into z <= 1, making the problem
        appear unbounded.
        """
        x, y, z = cp.Variable(), cp.Variable(), cp.Variable()
        prob = cp.Problem(cp.Minimize(z),
                          [x + y == 1, 2 * x + 2 * y == 2, z <= 1, z >= 1, x >= 0, y >= 0])
        prob.solve(solver='CVXOPT')
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, 1.0)

    def test_cvxopt_presolve_merged_inequality_duals(self) -> None:
        """Duals of inequalities merged by presolve must satisfy stationarity.

        The redundant equalities trigger inequality compression. The dual of
        a merged row used to be copied to every duplicate, double counting it.
        """
        x, y, z = cp.Variable(), cp.Variable(), cp.Variable()
        c1, c2 = z >= 1, z >= 1
        prob = cp.Problem(cp.Minimize(z),
                          [x + y == 1, 2 * x + 2 * y == 2, c1, c2, x >= 0, y >= 0])
        prob.solve(solver='CVXOPT')
        self.assertAlmostEqual(prob.value, 1.0)
        # Stationarity in z: 1 - c1.dual - c2.dual == 0.
        self.assertAlmostEqual(c1.dual_value + c2.dual_value, 1.0)

        # Scaled duplicate: 2z <= 2 merges into z <= 1 with ratio 2.
        x, y, z = cp.Variable(), cp.Variable(), cp.Variable()
        c1, c2 = z <= 1, 2 * z <= 2
        prob = cp.Problem(cp.Maximize(z),
                          [x + y == 1, 2 * x + 2 * y == 2, c1, c2, x >= 0, y >= 0])
        prob.solve(solver='CVXOPT')
        self.assertAlmostEqual(prob.value, 1.0)
        # Stationarity in z: 1 - c1.dual - 2 * c2.dual == 0.
        self.assertAlmostEqual(c1.dual_value + 2 * c2.dual_value, 1.0)

    def test_cvxopt_error_message(self) -> None:
        """An error raised by CVXOPT itself (e.g. rank-deficient constraints) must show
        up in the SolverError instead of the generic failure message.
        """
        import cvxopt

        options = cvxopt.solvers.options.copy()
        # One inequality and no equalities in two variables: Rank([G; A]) < n.
        prob = cp.Problem(cp.Maximize(cp.sum(self.x)), [cp.sum(self.x) <= 10])
        with pytest.raises(cp.error.SolverError, match=r"Rank\(A\) < p") as exc_info:
            prob.solve(solver=cp.CVXOPT, max_iters=50)
        assert isinstance(exc_info.value.__cause__, ValueError)
        # The options set for this solve (e.g. max_iters) must be restored.
        assert cvxopt.solvers.options == options


@unittest.skipUnless('SDPA' in INSTALLED_SOLVERS, 'SDPA is not installed.')
class TestSDPA(BaseTest):

    def test_sdpa_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='SDPA')

    def test_sdpa_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='SDPA')

    def test_sdpa_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='SDPA')

    def test_sdpa_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='SDPA')

    def test_sdpa_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='SDPA')

    def test_sdpa_lp_5(self) -> None:
        # this also tests the ability to pass solver options
        StandardTestLPs.test_lp_5(solver='SDPA',
                                  betaBar=0.1, gammaStar=0.8, epsilonDash=8.0E-6)

    def test_sdpa_lp_7(self) -> None:
        StandardTestLPs.test_lp_7(solver='SDPA')

    def test_sdpa_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='SDPA')

    def test_sdpa_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='SDPA')

    def test_sdpa_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='SDPA')

    def test_sdpa_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='SDPA')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='SDPA')

    def test_sdpa_sdp_1(self) -> None:
        # minimization
        StandardTestSDPs.test_sdp_1min(solver='SDPA')
        # maximization
        StandardTestSDPs.test_sdp_1max(solver='SDPA')

    def test_sdpa_sdp_2(self) -> None:
        StandardTestSDPs.test_sdp_2(solver='SDPA')


def fflush() -> None:
    """
    C code in some solvers uses libc buffering; if we want to capture log output from
    those solvers to use in tests, we must flush the libc buffers before trying to read
    the log contents from python.
    https://github.com/pytest-dev/pytest/issues/8753
    """
    import ctypes
    libc = ctypes.CDLL(None)
    libc.fflush(None)


# We can't inherit from unittest.TestCase since we access some advanced pytest features.
# As a result, we use the pytest skipif decorator instead of unittest.skipUnless.
@pytest.mark.skipif(('CBC' not in INSTALLED_SOLVERS) or sys.platform.startswith("win"),
                    reason='CBC is not installed or tests are being run on Windows.')
class TestCBC:

    def _cylp_checks_isProvenInfeasible():
        try:
            # https://github.com/coin-or/CyLP/pull/150
            from cylp.cy.CyCbcModel import problemStatus
            return problemStatus[0] == 'search completed'
        except ImportError:
            return False

    def test_cbc_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='CBC', duals=False)

    def test_cbc_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='CBC', duals=False)

    def test_cbc_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='CBC', duals=False)

    def test_cbc_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='CBC')

    def test_cbc_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='CBC')

    def test_cbc_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='CBC', duals=False)

    def test_cbc_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver='CBC')

    def test_cbc_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver='CBC')

    def test_cbc_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver='CBC')

    def test_cbc_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver='CBC')

    @pytest.mark.skipif(not _cylp_checks_isProvenInfeasible(),
                        reason='CyLP <= 0.91.4 has no working integer infeasibility detection')
    def test_cbc_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver='CBC')

    @pytest.mark.parametrize(
        "opts",
        [
            pytest.param(opts, id=next(iter(opts.keys())))
            for opts in [
                {"dualTolerance": 1.0},
                {"primalTolerance": 1.0},
                {"maxNumIteration": 1},
                {"scaling": 0},
                # {"automaticScaling": True},  # Doesn't work
                # {"infeasibilityCost": 0.000001},  # Doesn't work
                {"optimizationDirection": "max"},
                {"presolve": "off"},
            ]
        ]
    )
    def test_cbc_lp_options(self, opts: dict, capfd: pytest.LogCaptureFixture) -> None:
        """
        Validate that cylp is actually using each option.

        Tentative approach: run model with verbose output with or without the specified
        option; verbose output should be different each way.
        """
        # start by making sure capture buffer is empty to ensure valid results
        fflush()
        capfd.readouterr()
        # run the solver with verbose logging without this option and capture output
        sth = sths.lp_4()
        sth.solve(solver='CBC', logLevel=2)
        fflush()
        base = capfd.readouterr()
        # run the solver with verbose logging *with* the option under test
        try:
            sth.solve(solver='CBC', logLevel=2, **opts)
        except Exception:
            # if setting the option caused the case to fail, that's a pass
            pass
        else:
            # if the case still passes, we at least look for change in the log outputs
            fflush()
            with_opt = capfd.readouterr()
            assert base != with_opt

    def test_cbc_lp_logging(self, capfd: pytest.LogCaptureFixture) -> None:
        """Validate that logLevel parameter is passed to solver"""
        # start by making sure capture buffer is empty to ensure valid results
        fflush()
        capfd.readouterr()

        # for linear problems
        StandardTestLPs.test_lp_0(solver='CBC', duals=False, logLevel=0)
        fflush()
        quiet_output = capfd.readouterr()
        StandardTestLPs.test_lp_0(solver='CBC', duals=False, logLevel=5)
        fflush()
        verbose_output = capfd.readouterr()
        assert len(verbose_output.out) > len(quiet_output.out)

        # for mixed integer problems
        StandardTestLPs.test_mi_lp_0(solver='CBC', logLevel=0)
        fflush()
        quiet_output = capfd.readouterr()
        StandardTestLPs.test_mi_lp_0(solver='CBC', logLevel=5)
        fflush()
        verbose_output = capfd.readouterr()
        assert len(verbose_output.out) > len(quiet_output.out)

    def test_cbc_lp_bound_attr(self) -> None:
        StandardTestLPs.test_lp_bound_attr(solver='CBC', duals=False)


@unittest.skipUnless('GLPK' in INSTALLED_SOLVERS, 'GLPK is not installed.')
class TestGLPK(unittest.TestCase):

    def test_glpk_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='GLPK')

    def test_glpk_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='GLPK')

    def test_glpk_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='GLPK')

    def test_glpk_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='GLPK')

    def test_glpk_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='GLPK')

    def test_glpk_lk_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='GLPK')

    def test_glpk_lp_6(self) -> None:
        StandardTestLPs.test_lp_6(solver='GLPK')

    def test_glpk_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver='GLPK_MI')

    def test_glpk_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver='GLPK_MI')

    def test_glpk_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver='GLPK_MI')

    def test_glpk_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver='GLPK_MI')

    def test_glpk_mi_lp_4(self) -> None:
        StandardTestLPs.test_mi_lp_4(solver='GLPK_MI')

    def test_glpk_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver='GLPK_MI')

    def test_glpk_options(self) -> None:
        sth = sths.lp_1()
        import cvxopt
        assert "tm_lim" not in cvxopt.glpk.options
        sth.solve(solver='GLPK', tm_lim=100)
        assert "tm_lim" not in cvxopt.glpk.options
        sth.verify_objective(places=4)
        sth.check_primal_feasibility(places=4)
        sth.check_complementarity(places=4)
        sth.check_dual_domains(places=4)

    def test_glpk_mi_fresh_interpreter(self) -> None:
        # GLPK_MI must import cvxopt.glpk itself: availability checks no longer import it, and
        # an earlier GLPK solve in this process would hide a missing import.
        code = ("import cvxpy as cp; x = cp.Variable(integer=True); "
                "cp.Problem(cp.Minimize(x), [x >= 0.5]).solve(solver=cp.GLPK_MI); "
                "assert abs(x.value - 1) < 1e-6")
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_glpk_mi_options(self) -> None:
        sth = sths.mi_lp_1()
        import cvxopt
        assert "tm_lim" not in cvxopt.glpk.options
        sth.solve(solver='GLPK_MI', tm_lim=100, verbose=True)
        assert "tm_lim" not in cvxopt.glpk.options
        sth.verify_objective(places=4)
        sth.verify_primal_values(places=4)


@pytest.mark.ortools
@unittest.skipUnless('GLOP' in INSTALLED_SOLVERS, 'GLOP is not installed.')
class TestGLOP(unittest.TestCase):

    def test_glop_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='GLOP')

    def test_glop_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='GLOP')

    def test_glop_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='GLOP')

    def test_glop_lp_3_no_preprocessing(self) -> None:
        from ortools.glop import parameters_pb2
        params = parameters_pb2.GlopParameters()
        params.use_preprocessing = False
        StandardTestLPs.test_lp_3(solver='GLOP', parameters_proto=params)

    # With preprocessing enabled, Glop internally detects
    # INFEASIBLE_OR_UNBOUNDED. This status is translated to
    # MPSOLVER_INFEASIBLE. See
    # https://github.com/google/or-tools/blob/b37d9c786b69128f3505f15beca09e89bf078a89/ortools/linear_solver/glop_utils.cc#L25-L38.
    @unittest.skip('Known limitation of the GLOP interface.')
    def test_glop_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='GLOP')

    def test_glop_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='GLOP')

    def test_glop_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='GLOP')

    def test_glop_lp_6_no_preprocessing(self) -> None:
        from ortools.glop import parameters_pb2
        params = parameters_pb2.GlopParameters()
        params.use_preprocessing = False
        StandardTestLPs.test_lp_6(solver='GLOP', parameters_proto=params)

    # Same issue as with test_glop_lp_3.
    @unittest.skip('Known limitation of the GLOP interface.')
    def test_glop_lp_6(self) -> None:
        StandardTestLPs.test_lp_6(solver='GLOP')

    def test_glop_bad_parameters(self) -> None:
        x = cp.Variable(1)
        prob = cp.Problem(cp.Maximize(x), [x <= 1])
        with self.assertRaises(cp.error.SolverError):
            prob.solve(solver='GLOP', parameters_proto="not a proto")

    def test_glop_time_limit(self) -> None:
        sth = sths.lp_1()
        # Checks that the option doesn't error. A better test would be to solve
        # a large instance and check that the time limit is hit.
        sth.solve(solver='GLOP', time_limit_sec=1.0)

    def test_glop_lp_bound_attr(self) -> None:
        StandardTestLPs.test_lp_bound_attr(solver='GLOP', duals=False)


@pytest.mark.ortools
@unittest.skipUnless('PDLP' in INSTALLED_SOLVERS, 'PDLP is not installed.')
class TestPDLP(unittest.TestCase):

    def test_pdlp_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='PDLP')

    def test_pdlp_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='PDLP')

    def test_pdlp_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='PDLP')

    def test_pdlp_lp_3(self) -> None:
        sth = sths.lp_3()
        with self.assertWarns(Warning):
            sth.prob.solve(solver='PDLP')
            self.assertEqual(sth.prob.status, cp.settings.INFEASIBLE_OR_UNBOUNDED)

    # We get the precise status when presolve is disabled.
    def test_pdlp_lp_3_no_presolve(self) -> None:
        from ortools.pdlp import solvers_pb2
        params = solvers_pb2.PrimalDualHybridGradientParams()
        params.presolve_options.use_glop = False
        StandardTestLPs.test_lp_3(solver='PDLP', parameters_proto=params)

    def test_pdlp_lp_4(self) -> None:
        sth = sths.lp_4()
        with self.assertWarns(Warning):
            sth.prob.solve(solver='PDLP')
            self.assertEqual(sth.prob.status, cp.settings.INFEASIBLE_OR_UNBOUNDED)

    def test_pdlp_lp_4_no_presolve(self) -> None:
        from ortools.pdlp import solvers_pb2
        params = solvers_pb2.PrimalDualHybridGradientParams()
        params.presolve_options.use_glop = False
        StandardTestLPs.test_lp_4(solver='PDLP', parameters_proto=params)

    def test_pdlp_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='PDLP')

    def test_pdlp_lp_6(self) -> None:
        sth = sths.lp_6()
        with self.assertWarns(Warning):
            sth.prob.solve(solver='PDLP')
            self.assertEqual(sth.prob.status, cp.settings.INFEASIBLE_OR_UNBOUNDED)

    def test_pdlp_lp_6_no_presolve(self) -> None:
        from ortools.pdlp import solvers_pb2
        params = solvers_pb2.PrimalDualHybridGradientParams()
        params.presolve_options.use_glop = False
        StandardTestLPs.test_lp_6(solver='PDLP', parameters_proto=params)

    def test_pdlp_bad_parameters(self) -> None:
        x = cp.Variable(1)
        prob = cp.Problem(cp.Maximize(x), [x <= 1])
        with self.assertRaises(cp.error.SolverError):
            prob.solve(solver='PDLP', parameters_proto="not a proto")

    def test_pdlp_time_limit(self) -> None:
        sth = sths.lp_1()
        # Checks that the option doesn't error. A better test would be to solve
        # a large instance and check that the time limit is hit.
        sth.solve(solver='PDLP', time_limit_sec=1.0)


@unittest.skipUnless('QOCO' in INSTALLED_SOLVERS, 'QOCO is not installed.')
class TestQOCO(BaseTest):
    """ Unit tests for QOCO. """
    def setUp(self) -> None:
        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')
        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')
    def test_qoco_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='QOCO')
    def test_qoco_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='QOCO')
    def test_qoco_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='QOCO')

    # lp 3 and 4 are skipped since QOCO cannot detect infeasibility or unboundedness.
    def test_qoco_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='QOCO')
    def test_qoco_qp_0(self) -> None:
        StandardTestQPs.test_qp_0(solver='QOCO')
    def test_qoco_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='QOCO')
    def test_qoco_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='QOCO', reltol=1e-8)
    def test_qoco_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='QOCO')
    def test_qoco_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='QOCO')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='QOCO')


@unittest.skipUnless('CPLEX' in INSTALLED_SOLVERS, 'CPLEX is not installed.')
class TestCPLEX(BaseTest):
    """ Unit tests for solver specific behavior. """

    def setUp(self) -> None:
        self.a = cp.Variable(name='a')
        self.b = cp.Variable(name='b')
        self.c = cp.Variable(name='c')

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')
        self.z = cp.Variable(2, name='z')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_cplex_warm_start(self) -> None:
        """Make sure that warm starting CPLEX behaves as expected
           Note: This only checks output, not whether or not CPLEX is warm starting internally
        """
        if cp.CPLEX in INSTALLED_SOLVERS:

            A = cp.Parameter((2, 2))
            b = cp.Parameter(2)
            h = cp.Parameter(2)
            c = cp.Parameter(2)

            A.value = np.array([[1, 0], [0, 0]])
            b.value = np.array([1, 0])
            h.value = np.array([2, 2])
            c.value = np.array([1, 1])

            objective = cp.Maximize(c[0] * self.x[0] + c[1] * self.x[1])
            constraints = [self.x[0] <= h[0],
                           self.x[1] <= h[1],
                           A @ self.x == b]
            prob = cp.Problem(objective, constraints)
            result = prob.solve(solver=cp.CPLEX, warm_start=True)
            self.assertEqual(result, 3)
            self.assertItemsAlmostEqual(self.x.value, [1, 2])

            # Change A and b from the original values
            A.value = np.array([[0, 0], [0, 1]])   # <----- Changed
            b.value = np.array([0, 1])              # <----- Changed
            h.value = np.array([2, 2])
            c.value = np.array([1, 1])

            # Without setting update_eq_constrs = False,
            # the results should change to the correct answer
            result = prob.solve(solver=cp.CPLEX, warm_start=True)
            self.assertEqual(result, 3)
            self.assertItemsAlmostEqual(self.x.value, [2, 1])

            # Change h from the original values
            A.value = np.array([[1, 0], [0, 0]])
            b.value = np.array([1, 0])
            h.value = np.array([1, 1])              # <----- Changed
            c.value = np.array([1, 1])

            # Without setting update_ineq_constrs = False,
            # the results should change to the correct answer
            result = prob.solve(solver=cp.CPLEX, warm_start=True)
            self.assertEqual(result, 2)
            self.assertItemsAlmostEqual(self.x.value, [1, 1])

            # Change c from the original values
            A.value = np.array([[1, 0], [0, 0]])
            b.value = np.array([1, 0])
            h.value = np.array([2, 2])
            c.value = np.array([2, 1])              # <----- Changed

            # Without setting update_objective = False,
            # the results should change to the correct answer
            result = prob.solve(solver=cp.CPLEX, warm_start=True)
            self.assertEqual(result, 4)
            self.assertItemsAlmostEqual(self.x.value, [1, 2])

        else:
            with self.assertRaises(Exception) as cm:
                prob = cp.Problem(cp.Minimize(cp.norm(self.x, 1)), [self.x == 0])
                prob.solve(solver=cp.CPLEX, warm_start=True)
            self.assertEqual(str(cm.exception), "The solver %s is not installed." % cp.CPLEX)

    def test_cplex_params(self) -> None:
        if cp.CPLEX in INSTALLED_SOLVERS:
            n, m = 10, 4
            np.random.seed(0)
            A = np.random.randn(m, n)
            x = np.random.randn(n)
            y = A.dot(x)

            # Solve a simple basis pursuit problem for testing purposes.
            z = cp.Variable(n)
            objective = cp.Minimize(cp.norm1(z))
            constraints = [A @ z == y]
            problem = cp.Problem(objective, constraints)

            invalid_cplex_params = {
                "bogus": "foo"
            }
            with self.assertRaises(ValueError):
                problem.solve(solver=cp.CPLEX,
                              cplex_params=invalid_cplex_params)

            with self.assertRaises(ValueError):
                problem.solve(solver=cp.CPLEX, invalid_kwarg=None)

            cplex_params = {
                "advance": 0,  # int param
                "simplex.limits.iterations": 1000,  # long param
                "timelimit": 1000.0,  # double param
                "workdir": '"mydir"',  # string param
            }
            problem.solve(solver=cp.CPLEX, cplex_params=cplex_params)

    def test_cplex_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='CPLEX')

    def test_cplex_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='CPLEX')

    def test_cplex_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='CPLEX')

    def test_cplex_lp_3(self) -> None:
        # CPLEX initially produces an INFEASIBLE_OR_UNBOUNDED status
        sth = sths.lp_3()
        with self.assertWarns(Warning):
            sth.prob.solve(solver='CPLEX')
            self.assertEqual(sth.prob.status, cp.settings.INFEASIBLE_OR_UNBOUNDED)
        # Determine the precise status with reoptimize=True.
        StandardTestLPs.test_lp_3(solver='CPLEX', reoptimize=True)

    def test_cplex_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='CPLEX')

    def test_cplex_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='CPLEX')

    def test_cplex_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='CPLEX')

    def test_cplex_socp_1(self) -> None:
        # Parameters are set due to a minor dual-variable related
        # presolve bug in CPLEX, which will be fixed in the next
        # CPLEX release.
        StandardTestSOCPs.test_socp_1(solver='CPLEX', places=2,
                                      cplex_params={
                                          "preprocessing.presolve": 0,
                                          "preprocessing.reduce": 2})

    def test_cplex_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='CPLEX')

    def test_cplex_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='CPLEX')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='CPLEX')

    def test_cplex_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver='CPLEX')

    def test_cplex_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver='CPLEX')

    def test_cplex_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver='CPLEX')

    def test_cplex_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver='CPLEX')

    def test_cplex_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver='CPLEX')

    def test_cplex_mi_socp_1(self) -> None:
        StandardTestSOCPs.test_mi_socp_1(solver='CPLEX', places=3)

    def test_cplex_mi_socp_2(self) -> None:
        StandardTestSOCPs.test_mi_socp_2(solver='CPLEX')

    def test_cplex_lp_bound_attr(self) -> None:
        StandardTestLPs.test_lp_bound_attr(solver='CPLEX')

    def test_cplex_error_message(self) -> None:
        """An error raised by CPLEX itself (e.g. a size-limited edition) must show
        up in the SolverError instead of the generic failure message.
        """
        import cplex

        prob = cp.Problem(cp.Minimize(self.a), [cp.norm(self.x) <= self.a])
        error = cplex.exceptions.CplexSolverError("Problem size limits exceeded", None, 1016)
        with mock.patch.object(cplex.Cplex, "solve", side_effect=error):
            with pytest.raises(cp.error.SolverError, match="Problem size limits") as exc_info:
                prob.solve(solver=cp.CPLEX)
        assert exc_info.value.__cause__ is error

    def test_cplex_error_keeps_solution(self) -> None:
        """A solution found before the error is still returned."""
        import cplex

        solve = cplex.Cplex.solve

        def solve_then_fail(model):
            solve(model)
            raise cplex.exceptions.CplexSolverError("Failed after solving", None, 1)

        prob = cp.Problem(cp.Minimize(self.a), [cp.norm(self.x) <= self.a, self.x == 1])
        with mock.patch.object(cplex.Cplex, "solve", solve_then_fail):
            prob.solve(solver=cp.CPLEX)
        assert prob.status == cp.OPTIMAL
        self.assertAlmostEqual(self.a.value, np.sqrt(2), places=4)


@unittest.skipUnless('GUROBI' in INSTALLED_SOLVERS, 'GUROBI is not installed.')
class TestGUROBI(BaseTest):
    """NOTE: solves of LPs (or MILPs) get routed through GUROBI's QP interface!
    So many of these tests are testing the behavior of qurobi_qpif.py"""

    def setUp(self) -> None:
        self.a = cp.Variable(name='a')
        self.b = cp.Variable(name='b')
        self.c = cp.Variable(name='c')

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')
        self.z = cp.Variable(2, name='z')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_gurobi_warm_start(self) -> None:
        """Make sure that warm starting Gurobi behaves as expected
           Note: This only checks output, not whether or not Gurobi is warm starting internally
        """
        if cp.GUROBI in INSTALLED_SOLVERS:
            import gurobipy
            import numpy as np

            A = cp.Parameter((2, 2))
            b = cp.Parameter(2)
            h = cp.Parameter(2)
            c = cp.Parameter(2)

            A.value = np.array([[1, 0], [0, 0]])
            b.value = np.array([1, 0])
            h.value = np.array([2, 2])
            c.value = np.array([1, 1])

            objective = cp.Maximize(c[0] * self.x[0] + c[1] * self.x[1])
            constraints = [self.x[0]**2 <= h[0]**2,
                           self.x[1] <= h[1],
                           A @ self.x == b]
            prob = cp.Problem(objective, constraints)
            result = prob.solve(solver=cp.GUROBI, warm_start=True)
            self.assertAlmostEqual(result, 3)
            self.assertItemsAlmostEqual(self.x.value, [1, 2])

            # Change A and b from the original values
            A.value = np.array([[0, 0], [0, 1]])   # <----- Changed
            b.value = np.array([0, 1])              # <----- Changed
            h.value = np.array([2, 2])
            c.value = np.array([1, 1])

            # Without setting update_eq_constrs = False,
            # the results should change to the correct answer
            result = prob.solve(solver=cp.GUROBI, warm_start=True)
            self.assertAlmostEqual(result, 3)
            self.assertItemsAlmostEqual(self.x.value, [2, 1])

            # Change h from the original values
            A.value = np.array([[1, 0], [0, 0]])
            b.value = np.array([1, 0])
            h.value = np.array([1, 1])              # <----- Changed
            c.value = np.array([1, 1])

            # Without setting update_ineq_constrs = False,
            # the results should change to the correct answer
            result = prob.solve(solver=cp.GUROBI, warm_start=True)
            self.assertAlmostEqual(result, 2)
            self.assertItemsAlmostEqual(self.x.value, [1, 1])

            # Change c from the original values
            A.value = np.array([[1, 0], [0, 0]])
            b.value = np.array([1, 0])
            h.value = np.array([2, 2])
            c.value = np.array([2, 1])              # <----- Changed

            # Without setting update_objective = False,
            # the results should change to the correct answer
            result = prob.solve(solver=cp.GUROBI, warm_start=True)
            self.assertEqual(result, 4)
            self.assertItemsAlmostEqual(self.x.value, [1, 2])

            # Try creating a new problem and setting x.value.
            init_value = np.array([2, 3])
            self.x.value = init_value
            prob = cp.Problem(objective, constraints)
            result = prob.solve(solver=cp.GUROBI, warm_start=True)
            self.assertEqual(result, 4)
            self.assertItemsAlmostEqual(self.x.value, [1, 2])
            # Check that "start" value was set appropriately.
            model = prob.solver_stats.extra_stats
            model_x = model.getVars()
            for i in range(self.x.size):
                assert init_value[i] == model_x[i].start
                assert np.isclose(self.x.value[i], model_x[i].x)

            # Test with matrix variable.
            z = cp.Variable()
            Y = cp.Variable((3, 2))
            Y_val = np.reshape(np.arange(6), (3, 2))
            Y.value = Y_val + 1
            objective = cp.Maximize(z + cp.sum(Y))
            constraints = [Y <= Y_val,
                           z <= 2]
            prob = cp.Problem(objective, constraints)
            result = prob.solve(solver=cp.GUROBI, warm_start=True)
            self.assertEqual(result, Y_val.sum() + 2)
            self.assertAlmostEqual(z.value, 2)
            self.assertItemsAlmostEqual(Y.value, Y_val)
            # Check that "start" value was set appropriately.
            model = prob.solver_stats.extra_stats
            model_x = model.getVars()
            assert gurobipy.GRB.UNDEFINED == model_x[0].start
            assert np.isclose(2, model_x[0].x)
            for i in range(1, Y.size + 1):
                row = (i - 1) % Y.shape[0]
                col = (i - 1) // Y.shape[0]
                assert Y_val[row, col] + 1 == model_x[i].start
                assert np.isclose(Y.value[row, col], model_x[i].x)

        else:
            with self.assertRaises(Exception) as cm:
                prob = cp.Problem(cp.Minimize(cp.norm(self.x, 1)), [self.x == 0])
                prob.solve(solver=cp.GUROBI, warm_start=True)
            self.assertEqual(str(cm.exception), "The solver %s is not installed." % cp.GUROBI)

    def test_gurobi_time_limit_no_solution(self) -> None:
        """Make sure that if Gurobi terminates due to a time limit before finding a solution:
            1) no error is raised,
            2) solver stats are returned.
            The test is skipped if something changes on Gurobi's side so that:
            - a solution is found despite a time limit of zero,
            - a different termination criteria is hit first.
        """
        if cp.GUROBI in INSTALLED_SOLVERS:
            import gurobipy
            objective = cp.Minimize(self.x[0])
            constraints = [cp.square(self.x[0]) <= 1]
            prob = cp.Problem(objective, constraints)
            try:
                prob.solve(solver=cp.GUROBI, TimeLimit=0.0)
            except Exception as e:
                self.fail("An exception %s is raised instead of returning a result." % e)

            extra_stats = None
            solver_stats = getattr(prob, "solver_stats", None)
            if solver_stats:
                extra_stats = getattr(solver_stats, "extra_stats", None)
            self.assertTrue(extra_stats, "Solver stats have not been returned.")

            nb_solutions = getattr(extra_stats, "SolCount", None)
            if nb_solutions:
                self.skipTest("Gurobi has found a solution, the test is not relevant anymore.")

            solver_status = getattr(extra_stats, "Status", None)
            if solver_status != gurobipy.GRB.TIME_LIMIT:
                self.skipTest("Gurobi terminated for a different reason than reaching time limit, "
                              "the test is not relevant anymore.")

        else:
            with self.assertRaises(Exception) as cm:
                prob = cp.Problem(cp.Minimize(cp.norm(self.x, 1)), [self.x == 0])
                prob.solve(solver=cp.GUROBI, TimeLimit=0)
            self.assertEqual(str(cm.exception), "The solver %s is not installed." % cp.GUROBI)

    def test_gurobi_error_message(self) -> None:
        """An error raised by Gurobi itself (e.g. a size-limited license) must show
        up in the SolverError instead of the generic failure message.
        """
        if cp.GUROBI not in INSTALLED_SOLVERS:
            self.skipTest("GUROBI is not installed.")
        import gurobipy

        prob = cp.Problem(cp.Minimize(self.a), [cp.norm(self.x) <= self.a])
        error = gurobipy.GurobiError(10010, "Model too large for size-limited license")
        with mock.patch.object(gurobipy.Model, "optimize", side_effect=error):
            with pytest.raises(cp.error.SolverError, match="Model too large") as exc_info:
                prob.solve(solver=cp.GUROBI)
        assert exc_info.value.__cause__ is error

    def test_gurobi_environment(self) -> None:
        """Tests that Gurobi environments can be passed to Model.
        Gurobi environments can include licensing and model parameter data.
        """
        if cp.GUROBI in INSTALLED_SOLVERS:
            import gurobipy

            # Set a few parameters to random values close to their defaults
            params = {
                'MIPGap': np.random.random(),  # range {0, INFINITY}
                'AggFill': np.random.randint(10),  # range {-1, MAXINT}
                'PerturbValue': np.random.random(),  # range: {0, INFINITY}
            }

            # Create a custom environment and set some parameters
            custom_env = gurobipy.Env()
            for k, v in params.items():
                custom_env.setParam(k, v)

            # Testing Conic Solver Interface
            sth = StandardTestSOCPs.test_socp_0(solver='GUROBI', env=custom_env)
            model = sth.prob.solver_stats.extra_stats
            for k, v in params.items():
                # https://www.gurobi.com/documentation/9.1/refman/py_model_getparaminfo.html
                name, p_type, p_val, p_min, p_max, p_def = model.getParamInfo(k)
                self.assertEqual(v, p_val)

        else:
            with self.assertRaises(Exception) as cm:
                prob = cp.Problem(cp.Minimize(cp.norm(self.x, 1)), [self.x == 0])
                prob.solve(solver=cp.GUROBI, TimeLimit=0)
            self.assertEqual(str(cm.exception), "The solver %s is not installed." % cp.GUROBI)

    def test_gurobi_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='GUROBI')

    def test_gurobi_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='GUROBI')

    def test_gurobi_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='GUROBI')

    def test_gurobi_lp_3(self) -> None:
        # GUROBI initially produces an INFEASIBLE_OR_UNBOUNDED status
        sth = sths.lp_3()
        with self.assertWarns(Warning):
            sth.prob.solve(solver='GUROBI')
            self.assertEqual(sth.prob.status, cp.settings.INFEASIBLE_OR_UNBOUNDED)
        # The user disables presolve and so makes reoptimization unnecessary
        StandardTestLPs.test_lp_3(solver='GUROBI', InfUnbdInfo=1)
        # The user determines the precise status with reoptimize=True
        StandardTestLPs.test_lp_3(solver='GUROBI', reoptimize=True)

    def test_gurobi_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='GUROBI', reoptimize=True)

    def test_gurobi_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='GUROBI')

    def test_gurobi_lp_bound_attr(self) -> None:
        sth = StandardTestLPs.test_lp_bound_attr(solver='GUROBI')
        # check that the bounds do reach the solver and don't just generate constraints
        model = sth.prob.solver_stats.extra_stats
        expected_bounds = sth.prob.variables()[0].bounds
        actual_lb = [v.LB for v in model.getVars()]
        actual_ub = [v.UB for v in model.getVars()]
        np.testing.assert_equal([actual_lb, actual_ub], expected_bounds)

    def test_gurobi_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='GUROBI')

    def test_gurobi_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='GUROBI')

    def test_gurobi_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='GUROBI')

    def test_gurobi_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='GUROBI')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='GUROBI')

    def test_gurobi_socp_4(self) -> None:
        StandardTestSOCPs.test_socp_4(solver='GUROBI', places=4)

    def test_gurobi_socp_bound_attr(self) -> None:
        sth = StandardTestSOCPs.test_socp_bounds_attr(solver='GUROBI')
        # check that the bounds do reach the solver and don't just generate constraints
        model = sth.prob.solver_stats.extra_stats
        x = model.getVarByName("x_0")
        expected_bounds = sth.prob.variables()[0].bounds
        actual_bounds = [x.LB, x.UB]
        np.testing.assert_equal(actual_bounds, expected_bounds)

    def test_gurobi_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver='GUROBI')

    def test_gurobi_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver='GUROBI')

    def test_gurobi_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver='GUROBI')

    def test_gurobi_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver='GUROBI')

    def test_gurobi_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver='GUROBI')

    def test_gurobi_mi_socp_1(self) -> None:
        StandardTestSOCPs.test_mi_socp_1(solver='GUROBI', places=2)

    def test_gurobi_mi_socp_2(self) -> None:
        StandardTestSOCPs.test_mi_socp_2(solver='GUROBI')

    def test_gurobi_conic_uses_vectorized_api(self) -> None:
        """The conic interface must build models in bulk.

        Adding variables and rows one call at a time is what made this
        interface slow, so falling back to the scalar API is a regression even
        though it would still give the right answer.
        """
        import gurobipy

        def scalar_call(*args, **kwargs):
            raise AssertionError("conic interface fell back to the scalar API")

        np.random.seed(0)
        y = cp.Variable(5)
        z = cp.Variable(3, boolean=True)
        prob = cp.Problem(
            cp.Minimize(cp.norm(np.random.randn(4, 5) @ y - np.random.randn(4))
                        + cp.sum(z)),
            [cp.sum(y) == 1, y <= 2, cp.sum(z) >= 1])
        with mock.patch.object(gurobipy.Model, "addVar", scalar_call), \
                mock.patch.object(gurobipy.Model, "addLConstr", scalar_call):
            prob.solve(solver=cp.GUROBI)
        self.assertEqual(prob.status, cp.OPTIMAL)

    def test_gurobi_mixed_integer_types(self) -> None:
        """Boolean, integer and continuous variables in one conic problem.

        Variable types are assigned by index rather than by testing membership
        of every column, so a problem mixing all three kinds pins down that
        mapping. Coefficients are chosen to make the optimum unique.
        """
        z = cp.Variable(3, boolean=True)
        w = cp.Variable(2, integer=True)
        y = cp.Variable(2)
        objective = cp.Minimize(w[0] + 2 * w[1]
                                - (3 * z[0] + 2 * z[1] + z[2])
                                + cp.norm(y))
        prob = cp.Problem(objective,
                          [w >= -4, w <= 4, cp.sum(z) <= 2, y >= 1,
                           cp.sum(w) >= -5])
        prob.solve(solver=cp.GUROBI)
        self.assertEqual(prob.status, cp.OPTIMAL)

        self.assertItemsAlmostEqual(z.value, [1, 1, 0], places=4)
        self.assertItemsAlmostEqual(w.value, [-1, -4], places=4)
        self.assertItemsAlmostEqual(y.value, [1, 1], places=4)
        self.assertAlmostEqual(prob.value, -14 + np.sqrt(2), places=4)

        # The stuffed ordering of the three blocks is an implementation detail,
        # but each variable must reach Gurobi with the right type.
        model = prob.solver_stats.extra_stats
        vtypes = [model.getVarByName("x_%d" % i).VType for i in range(7)]
        self.assertEqual(sorted(vtypes), ['B', 'B', 'B', 'C', 'C', 'I', 'I'])


def test_xpress_make_unique_names() -> None:
    """Unit test for the Xpress column-name de-duplication helper.

    Runs without an Xpress installation since it exercises pure-Python logic.
    """
    from cvxpy.reductions.solvers.conic_solvers.xpress_conif import (
        make_unique_names,
    )

    # Duplicates (e.g. two variables sharing a name()) are disambiguated, while
    # the first occurrence of each name is kept unchanged.
    assert make_unique_names(["g_x_0", "g_x_1", "g_x_0", "g_x_1"]) == [
        "g_x_0", "g_x_1", "g_x_0__dup1", "g_x_1__dup1",
    ]

    # A pre-existing ``__dupN`` name cannot collide with a generated suffix: the
    # duplicated "foo" takes "foo__dup1", so the literal "foo__dup1" already in
    # the input is itself bumped to "foo__dup1__dup1".
    assert make_unique_names(["foo", "foo", "foo__dup1"]) == [
        "foo", "foo__dup1", "foo__dup1__dup1",
    ]

    # Triple duplicates all become unique with an incrementing suffix.
    assert make_unique_names(["v", "v", "v"]) == ["v", "v__dup1", "v__dup2"]

    # Pre-existing ``__dup1``/``__dup2`` ahead of the duplicate force the inner
    # suffix-search loop through multiple iterations: resolving the final "a"
    # probes "a__dup1" (taken) and "a__dup2" (taken) before settling on
    # "a__dup3". A second duplicate must resume from the cached counter rather
    # than rescan from 1, landing on "a__dup4".
    assert make_unique_names(["a", "a__dup1", "a__dup2", "a"]) == [
        "a", "a__dup1", "a__dup2", "a__dup3",
    ]
    assert make_unique_names(["a", "a__dup1", "a__dup2", "a", "a"]) == [
        "a", "a__dup1", "a__dup2", "a__dup3", "a__dup4",
    ]

    # Collision-free input is returned unchanged.
    assert make_unique_names(["a", "b", "c"]) == ["a", "b", "c"]


@unittest.skipUnless('XPRESS' in INSTALLED_SOLVERS, 'XPRESS is not installed.')
class TestXPRESS(BaseTest):

    def setUp(self) -> None:
        self.a = cp.Variable(name='a')
        self.b = cp.Variable(name='b')
        self.c = cp.Variable(name='c')

        self.x = cp.Variable(2, name='x', integer=True)
        self.y = cp.Variable(3, name='y')
        self.z = cp.Variable(2, name='z')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_xpress_duplicate_variable_names(self) -> None:
        """Two variables that share a name() must not crash the conic interface.

        cvxpy derives Xpress column names from ``Variable.name()``, so two
        variables created with the same name previously produced duplicate
        columns, which Xpress >= 9.5 rejects with ``?1030``. The SOC constraints
        force the problem through the conic interface.
        """
        x = cp.Variable(2, name='dup')
        y = cp.Variable(2, name='dup')
        prob = cp.Problem(
            cp.Minimize(cp.sum(x) + cp.sum(y)),
            [x >= 1, y >= 2, cp.norm(x, 2) <= 10, cp.norm(y, 2) <= 10],
        )
        prob.solve(solver=cp.XPRESS)
        assert prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
        self.assertItemsAlmostEqual(x.value, [1, 1], places=3)
        self.assertItemsAlmostEqual(y.value, [2, 2], places=3)

    def test_xpress_warm_start(self) -> None:
        """Make sure that warm starting Xpress behaves as expected
           Note: Xpress does not have warmstart yet, it will re-solve problem from scratch
        """
        if cp.XPRESS in INSTALLED_SOLVERS:
            import numpy as np

            A = cp.Parameter((2, 2))
            b = cp.Parameter(2)
            h = cp.Parameter(2)
            c = cp.Parameter(2)

            A.value = np.array([[1, 0], [0, 0]])
            b.value = np.array([1, 0])
            h.value = np.array([2, 2])
            c.value = np.array([1, 1])

            objective = cp.Maximize(c[0] * self.x[0] + c[1] * self.x[1])
            constraints = [self.x[0] <= h[0],
                           self.x[1] <= h[1],
                           A @ self.x == b]
            prob = cp.Problem(objective, constraints)
            result = prob.solve(solver=cp.XPRESS, warm_start=True)
            self.assertEqual(result, 3)
            self.assertItemsAlmostEqual(self.x.value, [1, 2])

            # Change A and b from the original values
            A.value = np.array([[0, 0], [0, 1]])   # <----- Changed
            b.value = np.array([0, 1])              # <----- Changed
            h.value = np.array([2, 2])
            c.value = np.array([1, 1])

            # Without setting update_eq_constrs = False,
            # the results should change to the correct answer
            result = prob.solve(solver=cp.XPRESS, warm_start=True)
            self.assertEqual(result, 3)
            self.assertItemsAlmostEqual(self.x.value, [2, 1])

            # Change h from the original values
            A.value = np.array([[1, 0], [0, 0]])
            b.value = np.array([1, 0])
            h.value = np.array([1, 1])              # <----- Changed
            c.value = np.array([1, 1])

            # Without setting update_ineq_constrs = False,
            # the results should change to the correct answer
            result = prob.solve(solver=cp.XPRESS, warm_start=True)
            self.assertEqual(result, 2)
            self.assertItemsAlmostEqual(self.x.value, [1, 1])

            # Change c from the original values
            A.value = np.array([[1, 0], [0, 0]])
            b.value = np.array([1, 0])
            h.value = np.array([2, 2])
            c.value = np.array([2, 1])              # <----- Changed

            # Without setting update_objective = False,
            # the results should change to the correct answer
            result = prob.solve(solver=cp.XPRESS, warm_start=True)
            self.assertEqual(result, 4)
            self.assertItemsAlmostEqual(self.x.value, [1, 2])

        else:
            with self.assertRaises(Exception) as cm:
                prob = cp.Problem(cp.Minimize(cp.norm(self.x, 1)), [self.x == 0])
                prob.solve(solver=cp.XPRESS, warm_start=True)
            self.assertEqual(str(cm.exception), "The solver %s is not installed." % cp.XPRESS)

    def test_xpress_params(self) -> None:
        if cp.XPRESS in INSTALLED_SOLVERS:
            n, m = 10, 4
            np.random.seed(0)
            A = np.random.randn(m, n)
            x = np.random.randn(n)
            y = A.dot(x)

            # Solve a simple basis pursuit problem for testing purposes.
            z = cp.Variable(n)
            objective = cp.Minimize(cp.norm1(z))
            constraints = [A @ z == y]
            problem = cp.Problem(objective, constraints)

            params = {
                "lpiterlimit": 1000,  # maximum number of simplex iterations
                "maxtime": 1000       # time limit
            }
            problem.solve(solver=cp.XPRESS, **params)

    def test_xpress_iis_none(self) -> None:
        if cp.XPRESS in INSTALLED_SOLVERS:
            A = np.array([[2, 1], [1, 2], [-3, -3]])
            b = np.array([2, 2, -5])

            x = cp.Variable(2)
            objective = cp.Minimize(cp.norm2(x))
            constraint = [A @ x <= b]
            problem = cp.Problem(objective, constraint)

            params = {'save_iis': 0}

            problem.solve(solver=cp.XPRESS, **params)

    def test_xpress_iis_full(self) -> None:
        if cp.XPRESS in INSTALLED_SOLVERS:
            A = np.array([[2, 1], [1, 2], [-3, -3]])
            b = np.array([2, 2, -5])

            x = cp.Variable(2)
            objective = cp.Minimize(cp.norm2(x))
            constraint = [A @ x <= b]
            problem = cp.Problem(objective, constraint)

            params = {'save_iis': -1}

            problem.solve(solver=cp.XPRESS, **params)

            assert 'XPRESS_IIS' in problem.solution.attr

    def test_xpress_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='XPRESS')

    def test_xpress_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='XPRESS')

    def test_xpress_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='XPRESS')

    def test_xpress_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='XPRESS')

    def test_xpress_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='XPRESS')

    def test_xpress_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='XPRESS')

    def test_xpress_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='XPRESS')

    def test_xpress_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='XPRESS')

    def test_xpress_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver='XPRESS')

    def test_xpress_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver='XPRESS')

    def test_xpress_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver='XPRESS')

    def test_xpress_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver='XPRESS')

    def test_xpress_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver='XPRESS')

    def test_xpress_mi_socp_1(self) -> None:
        StandardTestSOCPs.test_mi_socp_1(solver='XPRESS')

    def test_xpress_mi_socp_2(self) -> None:
        StandardTestSOCPs.test_mi_socp_2(solver='XPRESS')

    def test_xpress_lp_bound_attr(self) -> None:
        StandardTestLPs.test_lp_bound_attr(solver='XPRESS')


@unittest.skipUnless('NAG' in INSTALLED_SOLVERS, 'NAG is not installed.')
class TestNAG(BaseTest):

    def test_nag_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='NAG')

    def test_nag_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='NAG')

    def test_nag_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='NAG')

    def test_nag_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='NAG')

    def test_nag_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='NAG')

    def test_nag_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='NAG')

    def test_nag_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='NAG')

    def test_nag_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='NAG')

    def test_nag_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='NAG')

    def test_nag_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='NAG')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='NAG')

    def test_nag_quad_obj(self) -> None:
        """Test NAG canonicalization with a quadratic objective.
        """
        x = cp.Variable(2)
        expr = cp.sum_squares(x)
        constr = [x >= 1]
        prob = cp.Problem(cp.Minimize(expr), constr)
        data = prob.get_problem_data(solver='NAG')
        self.assertItemsAlmostEqual(data[0]["P"].A, 2*np.eye(2))
        solution1 = prob.solve(solver='NAG')

        # When use_quad_obj = False, the quadratic objective is
        # canonicalized to a SOC constraint.
        prob = cp.Problem(cp.Minimize(expr), constr)
        solver_opts = {"use_quad_obj": False}
        data = prob.get_problem_data(solver='NAG', solver_opts=solver_opts)
        assert "P" not in data[0]
        solution2 = prob.solve(solver='NAG', **solver_opts)

        assert np.isclose(solution1, solution2)

        # Check that there is no P for non-quadratic objectives.
        expr = cp.norm(x, 1)
        prob = cp.Problem(cp.Minimize(expr), constr)
        data = prob.get_problem_data(solver='NAG')
        assert "P" not in data[0]


# We can't inherit from unittest.TestCase since we access some advanced pytest features.
# As a result, we use the pytest skipif decorator instead of unittest.skipUnless.
@pytest.mark.skipif("SCIP" not in INSTALLED_SOLVERS, reason="SCIP is not installed.")
class TestSCIP:

    def test_scip_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver="SCIP")

    def test_scip_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver="SCIP")

    def test_scip_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver="SCIP", duals=False)

    def test_scip_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver="SCIP")

    def test_scip_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver="SCIP")

    def test_scip_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver="SCIP", duals=False)

    def test_scip_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver="SCIP", places=3, duals=False)

    def test_scip_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver="SCIP", places=2, duals=False)

    def test_scip_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver="SCIP", duals=False)
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver="SCIP", duals=False)

    def test_scip_socp_dense(self) -> None:
        # A continuous SOCP must not use the LP-only settings (presolve, heuristics
        # and propagation off). Large enough to crash SCIP if they are applied.
        np.random.seed(0)
        A = np.random.randn(30, 10)
        w = cp.Variable(10)
        problem = cp.Problem(
            cp.Minimize(cp.norm(A @ w, 2)),
            [cp.sum(w) == 1, w >= 0],
        )
        problem.solve(solver="SCIP")
        assert problem.status == cp.OPTIMAL

    def test_scip_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver="SCIP")

    def test_scip_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver="SCIP")

    def test_scip_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver="SCIP")

    def test_scip_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver="SCIP")

    def test_scip_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver="SCIP")

    def test_scip_mi_socp_1(self) -> None:
        StandardTestSOCPs.test_mi_socp_1(solver="SCIP", places=3)

    def test_scip_mi_socp_2(self) -> None:
        StandardTestSOCPs.test_mi_socp_2(solver="SCIP")

    def get_simple_problem(self):
        """Example problem that can be used within additional tests."""
        x = cp.Variable()
        y = cp.Variable()
        constraints = [
            x >= 0,  # x must be positive
            y >= 1,  # y must be greater or equal to 1
            x + y <= 4
        ]
        obj = cp.Maximize(x)
        prob = cp.Problem(obj, constraints)
        return prob

    def get_mip_problem(self):
        """Small MILP with one integer and one continuous variable."""
        x = cp.Variable(2, integer=True)
        y = cp.Variable()
        constraints = [x >= 0, x <= 5, y >= 0, y <= 3, cp.sum(x) + y <= 6]
        prob = cp.Problem(cp.Maximize(cp.sum(x) + 2 * y), constraints)
        return prob, x, y

    def test_scip_mip_start_init_value(self) -> None:
        """Variable values are collected for the MIP start, NaN where unset."""
        prob, x, y = self.get_mip_problem()

        # Nothing set: every entry is unknown.
        data, _, _ = prob.get_problem_data(solver=cp.SCIP)
        assert np.all(np.isnan(data['init_value']))

        # Only x set: its values are passed through, y stays unknown.
        x.value = np.array([2.0, 3.0])
        data, _, _ = prob.get_problem_data(solver=cp.SCIP)
        assert np.allclose(data['init_value'][:2], [2.0, 3.0])
        assert np.isnan(data['init_value'][2])

    @staticmethod
    def completesol_calls(prob) -> int:
        """How many times SCIP ran the heuristic that consumes a partial start.

        Read from SCIP's own statistics: the ``completesol`` row of the primal
        heuristics table, whose third numeric column is the call count.
        """
        model = prob.solver_stats.extra_stats["model"]
        path = tempfile.mktemp(suffix=".txt")
        try:
            model.writeStatistics(path)
            with open(path) as stats:
                for line in stats:
                    if line.strip().startswith("completesol"):
                        return int(line.split(":", 1)[1].split()[2])
        finally:
            if os.path.exists(path):
                os.unlink(path)
        return 0

    def test_scip_mip_start_reaches_solver(self) -> None:
        """The start is handed to SCIP, not silently dropped.

        Both solves pass ``warm_start=True``; the only difference is whether
        the user set any variable values. SCIP's ``completesol`` heuristic
        exists to complete a partial start, so it runs in the second case
        and not in the first.
        """
        prob, x, y = self.get_mip_problem()
        prob.solve(solver=cp.SCIP, warm_start=True)
        assert self.completesol_calls(prob) == 0

        prob, x, y = self.get_mip_problem()
        x.value = np.array([2.0, 3.0])
        prob.solve(solver=cp.SCIP, warm_start=True)
        assert self.completesol_calls(prob) > 0

    def test_scip_mip_start(self) -> None:
        """A MIP start does not change the optimum."""
        prob, x, y = self.get_mip_problem()
        expected = prob.solve(solver=cp.SCIP, warm_start=False)

        x.value = np.array([2.0, 3.0])
        assert prob.solve(solver=cp.SCIP, warm_start=True) == expected

    def test_scip_mip_start_without_values(self) -> None:
        """warm_start with no values set is a no-op rather than an error."""
        prob, x, y = self.get_mip_problem()
        x.value = None
        y.value = None
        assert prob.solve(solver=cp.SCIP, warm_start=True) == 9.0
        assert self.completesol_calls(prob) == 0

    def test_scip_mip_start_infeasible_values(self) -> None:
        """An unusable start is offered to SCIP but does not corrupt the result."""
        prob, x, y = self.get_mip_problem()
        x.value = np.array([99.0, 99.0])
        assert prob.solve(solver=cp.SCIP, warm_start=True) == 9.0
        assert self.completesol_calls(prob) > 0

    def test_scip_test_params__no_params_set(self) -> None:
        prob = self.get_simple_problem()
        prob.solve(solver="SCIP")
        # Important that passes without raising an error also check obj.
        assert prob.value == 3

    def test_scip_test_params__valid_params(self) -> None:
        prob = self.get_simple_problem()
        prob.solve(solver="SCIP", gp=False)
        # Important that passes without raising an error also check obj.
        assert prob.value == 3

    def test_scip_test_params__valid_scip_params(self) -> None:
        prob = self.get_simple_problem()
        prob.solve(solver="SCIP", scip_params={"lp/fastmip": 1, "limits/gap": 0.1})
        # Important that passes without raising an error also check obj.
        assert prob.value == 3

    def test_scip_test_params__invalid_params(self) -> None:
        prob = self.get_simple_problem()
        # Since an invalid NON-scip param is passed, an error is expected
        # to be raised when calling solve.
        with pytest.raises(KeyError) as ke:
            prob.solve(solver="SCIP", a="what?")
            exc = "One or more solver params in ['a'] are not valid: 'Not a valid parameter name'"
            assert ke.exception == exc

    def test_scip_test_params__invalid_scip_params(self) -> None:
        prob = self.get_simple_problem()
        # Since an invalid SCIP param is passed, an error is expected
        # to be raised when calling solve.
        with pytest.raises(KeyError) as ke:
            prob.solve(solver="SCIP", scip_params={"a": "what?"})
            exc = "One or more scip params in ['a'] are not valid: 'Not a valid parameter name'"
            assert ke.exception == exc

    def test_scip_time_limit_reached(self) -> None:
        sth = sths.mi_lp_7()

        # TODO doesn't work on windows.
        # run without enough time to find optimum
        # sth.solve(solver="SCIP", scip_params={"limits/time": 0.01})
        # assert sth.prob.status == cp.OPTIMAL_INACCURATE
        # assert all([v.value is not None for v in sth.prob.variables()])

        # run without enough time to do anything
        with pytest.raises(cp.error.SolverError) as se:
            sth.solve(solver="SCIP", scip_params={"limits/time": 0.0})
            exc = "Solver 'SCIP' failed. " \
                  "Try another solver, or solve with verbose=True for more information."
            assert str(se.value) == exc

        stats = sth.prob.solver_stats
        assert stats is not None
        assert stats.solver_name == "SCIP"
        assert stats.solve_time is not None
        assert stats.num_iters is not None
        assert stats.extra_stats["scip_status"] == "timelimit"

    def test_scip_solver_stats_replaced_after_failure(self) -> None:
        prob = self.get_simple_problem()
        prob.solve(solver=cp.CLARABEL)
        previous_stats = prob.solver_stats

        with pytest.raises(cp.error.SolverError, match="Solver 'SCIP' failed"):
            prob.solve(solver=cp.SCIP, warm_start=False, scip_params={"limits/time": 0.0})

        stats = prob.solver_stats
        assert stats is not previous_stats
        assert stats.solver_name == "SCIP"
        assert stats.extra_stats["scip_status"] == "timelimit"

    def test_scip_solver_stats(self) -> None:
        import pyscipopt

        sth = sths.lp_0()
        sth.solve(solver="SCIP")
        stats = sth.prob.solver_stats
        assert stats.solver_name == "SCIP"
        assert stats.solve_time is not None
        assert stats.num_iters is not None
        assert stats.extra_stats["scip_status"] == "optimal"
        assert isinstance(stats.extra_stats["model"], pyscipopt.Model)

    def test_scip_lp_bound_attr(self) -> None:
        StandardTestLPs.test_lp_bound_attr(solver='SCIP', duals=False)

    def test_scip_quad_obj_retains_p_and_fallback_toggle(self) -> None:
        """Retain P without an auxiliary SOC by default; fall back to SOC when disabled."""
        x = cp.Variable(2, integer=True)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [cp.sum(x) == 2])

        data_quad, _, _ = prob.get_problem_data(cp.SCIP)
        assert not data_quad[cp.settings.DIMS].soc
        assert data_quad[cp.settings.P].nnz == 2

        data_soc, _, _ = prob.get_problem_data(cp.SCIP, solver_opts={"use_quad_obj": False})
        assert data_soc[cp.settings.DIMS].soc == [4]
        assert cp.settings.P not in data_soc

        val_quad = prob.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob.status == cp.OPTIMAL
        assert prob.solution.opt_val == pytest.approx(2.0, abs=1e-5)
        x_quad = np.array(x.value)
        val_soc = prob.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob.status == cp.OPTIMAL
        assert val_quad == pytest.approx(2.0, abs=1e-5)
        assert val_soc == pytest.approx(2.0, abs=1e-5)
        assert np.sum(x_quad) == pytest.approx(2.0, abs=1e-5)

    def test_scip_quad_obj_large_curvature(self) -> None:
        """A small feasible interval must not hide the cost of a high-curvature square.

        Completing the square gives (5000*x - 1)**2 - 1. Check the solver's
        epigraph cost as well as the objective evaluated at the returned point.
        """
        x = cp.Variable(bounds=(0, 0.0008))
        prob = cp.Problem(cp.Minimize(25e6 * cp.square(x) - 1e4 * x))
        value = prob.solve(solver=cp.SCIP, warm_start=False)
        assert prob.status == cp.OPTIMAL
        assert x.value == pytest.approx(0.0002, abs=1e-7)
        assert value == pytest.approx(-1, abs=1e-5)
        assert prob.solution.opt_val == pytest.approx(-1, abs=1e-5)

    @pytest.mark.parametrize("denominator", [-1., 0.])
    def test_scip_quad_over_lin_domain(self, denominator: float) -> None:
        """A strictly positive numerator cannot have a nonpositive denominator."""
        x = cp.Variable(bounds=(1, 2))
        prob = cp.Problem(cp.Minimize(cp.quad_over_lin(x, denominator)))
        prob.solve(solver=cp.SCIP)
        assert prob.status == cp.INFEASIBLE

    def test_scip_quad_over_lin_changing_domain(self) -> None:
        """A change of denominator sign must make the cached problem infeasible."""
        x = cp.Variable(bounds=(1, 2))
        d = cp.Parameter(value=2.)
        prob = cp.Problem(cp.Minimize(cp.quad_over_lin(x, d)))
        assert prob.solve(solver=cp.SCIP, ignore_dpp=True) == pytest.approx(0.5, abs=1e-5)
        d.value = -1.
        prob.solve(solver=cp.SCIP, ignore_dpp=True)
        assert prob.status == cp.INFEASIBLE

    def test_scip_quad_obj_binary_cross_term(self) -> None:
        """A binary product should cost just one epigraph column, not a cone lift.

        With one bit set the cost is positive. With both set the cross
        term makes it negative, so omitting it changes the optimizer.
        """
        x = cp.Variable(2, boolean=True)
        q = np.array([[2., -1.], [-1., 2.]])
        prob = cp.Problem(cp.Minimize(cp.quad_form(x, q) - 1.5 * cp.sum(x)))
        data, chain, _ = prob.get_problem_data(cp.SCIP)
        raw = chain.solve_via_data(prob, data)
        assert raw["status"] == cp.OPTIMAL
        assert raw["model"].getNVars(transformed=False) == 3
        np.testing.assert_allclose(raw["primal"], [1., 1.], atol=1e-6)
        assert raw["value"] == pytest.approx(-1., abs=1e-6)

    def test_scip_quad_obj_changing_coupling(self) -> None:
        """Adding a binary-continuous product on a cached solve changes the lift.

        At the optimal first bit of one, the second coordinate minimizes
        y² - 1.5y initially and 2y² - 3.5y after the matrix update.
        """
        x = cp.Variable(2, boolean=[(0,)], bounds=(0, 1))
        q = cp.Parameter((2, 2), PSD=True, value=np.eye(2))
        prob = cp.Problem(cp.Minimize(cp.quad_form(x, q) - 2.5 * x[0] - 1.5 * x[1]))

        prob.solve(solver=cp.SCIP, enforce_dpp=True)
        assert prob.status == cp.OPTIMAL
        assert prob.solver_stats.extra_stats["model"].getNVars(transformed=False) == 3
        np.testing.assert_allclose(x.value, [1., 0.75], atol=1e-3)

        q.value = np.array([[2., -1.], [-1., 2.]])
        prob.solve(solver=cp.SCIP, enforce_dpp=True)
        assert prob.status == cp.OPTIMAL
        assert prob.solver_stats.extra_stats["model"].getNVars(transformed=False) > 3
        np.testing.assert_allclose(x.value, [1., 0.875], atol=1e-3)

    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_coupled_integer_enumeration(self, use_quad_obj: bool) -> None:
        """Check half factor, symmetric cross term, linear cost, and offset via enumeration."""
        x = cp.Variable(2, integer=True)
        q = np.array([[4.0, 1.5], [1.5, 3.0]])
        c = np.array([5.3, 4.1])
        obj = 0.5 * cp.quad_form(x, q) - c @ x + 7.0
        prob = cp.Problem(cp.Minimize(obj), [x >= 0, x <= 3])
        oracle = min(
            2.0 * a * a + 1.5 * a * b + 1.5 * b * b - 5.3 * a - 4.1 * b + 7.0
            for a in range(4)
            for b in range(4)
        )
        val = prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        # Problem.value re-evaluates the expression and can mask a lost offset.
        assert prob.solution.opt_val == pytest.approx(oracle, abs=1e-5)
        assert val == pytest.approx(oracle, abs=1e-5)
        assert x.value.shape == (2,)

    @pytest.mark.parametrize(
        ("q_mat", "c_vec"),
        [
            pytest.param(np.diag([3.0, 2.0]), np.array([4.0, 3.0]), id="diagonal"),
            pytest.param(np.array([[4.0, 1.5], [1.5, 3.0]]), np.array([5.3, 4.1]), id="coupled"),
        ],
    )
    @pytest.mark.parametrize(
        ("sense", "sign"),
        [
            pytest.param(cp.Minimize, 1.0, id="minimize"),
            pytest.param(cp.Maximize, -1.0, id="maximize"),
        ],
    )
    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_minimize_and_maximize_parity(
        self, q_mat: np.ndarray, c_vec: np.ndarray, sense, sign: float, use_quad_obj: bool
    ) -> None:
        """Minimize and maximize senses recover the enumerated integer optimum on both routes."""
        x = cp.Variable(2, integer=True, bounds=(0, 3))
        expr = 0.5 * cp.quad_form(x, q_mat) - c_vec @ x + 5.0
        prob = cp.Problem(sense(sign * expr))
        min_oracle = min(
            0.5 * (q_mat[0, 0] * a * a + 2.0 * q_mat[0, 1] * a * b + q_mat[1, 1] * b * b)
            - c_vec[0] * a
            - c_vec[1] * b
            + 5.0
            for a in range(4)
            for b in range(4)
        )
        expected = sign * min_oracle
        val = prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        assert val == pytest.approx(expected, abs=1e-5)
        assert prob.solution.opt_val == pytest.approx(expected, abs=1e-5)

    def test_scip_quad_obj_zero_matrix_keeps_lp_duals(self) -> None:
        """An explicitly zero quadratic matrix adds no epigraph and preserves LP duals."""
        x = cp.Variable(2, bounds=(0, 3))
        con = x[0] + x[1] >= 2
        prob = cp.Problem(
            cp.Minimize(cp.quad_form(x, np.zeros((2, 2))) + x[0] + 2 * x[1]),
            [con],
        )
        val = prob.solve(solver=cp.SCIP)
        assert prob.status == cp.OPTIMAL
        assert val == pytest.approx(2.0, abs=1e-5)
        np.testing.assert_allclose(x.value, [2.0, 0.0], atol=1e-5)
        assert con.dual_value == pytest.approx(1.0, abs=1e-5)

    def test_scip_quad_obj_parameter_updates(self) -> None:
        """Updating a parameter scaling a quadratic objective re-solves accurately."""
        weight = cp.Parameter(nonneg=True, value=2.0)
        x = cp.Variable(2, bounds=(0, 3))
        prob = cp.Problem(
            cp.Minimize(weight * cp.sum_squares(x) + cp.sum(x)),
            [x[0] + x[1] >= 2],
        )

        assert prob.solve(solver=cp.SCIP) == pytest.approx(6.0, abs=1e-4)
        assert prob.status == cp.OPTIMAL
        np.testing.assert_allclose(x.value, [1.0, 1.0], atol=1e-3)

        weight.value = 0.0
        assert prob.solve(solver=cp.SCIP) == pytest.approx(2.0, abs=1e-5)
        assert prob.status == cp.OPTIMAL
        assert np.sum(x.value) == pytest.approx(2.0, abs=1e-5)

        weight.value = 1.0
        assert prob.solve(solver=cp.SCIP) == pytest.approx(4.0, abs=1e-4)
        assert prob.status == cp.OPTIMAL
        np.testing.assert_allclose(x.value, [1.0, 1.0], atol=1e-3)

    def test_scip_quad_obj_with_soc_constraint(self) -> None:
        """Quadratic objective alongside a genuine SOC keeps only the genuine SOC."""
        x = cp.Variable(2)
        target = np.array([2.0, 2.0])
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x - target)), [cp.norm(x, 2) <= 1.0])

        data_quad, _, _ = prob.get_problem_data(cp.SCIP)
        data_soc, _, _ = prob.get_problem_data(cp.SCIP, solver_opts={"use_quad_obj": False})
        assert data_quad[cp.settings.DIMS].soc == [3]
        assert len(data_soc[cp.settings.DIMS].soc) == 2

        val_quad = prob.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob.status == cp.OPTIMAL
        x_quad = np.array(x.value)
        val_soc = prob.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob.status == cp.OPTIMAL
        assert val_quad == pytest.approx(val_soc, abs=1e-4)
        np.testing.assert_allclose(x_quad, [np.sqrt(0.5), np.sqrt(0.5)], atol=1e-3)

    def test_scip_quad_obj_continuous_qp_and_single_soc_skip_lp_duals(self) -> None:
        """Continuous QP and single-SOC linear control both skip LP dual recovery."""
        x = cp.Variable(2, bounds=(-5, 5))
        con_qp = x[0] + x[1] >= 2
        prob_qp = cp.Problem(cp.Minimize(cp.sum_squares(x)), [con_qp])
        val_qp = prob_qp.solve(solver=cp.SCIP)
        assert prob_qp.status == cp.OPTIMAL
        assert val_qp == pytest.approx(2.0, abs=1e-4)
        assert con_qp.dual_value is None

        y = cp.Variable(2)
        con_soc = cp.norm(y, 2) <= 1.0
        prob_soc = cp.Problem(cp.Minimize(-y[0] - y[1]), [con_soc])
        val_soc = prob_soc.solve(solver=cp.SCIP)
        assert prob_soc.status == cp.OPTIMAL
        assert val_soc == pytest.approx(-np.sqrt(2.0), abs=1e-4)
        assert con_soc.dual_value is None

    def test_scip_quad_obj_warm_start(self) -> None:
        """SCIP consumes the partial integer start and recovers the cold optimum."""
        x = cp.Variable(2, integer=True, bounds=(0, 3))
        q = np.array([[4.0, 1.5], [1.5, 3.0]])
        c = np.array([5.3, 4.1])
        prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, q) - c @ x + 7.0))

        expected = prob.solve(solver=cp.SCIP, warm_start=False)
        assert prob.status == cp.OPTIMAL
        x.value = np.array([1.0, 1.0])
        assert prob.solve(solver=cp.SCIP, warm_start=True) == pytest.approx(expected, abs=1e-5)
        assert prob.status == cp.OPTIMAL
        assert self.completesol_calls(prob) > 0

    def test_scip_quad_obj_solver_options(self) -> None:
        """Consume the conic toggle without mutating options or swallowing backend errors."""
        x = cp.Variable(2)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [cp.sum(x) == 2])
        caller_opts = {"use_quad_obj": False, "scip_params": {"limits/gap": 1e-6}}
        data, chain, _ = prob.get_problem_data(cp.SCIP, solver_opts=caller_opts)
        chain.solve_via_data(prob, data, solver_opts=caller_opts)
        assert caller_opts == {"use_quad_obj": False, "scip_params": {"limits/gap": 1e-6}}

        with pytest.raises(KeyError, match="One or more solver params"):
            prob.solve(solver=cp.SCIP, use_quad_obj=True, invalid_scip_opt=1)

    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_unconstrained(self, use_quad_obj: bool) -> None:
        """Both formulations recover the minimum of an unconstrained full-rank QP."""
        rng = np.random.default_rng(0)
        a_mat = rng.standard_normal((5, 5))
        z_star = rng.standard_normal(5)
        p_mat = a_mat.T @ a_mat
        q_vec = -2.0 * p_mat @ z_star
        expected = float(-z_star @ p_mat @ z_star)
        w = cp.Variable(5)
        prob = cp.Problem(cp.Minimize(cp.quad_form(w, p_mat) + q_vec @ w))
        val = prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        assert val == pytest.approx(expected, abs=1e-4)
        assert prob.solution.opt_val == pytest.approx(expected, abs=1e-4)
        np.testing.assert_allclose(w.value, z_star, atol=1e-3)

    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_singular(self, use_quad_obj: bool) -> None:
        """Rank-deficient PSD quadratics fall back cleanly and reach the exact optimum."""
        x = cp.Variable(2, bounds=(-5, 5))
        prob = cp.Problem(
            cp.Minimize(0.5 * cp.quad_form(x, np.array([[1.0, 1.0], [1.0, 1.0]])) - 3.0 * x[0])
        )
        val = prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        assert val == pytest.approx(-15.0, abs=1e-4)
        assert prob.solution.opt_val == pytest.approx(-15.0, abs=1e-4)

    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_independent_curvature_scales(self, use_quad_obj: bool) -> None:
        """A large coupled block must not drop an independent small-curvature term."""
        u = cp.Variable(2)
        z = cp.Variable(bounds=(0, 1e5))
        large = cp.quad_form(u, np.array([[10000.0, 5000.0], [5000.0, 10000.0]]))
        prob = cp.Problem(
            cp.Minimize(large + 1e-8 * cp.square(z) - 4e-4 * z),
            [u == 0],
        )
        prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        assert prob.value == pytest.approx(-4.0, abs=1e-5)
        assert prob.solution.opt_val == pytest.approx(-4.0, abs=1e-5)
        assert z.value == pytest.approx(20000.0, abs=1.0)

    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_two_coupled_blocks_different_scales(
        self, use_quad_obj: bool
    ) -> None:
        """Two disconnected coupled blocks at 1e4 and 1e-8 keep independent precision."""
        u = cp.Variable(2)
        w = cp.Variable(2, bounds=(0, 1e5))
        p_big = np.array([[1e4, 5e3], [5e3, 1e4]])
        p_small = np.array([[1e-8, 0.5e-8], [0.5e-8, 1e-8]])
        prob = cp.Problem(
            cp.Minimize(cp.quad_form(u, p_big) + cp.quad_form(w, p_small) - 6e-4 * cp.sum(w)),
            [u == 0],
        )
        prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        assert prob.value == pytest.approx(-12.0, abs=1e-5)
        assert prob.solution.opt_val == pytest.approx(-12.0, abs=1e-5)
        np.testing.assert_allclose(w.value, [20000.0, 20000.0], atol=1.0)

    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_param_matrix_resolve(self, use_quad_obj: bool) -> None:
        """Updating a parametric PSD matrix refreshes the solve on both routes."""
        x = cp.Variable(2)
        q = cp.Parameter((2, 2), PSD=True, value=np.eye(2))
        prob = cp.Problem(cp.Minimize(cp.quad_form(x, q) - 2.0 * cp.sum(x)))
        prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        np.testing.assert_allclose(x.value, 1.0, atol=1e-3)

        q.value = 4.0 * np.eye(2)
        prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        assert prob.value == pytest.approx(-0.5, abs=1e-5)
        assert prob.solution.opt_val == pytest.approx(-0.5, abs=1e-5)
        np.testing.assert_allclose(x.value, 0.25, atol=1e-3)

    def test_scip_quad_obj_zero_weight_empty_row_duals(self) -> None:
        """Redundant zero linear rows preserve dual alignment when weight drops to zero."""
        x = cp.Variable(2, bounds=(0, 3))
        weight = cp.Parameter(nonneg=True, value=2.0)
        con_eq = x[0] + x[1] == 2
        con_ineq = x[0] >= 1
        prob = cp.Problem(
            cp.Minimize(weight * cp.sum_squares(x) + x[0] + 2.0 * x[1]),
            [x[0] - x[0] == 0, con_eq, x[1] - x[1] <= 0, con_ineq],
        )
        prob.solve(solver=cp.SCIP)
        assert prob.status == cp.OPTIMAL

        weight.value = 0.0
        prob.solve(solver=cp.SCIP)
        assert prob.status == cp.OPTIMAL
        assert prob.value == pytest.approx(2.0, abs=1e-5)
        assert con_eq.dual_value == pytest.approx(-1.0, abs=1e-5)
        assert con_ineq.dual_value == pytest.approx(0.0, abs=1e-5)

    def test_scip_quad_obj_lp_dual_cleared_on_qp_resolve(self) -> None:
        """LP duals from a zero-weight solve are cleared when re-solving as a QP."""
        x = cp.Variable(2, bounds=(0, 3))
        weight = cp.Parameter(nonneg=True, value=0.0)
        con = cp.sum(x) >= 2
        prob = cp.Problem(cp.Minimize(weight * cp.sum_squares(x) + cp.sum(x)), [con])
        prob.solve(solver=cp.SCIP)
        assert prob.status == cp.OPTIMAL
        assert con.dual_value == pytest.approx(1.0, abs=1e-5)

        weight.value = 1.0
        prob.solve(solver=cp.SCIP)
        assert prob.status == cp.OPTIMAL
        assert prob.value == pytest.approx(4.0, abs=1e-5)
        assert con.id not in prob.solution.dual_vars
        assert con.dual_value is None

    def test_scip_quad_obj_binary_diagonal_folds_linear(self) -> None:
        """Isolated diagonal binary terms fold into linear costs with no epigraph."""
        b = cp.Variable(3, boolean=True)
        weights = np.array([2.0, 4.0, 6.0])
        lin = np.array([1.5, 3.0, 5.5])
        prob = cp.Problem(
            cp.Minimize(0.5 * cp.quad_form(b, np.diag(weights)) - lin @ b),
            [cp.sum(b) >= 1],
        )
        val_quad = prob.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob.status == cp.OPTIMAL
        model = prob.solver_stats.extra_stats["model"]
        assert model.getNVars(transformed=False) == 3
        assert model.getNConss(transformed=False) == 1
        val_quad_opt = prob.solution.opt_val
        val_soc = prob.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob.status == cp.OPTIMAL
        assert val_quad == pytest.approx(-4.0, abs=1e-6)
        assert val_quad == pytest.approx(val_soc, abs=1e-6)
        assert val_quad_opt == pytest.approx(val_soc, abs=1e-6)

    def test_scip_quad_obj_infeasible_and_unbounded(self) -> None:
        """Infeasible and unbounded QPs report the expected statuses."""
        x = cp.Variable(2)
        infeas = cp.Problem(cp.Minimize(cp.sum_squares(x)), [x >= 2.0, x <= 1.0])
        infeas.solve(solver=cp.SCIP)
        assert infeas.status == cp.INFEASIBLE

        unbnd = cp.Problem(cp.Minimize(cp.square(x[0]) - x[1]))
        unbnd.solve(solver=cp.SCIP)
        assert unbnd.status == cp.UNBOUNDED

    def test_scip_quad_obj_mixed_binary_coupled_and_continuous_diagonal(self) -> None:
        """Coupled binary and continuous diagonal components match the SOC route."""
        b = cp.Variable(3, boolean=True)
        y = cp.Variable(2, bounds=(-3, 3))
        q_bin = np.array([[2.0, -0.4, 0.0], [-0.4, 2.0, -0.4], [0.0, -0.4, 2.0]])
        c_bin = np.array([1.2, 0.8, 1.5])
        prob = cp.Problem(
            cp.Minimize(0.5 * cp.quad_form(b, q_bin) - c_bin @ b + cp.sum_squares(y)),
            [cp.sum(b) >= 1, y[0] + y[1] >= 1.5],
        )
        val_quad = prob.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob.status == cp.OPTIMAL
        val_quad_opt = prob.solution.opt_val
        val_soc = prob.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob.status == cp.OPTIMAL
        assert val_quad == pytest.approx(val_soc, abs=1e-4)
        assert val_quad_opt == pytest.approx(val_soc, abs=1e-4)

    def test_scip_quad_obj_complex_hermitian(self) -> None:
        """Complex Hermitian quad_form matches the SOC route after realification."""
        x = cp.Variable(2, complex=True)
        p_herm = np.array([[2.0, 1.0 + 1.0j], [1.0 - 1.0j, 3.0]])
        prob = cp.Problem(
            cp.Minimize(cp.quad_form(x, p_herm)),
            [cp.real(x[0]) >= 1.0, cp.real(x[1]) >= 1.0],
        )
        val_quad = prob.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob.status == cp.OPTIMAL
        val_quad_opt = prob.solution.opt_val
        val_soc = prob.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob.status == cp.OPTIMAL
        assert val_quad == pytest.approx(val_soc, abs=1e-4)
        assert val_quad_opt == pytest.approx(val_soc, abs=1e-4)

    def test_scip_quad_obj_low_rank_residual(self) -> None:
        """Low-rank sum_squares(A @ y - b) matches the SOC route."""
        rng = np.random.default_rng(7)
        a_mat = rng.standard_normal((2, 5))
        b_vec = rng.standard_normal(2)
        y = cp.Variable(5)
        prob = cp.Problem(
            cp.Minimize(cp.sum_squares(a_mat @ y - b_vec) + 0.1 * cp.sum(y)),
            [y >= -0.5, cp.sum(y) == 1.0],
        )
        val_quad = prob.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob.status == cp.OPTIMAL
        val_quad_opt = prob.solution.opt_val
        val_soc = prob.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob.status == cp.OPTIMAL
        assert val_quad == pytest.approx(val_soc, abs=1e-4)
        assert val_quad_opt == pytest.approx(val_soc, abs=1e-4)

    @pytest.mark.parametrize(
        ("m", "n", "density", "rank"),
        [
            pytest.param(30, 8, 1.0, 8, id="tall_dense"),
            pytest.param(40, 12, 0.25, 12, id="sparse"),
            pytest.param(20, 10, 1.0, 4, id="rank_deficient"),
        ],
    )
    def test_scip_quad_obj_residual_least_squares_variants(
        self, m: int, n: int, density: float, rank: int
    ) -> None:
        """Continuous residual least squares match the SOC route across shapes and ranks."""
        rng = np.random.default_rng(100 + m + rank)
        a_dense = rng.standard_normal((m, rank)) @ rng.standard_normal((rank, n))
        mask = rng.random((m, n)) <= density
        a_mat = a_dense * mask
        b_vec = rng.standard_normal(m)
        x = cp.Variable(n, bounds=(-5.0, 5.0))
        prob = cp.Problem(cp.Minimize(cp.sum_squares(a_mat @ x - b_vec)))

        val_quad = prob.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob.status == cp.OPTIMAL
        val_quad_opt = prob.solution.opt_val
        val_soc = prob.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob.status == cp.OPTIMAL
        assert val_quad == pytest.approx(val_soc, abs=1e-4)
        assert val_quad_opt == pytest.approx(val_soc, abs=1e-4)

    def test_scip_quad_obj_diagonal_stays_direct(self) -> None:
        """Diagonal continuous and integer objectives stay in a single direct epigraph."""
        from cvxpy.reductions.solvers.conic_solvers.scip_conif import SCIP

        x = cp.Variable(4, bounds=(-2.0, 2.0))
        z = cp.Variable(4, integer=True, bounds=(0, 3))
        controls = [
            cp.Problem(cp.Minimize(cp.sum_squares(x)), [cp.sum(x) == 1.0]),
            cp.Problem(cp.Minimize(cp.sum_squares(x)), [x == np.ones(4)]),
            cp.Problem(
                cp.Minimize(cp.quad_form(x, np.diag([1.0, 2.0, 3.0, 4.0]))),
                [cp.sum(x) == 1.0],
            ),
            cp.Problem(cp.Minimize(cp.sum_squares(z)), [cp.sum(z) == 3]),
        ]
        for prob in controls:
            data, _, _ = prob.get_problem_data(cp.SCIP, solver_opts={"use_quad_obj": True})
            _, direct_blocks, factored_blocks = SCIP._select_quad_obj(data)
            assert direct_blocks
            assert not factored_blocks

    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_residual_parameter_update(self, use_quad_obj: bool) -> None:
        """Re-solving after updating a parameterized residual matrix updates cleanly."""
        a_param = cp.Parameter((4, 2))
        b_vec = np.array([1.0, 2.0, 3.0, 4.0])
        x = cp.Variable(2)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(a_param @ x - b_vec)))

        a_param.value = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]])
        val1 = prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        expected1 = float(np.linalg.lstsq(a_param.value, b_vec, rcond=None)[1].item())
        assert prob.status == cp.OPTIMAL
        assert val1 == pytest.approx(expected1, abs=1e-5)
        assert prob.solution.opt_val == pytest.approx(expected1, abs=1e-5)

        a_param.value = np.array([[2.0, 1.0], [0.0, 0.0], [1.0, -1.0], [0.0, 3.0]])
        val2 = prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        expected2 = float(np.linalg.lstsq(a_param.value, b_vec, rcond=None)[1].item())
        assert prob.status == cp.OPTIMAL
        assert val2 == pytest.approx(expected2, abs=1e-5)
        assert prob.solution.opt_val == pytest.approx(expected2, abs=1e-5)

    def test_scip_quad_obj_coupled_block_reconstruction_and_singular_fallback(self) -> None:
        """Small coupled PD blocks preserve factor reconstruction; singular blocks solve cleanly."""
        from cvxpy.reductions.solvers.conic_solvers.scip_conif import SCIP

        scales = np.array([1e2, 1e1, 1.0, 1e-1])
        corr = np.array(
            [
                [1.0, 0.4, 0.1, 0.0],
                [0.4, 1.0, 0.3, 0.1],
                [0.1, 0.3, 1.0, 0.4],
                [0.0, 0.1, 0.4, 1.0],
            ]
        )
        q_mat = np.outer(scales, scales) * corr
        u_star = np.array([0.25, -0.5, 1.0, 2.0])
        c_vec = q_mat @ u_star
        u = cp.Variable(4)
        z = cp.Variable(bounds=(0.0, 1e5))
        prob = cp.Problem(
            cp.Minimize(
                0.5 * cp.quad_form(u, q_mat) - c_vec @ u + 1e-8 * cp.square(z) - 4e-4 * z
            )
        )
        data, _, _ = prob.get_problem_data(cp.SCIP, solver_opts={"use_quad_obj": True})
        _, direct_blocks, factored_blocks = SCIP._select_quad_obj(data)
        assert len(direct_blocks) == 1
        assert len(factored_blocks) == 1
        comp_vars, f_mat, block_scale = factored_blocks[0]
        p_sym = 0.5 * (data[cp.settings.P] + data[cp.settings.P].T)
        p_sub = 0.5 * p_sym.toarray()[np.ix_(comp_vars, comp_vars)]
        reconstructed = block_scale * (f_mat.T @ f_mat).toarray()
        np.testing.assert_allclose(reconstructed, p_sub, rtol=1e-10, atol=1e-10)

        expected = float(-0.5 * c_vec @ u_star - 4.0)
        val = prob.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob.status == cp.OPTIMAL
        assert val == pytest.approx(expected, abs=1e-4)
        assert prob.solution.opt_val == pytest.approx(expected, abs=1e-4)
        np.testing.assert_allclose(u.value, u_star, atol=1e-2)
        assert z.value == pytest.approx(20000.0, abs=1.0)

        # Rank-deficient small coupled PSD block must solve cleanly to the exact optimum.
        diff = np.diff(np.eye(4), axis=0)
        lap = diff.T @ diff
        target = np.array([0.0, 1.0, 0.0, 1.0])
        w = cp.Variable(4, bounds=(0.0, 1.0))
        prob_sing = cp.Problem(
            cp.Minimize(cp.quad_form(w, lap, assume_PSD=True) - 2.0 * (lap @ target) @ w),
            [cp.sum(w) == target.sum()],
        )
        val_sing = prob_sing.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob_sing.status == cp.OPTIMAL
        val_sing_opt = prob_sing.solution.opt_val
        val_sing_soc = prob_sing.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob_sing.status == cp.OPTIMAL
        assert val_sing == pytest.approx(-3.0, abs=1e-4)
        assert val_sing_opt == pytest.approx(-3.0, abs=1e-4)
        assert val_sing == pytest.approx(val_sing_soc, abs=1e-4)

    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_large_coupled_sparse_factor(self, use_quad_obj: bool) -> None:
        """Coupled blocks factor via equilibrated sparse_cholesky and solve accurately."""
        from cvxpy.reductions.solvers.conic_solvers.scip_conif import SCIP

        n = 20
        q_mat = (
            np.diag(np.full(n, 2.5))
            + np.diag(np.full(n - 1, -0.5), 1)
            + np.diag(np.full(n - 1, -0.5), -1)
        )
        x_star = np.linspace(-1.0, 1.0, n)
        c_vec = q_mat @ x_star
        y = cp.Variable(n, bounds=(-2.0, 2.0))
        prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(y, q_mat) - c_vec @ y))

        data, _, _ = prob.get_problem_data(cp.SCIP, solver_opts={"use_quad_obj": True})
        _, direct_blocks, factored_blocks = SCIP._select_quad_obj(data)
        assert not direct_blocks
        assert len(factored_blocks) == 1
        comp_vars, f_mat, block_scale = factored_blocks[0]
        assert comp_vars.size == n
        p_sym = 0.5 * (data[cp.settings.P] + data[cp.settings.P].T)
        p_sub = 0.5 * p_sym.toarray()[np.ix_(comp_vars, comp_vars)]
        np.testing.assert_allclose(
            block_scale * (f_mat.T @ f_mat).toarray(), p_sub, rtol=1e-10, atol=1e-10
        )

        expected = float(-0.5 * c_vec @ x_star)
        val = prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        assert val == pytest.approx(expected, abs=1e-4)
        assert prob.solution.opt_val == pytest.approx(expected, abs=1e-4)
        np.testing.assert_allclose(y.value, x_star, atol=1e-2)

    def test_scip_quad_obj_factor_failure_falls_back_to_direct(self) -> None:
        """A slightly indefinite assume_PSD block falls back to a direct epigraph."""
        from cvxpy.reductions.solvers.conic_solvers.scip_conif import SCIP

        x = cp.Variable(2, bounds=(-1.0, 1.0))
        q_noisy = np.array([[1.0, 1.0 + 1e-4], [1.0 + 1e-4, 1.0]])
        prob = cp.Problem(cp.Minimize(cp.quad_form(x, q_noisy, assume_PSD=True) - x[0]))

        data, _, _ = prob.get_problem_data(cp.SCIP, solver_opts={"use_quad_obj": True})
        _, direct_blocks, factored_blocks = SCIP._select_quad_obj(data)
        assert len(direct_blocks) == 1
        assert not factored_blocks

        prob.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob.status == cp.OPTIMAL

    def test_scip_quad_obj_binary_coupling_routing_and_component_atomicity(self) -> None:
        """Strongly coupled binary blocks factor into SOC; diag-dominant blocks stay direct.

        Verifies:
        1. A strongly coupled factor-type binary QP (off-diagonal mass > 4 * diagonal mass)
           routes to a factored SOC and matches the SOC fallback optimum.
        2. A diagonally dominant binary block with both O(1) and < 1e-2 cross terms stays
           atomic in a single direct epigraph rather than splitting across epigraphs.
        """
        from cvxpy.reductions.solvers.conic_solvers.scip_conif import SCIP

        rng = np.random.default_rng(4)
        m_mat = rng.standard_normal((4, 16))
        q_factor = m_mat.T @ m_mat + 0.25 * np.eye(16)
        c_factor = rng.uniform(1.0, 6.0, 16)
        b_fac = cp.Variable(16, boolean=True)
        prob_fac = cp.Problem(
            cp.Minimize(0.5 * cp.quad_form(b_fac, q_factor) - c_factor @ b_fac),
            [cp.sum(b_fac) <= 5],
        )
        data_fac, _, _ = prob_fac.get_problem_data(cp.SCIP, solver_opts={"use_quad_obj": True})
        _, direct_blocks, factored_blocks = SCIP._select_quad_obj(data_fac)
        assert not direct_blocks
        assert len(factored_blocks) == 1

        val_q = prob_fac.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob_fac.status == cp.OPTIMAL
        val_s = prob_fac.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob_fac.status == cp.OPTIMAL
        assert val_q == pytest.approx(val_s, abs=1e-4)

        b_mix = cp.Variable(3, boolean=True)
        q_mix = np.array([[2.0, -0.5, 1e-3], [-0.5, 2.0, -0.5], [1e-3, -0.5, 2.0]])
        prob_mix = cp.Problem(
            cp.Minimize(0.5 * cp.quad_form(b_mix, q_mix) - np.array([1.2, 0.8, 1.5]) @ b_mix),
            [cp.sum(b_mix) >= 1],
        )
        data_mix, _, _ = prob_mix.get_problem_data(cp.SCIP, solver_opts={"use_quad_obj": True})
        _, direct_blocks_m, factored_blocks_m = SCIP._select_quad_obj(data_mix)
        assert len(direct_blocks_m) == 1
        assert not factored_blocks_m
        val_mq = prob_mix.solve(solver=cp.SCIP, use_quad_obj=True)
        val_ms = prob_mix.solve(solver=cp.SCIP, use_quad_obj=False)
        assert val_mq == pytest.approx(val_ms, abs=1e-5)

    def test_scip_quad_obj_extreme_scales_and_column_clamping(self) -> None:
        """High-curvature residuals, extreme binary/tiny curvatures, and small A entries stay exact.

        Verifies four edge cases without amplifying SCIP's feasibility tolerance
        or dropping small constraint coefficients below SCIP's epsilon:
        1. High-curvature residual least squares (5e5, 1e6).
        2. High-curvature coupled binary QP (1e10) and tiny-curvature QPs (1e-12).
        3. Column scaling clamped when linear constraint coefficients are small.
        4. Lifted 2-variable equality alias propagation on unconstrained high-curvature QPs.
        """
        a_eye = np.eye(2)
        b_zero = np.zeros(2)
        for scale in (5e5, 1e6):
            x_star = np.sqrt(0.5 / scale)
            lin = 2.0 * scale * x_star
            xr = cp.Variable(2, bounds=(0.0, 4.0 * x_star))
            prob_r = cp.Problem(
                cp.Minimize(scale * cp.sum_squares(a_eye @ xr - b_zero) - lin * cp.sum(xr))
            )
            val_r = prob_r.solve(solver=cp.SCIP, warm_start=False)
            assert prob_r.status == cp.OPTIMAL
            assert val_r == pytest.approx(-1.0, abs=1e-4)
            assert prob_r.solution.opt_val == pytest.approx(-1.0, abs=1e-4)
            np.testing.assert_allclose(xr.value, [x_star, x_star], rtol=1e-2)

        b = cp.Variable(2, boolean=True)
        q_bin = 1e10 * np.array([[1.0, -1.0], [-1.0, 1.0]])
        prob_bin = cp.Problem(
            cp.Minimize(cp.quad_form(b, q_bin) - (1e10 - 100.0) * b[0] + 2e10 * b[1])
        )
        val_b = prob_bin.solve(solver=cp.SCIP, warm_start=False)
        assert prob_bin.status == cp.OPTIMAL
        np.testing.assert_allclose(b.value, [0.0, 0.0], atol=1e-6)
        assert val_b == pytest.approx(0.0, abs=1e-4)
        assert prob_bin.solution.opt_val == pytest.approx(0.0, abs=1e-4)

        w = cp.Variable(2, bounds=(0.0, 1e7))
        p_tiny = np.array([[1e-12, 0.5e-12], [0.5e-12, 1e-12]])
        prob_tiny = cp.Problem(cp.Minimize(cp.quad_form(w, p_tiny) - 6e-6 * cp.sum(w)))
        val_t = prob_tiny.solve(solver=cp.SCIP, warm_start=False)
        assert prob_tiny.status == cp.OPTIMAL
        assert val_t == pytest.approx(-12.0, abs=1e-4)
        assert prob_tiny.solution.opt_val == pytest.approx(-12.0, abs=1e-4)

        xs = cp.Variable()
        prob_small_a = cp.Problem(cp.Minimize(1e12 * cp.square(xs)), [1e-3 * xs == 1e-3])
        prob_small_a.solve(solver=cp.SCIP, warm_start=False)
        assert prob_small_a.status == cp.OPTIMAL
        assert xs.value == pytest.approx(1.0, abs=1e-5)

        prob_1e18 = cp.Problem(cp.Minimize(1e18 * cp.square(xs)), [xs == 1.0])
        prob_1e18.solve(solver=cp.SCIP, warm_start=False)
        assert prob_1e18.status == cp.OPTIMAL
        assert xs.value == pytest.approx(1.0, abs=1e-5)

        x2 = cp.Variable(2)
        prob_unc = cp.Problem(
            cp.Minimize(1e8 * cp.square(x2[0]) + cp.square(x2[1]) - 1e4 * x2[0] - 2.0 * x2[1])
        )
        val_u = prob_unc.solve(solver=cp.SCIP, warm_start=False)
        assert prob_unc.status == cp.OPTIMAL
        assert val_u == pytest.approx(-1.25, abs=1e-4)
        assert prob_unc.solution.opt_val == pytest.approx(-1.25, abs=1e-4)
        np.testing.assert_allclose(x2.value, [5e-5, 1.0], rtol=1e-3)

    def test_scip_quad_obj_multistart_default_and_override(self) -> None:
        """Disable multistart on continuous convex NLPs while honoring overrides and MIPs."""
        x = cp.Variable(2, bounds=(0.0, 3.0))
        prob_cont = cp.Problem(cp.Minimize(cp.sum_squares(x) - cp.sum(x)), [cp.sum(x) >= 1.0])

        prob_cont.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob_cont.status == cp.OPTIMAL
        assert (
            prob_cont.solver_stats.extra_stats["model"].getParam("heuristics/multistart/freq")
            == -1
        )

        prob_cont.solve(solver=cp.SCIP, use_quad_obj=False)
        assert prob_cont.status == cp.OPTIMAL
        assert (
            prob_cont.solver_stats.extra_stats["model"].getParam("heuristics/multistart/freq")
            == -1
        )

        prob_cont.solve(
            solver=cp.SCIP,
            use_quad_obj=True,
            scip_params={"heuristics/multistart/freq": 0},
        )
        assert prob_cont.status == cp.OPTIMAL
        assert (
            prob_cont.solver_stats.extra_stats["model"].getParam("heuristics/multistart/freq")
            == 0
        )

        z = cp.Variable(2, integer=True, bounds=(0, 3))
        prob_mip = cp.Problem(cp.Minimize(cp.sum_squares(z)), [cp.sum(z) == 2])
        prob_mip.solve(solver=cp.SCIP, use_quad_obj=True)
        assert prob_mip.status == cp.OPTIMAL
        assert (
            prob_mip.solver_stats.extra_stats["model"].getParam("heuristics/multistart/freq")
            == 0
        )

    @pytest.mark.parametrize("use_quad_obj", [True, False], ids=["retained", "soc"])
    def test_scip_quad_obj_bounded_weighted_continuous_diagonal(
        self, use_quad_obj: bool
    ) -> None:
        """Bounded weighted continuous diagonal QPs reach the exact optimum on both routes."""
        n = 30
        rng = np.random.default_rng(42)
        weights = rng.uniform(0.5, 4.0, n)
        x_star = rng.uniform(0.2, 2.8, n)
        lin = weights * x_star
        x = cp.Variable(n, bounds=(0.0, 3.0))
        prob = cp.Problem(
            cp.Minimize(0.5 * cp.quad_form(x, np.diag(weights)) - lin @ x),
            [cp.sum(x) <= 1.2 * x_star.sum(), cp.sum(x) >= 0.8 * x_star.sum()],
        )
        expected = float(-0.5 * lin @ x_star)
        val = prob.solve(solver=cp.SCIP, use_quad_obj=use_quad_obj)
        assert prob.status == cp.OPTIMAL
        assert val == pytest.approx(expected, abs=1e-4)
        assert prob.solution.opt_val == pytest.approx(expected, abs=1e-4)
        np.testing.assert_allclose(x.value, x_star, atol=1e-2)


# We can't inherit from unittest.TestCase since we access some advanced pytest features.
# As a result, we use the pytest skipif decorator instead of unittest.skipUnless.
@pytest.mark.skipif('HIGHS' not in INSTALLED_SOLVERS, reason="HiGHS is not installed.")
class TestHIGHS:
    @pytest.mark.parametrize(
        "problem",
        [
            StandardTestLPs.test_lp_0,
            StandardTestLPs.test_lp_1,
            StandardTestLPs.test_lp_2,
            StandardTestLPs.test_lp_3,
            StandardTestLPs.test_lp_4,
            StandardTestLPs.test_lp_5,
            StandardTestLPs.test_mi_lp_0,
            StandardTestLPs.test_mi_lp_1,
            StandardTestLPs.test_mi_lp_2,
            StandardTestLPs.test_mi_lp_3,
            StandardTestLPs.test_mi_lp_4,
            StandardTestLPs.test_mi_lp_5,
            StandardTestLPs.test_mi_lp_6,
        ],
    )
    def test_highs_solving(self, problem) -> None:
        # HACK needed to use the HiGHS conic interface rather than
        # the QP interface for LPs.
        from cvxpy.reductions.solvers.conic_solvers.highs_conif import HIGHS
        solver = HIGHS()
        solver.name = lambda: "HIGHS CONIC"
        problem(solver=solver)

    @pytest.mark.parametrize(
        ["problem", "confirmation_string"],
        [
            (StandardTestLPs.test_lp_2, "Solving LP with useful basis"),
            (StandardTestLPs.test_mi_lp_2, "Assessing feasibility of MIP"),
        ],
    )
    def test_highs_warm_start(self, problem, confirmation_string, capfd) -> None:
        """Test that HiGHS actually gets warm started for each problem type.

        Args:
            problem: LP or MIP.
            confirmation_string: Regex that confirms that HiGHS was warm started.
            capfd: Captures stdout to search for confirmation_string.
        """
        p = problem(cp.HIGHS, verbose=True)
        p.prob.solve(cp.HIGHS, warm_start=True, verbose=True)
        captured = capfd.readouterr()
        assert re.search(confirmation_string, captured.out) is not None

    def test_highs_validate_column_name(self) -> None:
        """Test that HiGHS column name check is working correctly.

        For more information about the rules, see:
        cvxpy.reductions.solvers.conic_solvers.highs_conif.INVALID_COLUMN_NAME_MESSAGE_TEMPLATE
        """
        from cvxpy.reductions.solvers.conic_solvers.highs_conif import validate_column_name

        must_not_be_a_keyword = set(
            ["st", "bounds", "min", "max", "bin", "binary", "gen", "semi", "end"]
        )
        must_not_begin_with = set(string.digits + "eE.=()<>[]")
        may_contain = set(string.ascii_letters + string.digits + "\"!#$%&/}{,;?@_‘’'`|~.=()<>")
        must_not_contain = set(string.printable) - set(may_contain)
        may_begin_with = (set(may_contain) - set(must_not_begin_with)).union(
            set(must_not_be_a_keyword) - set(["end"])
        )

        # Happy path: valid names
        valid_names = (
            ["a" * 255]
            + [single_char_name for single_char_name in may_begin_with - must_not_be_a_keyword]
            + [name for beginning, contains in zip(may_begin_with, may_contain)
               if (name := f"{beginning}{contains}") not in must_not_be_a_keyword]
        )
        for name in valid_names:
            validate_column_name(name)

        # Unhappy path: invalid names
        invalid_names = (
            ["a" * 256]
            + [keyword for keyword in must_not_be_a_keyword]
            + [f"{beginning}_with" for beginning in must_not_begin_with]
            + [f"a_{containing}_name" for containing in must_not_contain]
        )
        for name in invalid_names:
            with pytest.raises(ValueError):
                validate_column_name(name)

    @pytest.mark.parametrize(
        "variables",
        [
            [
                cp.Variable(name="var_with_no_shape"),
                cp.Variable(name="var_with_shape_1", shape=1),
                cp.Variable(name="var_with_shape_2_by_2_by_2", shape=[2, 2, 2]),
                cp.Variable(name="nonneg_var_with_no_shape", nonneg=True),
                cp.Variable(name="nonneg_var_with_shape_1", nonneg=True, shape=1),
                cp.Variable(name="nonneg_var_with_shape_2_by_2", nonneg=True, shape=[2, 2]),
                cp.Variable(name="boolean_variable_to_test_conif", boolean=True),
            ],
            [
                cp.Variable(name="var_with_no_shape"),
                cp.Variable(name="var_with_shape_1", shape=1),
                cp.Variable(name="var_with_shape_2_by_2_by_2", shape=[2, 2, 2]),
                cp.Variable(name="nonneg_var_with_no_shape", nonneg=True),
                cp.Variable(name="nonneg_var_with_shape_1", nonneg=True, shape=1),
                cp.Variable(name="nonneg_var_with_shape_2_by_2", nonneg=True, shape=[2, 2]),
                cp.Variable(name="no_boolean_variable_to_test_qpif", boolean=False),
            ],
        ],
    )
    def test_highs_written_model_contains_variable_names(self, variables, capfd) -> None:
        """Test that HiGHS actually receives and writes out the variable names.

        Args:
            variables: List of cvxpy variables to be used in the test.
            capfd: Captures stdout to search for confirmation_string.
        """
        prob = cp.Problem(cp.Minimize(cp.sum(cp.sum(variables))), [cp.sum(cp.sum(variables)) >= 1])

        fd, model_path = tempfile.mkstemp(suffix=".lp")
        os.close(fd)
        try:
            prob.solve(cp.HIGHS, verbose=True, write_model_file=model_path)

            captured = capfd.readouterr().out
            # Check that the model is written to the file
            assert re.search(
                rf"\nWriting the model to {re.escape(model_path)}\n", captured
            ), f"Expected model file to be written to {model_path}."

            # Check that the model contains the variable names as expected.
            # We search the entire model file because some variables (e.g.,
            # nonneg variables with BOUNDED_VARIABLES=True) may not appear
            # in the bounds section when their bounds match the LP default.
            with open(model_path, "r", encoding="utf-8") as model_file:
                model = model_file.read()

            for expected_var in variables:
                if expected_var.ndim == 0:
                    # Scalar variables appear by their plain name.
                    assert expected_var.name() in model, (
                        f"Expected variable {expected_var.name()} to appear "
                        f"in the model file."
                    )
                else:
                    # Array variables appear as name(idx) entries (parentheses,
                    # not brackets, because HiGHS uses [] for quadratic objectives).
                    sanitized_name = expected_var.name().replace("[", "(").replace("]", ")")
                    actual_var_count = len(re.findall(
                        re.escape(sanitized_name) + r"\(", model
                    ))
                    # Each element appears at least twice (objective + constraint),
                    # and possibly once more in the bounds section.
                    assert actual_var_count >= expected_var.size, (
                        f"Expected variable {sanitized_name} to appear "
                        f"at least {expected_var.size} times in the model file "
                        f"but found {actual_var_count}."
                    )
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.remove(model_path)

    def test_highs_nonstandard_name(self) -> None:
        """Test HiGHS solver with non-capitalized solver name."""
        # https://github.com/cvxpy/cvxpy/issues/2751
        StandardTestLPs.test_lp_0(solver="HiGHS")

    @pytest.mark.parametrize(
        "problem",
        # it is enough to validate the options with one problem from each type
        [StandardTestLPs.test_lp_0, StandardTestLPs.test_mi_lp_0],
    )
    def test_highs_options(self, problem) -> None:
        with pytest.raises(ValueError):
            problem(solver=cp.HIGHS, highs_options={"invalid_highs_option": None})

        with pytest.raises(ValueError):
            problem(solver=cp.HIGHS, invalid_highs_option=None)

        invalid_value = "_invalid_value_"
        with pytest.raises(ValueError):
            problem(solver=cp.HIGHS, highs_options={"threads": invalid_value})

        with pytest.raises(ValueError):
            problem(solver=cp.HIGHS, threads=invalid_value)

        # Duplicate options
        with pytest.raises(TypeError):
            problem(solver=cp.HIGHS, presolve="off", highs_options=dict(presolve="off"))

        # Happy path
        highs_options = {
            "solver": "simplex",  # string option -- also `"solver"` shouldn't name-clash
            "output_flag": True,  # bool option
            "time_limit": 0.123,  # double option
            "random_seed": 1234,  # int option
            # no need to optimize for real
            "mip_rel_gap": 1.0,
            "primal_feasibility_tolerance": 1e-3,
            "dual_feasibility_tolerance": 1e-3,
            # advanced option, not available on HighsOptions
            "presolve_rule_off": 2**10,
        }
        problem(solver=cp.HIGHS, highs_options=highs_options)


class TestAllSolvers(BaseTest):

    def setUp(self) -> None:
        self.a = cp.Variable(name='a')
        self.b = cp.Variable(name='b')
        self.c = cp.Variable(name='c')

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')
        self.z = cp.Variable(2, name='z')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_installed_solvers(self) -> None:
        """Test the list of installed solvers.
        """
        from cvxpy.reductions.solvers.defines import (
            INSTALLED_SOLVERS,
            SOLVER_MAP_CONIC,
            SOLVER_MAP_QP,
        )
        prob = cp.Problem(cp.Minimize(cp.norm(self.x, 1) + 1.0), [self.x == 0])
        for solver in SOLVER_MAP_CONIC.keys():
            if solver in INSTALLED_SOLVERS:
                if solver is cp.MOSEK and not is_mosek_available():
                    pass
                elif solver is cp.KNITRO and not is_knitro_available():
                    pass
                # OR-Tools >= 9.14 bundles HiGHS inside libortools.so.
                # Loading both in the same process causes native symbol
                # conflicts (google/or-tools#5246); GLOP/PDLP coverage
                # is provided by TestGLOP/TestPDLP in the isolated
                # -m ortools pytest invocation.
                elif solver in ("GLOP", "PDLP"):
                    pass
                else:
                    prob.solve(solver=solver)
                    self.assertAlmostEqual(prob.value, 1.0)
                    self.assertItemsAlmostEqual(self.x.value, [0, 0])
            else:
                with self.assertRaises(Exception) as cm:
                    prob.solve(solver=solver)
                self.assertEqual(str(cm.exception), "The solver %s is not installed." % solver)

        for solver in SOLVER_MAP_QP.keys():
            if solver in INSTALLED_SOLVERS:
                if solver is cp.KNITRO and not is_knitro_available():
                    pass
                else:
                    prob.solve(solver=solver)
                    self.assertItemsAlmostEqual(self.x.value, [0, 0])
            else:
                with self.assertRaises(Exception) as cm:
                    prob.solve(solver=solver)
                self.assertEqual(str(cm.exception), "The solver %s is not installed." % solver)

    def test_mixed_integer_behavior(self) -> None:
        x = cp.Variable(2, name='x', integer=True)
        objective = cp.Minimize(cp.sum(x))
        prob = cp.Problem(objective, [x >= 0])
        if INSTALLED_MI_SOLVERS == [cp.ECOS_BB]:
            with pytest.raises(cp.error.SolverError, match="You need a mixed-integer "
                                                           "solver for this model"):
                prob.solve()
        elif is_mosek_available() and cp.MOSEK in INSTALLED_MI_SOLVERS:
            prob.solve(solver=cp.MOSEK)
            self.assertItemsAlmostEqual(x.value, [0, 0])
        elif cp.HIGHS in INSTALLED_MI_SOLVERS:
            prob.solve(solver=cp.HIGHS)
            self.assertItemsAlmostEqual(x.value, [0, 0])
        else:
            pass


@unittest.skipUnless('ECOS' in INSTALLED_SOLVERS, 'ECOS_BB is not installed.')
class TestECOS_BB(unittest.TestCase):

    def test_ecos_bb_explicit_only(self) -> None:
        """Test that ECOS_BB isn't chosen by default.
        """
        x = cp.Variable(1, name='x', integer=True)
        objective = cp.Minimize(cp.sum(x))
        prob = cp.Problem(objective, [x >= 0])
        if INSTALLED_MI_SOLVERS != [cp.ECOS_BB] and is_mosek_available():
            prob.solve()
            assert prob.solver_stats.solver_name != cp.ECOS_BB
        # The optional solvers build will always have MOSEK installed.
        """
        else:
            if not is_mosek_available():
                with pytest.raises(cp.error.SolverError, match="You need a mixed-integer "
                                                            "solver for this model"):
                    prob.solve()
        """

    def test_ecos_bb_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='ECOS_BB')

    def test_ecos_bb_lp_1(self) -> None:
        # default settings
        StandardTestLPs.test_lp_1(solver='ECOS_BB')
        # require a basic feasible solution
        StandardTestLPs.test_lp_1(solver='ECOS_BB')

    def test_ecos_bb_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='ECOS_BB')

    def test_ecos_bb_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='ECOS_BB')

    def test_ecos_bb_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='ECOS_BB')

    def test_ecos_bb_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='ECOS_BB')

    def test_ecos_bb_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='ECOS_BB')

    def test_ecos_bb_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='ECOS_BB')

    def test_ecos_bb_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='ECOS_BB')

    def test_ecos_bb_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='ECOS_BB')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='ECOS_BB')

    def test_ecos_bb_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='ECOS_BB')

    def test_ecos_bb_exp_soc_1(self) -> None:
        StandardTestMixedCPs.test_exp_soc_1(solver='ECOS_BB')

    def test_ecos_bb_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver='ECOS_BB')

    @pytest.mark.skip(reason="Known bug in ECOS BB")
    def test_ecos_bb_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver='ECOS_BB')

    def test_ecos_bb_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver='ECOS_BB')

    def test_ecos_bb_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver='ECOS_BB')

    @pytest.mark.skip(reason="Known bug in ECOS BB")
    def test_ecos_bb_mi_socp_1(self) -> None:
        StandardTestSOCPs.test_mi_socp_1(solver='ECOS_BB')


class TestSCIPY(unittest.TestCase):

    def test_scipy_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='SCIPY')

    def test_scipy_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='SCIPY')

    def test_scipy_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='SCIPY')

    def test_scipy_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='SCIPY')

    def test_scipy_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='SCIPY')

    def test_scipy_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='SCIPY')

    def test_scipy_lp_solver_stats(self) -> None:
        sth = StandardTestLPs.test_lp_0(solver='SCIPY')

        # Equal because presolve might directly find the solution in 0 iterations
        self.assertGreaterEqual(sth.prob.solver_stats.num_iters, 0)

    @unittest.skipUnless('SCIPY' in INSTALLED_MI_SOLVERS, 'SCIPY version cannot solve MILPs')
    def test_scipy_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver='SCIPY')

    @unittest.skipUnless('SCIPY' in INSTALLED_MI_SOLVERS, 'SCIPY version cannot solve MILPs')
    def test_scipy_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver='SCIPY')

    @unittest.skipUnless('SCIPY' in INSTALLED_MI_SOLVERS, 'SCIPY version cannot solve MILPs')
    def test_scipy_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver='SCIPY')

    @unittest.skipUnless('SCIPY' in INSTALLED_MI_SOLVERS, 'SCIPY version cannot solve MILPs')
    def test_scipy_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver='SCIPY')

    @unittest.skipUnless('SCIPY' in INSTALLED_MI_SOLVERS, 'SCIPY version cannot solve MILPs')
    def test_scipy_mi_lp_4(self) -> None:
        StandardTestLPs.test_mi_lp_4(solver='SCIPY')

    @unittest.skipUnless('SCIPY' in INSTALLED_MI_SOLVERS, 'SCIPY version cannot solve MILPs')
    def test_scipy_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver='SCIPY')

    @unittest.skipUnless('SCIPY' in INSTALLED_MI_SOLVERS, 'SCIPY version cannot solve MILPs')
    def test_scipy_mi_time_limit_reached(self) -> None:
        sth = sths.mi_lp_7()

        # We only check that the option does not raise an error.
        sth.solve(solver='SCIPY', scipy_options={"time_limit": 0.1})

    @unittest.skipUnless('SCIPY' in INSTALLED_MI_SOLVERS, 'SCIPY version cannot solve MILPs')
    def test_scipy_mi_solver_stats(self) -> None:
        sth = sths.mi_lp_7()
        sth.solve(solver='SCIPY')

        self.assertTrue("mip_gap" in sth.prob.solver_stats.extra_stats)
        self.assertTrue("mip_node_count" in sth.prob.solver_stats.extra_stats)
        self.assertTrue("mip_dual_bound" in sth.prob.solver_stats.extra_stats)

    def test_scipy_lp_bound_attr(self) -> None:
        StandardTestLPs.test_lp_bound_attr(solver='SCIPY')


@unittest.skipUnless('COPT' in INSTALLED_SOLVERS, 'COPT is not installed.')
class TestCOPT(unittest.TestCase):

    def test_copt_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='COPT')

    def test_copt_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='COPT')

    def test_copt_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='COPT')

    def test_copt_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='COPT')

    def test_copt_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='COPT')

    def test_copt_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='COPT')

    def test_copt_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='COPT')

    def test_copt_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='COPT', places=3)

    def test_copt_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='COPT')

    def test_copt_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='COPT')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='COPT')

    def test_copt_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='COPT')

    def test_copt_exp_soc_1(self) -> None:
        # Tighten tolerances so the exponential-cone dual values converge
        # to the 3 decimal places the test checks.
        StandardTestMixedCPs.test_exp_soc_1(solver='COPT', FeasTol=1e-9, DualTol=1e-9)

    def test_copt_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver='COPT')

    def test_copt_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver='COPT')

    def test_copt_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver='COPT')

    def test_copt_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver='COPT')

    def test_copt_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver='COPT')

    def test_copt_mi_lp_inf_or_unb(self) -> None:
        """COPT status 4 must map to the INFEASIBLE_OR_UNBOUNDED status
        string, not the s.INF_OR_UNB status list (which made unpack raise).
        """
        y = cp.Variable(integer=True)
        prob = cp.Problem(cp.Minimize(y), [y <= 10])
        prob.solve(solver='COPT')
        self.assertEqual(prob.status, cp.settings.INFEASIBLE_OR_UNBOUNDED)

    def test_copt_mi_socp_1(self) -> None:
        StandardTestSOCPs.test_mi_socp_1(solver='COPT', places=3)

    def test_copt_mi_socp_2(self) -> None:
        StandardTestSOCPs.test_mi_socp_2(solver='COPT')

    def test_copt_sdp_1min(self) -> None:
        StandardTestSDPs.test_sdp_1min(solver='COPT')

    def test_copt_sdp_1max(self) -> None:
        StandardTestSDPs.test_sdp_1max(solver='COPT')

    def test_copt_sdp_2(self) -> None:
        StandardTestSDPs.test_sdp_2(solver='COPT')

    def test_copt_params(self) -> None:
        n = 10
        m = 4
        np.random.seed(0)
        A = np.random.randn(m, n)
        x = np.random.randn(n)
        y = A.dot(x)

        # Solve a simple basis pursuit problem for testing purposes.
        z = cp.Variable(n)
        objective = cp.Minimize(cp.norm1(z))
        constraints = [A @ z == y]
        problem = cp.Problem(objective, constraints)

        with self.assertRaises(AttributeError):
            problem.solve(solver=cp.COPT, invalid_kwarg=None)

        # Valid arg.
        problem.solve(solver=cp.COPT, feastol=1e-9)

    def test_copt_lp_bound_attr(self) -> None:
        StandardTestLPs.test_lp_bound_attr(solver='COPT', duals=False)

    def test_copt_sdp_bound_attr(self) -> None:
        """Test COPT PSD path with variable bounds.

        Exercises the PSD branch in copt_conif.py where bounds are
        converted to explicit inequality constraints for loadConeMatrix.
        Uses tight bounds so the bound constraint is active.
        """
        X = cp.Variable((2, 2), symmetric=True)
        t = cp.Variable(bounds=[2, 5])
        prob = cp.Problem(cp.Minimize(t), [X >> 0, cp.trace(X) == 1])
        prob.solve(solver='COPT')
        self.assertAlmostEqual(t.value, 2.0, places=3)

    def test_copt_infeasible_lp_ineq(self) -> None:
        # Verifies COPT returns a valid dual Farkas infeasibility certificate.
        StandardTestInfeasibleProblems.test_lp_ineq_constraints(solver='COPT')

    def test_copt_infeasible_lp_eq(self) -> None:
        StandardTestInfeasibleProblems.test_lp_eq_constraints(solver='COPT')

    def test_copt_error_message(self) -> None:
        """An error raised by COPT itself (e.g. a size-limited license) must show
        up in the SolverError instead of the generic failure message.
        """
        import coptpy

        x = cp.Variable(2)
        a = cp.Variable()
        prob = cp.Problem(cp.Minimize(a), [cp.norm(x) <= a])
        error = coptpy.CoptError(4, "(LICENSE) Fail to solve problem")
        with mock.patch.object(coptpy.Model, "solve", side_effect=error):
            with pytest.raises(cp.error.SolverError, match="Fail to solve") as exc_info:
                prob.solve(solver=cp.COPT)
        assert exc_info.value.__cause__ is error

    def test_copt_explicit_cone_types(self) -> None:
        """Pass explicit cone types to COPT's loadCone and loadExpCone.

        Solves a small problem with two second-order cones of different
        dimensions (3 and 4) and two exponential cones while wrapping
        ``Model.loadCone`` and ``Model.loadExpCone``. Asserts that each call
        receives explicit cone type sequences matching the cone count instead
        of ``None`` (which segfaults ``loadCone`` in coptpy 9.0.1), and checks
        the optimal value.
        """
        import coptpy

        x = cp.Variable(2)
        y = cp.Variable(3)
        t = cp.Variable(2)
        v = cp.Variable(2)
        u = cp.Variable(2)
        prob = cp.Problem(
            cp.Minimize(cp.sum(t) + cp.sum(u)),
            [
                x == np.array([3.0, 4.0]),
                y == np.array([2.0, 3.0, 6.0]),
                cp.norm2(x) <= t[0],
                cp.norm2(y) <= t[1],
                v == np.array([0.0, 1.0]),
                cp.exp(v) <= u,
            ],
        )

        orig_load_cone = coptpy.Model.loadCone
        orig_load_exp_cone = coptpy.Model.loadExpCone
        cone_calls = []
        exp_cone_calls = []

        def record_load_cone(model, ncone, types, dims, indices):
            cone_calls.append((ncone, types, list(dims)))
            return orig_load_cone(model, ncone, types, dims, indices)

        def record_load_exp_cone(model, ncone, types, indices):
            exp_cone_calls.append((ncone, types))
            return orig_load_exp_cone(model, ncone, types, indices)

        with (
            mock.patch.object(coptpy.Model, "loadCone", record_load_cone),
            mock.patch.object(coptpy.Model, "loadExpCone", record_load_exp_cone),
        ):
            prob.solve(solver=cp.COPT)

        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, 13.0 + np.e, places=4)
        self.assertEqual(
            cone_calls,
            [(2, [coptpy.COPT.CONE_QUAD, coptpy.COPT.CONE_QUAD], [3, 4])],
        )
        self.assertEqual(
            exp_cone_calls,
            [(2, [coptpy.COPT.EXPCONE_PRIMAL, coptpy.COPT.EXPCONE_PRIMAL])],
        )


@unittest.skipUnless('COSMO' in INSTALLED_SOLVERS, 'COSMO is not installed.')
class TestCOSMO(BaseTest):
    """Unit tests for COSMO solver interface."""

    def setUp(self) -> None:
        self.a = cp.Variable(name='a')
        self.b = cp.Variable(name='b')
        self.c = cp.Variable(name='c')

        self.x = cp.Variable(2, name='x')
        self.y = cp.Variable(3, name='y')
        self.z = cp.Variable(2, name='z')

        self.A = cp.Variable((2, 2), name='A')
        self.B = cp.Variable((2, 2), name='B')
        self.C = cp.Variable((3, 2), name='C')

    def test_cosmo_options(self) -> None:
        """Test that COSMO solver options work."""
        # Test basic options with simple problem
        prob = cp.Problem(cp.Minimize(cp.norm(self.x, 1) + 1.0), [self.x == 0])

        # Test with default settings
        prob.solve(solver=cp.COSMO, verbose=True)
        self.assertAlmostEqual(prob.value, 1.0)
        self.assertItemsAlmostEqual(self.x.value, [0, 0])

        # Test with custom settings
        prob.solve(solver=cp.COSMO, eps_abs=1e-4, verbose=True)
        self.assertAlmostEqual(prob.value, 1.0)
        self.assertItemsAlmostEqual(self.x.value, [0, 0])

    def test_cosmo_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver='COSMO')

    def test_cosmo_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver='COSMO')

    def test_cosmo_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver='COSMO')

    def test_cosmo_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver='COSMO')

    def test_cosmo_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver='COSMO')

    def test_cosmo_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver='COSMO')

    def test_cosmo_qp_0(self) -> None:
        StandardTestQPs.test_qp_0(solver='COSMO')

    def test_cosmo_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver='COSMO')

    def test_cosmo_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver='COSMO')

    def test_cosmo_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver='COSMO')

    def test_cosmo_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver='COSMO')
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver='COSMO')

    def test_cosmo_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver='COSMO')

    def test_cosmo_exp_soc_1(self) -> None:
        StandardTestMixedCPs.test_exp_soc_1(solver='COSMO')

    def test_cosmo_pcp_1(self) -> None:
        StandardTestPCPs.test_pcp_1(solver='COSMO')

    def test_cosmo_pcp_2(self) -> None:
        StandardTestPCPs.test_pcp_2(solver='COSMO')

    def test_cosmo_pcp_3(self) -> None:
        StandardTestPCPs.test_pcp_3(solver='COSMO')

    def test_cosmo_sdp_1min(self) -> None:
        StandardTestSDPs.test_sdp_1min(solver='COSMO')

    def test_cosmo_sdp_2(self) -> None:
        places = 3
        sth = sths.sdp_2()
        sth.solve(solver='COSMO')
        sth.verify_objective(places)
        sth.check_primal_feasibility(places)
        sth.verify_primal_values(places)
        sth.check_complementarity(places)
        sth.check_dual_domains(places)

    def test_warm_start(self) -> None:
        """Test warm starting.
        """
        x = cp.Variable(10)
        obj = cp.Minimize(cp.sum(cp.exp(x)))
        prob = cp.Problem(obj, [cp.sum(x) == 1])
        result = prob.solve(solver=cp.COSMO)
        time = prob.solver_stats.solve_time
        result2 = prob.solve(solver=cp.COSMO, warm_start=True)
        time2 = prob.solver_stats.solve_time
        self.assertAlmostEqual(result2, result, places=2)
        print(time > time2)


def is_knitro_available():
    """Check if KNITRO is installed and a license is available.

    Detection is intentionally based on environment variables rather than
    importing ``knitro``: importing it loads the native KNITRO runtime (and
    a bundled OpenMP library on macOS) into the test process, which can
    crash other solvers -- e.g. an IPOPT solve segfaults on macOS once
    knitro has been imported.
    """
    if 'KNITRO' not in INSTALLED_SOLVERS:
        return False
    return bool(
        os.environ.get('ARTELYS_LICENSE')
        or os.environ.get('ARTELYS_LICENSE_NETWORK_ADDR')
    )


@pytest.mark.knitro
@unittest.skipUnless(is_knitro_available(), 'KNITRO is not installed or license is not available.')
class TestKNITRO(BaseTest):

    def test_knitro_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver=cp.KNITRO)

    def test_knitro_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver=cp.KNITRO)

    def test_knitro_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver=cp.KNITRO)

    def test_knitro_lp_3(self) -> None:
        StandardTestLPs.test_lp_3(solver=cp.KNITRO)

    def test_knitro_lp_4(self) -> None:
        StandardTestLPs.test_lp_4(solver=cp.KNITRO)

    def test_knitro_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver=cp.KNITRO)

    def test_knitro_lp_6(self) -> None:
        StandardTestLPs.test_lp_6(solver=cp.KNITRO)

    def test_knitro_lp_bound_attr(self) -> None:
        StandardTestLPs.test_lp_bound_attr(solver=cp.KNITRO)

    def test_knitro_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(solver=cp.KNITRO)

    def test_knitro_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(solver=cp.KNITRO)

    def test_knitro_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(solver=cp.KNITRO)

    def test_knitro_socp_3(self) -> None:
        # axis 0
        StandardTestSOCPs.test_socp_3ax0(solver=cp.KNITRO)
        # axis 1
        StandardTestSOCPs.test_socp_3ax1(solver=cp.KNITRO)

    def test_knitro_socp_bounds_attr(self) -> None:
        StandardTestSOCPs.test_socp_bounds_attr(solver=cp.KNITRO)

    def test_knitro_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver=cp.KNITRO)

    def test_knitro_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver=cp.KNITRO)

    def test_knitro_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver=cp.KNITRO)

    def test_knitro_mi_lp_3(self) -> None:
        StandardTestLPs.test_mi_lp_3(solver=cp.KNITRO)

    def test_knitro_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver=cp.KNITRO)

    def test_knitro_mi_socp_1(self) -> None:
        StandardTestSOCPs.test_mi_socp_1(solver=cp.KNITRO)

    def test_knitro_mi_socp_2(self) -> None:
        StandardTestSOCPs.test_mi_socp_2(solver=cp.KNITRO)

    def test_knitro_qp_0(self) -> None:
        StandardTestQPs.test_qp_0(solver=cp.KNITRO)

    def test_knitro_expcone_1(self) -> None:
        StandardTestECPs.test_expcone_1(solver=cp.KNITRO)

    def test_knitro_pcp_1(self) -> None:
        StandardTestPCPs.test_pcp_1(solver=cp.KNITRO)

    def test_knitro_pcp_2(self) -> None:
        StandardTestPCPs.test_pcp_2(solver=cp.KNITRO)

    def test_knitro_pcp_3(self) -> None:
        StandardTestPCPs.test_pcp_3(solver=cp.KNITRO)

    def test_knitro_mi_pcp_0(self) -> None:
        StandardTestPCPs.test_mi_pcp_0(solver=cp.KNITRO)

    def test_knitro_sdp_1min(self) -> None:
        StandardTestSDPs.test_sdp_1min(solver=cp.KNITRO)

    def test_knitro_sdp_1max(self) -> None:
        StandardTestSDPs.test_sdp_1max(solver=cp.KNITRO)

    def test_knitro_sdp_2(self) -> None:
        StandardTestSDPs.test_sdp_2(solver=cp.KNITRO)

    def test_knitro_exp_soc_1(self) -> None:
        StandardTestMixedCPs.test_exp_soc_1(solver=cp.KNITRO)

    def test_knitro_sdp_pcp_1(self) -> None:
        StandardTestMixedCPs.test_sdp_pcp_1(solver=cp.KNITRO)

    def test_knitro_params(self) -> None:
        n = 10
        m = 4
        np.random.seed(0)
        A = np.random.randn(m, n)
        x = np.random.randn(n)
        y = A.dot(x)

        # Solve a simple basis pursuit problem for testing purposes.
        z = cp.Variable(n)
        objective = cp.Minimize(cp.norm1(z))
        constraints = [A @ z == y]
        problem = cp.Problem(objective, constraints)

        with self.assertRaises(Exception):
            opts = {"a": "invalid"}
            problem.solve(solver=cp.KNITRO, **opts)

        with self.assertRaises(Exception):
            opts = {"algorithm": "invalid"}
            problem.solve(solver=cp.KNITRO, **opts)

        opts = {"algorithm": 0}
        problem.solve(solver=cp.KNITRO, **opts)


@unittest.skipUnless("CUOPT" in INSTALLED_SOLVERS, "CUOPT is not installed.")
class TestCUOPT(unittest.TestCase):
    import os

    kwargs = {
        "pdlp_solver_mode": os.environ.get("CUOPT_PDLP_SOLVER_MODE", "Stable2"),
        "solver_method": os.environ.get("CUOPT_SOLVER_METHOD", 0),
    }

    def test_cuopt_lp_0(self) -> None:
        StandardTestLPs.test_lp_0(solver="CUOPT", duals=True, places=4, **TestCUOPT.kwargs)

    def test_cuopt_lp_1(self) -> None:
        StandardTestLPs.test_lp_1(solver="CUOPT", duals=True, places=4, **TestCUOPT.kwargs)

    def test_cuopt_lp_2(self) -> None:
        StandardTestLPs.test_lp_2(solver="CUOPT", duals=True, places=4, **TestCUOPT.kwargs)

    def test_cuopt_lp_3(self) -> None:
        # cuOpt's PSLP presolve returns UnboundedOrInfeasible for this
        # unbounded LP, which maps to INFEASIBLE_OR_UNBOUNDED (prob.value
        # is None rather than -inf). Assert status directly instead of
        # calling verify_objective (which would assertAlmostEqual(None, -inf)).
        # Precedent: test_pdlp_lp_4 handles the same situation for PDLP.
        sth = sths.lp_3()
        sth.solve(solver="CUOPT", duals=True, **TestCUOPT.kwargs)
        self.assertIn(
            sth.prob.status,
            [cp.settings.UNBOUNDED, cp.settings.INFEASIBLE_OR_UNBOUNDED],
        )

    def test_cuopt_lp_4(self) -> None:
        # In this case cuopt throws an exception because there are crossing
        # variable bounds x <= 0 and x >= 1
        try:
            StandardTestLPs.test_lp_4(solver="CUOPT", duals=True, places=4, **TestCUOPT.kwargs)
        except Exception as e:
            assert "crossing bounds" in str(e)

    def test_cuopt_lp_5(self) -> None:
        StandardTestLPs.test_lp_5(solver="CUOPT", duals=True, places=4, **TestCUOPT.kwargs)

    def test_cuopt_lp_6(self) -> None:
        StandardTestLPs.test_lp_5(solver="CUOPT", duals=True, places=4, **TestCUOPT.kwargs)

    def test_cuopt_lp_7(self) -> None:
        StandardTestLPs.test_lp_5(solver="CUOPT", duals=True, places=4, **TestCUOPT.kwargs)

    def test_cuopt_mi_lp_0(self) -> None:
        StandardTestLPs.test_mi_lp_0(solver="CUOPT", **TestCUOPT.kwargs)

    def test_cuopt_mi_lp_1(self) -> None:
        StandardTestLPs.test_mi_lp_1(solver="CUOPT", **TestCUOPT.kwargs)

    def test_cuopt_mi_lp_2(self) -> None:
        StandardTestLPs.test_mi_lp_2(solver="CUOPT", **TestCUOPT.kwargs)

    def test_cuopt_mi_lp_3(self) -> None:
        TestCUOPT.kwargs["time_limit"] = 5
        try:
            StandardTestLPs.test_mi_lp_3(solver="CUOPT", **TestCUOPT.kwargs)
        finally:
            del TestCUOPT.kwargs["time_limit"]

    # This is an unconstrained problem, which cuopt doesn't handle.
    # Error message from cvxpy should be returned
    def test_cuopt_mi_lp_4(self) -> None:
        try:
            StandardTestLPs.test_mi_lp_4(solver="CUOPT", **TestCUOPT.kwargs)
        except Exception as e:
            assert "cannot solve this problem" in str(e)

    def test_cuopt_mi_lp_5(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver="CUOPT", **TestCUOPT.kwargs, time_limit=5)

    def test_cuopt_mi_lp_7(self) -> None:
        StandardTestLPs.test_mi_lp_5(solver="CUOPT", **TestCUOPT.kwargs, time_limit=5)

    def test_cuopt_qp_0(self) -> None:
        StandardTestQPs.test_qp_0(solver="CUOPT", **TestCUOPT.kwargs, time_limit=5)

    socp_kwargs = {
        **kwargs,
        "solver_method": "Barrier",
        "presolve": 0,
    }

    def test_cuopt_socp_0(self) -> None:
        StandardTestSOCPs.test_socp_0(
            solver="CUOPT", duals=False, places=3, **TestCUOPT.socp_kwargs
        )

    def test_cuopt_socp_1(self) -> None:
        StandardTestSOCPs.test_socp_1(
            solver="CUOPT", duals=False, places=3, **TestCUOPT.socp_kwargs
        )

    def test_cuopt_socp_2(self) -> None:
        StandardTestSOCPs.test_socp_2(
            solver="CUOPT", duals=False, places=3, **TestCUOPT.socp_kwargs
        )

    def test_cuopt_socp_3(self) -> None:
        StandardTestSOCPs.test_socp_3ax0(
            solver="CUOPT", duals=False, places=3, **TestCUOPT.socp_kwargs
        )
        StandardTestSOCPs.test_socp_3ax1(
            solver="CUOPT", duals=False, places=3, **TestCUOPT.socp_kwargs
        )

    def test_cuopt_socp_lorentz_min_x0(self) -> None:
        """Matches cuOpt barrier Lorentz QCMATRIX smoke test (min x0, x1=1, SOC).

        x0 is unconstrained below; cuOpt still requires a non-negative lower
        bound on the lifted SOC head auxiliary variable.
        """
        x0 = cp.Variable()
        x1 = cp.Variable(nonneg=True)
        x2 = cp.Variable()
        prob = cp.Problem(cp.Minimize(x0), [x1 == 1, cp.norm(cp.hstack([x1, x2])) <= x0])
        prob.solve(solver="CUOPT", **TestCUOPT.socp_kwargs)
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, 1.0, places=3)
        self.assertAlmostEqual(x0.value, 1.0, places=3)
        self.assertAlmostEqual(x1.value, 1.0, places=3)
        self.assertAlmostEqual(x2.value, 0.0, places=3)

    def test_cuopt_mi_socp_error(self) -> None:
        sth = sths.mi_socp_1()
        with self.assertRaises(cp.error.SolverError):
            sth.solve(solver="CUOPT", **TestCUOPT.kwargs)

    def test_cuopt_mi_socp_not_advertised(self) -> None:
        """cuOpt must not advertise mixed-integer SOC support.

        Otherwise solver selection routes an MI-SOCP to cuOpt and the user
        hits a hard SolverError at solve time (see test_cuopt_mi_socp_error)
        instead of the problem being deferred to a capable backend.
        """
        # SOC is fine for continuous problems but not for mixed-integer ones.
        self.assertIn(SOC, CUOPT.SUPPORTED_CONSTRAINTS)
        self.assertNotIn(SOC, CUOPT.MI_SUPPORTED_CONSTRAINTS)

        x = cp.Variable(2, integer=True)
        mi_socp = cp.Problem(
            cp.Minimize(cp.norm(x, 2)), [x[0] + x[1] >= 3, x >= 0, x <= 5]
        )
        pf = ProblemForm(mi_socp)
        self.assertTrue(pf.is_mixed_integer())
        self.assertFalse(CUOPT().can_solve(pf))

    def test_cuopt_boolean_bounds(self) -> None:
        """Bounds on boolean variables are intersected with [0, 1], not replaced.

        Booleans become integer columns in cuOpt with bounds [0, 1]. A tighter
        user bound, such as a binary fixed to 1, must survive that step. The
        constraint makes the lost bound change the optimum: cvxpy clips the
        returned values to the variable bounds, so a problem where the bound is
        never active would pass even with the bound dropped.
        """
        x = cp.Variable(2, boolean=True, bounds=[np.array([1, 0]), np.array([1, 1])])
        prob = cp.Problem(cp.Minimize(0.5 * x[0] - x[1]), [x[0] + x[1] <= 1])
        prob.solve(solver="CUOPT", **TestCUOPT.kwargs)
        self.assertEqual(prob.status, cp.OPTIMAL)
        self.assertAlmostEqual(prob.value, 0.5, places=4)
        np.testing.assert_allclose(x.value, [1, 0], atol=1e-4)

    def test_cuopt_mi_lp_time_limit_no_incumbent(self) -> None:
        """A MILP that hits the time limit before any incumbent is found.

        cuOpt reports TimeLimit (mapped to USER_LIMIT) with an empty primal
        solution. Previously invert() tried to reshape that 0-length array
        into the variables' shape and crashed with a ValueError; the status
        must instead be downgraded to INFEASIBLE_INACCURATE (matching Gurobi
        and COPT), so solve() returns cleanly with prob.value None.
        """
        rng = np.random.RandomState(0)
        n = 400
        w = cp.Variable(n, boolean=True)
        weight = rng.rand(n)
        value = rng.rand(n)
        prob = cp.Problem(
            cp.Maximize(value @ w),
            [weight @ w <= weight.sum() * 0.3, cp.sum(w) >= n * 0.25],
        )
        # A tiny time limit makes it very unlikely an incumbent is found.
        prob.solve(solver="CUOPT", time_limit=0.001)
        self.assertIn(
            prob.status,
            [cp.settings.INFEASIBLE_INACCURATE, cp.settings.USER_LIMIT, cp.OPTIMAL],
        )
        if prob.status == cp.settings.INFEASIBLE_INACCURATE:
            self.assertIsNone(w.value)


def test_cuopt_miqp_not_advertised() -> None:
    """cuOpt must not advertise mixed-integer quadratic objectives.

    cuOpt does not support MIQPs (NVIDIA/cuopt#2032). Without this check,
    can_solve accepted them because supports_quad_obj() is True, so solver
    selection could route a MIQP to cuOpt. This runs without cuOpt installed.
    """
    w = cp.Variable(3)
    z = cp.Variable(3, boolean=True)
    constraints = [cp.sum(w) == 1, w >= 0, w <= z, cp.sum(z) <= 2]
    miqp = cp.Problem(cp.Minimize(cp.sum_squares(w)), constraints)
    pf = ProblemForm(miqp)
    assert pf.is_mixed_integer() and pf.has_quadratic_objective()
    assert not CUOPT().can_solve(pf)

    # MILPs and continuous QPs are still advertised.
    milp = cp.Problem(cp.Minimize(cp.sum(w)), constraints)
    assert CUOPT().can_solve(ProblemForm(milp))
    qp = cp.Problem(cp.Minimize(cp.sum_squares(w)), [cp.sum(w) == 1, w >= 0])
    assert CUOPT().can_solve(ProblemForm(qp))


def _ortools_params(solvers):
    """Wrap GLOP/PDLP solver names with ``pytest.mark.ortools``.

    This keeps those parameter variants in the isolated OR-Tools pytest
    process and out of the main conic-solver invocation (google/or-tools#5246).
    """
    result = []
    for s in solvers:
        if s in ("GLOP", "PDLP"):
            result.append(pytest.param(s, marks=[pytest.mark.ortools], id=s))
        else:
            result.append(s)
    return result


@pytest.mark.parametrize("solver", _ortools_params(INSTALLED_SOLVERS))
def test_offset_in_opt_val(solver):
    """Solvers must add the constant OFFSET back in invert().

    partial_optimize uses prob._solution.opt_val directly, so a missing
    OFFSET causes it to return the wrong value.  A large constant in the
    objective makes the error obvious.
    """
    x = cp.Variable()
    t = cp.Variable()
    inner = cp.Problem(cp.Minimize(t + 1000), [t >= x])
    try:
        f = partial_optimize(inner, opt_vars=[t], solver=solver)
        x.value = 0.0
        f.value
    except (cp.error.SolverError, Exception) as e:
        if "SolverError" in type(e).__name__ or "license" in str(e).lower():
            pytest.skip(f"Solver {solver} cannot solve this problem")
        raise
    assert abs(f.value - 1000.0) < 1e-2
