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

import numpy as np
import pytest
import scipy.sparse as sp

import cvxpy as cp
from cvxpy.lin_ops import lin_utils as lu
from cvxpy.lin_ops.lin_op import (
    DENSE_CONST,
    NEG,
    PARAM,
    SCALAR_CONST,
    SPARSE_CONST,
    SUM_ENTRIES,
    VARIABLE,
)
from cvxpy.lin_ops.lin_utils import (
    create_const,
    create_param,
    create_var,
    neg_expr,
    sum_entries,
    sum_expr,
)
from cvxpy.tests.base_test import BaseTest


class test_lin_ops(BaseTest):
    """ Unit tests for the lin_ops module. """

    def test_variables(self) -> None:
        """Test creating a variable.
        """
        var = create_var((5, 4), var_id=1)
        self.assertEqual(var.shape, (5, 4))
        self.assertEqual(var.data, 1)
        self.assertEqual(len(var.args), 0)
        self.assertEqual(var.type, VARIABLE)

    def test_param(self) -> None:
        """Test creating a parameter.
        """
        var = create_param((5, 4))
        self.assertEqual(var.shape, (5, 4))
        self.assertEqual(len(var.args), 0)
        self.assertEqual(var.type, PARAM)

    def test_constant(self) -> None:
        """Test creating a constant.
        """
        # Scalar constant.
        shape = (1, 1)
        mat = create_const(1.0, shape)
        self.assertEqual(mat.shape, shape)
        self.assertEqual(len(mat.args), 0)
        self.assertEqual(mat.type, SCALAR_CONST)
        assert mat.data == 1.0

        # Dense matrix constant.
        shape = (5, 4)
        mat = create_const(np.ones(shape), shape)
        self.assertEqual(mat.shape, shape)
        self.assertEqual(len(mat.args), 0)
        self.assertEqual(mat.type, DENSE_CONST)
        assert (mat.data == np.ones(shape)).all()

        # Sparse matrix constant.
        shape = (5, 5)
        mat = create_const(sp.eye_array(5), shape, sparse=True)
        self.assertEqual(mat.shape, shape)
        self.assertEqual(len(mat.args), 0)
        self.assertEqual(mat.type, SPARSE_CONST)
        assert (mat.data.todense() == np.eye(5)).all()

    def test_add_expr(self) -> None:
        """Test adding lin expr.
        """
        shape = (5, 4)
        x = create_var(shape)
        y = create_var(shape)
        # Expanding dict.
        add_expr = sum_expr([x, y])
        self.assertEqual(add_expr.shape, shape)
        assert len(add_expr.args) == 2

    def test_neg_expr(self) -> None:
        """Test negating an expression.
        """
        shape = (5, 4)
        var = create_var(shape)
        expr = neg_expr(var)
        assert len(expr.args) == 1
        self.assertEqual(expr.shape, shape)
        self.assertEqual(expr.type, NEG)

    def test_sum(self) -> None:
        """Test sum entries op.
        """
        shape = (5, 5)
        x = create_var(shape)
        expr = sum_entries(x, (1, 1))
        self.assertEqual(expr.shape, (1, 1))
        self.assertEqual(len(expr.args), 1)
        self.assertEqual(expr.type, SUM_ENTRIES)

    def test_identity_transpose_reuses_linop(self) -> None:
        x = lu.create_var((2, 3))
        self.assertIs(lu.transpose(x, axes=(0, -1)), x)

    def test_constructors(self) -> None:
        x = lu.create_var((2, 2), var_id=10)
        y = lu.create_var((2, 2), var_id=11)
        param = cp.Parameter((2, 2))
        param.value = np.arange(4).reshape((2, 2))
        p_op = lu.create_param((2, 2), param)

        self.assertTrue(lu.is_scalar(lu.create_var(tuple())))
        self.assertEqual(lu.rmul_expr(x, p_op, (2, 2)).type, lu.lo.RMUL)
        self.assertEqual(lu.multiply(x, y).type, lu.lo.MUL_ELEM)
        self.assertEqual(lu.kron_r(p_op, x, (4, 4)).type, lu.lo.KRON_R)
        self.assertEqual(lu.kron_l(x, p_op, (4, 4)).type, lu.lo.KRON_L)
        self.assertEqual(lu.div_expr(x, lu.create_const(2, (1, 1))).type, lu.lo.DIV)
        self.assertEqual(lu.promote(lu.create_const(1, (1, 1)), (2, 2)).type, lu.lo.PROMOTE)
        self.assertEqual(lu.broadcast_to([x, y], (2, 2)).type, lu.lo.BROADCAST_TO)
        self.assertEqual(lu.trace(x).type, lu.lo.TRACE)
        self.assertEqual(lu.index(x, (1, 2), (slice(0, 1), slice(None))).type, lu.lo.INDEX)
        self.assertEqual(lu.conv(p_op, x, (3,)).type, lu.lo.CONV)
        self.assertEqual(lu.transpose(lu.create_var((3,))).shape, (3,))
        self.assertEqual(lu.transpose(x).shape, (2, 2))
        self.assertEqual(lu.transpose(lu.create_var((2, 3, 4)), axes=(2, 0, 1)).shape, (4, 2, 3))
        self.assertEqual(lu.reshape(x, (4, 1)).type, lu.lo.RESHAPE)
        self.assertEqual(lu.diag_vec(lu.create_var((2, 1))).shape, (2, 2))
        self.assertEqual(lu.diag_mat(x).shape, (2, 1))
        self.assertEqual(lu.upper_tri(x).shape, (1, 1))
        self.assertEqual(lu.hstack([x, y], (2, 4)).type, lu.lo.HSTACK)
        self.assertEqual(lu.vstack([x, y], (4, 2)).type, lu.lo.VSTACK)
        self.assertEqual(lu.concatenate([x, y], (4, 2), axis=0).type, lu.lo.CONCATENATE)
        self.assertEqual(lu.mul_expr(p_op, x, (2, 2)).type, lu.lo.MUL)


class TestCvxcoreAssertions:
    """Regression tests for cvxcore C++ invariants and assertion-enabled builds (#1690)."""

    def test_linop_default_data_fields_initialized(self) -> None:
        """Construct a C++ LinOp without setting linOp_data or data_ndim.

        Verify that both fields are deterministically initialized (nullptr and 0)
        so get_const_coeffs's assertion and any reader never observe uninitialized memory.
        """
        cvxcore = pytest.importorskip("cvxpy.cvxcore.python.cvxcore")
        shape = cvxcore.IntVector()
        shape.push_back(1)
        shape.push_back(1)
        lin = cvxcore.LinOp(cvxcore.SCALAR_CONST, shape, cvxcore.ConstLinOpVector())
        assert lin.get_linOp_data() is None
        assert lin.get_data_ndim() == 0

    @pytest.mark.parametrize(
        "include_constant_id",
        [True, False],
        ids=["with_constant_id", "without_constant_id"],
    )
    def test_build_matrix_handles_constant_id_in_param_to_size(
        self, include_constant_id: bool
    ) -> None:
        """Invoke cvxcore.build_matrix with CONSTANT_ID present or absent in param_to_size.

        Build a single constant constraint (value 3.5) and verify that init_data_tensor
        does not double-initialize CONSTANT_ID and extracts the expected constant entry.
        """
        cvxcore = pytest.importorskip("cvxpy.cvxcore.python.cvxcore")
        shape = cvxcore.IntVector()
        shape.push_back(1)
        shape.push_back(1)
        const_lin = cvxcore.LinOp(cvxcore.SCALAR_CONST, shape, cvxcore.ConstLinOpVector())
        const_lin.set_dense_data(np.asfortranarray([[3.5]]))
        const_lin.set_data_ndim(0)

        lin_vec = cvxcore.ConstLinOpVector()
        lin_vec.push_back(const_lin)
        id_to_col = cvxcore.IntIntMap()
        param_to_size = cvxcore.IntIntMap()
        if include_constant_id:
            param_to_size[cvxcore.CONSTANT_ID] = 1

        prob_data = cvxcore.build_matrix(lin_vec, 0, id_to_col, param_to_size, 1)
        prob_data.param_id = cvxcore.CONSTANT_ID
        prob_data.vec_idx = 0
        length = prob_data.getLen()
        assert length == 1
        np.testing.assert_allclose(prob_data.getV(length), [3.5])
        np.testing.assert_array_equal(prob_data.getI(length), [0])
        np.testing.assert_array_equal(prob_data.getJ(length), [0])

    @pytest.mark.parametrize(
        ("expr_fn", "expected_fn"),
        [
            (lambda X: cp.diag(X)[0], lambda A: np.array([np.diag(A)[0]])),
            (lambda X: cp.diag(X)[1:3], lambda A: np.diag(A)[1:3]),
            (lambda X: cp.upper_tri(X)[0], lambda A: np.array([A[0, 1]])),
            (
                lambda X: cp.upper_tri(X)[1:3],
                lambda A: A[np.triu_indices(A.shape[0], k=1)][1:3],
            ),
        ],
        ids=["diag_scalar", "diag_slice", "upper_tri_scalar", "upper_tri_slice"],
    )
    def test_cpp_backend_indexes_trailing_singleton_linops(
        self, expr_fn, expected_fn
    ) -> None:
        """Compile 1D indexing on diag and upper_tri using the C++ canonicalization backend.

        diag_mat and upper_tri produce LinOps with a trailing singleton dimension (n, 1)
        while the 1D expression supplies a single slice. Verify that CPP canonicalization
        succeeds (including under assertion-enabled builds) and matches the expected entries.
        """
        pytest.importorskip("cvxpy.cvxcore.python.cvxcore")
        probe = np.arange(1.0, 10.0).reshape((3, 3), order="F")
        X = cp.Variable((3, 3))
        expr = expr_fn(X)
        problem = cp.Problem(cp.Minimize(0), [expr == 0])

        cpp_data, _, _ = problem.get_problem_data(
            cp.CLARABEL, canon_backend=cp.CPP_CANON_BACKEND
        )
        scipy_data, _, _ = problem.get_problem_data(
            cp.CLARABEL, canon_backend=cp.SCIPY_CANON_BACKEND
        )

        expected = expected_fn(probe)
        np.testing.assert_allclose(
            cpp_data["A"] @ probe.ravel(order="F") - cpp_data["b"], expected
        )
        np.testing.assert_allclose(
            cpp_data["A"].toarray(), scipy_data["A"].toarray()
        )
        np.testing.assert_allclose(cpp_data["b"], scipy_data["b"])
