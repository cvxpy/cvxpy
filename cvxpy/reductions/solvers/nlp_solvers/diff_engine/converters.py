"""
Copyright 2025, the CVXPY developers

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Main entry point for converting CVXPY expressions to C diff engine expressions.
"""
import numpy as np
from scipy import sparse
from sparsediffpy import _sparsediffengine as _diffengine

import cvxpy as cp
import cvxpy.settings as s
from cvxpy.atoms.elementwise.power import Power
from cvxpy.atoms.quad_form import QuadForm
from cvxpy.atoms.quad_over_lin import quad_over_lin
from cvxpy.expressions.constants.parameter import is_param_free
from cvxpy.reductions.solvers.nlp_solvers.diff_engine.helpers import (
    make_constant_quad_form,
    make_dense_left_matmul,
    make_dense_right_matmul,
    make_sparse_left_matmul,
    make_sparse_right_matmul,
    normalize_shape,
    to_dense_float,
)
from cvxpy.reductions.solvers.nlp_solvers.diff_engine.registry import ATOM_CONVERTERS


def _matmul_children(expr, var_dict, n_vars, param_dict):
    """Convert a matmul's operands, leaving out the one whose value
    ``convert_matmul`` reads numerically -- an engine node for it would be
    built and then ignored. A parametric operand is always converted, since
    the engine re-evaluates it.
    """
    left_arg, right_arg = expr.args
    skip = None
    if left_arg.is_constant() and is_param_free(left_arg) and not right_arg.is_constant():
        skip = 0
    elif right_arg.is_constant() and is_param_free(right_arg) and not left_arg.is_constant():
        skip = 1
    return [None if i == skip else convert_expr(arg, var_dict, n_vars, param_dict)
            for i, arg in enumerate(expr.args)]


def _uniform_vector_value(arg, free_axis):
    """Return c if ``arg`` is a constant vector c * 1 along the contracted axis, else None."""
    if (not is_param_free(arg) or arg.size == 0
            or (arg.ndim == 2 and arg.shape[free_axis] != 1)):
        return None
    x = to_dense_float(arg.value).ravel()
    return x[0] if np.all(x == x[0]) else None


def _uniform_matmul_as_sum(expr, children, n_vars):
    """Lower c 1' @ X and X @ c 1 to c * sum(X), skipping the per-column matmul blocks."""
    left_arg, right_arg = expr.args
    if left_arg.is_constant() and not right_arg.is_constant():
        c = _uniform_vector_value(left_arg, 0)
        child, axis = children[1], 0 if right_arg.ndim == 2 else -1
    elif right_arg.is_constant() and not left_arg.is_constant():
        c = _uniform_vector_value(right_arg, 1)
        child, axis = children[0], 1 if left_arg.ndim == 2 else -1
    else:
        return None
    if c is None or c == 0:
        return None
    node = _diffengine.make_sum(child, axis)
    if axis == 1 and expr.ndim == 2:
        # The engine returns axis sums as a row; reshape to the (m, 1) column.
        node = _diffengine.make_reshape(node, *expr.shape)
    if c != 1:
        c_node = _diffengine.make_parameter(1, 1, -1, n_vars, np.array([c]))
        node = _diffengine.make_param_scalar_mult(c_node, node)
    return node


def convert_matmul(expr, children, var_dict, n_vars, param_dict):
    """Convert matrix multiplication A @ f(x), f(x) @ A, or X @ Y.

    Follows numpy's matmul broadcasting rules for 1D operands.
    """
    left_arg, right_arg = expr.args

    uniform_sum = _uniform_matmul_as_sum(expr, children, n_vars)
    if uniform_sum is not None:
        return uniform_sum

    if left_arg.is_constant():
        A = left_arg.value
        if A.ndim == 1:
            A = A.reshape(1, -1)
        param_node = children[0] if left_arg.parameters() else None
        if param_node is not None:
            return make_dense_left_matmul(param_node, children[1], to_dense_float(A))
        if sparse.issparse(A):
            return make_sparse_left_matmul(children[1], A)
        # A constant dense matrix that is mostly zeros: route it to the sparse CSR binding
        # to avoid building a dense Jacobian/Hessian. Restricted to constants
        # (param_node is None) because sparsifying a parametric matrix would freeze its
        # sparsity pattern to the current value.
        density = np.count_nonzero(A) / A.size if A.size else 1.0
        if density < s.SPARSE_DENSITY_THRESHOLD:
            return make_sparse_left_matmul(children[1], sparse.csr_array(A))
        return make_dense_left_matmul(None, children[1], A)

    elif right_arg.is_constant():
        A = right_arg.value
        if A.ndim == 1:
            A = A.reshape(-1, 1)
        param_node = children[1] if right_arg.parameters() else None
        if param_node is not None:
            return make_dense_right_matmul(param_node, children[0], to_dense_float(A))
        if sparse.issparse(A):
            return make_sparse_right_matmul(children[0], A)
        return make_dense_right_matmul(None, children[0], A)

    else:
        # The diffengine doesn't natively support a 1D right operand in matmul,
        # so reshape (n,) -> (n, 1) here to match numpy's column-vector convention.
        right_node = children[1]
        if len(right_arg.shape) == 1:
            right_node = _diffengine.make_reshape(right_node, right_arg.shape[0], 1)
        return _diffengine.make_matmul(children[0], right_node)

# TODO we should support sparse elementwise multiply at some point.
def convert_multiply(expr, children, var_dict, n_vars, param_dict):
    """Convert elementwise multiplication."""
    left_arg, right_arg = expr.args

    if left_arg.is_constant():
        if left_arg.size == 1:
            return _diffengine.make_param_scalar_mult(children[0], children[1])
        else:
            return _diffengine.make_param_vector_mult(children[0], children[1])
    elif right_arg.is_constant():
        if right_arg.size == 1:
            return _diffengine.make_param_scalar_mult(children[1], children[0])
        else:
            return _diffengine.make_param_vector_mult(children[1], children[0])
    else:
        return _diffengine.make_multiply(children[0], children[1])


def convert_symbolic_quad_form(expr, var_dict, n_vars, param_dict):
    """Convert a SymbolicQuadForm (Dcp2Cone quadratic-objective placeholder).

    Scalar x'Px (QuadForm / quad_over_lin / sum_squares) uses the native quad_form
    binding. A symbolic P becomes a matrix-valued child the engine re-evaluates
    each solve; a constant P is routed by its content as in the NLP path
    (``make_constant_quad_form``): a sparse or mostly-zero P takes the sparse CSR
    binding, a genuinely dense P the dense one. power/PowerApprox is the
    elementwise square, lowered to multiply.
    """
    if expr.block_indices is not None:
        raise NotImplementedError(
            "SymbolicQuadForm with block_indices (axis-reduced quad form) is not "
            "supported by the diff engine."
        )

    orig = expr.original_expression
    if isinstance(orig, (QuadForm, quad_over_lin)):
        x = expr.args[0]
        P = expr.args[1]
        x_c = convert_expr(x, var_dict, n_vars, param_dict)
        if P.parameters():
            # A symbolic P (quad_over_lin's eye/y, say) is independent of x, so
            # the Hessian is still 2P: feed it as a matrix-valued child the
            # engine re-evaluates each solve. A parametric quad_form never
            # reaches here -- QuadForm._supports_diffengine keeps it off this
            # backend, because its cone canon needs a concrete P.
            P_c = convert_expr(P, var_dict, n_vars, param_dict)
            return _diffengine.make_quad_form(P_c, x_c, "dense", None, x.size)
        return make_constant_quad_form(x_c, P.value, x.size)

    if isinstance(orig, Power):  # PowerApprox subclasses Power; canon only p == 2
        # The elementwise square, rebuilt over the leaf arg: the engine's
        # init_jacobian segfaults on a quad form over a compound argument.
        x = expr.args[0]
        return convert_expr(cp.multiply(x, x), var_dict, n_vars, param_dict)

    raise NotImplementedError(
        f"SymbolicQuadForm over '{type(orig).__name__}' is not supported by the "
        "diff engine."
    )


def convert_expr(expr, var_dict, n_vars, param_dict=None):
    """Convert a CVXPY expression to a C diff engine expression.

    Args:
        expr: CVXPY expression tree node
        var_dict: {var_id: C variable capsule} mapping
        n_vars: total number of scalar variables
        param_dict: optional {param_id: C parameter capsule} mapping
    """
    # Base case: variable lookup
    if isinstance(expr, cp.Variable):
        return var_dict[expr.id]

    # Base case: parameter lookup
    if isinstance(expr, cp.Parameter):
        if param_dict is None:
            raise ValueError("param_dict is required when converting a Parameter.")
        return param_dict[expr.id]

    # Base case: a constant leaf or subtree (a parameter with ID -1 in the
    # engine). Dcp2Cone leaves constant subtrees alone, so nonlinear atoms
    # over constants reach the converter.
    if expr.is_constant() and is_param_free(expr):
        c = to_dense_float(expr.value)
        d1, d2 = normalize_shape(expr.shape)
        return _diffengine.make_parameter(d1, d2, -1, n_vars, c.flatten(order='F'))

    # Recursive case: atoms
    atom_name = type(expr).__name__

    # Handle SymbolicQuadForm before converting its args: its P arg may
    # itself be unconvertible (e.g. a parametric divisor).
    if atom_name == "SymbolicQuadForm":
        return convert_symbolic_quad_form(expr, var_dict, n_vars, param_dict)

    if atom_name == "MulExpression":
        children = _matmul_children(expr, var_dict, n_vars, param_dict)
    else:
        children = [convert_expr(arg, var_dict, n_vars, param_dict)
                    for arg in expr.args]

    if atom_name == "MulExpression":
        C_expr = convert_matmul(expr, children, var_dict, n_vars, param_dict)
    elif atom_name == "multiply":
        C_expr = convert_multiply(expr, children, var_dict, n_vars, param_dict)
    elif atom_name in ATOM_CONVERTERS:
        C_expr = ATOM_CONVERTERS[atom_name](expr, children)
    else:
        # Variable-free parametric subtrees with no converter fail loud
        # rather than baking a stale value.
        raise NotImplementedError(f"Atom '{atom_name}' not supported")

    # check that python dimension is consistent with C dimension
    d1_C, d2_C = _diffengine.get_expr_dimensions(C_expr)
    d1_Python, d2_Python = normalize_shape(expr.shape)

    if d1_C != d1_Python or d2_C != d2_Python:
        # A row and a column of the same length hold the same entries in the
        # same order, so a reshape only relabels them. This covers a 1-D shape
        # (n,), which normalizes to (1, n) while C may produce (n, 1), and an
        # axis reduction with keepdims=True: the engine returns sum or prod
        # over axis=1 as a row, but CVXPY expects a column.
        same_size = d1_C * d2_C == d1_Python * d2_Python
        both_vectors = 1 in (d1_C, d2_C) and 1 in (d1_Python, d2_Python)
        if same_size and (len(expr.shape) <= 1 or both_vectors):
            C_expr = _diffengine.make_reshape(C_expr, d1_Python, d2_Python)
        else:
            raise ValueError(
                f"Dimension mismatch for atom '{atom_name}': "
                f"C dimensions ({d1_C}, {d2_C}) vs "
                f"Python dimensions ({d1_Python}, {d2_Python})"
            )

    return C_expr
