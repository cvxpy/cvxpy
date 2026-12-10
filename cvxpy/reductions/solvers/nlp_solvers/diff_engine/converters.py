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
"""
import numpy as np
import sparsediffpy as sd
from scipy import sparse

import cvxpy as cp
from cvxpy.atoms.elementwise.power import Power
from cvxpy.atoms.quad_form import QuadForm
from cvxpy.atoms.quad_over_lin import quad_over_lin
from cvxpy.reductions.solvers.nlp_solvers.diff_engine.helpers import (
    matrix_data,
    normalize_shape,
    reshape,
)
from cvxpy.reductions.solvers.nlp_solvers.diff_engine.registry import ATOM_CONVERTERS


def _matmul(expr, convert):
    a, b = expr.args
    operands = []
    for axis, arg in enumerate((a, b)):
        shape = normalize_shape(arg.shape)
        if axis == 1 and arg.ndim == 1:
            shape = (arg.size, 1)
        if arg.is_constant() and not arg.parameters():
            val = arg.value.reshape(shape)
            # Avoid building per-column matmul blocks for c 1' @ X or X @ c 1.
            if shape[axis] == 1 and not sparse.issparse(val):
                c = val.flat[0]
                if c != 0 and np.all(val == c):
                    other = expr.args[1-axis]
                    return c * sd.sum(convert(other), axis=axis if other.ndim == 2 else None)
            operands.append(matrix_data(val))
        else:
            operands.append(reshape(convert(arg), shape))
    return operands[0] @ operands[1]


def _quad_form(x, P, convert):
    if not P.is_constant():
        raise NotImplementedError("quad_form requires P to be a constant matrix")
    x = reshape(convert(x), (x.size, 1))
    if not P.parameters():
        return sd.quad_form(x, matrix_data(P.value))
    Q = convert(P)
    if isinstance(Q, sd.Parameter):
        return sd.quad_form(x, Q)
    # Public quad_form accepts a Parameter but not an expression such as diag(p).
    return sd.sum(x * (Q @ x))


def convert_symbolic_quad_form(expr, convert):
    if expr.block_indices is not None:
        raise NotImplementedError("SymbolicQuadForm with block_indices is not supported.")
    if isinstance(expr.original_expression, (QuadForm, quad_over_lin)):
        return _quad_form(*expr.args, convert)
    if isinstance(expr.original_expression, Power):
        return convert(expr.args[0]) ** 2
    raise NotImplementedError(
        f"SymbolicQuadForm over '{type(expr.original_expression).__name__}' is not supported.")


def convert_expr(expr, var_dict, param_dict):
    """Translate a lowered expression, preserving the solver's column-major packing."""
    def convert(arg):
        return convert_expr(arg, var_dict, param_dict)

    if isinstance(expr, cp.Variable):
        return var_dict[expr.id]
    if isinstance(expr, cp.Parameter):
        return param_dict[expr.id]
    shape = normalize_shape(expr.shape)
    if expr.is_constant() and not expr.parameters():
        value = expr.value
        if not sparse.issparse(value):
            value = np.asarray(value)
        return sd.broadcast(value.reshape(shape), shape)

    name = type(expr).__name__
    if name == "SymbolicQuadForm":
        node = convert_symbolic_quad_form(expr, convert)
    elif name == "QuadForm":
        node = _quad_form(*expr.args, convert)
    elif name == "MulExpression":
        node = _matmul(expr, convert)
    elif name in ATOM_CONVERTERS:
        node = ATOM_CONVERTERS[name](expr, [convert(a) for a in expr.args])
    else:
        raise NotImplementedError(f"Atom '{name}' not supported")
    if node.shape != shape and not (1 in shape and 1 in node.shape):
        raise ValueError(f"Dimension mismatch for {name}: {node.shape} vs {shape}")
    return reshape(node, shape)
