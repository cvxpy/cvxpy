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

from cvxpy.reductions.solvers.nlp_solvers.diff_engine.helpers import (
    chain_add,
    normalize_shape,
    reshape,
)


def _index(expr, args):
    child, = args
    axes = [np.arange(s.start, s.stop, s.step) for s in expr.key]
    idx = axes[0] if len(axes) == 1 else (
        axes[0][:, None] + child.shape[0] * axes[1]).ravel(order="F")
    return sd.index_flat(child, idx, normalize_shape(expr.shape))


def _reshape(expr, args):
    child, = args
    shape = normalize_shape(expr.shape)
    if expr.order == "F":
        return reshape(child, shape)
    return reshape(child.T, shape[::-1]).T


def _diag(expr, args):
    if expr.k:
        raise NotImplementedError("Offset diagonals are not supported by the diff engine.")
    x, = args
    if type(expr).__name__ == "diag_vec":
        return sd.diag_vec(reshape(x, (x.size, 1)))
    n = x.shape[0]
    return sd.index_flat(x, (n + 1) * np.arange(n), (1, n))


def _upper(expr, args):
    x, = args
    rows, cols = np.triu_indices(x.shape[0], k=1)
    return sd.index_flat(x, rows + x.shape[0] * cols, normalize_shape(expr.shape))


def _linear_product(expr, args):
    """Convolution and kron have no public atom. Scatter their pairwise products."""
    left = expr.args[0].is_constant()
    data, x = args if left else args[::-1]
    arg = expr.args[0 if left else 1]
    if not arg.is_constant():
        raise ValueError(f"{type(expr).__name__} requires a variable-free operand")
    fixed = not arg.parameters()
    if fixed:
        val = arg.value
        if sparse.issparse(val):
            coo = val.tocoo()
            keep = coo.data != 0
            active = coo.row[keep] + coo.col[keep] * data.shape[0]
            weights = coo.data[keep]
        else:
            flat = np.asarray(val).ravel(order="F")
            active = np.flatnonzero(flat)
            weights = flat[active]
    else:
        active = np.arange(data.size)

    i, j = np.repeat(active, x.size), np.tile(np.arange(x.size), len(active))
    if type(expr).__name__ == "kron":
        a, b = args
        a_idx, b_idx = (i, j) if left else (j, i)
        row = (a_idx % a.shape[0]) * b.shape[0] + b_idx % b.shape[0]
        col = (a_idx // a.shape[0]) * b.shape[1] + b_idx // b.shape[0]
        out = row + expr.shape[0] * col
    else:
        out = i + j
    if fixed:
        matrix = sparse.csr_array((np.repeat(weights, x.size), (out, j)),
                                  shape=(expr.size, x.size))
        flat = matrix @ reshape(x, (x.size, 1))
    else:
        shape = (len(out), 1)
        pairs = sd.index_flat(data, i, shape) * sd.index_flat(x, j, shape)
        scatter = sparse.csr_array((np.ones(len(out)), (out, np.arange(len(out)))),
                                   shape=(expr.size, len(out)))
        flat = scatter @ pairs
    return reshape(flat, normalize_shape(expr.shape))


def _div(expr, args):
    divisor = expr.args[1].value
    if sparse.issparse(divisor):
        divisor = divisor.toarray()
    if np.any(divisor == 0):
        raise ValueError("Division by zero encountered in divisor")
    if not expr.args[1].parameters():
        return args[0] / np.asarray(divisor).reshape(args[1].shape)
    return args[0] * args[1] ** -1


def _quad_over_lin(expr, args):
    x, y = args
    if x is not y and isinstance(x, sd.Variable) and isinstance(y, sd.Variable):
        return sd.quad_over_lin(x, y)
    return sd.sum(x**2) * y**-1


ATOM_CONVERTERS = {
    **{name: (lambda _, a, fn=getattr(sd, name): fn(*a)) for name in (
        "log", "exp", "sin", "cos", "tan", "atan", "atan2", "sinh", "tanh",
        "asinh", "atanh", "entr", "logistic", "xexp", "rel_entr")},
    **{name: (lambda _, a: a[0]) for name in (
        "conj", "nonneg_wrap", "nonpos_wrap", "psd_wrap", "nsd_wrap", "hermitian_wrap",
        "skew_symmetric_wrap", "symmetric_wrap")},
    "normcdf": lambda _, a: sd.normal_cdf(a[0]),
    "NegExpression": lambda _, a: -a[0],
    "Promote": lambda e, a: sd.broadcast(a[0], normalize_shape(e.shape)),
    "broadcast_to": lambda e, a: sd.broadcast(a[0], normalize_shape(e.shape)),
    "DivExpression": _div,
    "AddExpression": lambda _, a: chain_add(a),
    "multiply": lambda _, a: a[0] * a[1],
    "quad_over_lin": _quad_over_lin,
    "Sum": lambda e, a: sd.sum(a[0], axis=e.axis if e.args[0].ndim == 2 else None),
    "Prod": lambda e, a: sd.prod(a[0], axis=e.axis if e.args[0].ndim == 2 else None),
    "Power": lambda e, a: a[0] ** float(e.p.value),
    "PowerApprox": lambda e, a: a[0] ** float(e.p.value),
    "index": _index,
    "special_index": lambda e, a: sd.index_flat(
        a[0], e._select_mat.ravel(order="F"), normalize_shape(e.shape)),
    "reshape": _reshape,
    "transpose": lambda e, a: a[0] if e.ndim < 2 else a[0].T,
    "Hstack": lambda _, a: sd.hstack(a),
    "Vstack": lambda _, a: sd.vstack(a),
    "conv": _linear_product,
    "convolve": _linear_product,
    "kron": _linear_product,
    "Trace": lambda _, a: sd.trace(a[0]),
    "diag_vec": _diag,
    "diag_mat": _diag,
    "upper_tri": _upper,
}
