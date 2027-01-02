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

import builtins
from functools import wraps
from types import GeneratorType

import numpy as np
from numpy.exceptions import AxisError
from numpy.lib.array_utils import normalize_axis_tuple

import cvxpy.interface as intf
import cvxpy.lin_ops.lin_op as lo
import cvxpy.lin_ops.lin_utils as lu
from cvxpy.atoms.affine.affine_atom import AffAtom
from cvxpy.atoms.axis_atom import AxisAtom, normalize_axis
from cvxpy.constraints.constraint import Constraint
from cvxpy.expressions.expression import Expression
from cvxpy.utilities import bounds as bounds_utils
from cvxpy.utilities import performance_utils as perf


class Sum(AxisAtom, AffAtom):
    """Sum the entries of an expression over a given axis.

    Parameters
    ----------
    expr : Expression
        The expression to sum the entries of.
    axis : None or int or tuple of ints, optional
        The axis or axes along which to sum. The default (axis=None) will
        sum all of the elements of the expression.

        .. versionadded:: 1.6.0

        If axis is a tuple of ints, a sum is performed on all of the axes
        specified in the tuple.
    keepdims : bool, optional
        If set to true, the axes which are summed over remain in the output
        as dimensions with size one.

    Examples
    --------
    >>> import cvxpy as cp
    >>> x = cp.Variable((2, 3, 4))
    >>> expr = cp.sum(x)
    >>> expr.shape
    ()
    >>> expr = cp.sum(x, axis=0)
    >>> expr.shape
    (3, 4)
    >>> expr = cp.sum(x, axis=(1, 2))
    >>> expr.shape
    (2,)
    """

    def __init__(self, expr, axis=None, keepdims=False) -> None:
        super(Sum, self).__init__(expr, axis=axis, keepdims=keepdims)

    def _sums_only_batch_axes(self) -> bool:
        arg = self.args[0]
        if self.axis is None or arg.ndim < 2:
            return False
        axes = normalize_axis_tuple(self.axis, arg.ndim)
        return all(axis < arg.ndim - 2 for axis in axes)

    @perf.compute_once
    def is_psd(self) -> bool:
        return self._sums_only_batch_axes() and self.args[0].is_psd()

    @perf.compute_once
    def is_nsd(self) -> bool:
        return self._sums_only_batch_axes() and self.args[0].is_nsd()

    def is_atom_log_log_convex(self) -> bool:
        """Is the atom log-log convex?"""
        return True

    def is_atom_log_log_concave(self) -> bool:
        """Is the atom log-log concave?"""
        return False

    def bounds_from_args(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns bounds for the sum based on argument bounds."""
        lb, ub = self.args[0].get_bounds()
        return bounds_utils.sum_bounds(lb, ub, axis=self.axis, keepdims=self.keepdims)

    def validate_arguments(self) -> None:
        """Validates arguments using NumPy's sum validation."""
        self.shape_from_args()
        super(AxisAtom, self).validate_arguments()

    def is_incr(self, idx) -> bool:
        return True

    def is_decr(self, idx) -> bool:
        return False

    def shape_from_args(self) -> tuple[int, ...]:
        """Returns shape using an exact tuple calculation."""
        input_shape = self.args[0].shape
        ndim = len(input_shape)
        if self.axis is None:
            return (1,) * ndim if self.keepdims else ()
        # NumPy accepts integer axes 0 and -1 for scalars, but not tuple axes.
        if (
            ndim == 0
            and isinstance(self.axis, (int, np.integer))
            and not isinstance(self.axis, (bool, np.bool_))
            and self.axis in (0, -1)
        ):
            return ()
        try:
            axes = normalize_axis_tuple(self.axis, ndim)
        except (ValueError, AxisError, TypeError) as e:
            raise ValueError(f"Invalid arguments for cp.sum: {e}") from e
        if self.keepdims:
            return tuple(1 if i in axes else d for i, d in enumerate(input_shape))
        else:
            return tuple(d for i, d in enumerate(input_shape) if i not in axes)

    def numeric(self, values):
        """Sums the entries of value."""
        if intf.is_sparse(values[0]):
            result = np.asarray(values[0].sum(axis=self.axis))
            if self.keepdims:
                result = result.reshape(self.shape)
            elif self.axis is not None:
                result = result.flatten()
        else:
            result = np.sum(values[0], axis=self.axis, keepdims=self.keepdims)
        return result

    def graph_implementation(
        self, arg_objs: list[lo.LinOp], shape: tuple[int, ...], data=None
    ) -> tuple[lo.LinOp, list[Constraint]]:
        """
        Sum the linear expression's entries.

        Parameters
        ----------
        arg_objs : list
            LinExpr for each argument.
        shape : int or tuple of ints
            The shape of the resulting expression.
        data : [axis, keepdims] or None
            The axis and keepdims parameters of the sum expression.
        """
        axis, keepdims = data
        arg = arg_objs[0]
        if axis is None and shape == () and len(arg.shape) == 1 and arg.type == lo.SUM:
            # Reduce scalar broadcasts without building a dense intermediate tensor.
            scalar_terms = []
            vector_terms = []
            for term in arg.args:
                negated = term.type == lo.NEG
                promoted = term.args[0] if negated else term
                if (
                    promoted.type == lo.PROMOTE
                    and promoted.shape == arg.shape
                    and promoted.args[0].shape == ()
                ):
                    scalar = promoted.args[0]
                    scalar_terms.append(lu.neg_expr(scalar) if negated else scalar)
                else:
                    vector_terms.append(term)
            if scalar_terms:
                scale = lu.create_const(np.asarray(arg.shape[0], dtype=float), ())
                scalar = scalar_terms[0] if len(scalar_terms) == 1 else lu.sum_expr(scalar_terms)
                reduced = lu.multiply(scale, scalar)
                if vector_terms:
                    vector = lu.sum_expr(vector_terms)
                    reduced = lu.sum_expr([lu.sum_entries(vector, shape=shape), reduced])
                return (reduced, [])
        # Normalize tuple axes so they use the fast path when possible.
        if isinstance(axis, tuple):
            ndim = len(arg_objs[0].shape)
            axis = normalize_axis(axis, ndim)

        # Note: added new case for summing with n-dimensional shapes and
        # multiple axes. Previous behavior is kept in the else statement.
        if len(arg_objs[0].shape) > 2 or axis not in {None, 0, 1}:
            obj = lu.sum_entries(arg_objs[0], shape=shape, axis=axis, keepdims=keepdims)
        else:
            if axis is None:
                obj = lu.sum_entries(arg_objs[0], shape=shape)
            elif axis == 1:
                if keepdims:
                    const_shape = (arg_objs[0].shape[1], 1)
                else:
                    const_shape = (arg_objs[0].shape[1],)
                ones = lu.create_const(np.ones(const_shape), const_shape)
                obj = lu.rmul_expr(arg_objs[0], ones, shape)
            else:  # axis == 0
                if keepdims:
                    const_shape = (1, arg_objs[0].shape[0])
                else:
                    const_shape = (arg_objs[0].shape[0],)
                ones = lu.create_const(np.ones(const_shape), const_shape)
                obj = lu.mul_expr(ones, arg_objs[0], shape)
        return (obj, [])


@wraps(Sum)
def sum(expr, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Expression:
    """
    Wrapper for Sum class.
    """
    if isinstance(expr, (list, GeneratorType)):
        return builtins.sum(expr)
    else:
        return Sum(expr, axis, keepdims)
