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
from numpy.lib.array_utils import normalize_axis_tuple

import cvxpy.lin_ops.lin_op as lo
import cvxpy.lin_ops.lin_utils as lu
from cvxpy.atoms.affine.affine_atom import AffAtom, postfix_operand_str
from cvxpy.constraints.constraint import Constraint
from cvxpy.expressions.expression import Expression
from cvxpy.utilities import bounds as bounds_utils


class transpose(AffAtom):
    """Transpose an expression.

    For an n-D expression, if axes are given, the order indicates the permutation of axes.
    """

    def __init__(self, expr, axes=None) -> None:
        self.axes = axes
        super(AffAtom, self).__init__(expr)

    # The string representation of the atom.
    def name(self) -> str:
        if self.axes is None:
            return f"{postfix_operand_str(self.args[0])}.T"
        else:
            return f"transpose({self.args[0]}, axes={self.axes})"

    def format_labeled(self) -> str:
        if self._label is not None:
            return self._label
        if self.axes is None:
            return f"{postfix_operand_str(self.args[0], use_labels=True)}.T"
        else:
            return f"transpose({self.args[0].format_labeled()}, axes={self.axes})"

    # Returns the transpose of the given value.
    @AffAtom.numpy_numeric
    def numeric(self, values):
        return np.transpose(values[0], axes=self.axes)

    def is_atom_log_log_convex(self) -> bool:
        """Is the atom log-log convex?
        """
        return True

    def is_atom_log_log_concave(self) -> bool:
        """Is the atom log-log concave?
        """
        return True

    def bounds_from_args(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns bounds for transposed expression."""
        lb, ub = self.args[0].get_bounds()
        return bounds_utils.transpose_bounds(lb, ub, self.axes)

    def _preserves_matrix_axes(self) -> bool:
        """Whether the permutation keeps both matrix axes as matrix axes."""
        ndim = self.args[0].ndim
        if ndim <= 2:
            return True
        if self.axes is None:
            return False
        # shape_from_args has already validated the permutation.
        return {axis % ndim for axis in self.axes[-2:]} == {ndim - 2, ndim - 1}

    def is_psd(self) -> bool:
        return self._preserves_matrix_axes() and self.args[0].is_psd()

    def is_nsd(self) -> bool:
        return self._preserves_matrix_axes() and self.args[0].is_nsd()

    def is_symmetric(self) -> bool:
        """Is the expression symmetric?
        """
        return self._preserves_matrix_axes() and self.args[0].is_symmetric()

    def is_skew_symmetric(self) -> bool:
        """Is the expression skew-symmetric?
        """
        return self._preserves_matrix_axes() and self.args[0].is_skew_symmetric()

    def is_hermitian(self) -> bool:
        """Is the expression Hermitian?
        """
        return self._preserves_matrix_axes() and self.args[0].is_hermitian()

    def is_incr(self, idx) -> bool:
        return True

    def is_decr(self, idx) -> bool:
        return False

    def shape_from_args(self) -> tuple[int, ...]:
        """Returns the shape of the transpose expression.
        """
        arr = np.empty(self.args[0].shape, dtype=np.dtype([]))
        return np.transpose(arr, axes=self.axes).shape

    def get_data(self):
        """Returns the axes for transposition.
        """
        return [self.axes]

    def graph_implementation(
        self, arg_objs, shape: tuple[int, ...], data=None
    ) -> tuple[lo.LinOp, list[Constraint]]:
        """Create a new variable equal to the argument transposed.

        Parameters
        ----------
        arg_objs : list
            LinExpr for each argument.
        shape : tuple
            The shape of the resulting expression.
        data :
            Additional data required by the atom.

        Returns
        -------
        tuple
            (LinOp for objective, list of constraints)
        """
        return (lu.transpose(arg_objs[0], self.axes), [])

def permute_dims(expr, axes: list[int]) -> Expression:
    """Permute the dimensions of the expression.

    Alias for transpose with specified axes.

    Parameters
    ----------
    expr : AffAtom
        The expression to permute dimensions of.
    axes : list or tuple of int
        The new order of the axes.

    Returns
    -------
    AffAtom
        A transpose atom with the specified axes.
    """
    return transpose(expr, axes=axes)

def swapaxes(expr, axis1: int, axis2: int) -> Expression:
    """Swap two axes of the expression.

    Parameters
    ----------
    expr : AffAtom
        The expression to swap axes of.
    axis1 : int
        The first axis to swap.
    axis2 : int
        The second axis to swap.

    Returns
    -------
    AffAtom
        A transpose atom with the axes swapped.
    """
    axes = list(range(len(expr.shape)))
    axes[axis1], axes[axis2] = axes[axis2], axes[axis1]
    return transpose(expr, axes=axes)

def moveaxis(expr, source, destination) -> Expression:
    """Move axes of the expression to new positions.

    Parameters
    ----------
    expr : AffAtom
        The expression to move axes of.
    source : int or sequence of int
        The original positions of the axes to move. Negative values count
        from the last axis, as in :func:`numpy.moveaxis`.
    destination : int or sequence of int
        The new positions for the moved axes. Negative values count from
        the last axis, as in :func:`numpy.moveaxis`.

    Returns
    -------
    AffAtom
        A new transpose atom with the axes moved.
    """
    source = normalize_axis_tuple(source, expr.ndim, 'source')
    destination = normalize_axis_tuple(destination, expr.ndim, 'destination')
    if len(source) != len(destination):
        raise ValueError('`source` and `destination` arguments must have '
                         'the same number of elements')

    order = [n for n in range(expr.ndim) if n not in source]

    for dest, src in sorted(zip(destination, source)):
        order.insert(dest, src)

    return transpose(expr, axes=order)
