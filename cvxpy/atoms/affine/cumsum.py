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
import scipy.sparse as sp
from numpy.lib.array_utils import normalize_axis_index

from cvxpy.atoms.affine.affine_atom import AffAtom
from cvxpy.atoms.axis_atom import AxisAtom
from cvxpy.expressions.expression import Expression
from cvxpy.utilities import performance_utils as perf
from cvxpy.utilities.warn import warn


def _sparse_tril_ones(dim: int) -> sp.csc_array:
    """Build the lower triangular cumulative sum operator directly in CSC format."""
    # Column j contains ones in rows j through dim - 1. Write these sorted
    # indices directly instead of constructing COO coordinates and transposing.
    indptr = np.empty(dim + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(np.arange(dim, 0, -1), out=indptr[1:])
    indices = np.empty(indptr[-1], dtype=np.int64)
    rows = np.arange(dim, dtype=np.int64)
    for j in range(dim):
        indices[indptr[j]:indptr[j + 1]] = rows[j:]
    return sp.csc_array((np.ones(indices.size), indices, indptr), shape=(dim, dim))


def _cumsum_axis_op(shape: tuple[int, ...], axis: int) -> sp.csc_array:
    """Return the sparse operator for cumsum along one axis.

    The operator acts on the F-order vectorization of an array with ``shape``.
    """
    axis = normalize_axis_index(axis, len(shape))
    dim = shape[axis]
    tril = _sparse_tril_ones(dim)

    pre_size = int(np.prod(shape[:axis], dtype=int))
    post_size = int(np.prod(shape[axis + 1:], dtype=int))
    if pre_size == post_size == 1:
        return tril

    post_eye = sp.eye_array(post_size, format="csc")
    pre_eye = sp.eye_array(pre_size, format="csc")
    return sp.kron(sp.kron(post_eye, tril, format="csc"), pre_eye, format="csc")


class cumsum(AffAtom, AxisAtom):
    """
    Cumulative sum of the elements of an expression.

    Attributes
    ----------
    expr : CVXPY expression
        The expression being summed.
    axis : int, optional
        The axis to sum across. If None, the array is flattened before cumsum.
        Note: NumPy's default is axis=None, while CVXPY defaults to axis=0.
    """

    _reduce_all_axes_to_none = False

    def __init__(self, expr: Expression, axis: int | None = 0) -> None:
        super(cumsum, self).__init__(expr, axis)

    def validate_arguments(self) -> None:
        """Validate axis, but handle 0D arrays specially."""
        if self.args[0].ndim == 0:
            if self.axis is not None:
                warn(
                    "cumsum on 0-dimensional arrays currently returns a scalar, "
                    "but in a future CVXPY version it will return a 1-element "
                    "array to match numpy.cumsum behavior. Additionally, only "
                    "axis=0, axis=-1, or axis=None will be valid for 0D arrays.",
                    FutureWarning
                )
        else:
            super().validate_arguments()

    def _sums_only_batch_axis(self) -> bool:
        return (self.axis is not None and self.args[0].ndim >= 2
                and normalize_axis_index(self.axis, self.args[0].ndim) < self.args[0].ndim - 2)

    @perf.compute_once
    def is_psd(self) -> bool:
        return self._sums_only_batch_axis() and self.args[0].is_psd()

    @perf.compute_once
    def is_nsd(self) -> bool:
        return self._sums_only_batch_axis() and self.args[0].is_nsd()

    @AffAtom.numpy_numeric
    def numeric(self, values):
        """
        Returns the cumulative sum of elements of an expression over an axis.
        """
        return np.cumsum(values[0], axis=self.axis)

    def is_incr(self, idx) -> bool:
        return True

    def is_decr(self, idx) -> bool:
        return False

    def shape_from_args(self) -> tuple[int, ...]:
        """Flattened if axis=None, otherwise same as input."""
        if self.axis is None:
            return (self.args[0].size,)
        return self.args[0].shape

    def _grad(self, values):
        """Gives the (sub/super)gradient of the atom w.r.t. each argument.

        Matrix expressions are vectorized, so the gradient is a matrix.
        CVXPY convention: grad[i, j] = d(output[j]) / d(input[i]).

        Args:
            values: A list of numeric values for the arguments.

        Returns:
            A list of SciPy CSC sparse matrices or None.
        """
        ndim = len(values[0].shape)
        axis = self.axis

        # Handle axis=None: treat as 1D cumsum over C-order flattened array
        if axis is None:
            dim = values[0].size
            # For cumsum with axis=None:
            # - Input x is vectorized in F-order (CVXPY convention)
            # - cumsum flattens in C-order then computes cumsum
            # - Let x_f = F-order input, x_c = C-order = P @ x_f
            # - y = L @ x_c = L @ P @ x_f (L is lower triangular)
            # - dy/dx_f = L @ P
            # - CVXPY wants grad[i,j] = dy[j]/dx_f[i] = (L @ P).T = P.T @ L.T = P.T @ U
            # where U is upper triangular
            axis_op = _cumsum_axis_op((dim,), 0)
            # Permutation: P @ f_vec = c_vec
            c_order_indices = np.arange(dim).reshape(values[0].shape, order='F').flatten(order='C')
            P = sp.csc_array((np.ones(dim), (np.arange(dim), c_order_indices)), shape=(dim, dim))
            grad = P.T @ axis_op.T
            return [grad.tocsc()]

        axis = normalize_axis_index(axis, ndim)
        # The cumsum operator maps input to output; CVXPY's gradient convention
        # stores its transpose: grad[i, j] = d(output[j]) / d(input[i]).
        return [_cumsum_axis_op(values[0].shape, axis).T.tocsc()]

    def get_data(self):
        """Returns the axis being summed."""
        return [self.axis]
