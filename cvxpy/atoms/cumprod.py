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

from cvxpy.atoms.affine.affine_atom import AffAtom
from cvxpy.atoms.axis_atom import AxisAtom
from cvxpy.expressions.expression import Expression


class cumprod(AffAtom, AxisAtom):
    """
    Cumulative product of the elements of an expression.

    Attributes
    ----------
    expr : CVXPY expression
        The expression being multiplied.
    axis : int
        The axis to multiply across.
    """

    _reduce_all_axes_to_none = False

    def __init__(self, expr: Expression, axis: int = 0) -> None:
        super(cumprod, self).__init__(expr, axis)

    @AffAtom.numpy_numeric
    def numeric(self, values) -> np.ndarray:
        """
        Returns the cumulative product of the elements of the expression.
        """
        return np.cumprod(values[0], axis=self.axis)

    def shape_from_args(self) -> tuple[int, ...]:
        """The same as the input."""
        return self.args[0].shape

    def is_atom_convex(self) -> bool:
        """Is the atom convex?"""
        return False

    def is_atom_concave(self) -> bool:
        """Is the atom concave?"""
        return False

    def is_atom_log_log_convex(self) -> bool:
        """Is the atom log-log convex?"""
        return True

    def is_atom_log_log_concave(self) -> bool:
        """Is the atom log-log concave?"""
        return True

    def is_incr(self, idx) -> bool:
        return self.args[0].is_nonneg()

    def is_decr(self, idx) -> bool:
        return False

    def _grad(self, values) -> list:
        """Gives the (sub/super)gradient of the atom w.r.t. each argument.

        Matrix expressions are vectorized, so the gradient is a matrix.

        Args:
            values: A list of numeric values for the arguments.

        Returns:
            A list of SciPy CSC sparse matrices or None.
        """
        x = values[0]
        if sp.issparse(x):
            x = x.toarray()

        # Each column tracks one independent product in CVXPY's F-order indexing.
        indices = np.arange(x.size).reshape(x.shape, order="F")
        if self.axis is None:
            indices = indices.reshape(-1, 1)  # NumPy flattens in C order.
            output_indices = np.arange(x.size).reshape(-1, 1)
        else:
            indices = np.moveaxis(indices, self.axis, 0).reshape(x.shape[self.axis], -1)
            output_indices = indices
        x = x.ravel(order="F")[indices]

        # For y[j] = y[j-1] * x[j], the new partial is y[j-1] and all earlier
        # partials are multiplied by x[j]. This also works when x[j] is zero.
        partials = np.empty_like(x)
        partials[0] = 1
        partials[1:] = np.cumprod(x[:-1], axis=0)
        rows, cols, data = [], [], []
        for j in range(len(x)):
            partials[:j] *= x[j]
            i, k = np.nonzero(partials[:j + 1])
            rows.append(indices[i, k])
            cols.append(output_indices[j, k])
            data.append(partials[i, k])

        coords = (np.concatenate(rows), np.concatenate(cols))
        return [sp.csc_array((np.concatenate(data), coords), shape=(x.size, x.size))]

    def get_data(self) -> list:
        """Returns the axis being multiplied."""
        return [self.axis]
