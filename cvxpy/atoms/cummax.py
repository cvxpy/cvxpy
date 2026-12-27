"""
Copyright 2017 Steven Diamond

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

import numbers

import numpy as np
import scipy.sparse as sp

from cvxpy.atoms.atom import Atom
from cvxpy.atoms.axis_atom import AxisAtom


class cummax(AxisAtom):
    """Cumulative maximum.
    """

    _reduce_all_axes_to_none = False

    def __init__(self, x, axis: int = 0) -> None:
        super(cummax, self).__init__(x, axis=axis)

    def validate_arguments(self) -> None:
        """Checks that the axis is a single axis.
        """
        if self.axis is None or (
            not isinstance(self.axis, numbers.Integral) and len(self.axis) != 1
        ):
            raise ValueError(
                f"cummax takes a single integer axis, got axis={self.axis!r}."
            )
        super(cummax, self).validate_arguments()

    @Atom.numpy_numeric
    def numeric(self, values):
        """Returns the largest entry in x.
        """
        return np.maximum.accumulate(values[0], axis=self.axis)

    def shape_from_args(self) -> tuple[int, ...]:
        """The same as the input.
        """
        return self.args[0].shape

    def _grad(self, values):
        """Gives the (sub/super)gradient of the atom w.r.t. each argument.

        Matrix expressions are vectorized, so the gradient is a matrix.

        Args:
            values: A list of numeric values for the arguments.

        Returns:
            A list of SciPy CSC sparse matrices or None.
        """
        # Each output entry equals the input entry holding the running
        # maximum so far along the axis, so its gradient is 1 there.
        value = np.asarray(values[0], dtype=float)
        idx = np.arange(value.size).reshape(value.shape, order='F')
        value = np.moveaxis(value, self.axis, -1)
        idx = np.moveaxis(idx, self.axis, -1)
        maxes = np.maximum.accumulate(value, axis=-1)
        steps = np.arange(value.shape[-1])
        argmax = np.maximum.accumulate(np.where(value == maxes, steps, 0), axis=-1)
        rows = np.take_along_axis(idx, argmax, axis=-1)
        rows = np.moveaxis(rows, -1, self.axis).ravel(order='F')
        cols = np.arange(value.size)
        D = sp.csc_array((np.ones(value.size), (rows, cols)),
                         shape=(value.size, value.size))
        return [D]

    def sign_from_args(self) -> tuple[bool, bool]:
        """Returns sign (is positive, is negative) of the expression.
        """
        # Same as argument.
        return (self.args[0].is_nonneg(), self.args[0].is_nonpos())

    def get_data(self):
        """Returns the axis being summed.
        """
        return [self.axis]

    def is_atom_convex(self) -> bool:
        """Is the atom convex?
        """
        return True

    def is_atom_concave(self) -> bool:
        """Is the atom concave?
        """
        return False

    def is_incr(self, idx) -> bool:
        """Is the composition non-decreasing in argument idx?
        """
        return True

    def is_decr(self, idx) -> bool:
        """Is the composition non-increasing in argument idx?
        """
        return False
