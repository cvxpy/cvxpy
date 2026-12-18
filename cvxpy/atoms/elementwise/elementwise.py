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

import cvxpy.lin_ops.lin_utils as lu
import cvxpy.utilities as u
from cvxpy.atoms.affine.broadcast_to import broadcast_to
from cvxpy.atoms.atom import Atom


class Elementwise(Atom):
    """ Abstract base class for elementwise atoms. """

    def __init__(self, *args) -> None:
        # Make broadcasting explicit, so that gradients and canonicalizers only
        # see arguments that are scalar or have the same shape as the atom.
        args = [Atom.cast(arg) for arg in args]
        shape = u.shape.sum_shapes([arg.shape for arg in args])
        super(Elementwise, self).__init__(*[
            arg if arg.is_scalar() or arg.shape == shape else broadcast_to(arg, shape)
            for arg in args
        ])

    def shape_from_args(self) -> tuple[int, ...]:
        """Shape is the same as the sum of the arguments.
        """
        return u.shape.sum_shapes([arg.shape for arg in self.args])

    def validate_arguments(self) -> None:
        """
        Verify that all the shapes are the same
        or can be promoted.
        """
        u.shape.sum_shapes([arg.shape for arg in self.args])
        super(Elementwise, self).validate_arguments()

    def is_symmetric(self) -> bool:
        """Is the expression symmetric?
        """
        if self.ndim == 2 and self.shape[0] == self.shape[1]:
            return all(arg.is_symmetric() for arg in self.args)
        # Fall back to the Expression default (true only for scalars).
        return super(Elementwise, self).is_symmetric()

    @staticmethod
    def elemwise_grad_to_diag(value, rows, cols):
        """Converts elementwise derivatives to a CSC matrix for Atom._grad().

        Args:
            value: A scalar or NumPy matrix.

        Returns:
            A SciPy CSC sparse matrix.
        """
        if not np.isscalar(value):
            value = value.ravel(order='F')
        if rows == 1 and cols > 1:
            # A promoted scalar contributes to every output.
            return sp.csc_array(np.broadcast_to(value, (rows, cols)))
        return sp.dia_array((np.atleast_1d(value), [0]), shape=(rows, cols)).tocsc()

    @staticmethod
    def _promote(arg, shape: tuple[int, ...]):
        """Promotes the lin op if necessary.

        Parameters
        ----------
        arg : LinOp
            LinOp to promote.
        shape : tuple
            The shape desired.

        Returns
        -------
        tuple
            Promoted LinOp.
        """
        if arg.shape != shape:
            return lu.promote(arg, shape)
        else:
            return arg
