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
import operator as op
from collections.abc import Iterable
from functools import reduce
from typing import Any

import numpy as np

import cvxpy.lin_ops.lin_op as lo
import cvxpy.lin_ops.lin_utils as lu
import cvxpy.utilities as u
from cvxpy.atoms.affine.affine_atom import AffAtom
from cvxpy.constraints.constraint import Constraint
from cvxpy.expressions.expression import Expression
from cvxpy.utilities import bounds as bounds_utils
from cvxpy.utilities import performance_utils as perf


class AddExpression(AffAtom):
    """The sum of any number of expressions.
    """

    def __init__(self, arg_groups: Iterable[Expression]) -> None:
        super(AddExpression, self).__init__(*arg_groups)
        self.args = []
        for group in arg_groups:
            self.args += self.expand_args(group)

    @perf.compute_once
    def is_psd(self) -> bool:
        return all(arg.is_psd() for arg in self.args)

    @perf.compute_once
    def is_nsd(self) -> bool:
        return all(arg.is_nsd() for arg in self.args)

    def is_incr(self, idx) -> bool:
        return True

    def is_decr(self, idx) -> bool:
        return False

    def shape_from_args(self) -> tuple[int, ...]:
        """Returns the (row, col) shape of the expression.
        """
        return u.shape.sum_shapes([arg.shape for arg in self.args])

    def expand_args(self, expr: Expression) -> list[Expression]:
        """Helper function to extract the arguments from an AddExpression.
        """
        if isinstance(expr, AddExpression):
            return expr.args
        else:
            return [expr]

    def name(self) -> str:
        result = str(self.args[0])
        for i in range(1, len(self.args)):
            result += " + " + str(self.args[i])
        return result

    def format_labeled(self):
        """Format addition with labels where available."""
        # Check for own label first
        if self._label is not None:
            return self._label

        # Build from sub-expressions using their labels
        result = self.args[0].format_labeled()
        for i in range(1, len(self.args)):
            result += " + " + self.args[i].format_labeled()
        return result

    def numeric(self, values: Iterable[Any]) -> Any:
        return reduce(op.add, values)

    def is_atom_log_log_convex(self) -> bool:
        """Is the atom log-log convex?
        """
        return True

    def is_atom_log_log_concave(self) -> bool:
        """Is the atom log-log concave?
        """
        return False

    def bounds_from_args(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns bounds for addition based on argument bounds."""
        # Start with first argument's bounds
        lb, ub = self.args[0].get_bounds()
        # Broadcast to output shape if needed
        lb, ub = bounds_utils.broadcast_bounds(lb, ub, self.shape)
        # Add remaining arguments
        for arg in self.args[1:]:
            arg_lb, arg_ub = arg.get_bounds()
            arg_lb, arg_ub = bounds_utils.broadcast_bounds(arg_lb, arg_ub, self.shape)
            lb, ub = bounds_utils.add_bounds(lb, ub, arg_lb, arg_ub)
        return (lb, ub)

    def is_symmetric(self) -> bool:
        """Is the expression symmetric?
        """
        symm_args = all(arg.is_symmetric() for arg in self.args)
        return self.shape[0] == self.shape[1] and symm_args

    def is_hermitian(self) -> bool:
        """Is the expression Hermitian?
        """
        herm_args = all(arg.is_hermitian() for arg in self.args)
        return self.shape[0] == self.shape[1] and herm_args

    # As __init__ takes in the arg_groups instead of args, we need a special
    # copy() function.
    def copy(self, args=None, id_objects=None) -> 'AddExpression':
        """Returns a shallow copy of the AddExpression atom.

        Parameters
        ----------
        args : list, optional
            The arguments to reconstruct the atom. If args=None, use the
            current args of the atom.

        Returns
        -------
        AddExpression atom
        """
        if id_objects is not None and id(self) in id_objects:
            return id_objects[id(self)]
        if args is None:
            # The __init__ method of AddExpression recreates the args,
            # but passes *arg_groups to the super class for checks.
            # Since these checks are already done for self, we pass [self], i.e.,
            # a single [AddExpression], before the args are recreated.
            args = [self]
        copy = type(self).__new__(type(self))
        copy.__init__(args)
        return self._copy_label(copy)

    def graph_implementation(
        self, arg_objs, shape: tuple[int, ...], data=None
    ) -> tuple[lo.LinOp, list[Constraint]]:
        """Sum the linear expressions.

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
        for i, arg in enumerate(arg_objs):
            if arg.shape != shape and lu.is_scalar(arg):
                arg_objs[i] = lu.promote(arg, shape)
        return (lu.sum_expr(arg_objs), [])
