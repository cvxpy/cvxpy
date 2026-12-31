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


import numpy as np

import cvxpy.utilities.performance_utils as perf
from cvxpy.constraints.constraint import Constraint
from cvxpy.expressions.expression import Expression
from cvxpy.utilities import scopes


class indicator(Expression):
    """An expression representing the convex function I(constraints) = 0
       if constraints hold, +infty otherwise.

    Parameters
    ----------
    constraints : list
       A list of constraint objects.
    err_tol:
       A numeric tolerance for determining whether the constraints hold.
    """

    def __init__(self, constraints: list[Constraint], err_tol: float = 1e-3) -> None:
        self.args = constraints
        self.err_tol = err_tol
        super(indicator, self).__init__()

    @perf.compute_once
    def is_constant(self) -> bool:
        """The Indicator is constant if all constraints have constant args.
        """
        all_args = sum([c.args for c in self.args], [])
        return all([arg.is_constant() for arg in all_args])

    def copy(self, args=None, id_objects=None):
        """Returns a shallow copy of the indicator.

        The constructor takes the constraints as a single list, so the
        inherited copy, which passes each argument separately, does not apply.

        Parameters
        ----------
        args : list, optional
            The constraints of the copy. If args=None, use the
            current constraints of the indicator.

        Returns
        -------
        indicator
        """
        id_objects = {} if id_objects is None else id_objects
        if id(self) in id_objects:
            return id_objects[id(self)]
        if args is None:
            args = self.args
        return self._copy_label(type(self)(list(args), self.err_tol))

    def is_convex(self) -> bool:
        """The indicator is convex if every constraint is DCP.

        During DPP analysis the constraints must also be DPP.
        """
        dpp = scopes.dpp_scope_active()
        return all(constr.is_dcp(dpp=dpp) for constr in self.args)

    def is_concave(self) -> bool:
        """Is the expression concave?
        """
        return False

    def is_linearizable_convex(self) -> bool:
        return True

    def is_linearizable_concave(self) -> bool:
        return False

    def is_log_log_convex(self) -> bool:
        return False

    def is_log_log_concave(self) -> bool:
        return False

    def is_nonneg(self) -> bool:
        """Is the expression positive?
        """
        return True

    def is_nonpos(self) -> bool:
        """Is the expression negative?
        """
        return False

    def is_imag(self) -> bool:
        """Is the Leaf imaginary?
        """
        return False

    def is_complex(self) -> bool:
        """Is the Leaf complex valued?
        """
        return False

    def get_data(self) -> list[float]:
        """Returns info needed to reconstruct the expression besides the args.
        """
        return [self.err_tol]

    @property
    def shape(self) -> tuple[int, ...]:
        """Returns the (row, col) dimensions of the expression.
        """
        return ()

    def get_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns the bounds on the expression.

        Indicator is 0 if constraints hold, +inf otherwise.
        """
        return (np.array(0.0), np.array(np.inf))

    def is_dpp(self, context: str = 'dcp') -> bool:
        """The expression is a disciplined parameterized expression.
        """
        if context.lower() == 'dcp':
            with scopes.dpp_scope():
                return self.is_convex()
        elif context.lower() == 'dgp':
            return False
        else:
            raise ValueError("Unsupported context", context)

    def name(self) -> str:
        """Returns the string representation of the expression.
        """
        return f"Indicator({self.args})"

    def format_labeled(self) -> str:
        """Format the indicator with labels substituted into constraints."""
        if self._label is not None:
            return self._label
        constraint_text = [constraint.format_labeled() for constraint in self.args]
        return f"Indicator({constraint_text})"

    def domain(self) -> list[Constraint]:
        """A list of constraints describing the closure of the region
           where the expression is finite.
        """
        return self.args

    @property
    def value(self) -> float:
        """Returns the numeric value of the expression.

        Returns:
            A numpy matrix or a scalar.
        """
        if all(cons.value(tolerance=self.err_tol) for cons in self.args):
            return 0.0
        else:
            return np.inf

    @property
    def grad(self):
        """Gives the (sub/super)gradient of the expression w.r.t. each variable.

        Matrix expressions are vectorized, so the gradient is a matrix.
        None indicates variable values unknown or outside domain.

        Returns:
            A map of variable to SciPy CSC sparse matrix or None.
        """
        # TODO
        raise NotImplementedError()
