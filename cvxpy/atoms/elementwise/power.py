"""
Copyright 2013 Steven Diamond

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at


Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import numpy as np
import scipy.sparse as sp

import cvxpy.utilities as u
from cvxpy.atoms.elementwise.elementwise import Elementwise
from cvxpy.constraints.constraint import Constraint
from cvxpy.expressions import cvxtypes
from cvxpy.expressions.expression import Expression
from cvxpy.utilities import bounds as bounds_utils
from cvxpy.utilities.power_tools import is_power2, pow_high, pow_mid, pow_neg


def _is_const(p) -> bool:
    return isinstance(p, cvxtypes.constant())


def power(x, p, max_denom: int = 1024, approx: bool = True) -> Expression:
    """Factory function for elementwise power.

    Parameters
    ----------
    x : Expression
        The base expression, OR a positive constant if p is a variable.
    p : int, float, Fraction, Parameter, or Expression
        The exponent. If p is a non-constant Expression and x is a
        positive constant, uses the identity b**x = exp(x * log(b)).
    max_denom : int
        Maximum denominator for rational approximation.
    approx : bool
        When True (default), uses SOC approximation. When False,
        uses power cone (exact).

    Returns
    -------
    Power, PowerApprox, or exp expression
    """

    # Cast both to CVXPY expressions for inspection
    x_expr = Expression.cast(x)
    p_expr = Expression.cast(p)

    # Case: b**x where b is constant and x is variable
    # e.g. cp.power(2, x) — dispatch to exp(x * log(b))
    if x_expr.is_constant() and not p_expr.is_constant():
        from cvxpy.expressions.expression import _pow_const_base
        return _pow_const_base(x_expr, p_expr)

    # Default case: x**p where x is variable and p is constant
    if approx:
        return PowerApprox(x, p, max_denom)
    else:
        return Power(x, p, max_denom)


class Power(Elementwise):
    r""" Elementwise power function :math:`f(x) = x^p`.

    If ``expr`` is a CVXPY expression, then ``expr**p``
    is equivalent to ``power(expr, p)``.

    For DCP problems, the exponent `p` must be a numeric constant. For DGP
    problems, `p` can also be a scalar Parameter.


    Specifically, the atom is given by the cases

    .. math::

        \begin{array}{ccl}
        p = 0 & f(x) = 1 & \text{constant, positive} \\
        p = 1 & f(x) = x & \text{affine, increasing, same sign as $x$} \\
        p = 2,4,8,\ldots &f(x) = |x|^p  & \text{convex, signed monotonicity, positive} \\
        p < 0 & f(x) = \begin{cases} x^p & x > 0 \\ +\infty & x \leq 0 \end{cases}
          & \text{convex, decreasing, positive} \\
        0 < p < 1 & f(x) = \begin{cases} x^p & x \geq 0 \\ -\infty & x < 0 \end{cases}
          & \text{concave, increasing, positive} \\
        p > 1,\ p \neq 2,4,8,\ldots & f(x) = \begin{cases} x^p & x \geq 0 \\
          +\infty & x < 0 \end{cases} & \text{convex, increasing, positive}.
        \end{array}


    .. note::

        For DCP problems, ``power`` assumes ``p`` has a rational representation
        with a small denominator. **Approximations** are employed when this is not
        the case. Specifically, ``power`` computes a rational approximation
        to ``p`` with a denominator up to ``max_denom``.
        Increasing ``max_denom`` can give better approximations.
        When ``p`` is an ``int`` or ``Fraction`` object, the approximation
        is usually *exact*. No such approximation
        is used for DGP problems.

        CVXPY supports exponential cone and power cone constraints.
        Such constraints could be used to handle the ``power`` atom in DCP problems
        without relying on approximations. Such an approach would also result in
        fewer variables than the current method, even when the current method is
        an exact reformulation. If you're interested in helping enhance CVXPY with
        this ability, please get in touch with us and check out
        `GitHub Issue 1222 <https://github.com/cvxpy/cvxpy/issues/1222>`_!

    .. note::

        The final domain, sign, monotonicity, and curvature of the ``power`` atom
        are determined by the rational approximation to ``p``, **not** the input parameter ``p``.

        For example,

        >>> from cvxpy import Variable, power
        >>> x = Variable()
        >>> g = power(x, 1.001)
        >>> g.p_used
        Fraction(1001, 1000)
        >>> g
        Expression(CONVEX, NONNEGATIVE, ())

        results in a convex atom with implicit constraint :math:`x \geq 0`, while

        >>> g = power(x, 1.0001)
        >>> g.p_used
        1
        >>> g
        Expression(AFFINE, UNKNOWN, ())

        results in an affine atom with no constraint on ``x``, because the
        rational approximation to ``1.0001`` is exactly ``1``.

    - When :math:`p > 1` and ``p`` is not a power of two, the monotonically increasing version
      of the function with full domain,

      .. math::

          f(x) = \begin{cases} x^p & x \geq 0 \\ 0 & x < 0 \end{cases}

      can be formed with the composition ``power(pos(x), p)``.

    - The symmetric version with full domain,

      .. math::

          f(x) = |x|^p

      can be formed with the composition ``power(abs(x), p)``.


    Parameters
    ----------

    x : cvxpy.Variable

    p : int, float, Fraction, or Parameter.
        Scalar power. ``p`` may be a Parameter in DGP programs, but not
        in DCP programs.

    max_denom : int
        The maximum denominator considered in forming a rational approximation
        of ``p``; only relevant when solving as a DCP program.
    """

    def __init__(self, x, p, max_denom: int = 1024) -> None:
        self._p_orig = p
        # NB: It is important that the exponent is an attribute, not
        # an argument. This prevents parametrized exponents from being replaced
        # with their logs in Dgp2Dcp.
        self.p = cvxtypes.expression().cast(p)
        if not (isinstance(self.p, cvxtypes.constant()) or
                isinstance(self.p, cvxtypes.parameter())):
            raise ValueError("The exponent `p` must be either a Constant or "
                             "a Parameter; received ", type(p))
        self.max_denom = max_denom

        if isinstance(self.p, cvxtypes.constant()):
            self.p_used = float(self.p.value)
            # Store an integral exponent as an int, as the rational
            # approximation in PowerApprox does, so that is_power2 recognizes
            # exponents such as 2.0 and is_incr/is_decr agree with it.
            if self.p_used.is_integer():
                self.p_used = int(self.p_used)
        else:
            self.p_used = None
        self.approx_error = 0.0

        super(Power, self).__init__(x)

    @Elementwise.numpy_numeric
    def numeric(self, values):
        return np.power(values[0], float(self.p.value))

    def sign_from_args(self) -> tuple[bool, bool]:
        """Returns sign (is positive, is negative) of the expression.
        """
        # The sign follows the rational approximation p_used rather than the
        # input exponent, matching is_incr/is_decr and is_atom_convex.
        # p_used is None exactly when the exponent is non-constant (set in
        # __init__), in which case p.value may be None and neither branch
        # below applies, leaving the atom unconditionally positive.
        p = self.p.value if self.p_used is None else self.p_used
        if p == 1:
            # Same as input.
            return (self.args[0].is_nonneg(), self.args[0].is_nonpos())
        else:
            # Always positive.
            return (True, False)

    def bounds_from_args(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns bounds for power based on argument bounds."""
        lb, ub = self.args[0].get_bounds()
        p = float(self.p.value) if self.p.value is not None else 1.0
        return bounds_utils.power_bounds(lb, ub, p)

    def is_atom_convex(self) -> bool:
        """Is the atom convex?
        """
        # Parametrized powers are not allowed for DCP (curvature analysis
        # depends on the value of the power, not just the sign).
        #
        # p == 0 is affine here.
        #
        # Curvature is determined by the rational approximation p_used, not
        # by the input exponent, so power(x, 1.0001) -- which approximates to
        # p_used == 1 -- is affine just like power(x, 1). p_used is None
        # exactly when the exponent is non-constant (set in __init__).
        if self.p_used is None:
            return False
        return self.p_used <= 0 or self.p_used >= 1

    def is_atom_concave(self) -> bool:
        """Is the atom concave?
        """
        # Parametrized powers are not allowed for DCP.
        #
        # p == 0 is affine here.
        #
        # As in is_atom_convex, curvature follows the rational approximation
        # p_used rather than the input exponent.
        if self.p_used is None:
            return False
        return 0 <= self.p_used <= 1

    def is_atom_smooth(self) -> bool:
        """Is the atom smooth?"""
        return _is_const(self.p)

    def parameters(self):
        # This is somewhat of a hack. When checking DPP for DGP,
        # we need to know whether the exponent p is a parameter, because
        # expressions like power(power(x, parameter), parameter) are
        # unallowed.
        #
        # It seems natural that p should be an argument, not
        # a member of the atom. However, this doesn't work because power
        # is a special case: while in general parameters in a DGP program
        # must be positive, they can have any sign when appearing as an
        # exponent, since in this case we don't need to take the log
        # (eg, in a monomial x_1^a_1x_2a^2, a_1 and a_2 don't need to be
        # positive). If the parameter p were an arg and was negative,
        # then x^p would get falsely flagged as unknown curvature under DGP.
        #
        # So, as a workaround, we overload the parameters method.
        return self.args[0].parameters() + self.p.parameters()

    def is_atom_log_log_convex(self) -> bool:
        """Is the atom log-log convex?
        """
        if u.scopes.dpp_scope_active():
            # This branch applies curvature rules for DPP.
            #
            # Because a DPP scope is active, parameters will be
            # treated as affine (like variables, not constants) by curvature
            # analysis methods.
            #
            # A power x^p is log-log convex (actually, affine) as long as
            # at least one of x and p do not contain parameters.
            #
            # Note by construction (see __init__, p is either a Constant or
            # a Parameter, ie, either isinstance(p, Constant) or isinstance(p,
            # Parameter)).
            x = self.args[0]
            p = self.p
            return not (x.parameters() and p.parameters())
        else:
            return True

    def is_atom_log_log_concave(self) -> bool:
        """Is the atom log-log concave?
        """
        return self.is_atom_log_log_convex()

    def is_constant(self) -> bool:
        """Is the expression constant?
        """
        return (_is_const(self.p) and self.p.value == 0) or super(Power, self).is_constant()

    def is_incr(self, idx) -> bool:
        """Is the composition non-decreasing in argument idx?
        """
        # p_used is None exactly when the exponent is non-constant (set in
        # __init__); guarding on it also narrows p_used to a float below.
        if self.p_used is None:
            return self.p.is_nonneg() and self.args[idx].is_nonneg()

        p = self.p_used
        if 0 <= p <= 1:
            return True
        elif p > 1:
            if is_power2(p):
                return self.args[idx].is_nonneg()
            else:
                return True
        else:
            return False

    def is_decr(self, idx) -> bool:
        """Is the composition non-increasing in argument idx?
        """
        # p_used is None exactly when the exponent is non-constant (set in
        # __init__); guarding on it also narrows p_used to a float below.
        if self.p_used is None:
            return self.p.is_nonpos() and self.args[idx].is_nonneg()

        p = self.p_used
        if p <= 0:
            return True
        elif p > 1:
            if is_power2(p):
                return self.args[idx].is_nonpos()
            else:
                return False
        else:
            return False

    def is_quadratic(self) -> bool:
        if not _is_const(self.p):
            return False

        p = self.p_used
        if p == 0:
            return True
        elif p == 1:
            return self.args[0].is_quadratic()
        elif p == 2:
            return self.args[0].is_affine()
        else:
            return self.args[0].is_constant()

    def has_quadratic_term(self) -> bool:
        """Does the affine head of the expression contain a quadratic term?

        The affine head is all nodes with a path to the root node
        that does not pass through any non-affine atom. If the root node
        is non-affine, then the affine head is the root alone.
        """
        if not _is_const(self.p):
            return False

        p = self.p_used
        if p == 1:
            return self.args[0].has_quadratic_term()
        elif p == 2:
            return True
        else:
            return False

    def is_qpwa(self) -> bool:
        if not _is_const(self.p):
            # disallow parameters
            return False

        p = self.p_used
        if p == 0:
            return True
        elif p == 1:
            return self.args[0].is_qpwa()
        elif p == 2:
            return self.args[0].is_pwl()
        else:
            return self.args[0].is_constant()

    def _quadratic_power(self) -> bool:
        """Utility function to check if power is 0, 1 or 2."""
        p = self.p_used
        return p in [0, 1, 2]

    def _grad(self, values):
        """Gives the (sub/super)gradient of the atom w.r.t. each argument.

        Matrix expressions are vectorized, so the gradient is a matrix.

        Args:
            values: A list of numeric values for the arguments.

        Returns:
            A list of SciPy CSC sparse matrices or None.
        """
        rows = self.args[0].size
        cols = self.size

        if self.p_used is not None:
            p = self.p_used
        elif self.p.value is not None:
            p = self.p.value
        else:
            raise ValueError("Cannot compute grad of parametrized power when "
                             "parameter value is unspecified.")

        if p == 0:
            # All zeros.
            return [sp.csc_array((rows, cols), dtype='float64')]
        # Outside domain: for non-power-of-2 exponents, domain is x >= 0
        if not is_power2(p) and np.min(values[0]) <= 0:
            return [None]

        grad_vals = float(p)*np.power(values[0], float(p)-1)
        return [Power.elemwise_grad_to_diag(grad_vals, rows, cols)]

    def _domain(self) -> list[Constraint]:
        """Returns constraints describing the domain of the node.
        """
        # The domain follows the exponent actually used, p_used (the rational
        # approximation for PowerApprox), as documented above; p_used is None
        # exactly when the exponent is a parameter.
        if self.p_used is not None:
            p = self.p_used
        else:
            p = self.p.value

        if p is None:
            raise ValueError("Cannot compute domain of parametrized power when "
                             "parameter value is unspecified.")
        # Treat an integral exponent such as 2.0 or Fraction(2, 1) as an int,
        # so that is_power2 gives the same domain for 2, 2.0, and 2.0001
        # approximated to 2.
        if float(p).is_integer():
            p = int(p)
        if (p < 1 and not p == 0) or (p > 1 and not is_power2(p)):
            return [self.args[0] >= 0]
        else:
            return []

    def get_data(self):
        return [self._p_orig, self.max_denom]

    def copy(self, args=None, id_objects=None) -> "Power":
        """Returns a shallow copy of the Power atom.

        Parameters
        ----------
        args : list, optional
            The arguments to reconstruct the atom. If args=None, use the
            current args of the atom.

        Returns
        -------
        Power atom
        """
        if args is None:
            args = self.args
        return self._copy_label(type(self)(args[0], self._p_orig, self.max_denom))

    def name(self) -> str:
        return f"{type(self).__name__}({self.args[0].name()}, {self.p.value})"

    def format_labeled(self) -> str:
        if self._label is not None:
            return self._label
        return f"{type(self).__name__}({self.args[0].format_labeled()}, {self.p.value})"


class PowerApprox(Power):
    """Power with SOC-based rational approximation of p.

    Overrides ``p_used`` and ``w`` with a rational approximation of the
    exponent, enabling canonicalization via second-order cones.
    """

    def __init__(self, x, p, max_denom: int = 1024) -> None:
        super().__init__(x, p, max_denom)

        if self.p_used is None:
            # Parameter exponent — nothing to approximate at construction time.
            return

        p_val = self.p_used
        if p_val > 1:
            p_val, w = pow_high(p_val, max_denom, approx=True)
        elif 0 < p_val < 1:
            p_val, w = pow_mid(p_val, max_denom, approx=True)
        elif p_val < 0:
            p_val, w = pow_neg(p_val, max_denom, approx=True)
        else:
            # p == 0 or p == 1: no approximation needed
            w = None

        self.p_used = p_val
        self.w = w
        self.approx_error = float(abs(self.p_used - self.p.value))
