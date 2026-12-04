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

import math
from fractions import Fraction
from itertools import pairwise

import numpy as np
import scipy.sparse as sp

from cvxpy.atoms.affine.sum import sum as sum_atom
from cvxpy.atoms.atom import Atom
from cvxpy.constraints.constraint import Constraint


def _cash_flow_coefficients(value) -> tuple[list[int], int] | None:
    """Express finite binary floating-point cash flows with a common denominator."""
    if sp.issparse(value):
        value = value.toarray()
    x = np.asarray(value, dtype=float).ravel()
    if not np.all(np.isfinite(x)):
        return None
    ratios = [float(coefficient).as_integer_ratio() for coefficient in x]
    denominator = max(q for _, q in ratios)
    return [p * (denominator // q) for p, q in ratios], denominator


def _derivative(p: list[int]) -> list[int]:
    return [i * coefficient for i, coefficient in enumerate(p) if i]


def _sturm_sequence(p: list[int]) -> list[list[int]]:
    """Build a Sturm sequence using signed, primitive integer remainders."""
    sequence = [p, _derivative(p)]
    while len(sequence[-1]) > 1:
        remainder, divisor = sequence[-2].copy(), sequence[-1]
        while len(remainder) >= len(divisor):
            # Positive scaling preserves the sign of the ordinary remainder.
            scale = abs(divisor[-1])
            leading = remainder[-1] if divisor[-1] > 0 else -remainder[-1]
            offset = len(remainder) - len(divisor)
            remainder = [value * scale for value in remainder]
            for i, coefficient in enumerate(divisor):
                remainder[offset + i] -= leading * coefficient
            while remainder and not remainder[-1]:
                remainder.pop()
            divisor_gcd = math.gcd(*remainder)
            if divisor_gcd > 1:
                remainder = [value // divisor_gcd for value in remainder]
        if not remainder:
            break
        sequence.append([-value for value in remainder])
    return sequence


def _evaluate(p: list[int], u: Fraction) -> int:
    """Return the numerator of p(u) under a positive common denominator."""
    numerator = p[-1]
    denominator_power = 1
    for coefficient in reversed(p[:-1]):
        denominator_power *= u.denominator
        numerator = numerator * u.numerator + coefficient * denominator_power
    return numerator


def _variations(sequence: list[list[int]], u: Fraction) -> int:
    """Count sign changes immediately to the right of u, including at roots."""
    previous = changes = 0
    for p in sequence:
        value = _evaluate(p, u)
        while not value:
            p = _derivative(p)
            value = _evaluate(p, u)
        sign = 1 if value > 0 else -1
        changes += previous * sign < 0
        previous = sign
    return changes


def _largest_unit_interval_root(coefficients: list[int]) -> tuple[Fraction | None, bool]:
    """Isolate the largest root with exact sign tests on the supplied coefficients."""
    first = next(i for i, value in enumerate(coefficients) if value)
    last = next(i for i in reversed(range(len(coefficients))) if coefficients[i])
    p = coefficients[first:last + 1]  # Roots at zero lie outside the interval.
    if len(p) == 1:
        return None, False
    if len(p) == 2:
        u = Fraction(-p[0], p[1])
        return (u, True) if 0 < u < 1 else (None, False)

    signs = [coefficient > 0 for coefficient in p if coefficient]
    variations = sum(left != right for left, right in pairwise(signs))
    if variations == 0:
        return None, False
    # With a single sign change, Descartes' rule guarantees a unique
    # positive simple root. Exact sign bisection suffices in that case.
    sequence = [p, [1]] if variations == 1 else _sturm_sequence(p)
    lo, hi = Fraction(0), Fraction(1)
    changes_at_one = _variations(sequence, hi)
    if _variations(sequence, lo) == changes_at_one:
        return None, False
    # Resolve the root relative to both endpoints so that (1-u)/u retains
    # precision at very small and very large rates.
    while (hi - lo) * 2**54 > min(lo, 1 - hi):
        mid = (lo + hi) / 2
        if _variations(sequence, mid) > changes_at_one:
            lo = mid
        else:
            hi = mid
            if _evaluate(p, hi) == 0:
                return hi, _evaluate(_derivative(p), hi) != 0

    # The last nonzero remainder is a gcd of p and p'. Check for a
    # repeated root in the isolating interval, even when it is irrational.
    gcd = sequence[-1]
    simple = True
    if len(gcd) > 1:
        gcd_sequence = _sturm_sequence(gcd)
        simple = _variations(gcd_sequence, lo) == _variations(gcd_sequence, hi)
    return (lo + hi) / 2, simple


class IRR(Atom):
    """Internal rate of return of a cash flow sequence.

    For a cash flow vector :math:`x = (x_0, x_1, \\dots, x_n) \\in \\mathbf{R}^{n+1}`
    (:math:`n \\ge 1`), the present value at interest rate :math:`r \\ge 0` is

    .. math::

        \\operatorname{PV}(x, r) = \\sum_{i=0}^{n} (1 + r)^{-i} x_i.

    The internal rate of return is defined (Boyd & Vandenberghe, *Convex
    Optimization*, Example 3.34) as

    .. math::

        \\operatorname{IRR}(x) = \\begin{cases}
            \\inf \\{ r \\ge 0 \\mid \\operatorname{PV}(x, r) = 0 \\}
                & \\text{if } \\sum_{i=0}^{n} x_i > 0
                \\text{ (with } \\inf \\emptyset = +\\infty\\text{)}, \\\\
            0 & \\text{if } \\sum_{i=0}^{n} x_i = 0, \\\\
            -\\infty & \\text{if } \\sum_{i=0}^{n} x_i < 0.
        \\end{cases}

    When :math:`x_0 < 0` and :math:`\\sum_{i=0}^{n} x_i > 0`, :math:`\\operatorname{IRR}(x)`
    is finite and strictly positive.

    This atom is quasiconcave, nonnegative on its domain
    :math:`\\{ x \\mid \\sum_{i=0}^{n} x_i \\ge 0 \\}`, and nondecreasing in :math:`x`.

    .. note::

        :math:`\\operatorname{IRR}` is positively homogeneous of degree 0
        (:math:`\\operatorname{IRR}(\\lambda x) = \\operatorname{IRR}(x)` for
        :math:`\\lambda > 0`). In DQCP optimization, its superlevel sets are
        represented by their closed conic hulls
        :math:`\\{ x \\mid \\operatorname{PV}(x, r) \\ge 0 \\; \\forall r \\in [0, R] \\}`,
        which contain :math:`x = 0`. When maximizing :math:`\\operatorname{IRR}(x)`,
        constrain the scale of :math:`x` (for example, fix :math:`x_0 = -1` or
        bound :math:`x_0 \\le -c < 0`) so that :math:`x = 0` is excluded.
        General cash flows with more than one future period can require a
        semidefinite solver.
    """

    def __init__(self, x) -> None:
        super().__init__(x)

    def validate_arguments(self) -> None:
        """Verify that the argument is a real vector of length at least 2."""
        super().validate_arguments()
        if not self.args[0].is_vector() or self.args[0].size < 2:
            raise ValueError(
                "The argument to IRR must be a vector of length at least 2."
            )

    def numeric(self, values) -> float:
        """Returns the internal rate of return of the cash flow vector."""
        cash_flows = _cash_flow_coefficients(values[0])
        if cash_flows is None:
            return np.nan
        coefficients, _ = cash_flows
        total = sum(coefficients)
        if total <= 0:
            return 0.0 if total == 0 else -np.inf
        u_star, _ = _largest_unit_interval_root(coefficients)
        if u_star is None:
            return np.inf
        try:
            return float((1 - u_star) / u_star)
        except OverflowError:
            return np.inf

    def _domain(self) -> list[Constraint]:
        """Returns constraints describing the domain of the node."""
        return [sum_atom(self.args[0]) >= 0]

    def _grad(self, values):
        """Gives the gradient of IRR w.r.t. the cash flow vector.

        By the Implicit Function Theorem, at any point with finite positive
        :math:`r^* = \\operatorname{IRR}(x)` where :math:`u^* = (1 + r^*)^{-1}`
        is a simple root of :math:`p_x(u) = \\sum_{i=0}^{n} x_i u^i`,

        .. math::

            \\frac{\\partial \\operatorname{IRR}}{\\partial x_i}(x)
            = \\frac{(u^*)^i}{(u^*)^2 \\, p_x'(u^*)}.

        Returns ``[None]`` outside the smooth interior (non-finite IRR,
        :math:`r^* = 0`, or repeated root where :math:`p_x'(u^*) = 0`).
        """
        cash_flows = _cash_flow_coefficients(values[0])
        if cash_flows is None:
            return [None]
        coefficients, scale = cash_flows
        if sum(coefficients) <= 0:
            return [None]
        u_star, is_simple = _largest_unit_interval_root(coefficients)
        if u_star is None or not is_simple:
            return [None]
        derivative = _derivative(coefficients)
        numerator = _evaluate(derivative, u_star)
        if numerator <= 0:
            return [None]
        p_prime = Fraction(numerator, scale * u_star.denominator ** (len(derivative) - 1))
        common = 1 / (u_star**2 * p_prime)
        try:
            gradient = [float(common * u_star**i) for i in range(len(coefficients))]
        except OverflowError:
            return [None]
        return [sp.csc_array(np.asarray(gradient).reshape(-1, 1))]

    def shape_from_args(self) -> tuple[int, ...]:
        """Returns the shape of the expression (scalar)."""
        return tuple()

    def sign_from_args(self) -> tuple[bool, bool]:
        """Returns sign (is positive, is negative) of the expression."""
        # Nonnegative on its domain {x | sum(x) >= 0}.
        return (True, False)

    def is_atom_convex(self) -> bool:
        """Is the atom convex?"""
        return False

    def is_atom_concave(self) -> bool:
        """Is the atom concave?"""
        return False

    def is_atom_quasiconvex(self) -> bool:
        """Is the atom quasiconvex?"""
        return False

    def is_atom_quasiconcave(self) -> bool:
        """Is the atom quasiconcave?"""
        return True

    def is_incr(self, idx) -> bool:
        """Is the composition non-decreasing in argument idx?"""
        return True

    def is_decr(self, idx) -> bool:
        """Is the composition non-increasing in argument idx?"""
        return False
