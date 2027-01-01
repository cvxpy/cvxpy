"""
Copyright, the CVXPY authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License. You may obtain
a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
from collections import namedtuple
from typing import Any

import numpy as np

from cvxpy import problems
from cvxpy.atoms.atom import Atom
from cvxpy.atoms.elementwise.ceil import ceil, floor
from cvxpy.atoms.elementwise.maximum import maximum
from cvxpy.atoms.elementwise.minimum import minimum
from cvxpy.atoms.elementwise.power import Power, power
from cvxpy.atoms.max import max as max_atom
from cvxpy.atoms.min import min as min_atom
from cvxpy.constraints import Inequality
from cvxpy.expressions.constants.constant import Constant
from cvxpy.expressions.constants.parameter import Parameter
from cvxpy.expressions.leaf import Leaf
from cvxpy.expressions.variable import Variable
from cvxpy.problems.objective import Minimize
from cvxpy.reductions.canonicalization import Canonicalization
from cvxpy.reductions.dcp2cone.canonicalizers import CANON_METHODS
from cvxpy.reductions.dqcp2dcp import inverse, sets, tighten
from cvxpy.reductions.inverse_data import InverseData
from cvxpy.reductions.solution import Solution

# A tuple (feas_problem, param, tighten_lower, tighten_upper), where
#
#   `feas_problem` is a problem that can be used to check if the original
#       problem was feasible
#   `param` is the Parameter on which to bisect,
#   `tighten_lower` is a callable that takes a value of param for which
#       the problem is infeasible, and returns a larger value
#       for which the problem is still infeasible (or the smallest value for
#       which it is feasible)
#   `tighten_upper` is a callable that takes a value of param for which
#       the problem is feasible, and returns a smaller value for which the
#       problem is still feasible
BisectionData = namedtuple(
    "BisectionData",
    ['feas_problem', 'param', 'tighten_lower', 'tighten_upper'])


def _get_lazy_and_real_constraints(constraints):
    lazy_constraints = []
    real_constraints = []
    for c in constraints:
        if callable(c):
            lazy_constraints.append(c)
        else:
            real_constraints.append(c)
    return lazy_constraints, real_constraints


def _power_exponent(expr):
    """The exponent of the power expr as canonicalized: p_used (the rational
    approximation for PowerApprox) when available, else the parameter's
    value. Domain, sign, and monotonicity of a power follow p_used."""
    return expr.p.value if expr.p_used is None else expr.p_used


def _is_power(expr) -> bool:
    """Whether expr is a power that DQCP inverts with _canonicalize_power."""
    return isinstance(expr, Power) and _power_exponent(expr) != 1


def _is_integer_valued(expr) -> bool:
    """Whether expr only takes integer values: ceil, floor, or an integer
    or boolean leaf."""
    if isinstance(expr, (ceil, floor)):
        return True
    return isinstance(expr, Leaf) and bool(
        expr.attributes.get("integer") or expr.attributes.get("boolean"))


def _atom_domain(expr) -> list:
    """The domain of the atom expr itself, without that of its arguments.

    For p < 0, z ** p needs z > 0; Power._domain gives its closure z >= 0.
    An integer-valued z is > 0 exactly when it is >= 1, so that is used.
    """
    if (isinstance(expr, Power) and _power_exponent(expr) is not None
            and _power_exponent(expr) < 0
            and _is_integer_valued(expr.args[0])):
        return [expr.args[0] >= 1]
    return expr._domain()


def _tree_domain(expr) -> list:
    """The domain of expr, collected from every atom in its tree, like
    expr.domain but with _atom_domain for each atom."""
    if not isinstance(expr, Atom):
        return list(expr.domain)
    return _atom_domain(expr) + [c for arg in expr.args
                                 for c in _tree_domain(arg)]


class Dqcp2Dcp(Canonicalization):
    """Reduce DQCP problems to a parameterized DCP problem.

    This reduction takes as input a DQCP problem and returns a parameterized
    DCP problem that can be solved by bisection. Some of the constraints might
    be lazy, i.e., callables that return a constraint when called. The problem
    will only be DCP once the lazy constraints are replaced with actual
    constraints.

    Problems emitted by this reduction can be solved with the `cp.bisect`
    function.
   """
    def __init__(self, problem=None) -> None:
        super(Dqcp2Dcp, self).__init__(
            canon_methods=CANON_METHODS, problem=problem)
        self._bisection_data = None

    def accepts(self, problem):
        """A problem is accepted if it is (a minimization) DQCP.
        """
        return type(problem.objective) == Minimize and problem.is_dqcp()

    def invert(self, solution, inverse_data):
        pvars = {vid: solution.primal_vars[vid] for vid in inverse_data.id_map
                 if vid in solution.primal_vars}
        for vid in inverse_data.id_map:
            if vid not in pvars:
                # Variable was optimized out because it was unconstrained.
                pvars[vid] = 0.0
        return Solution(solution.status, solution.opt_val, pvars, {},
                        solution.attr)

    def apply(self, problem):
        """Recursively canonicalize the objective and every constraint.
        """
        constraints = []
        for constr in problem.constraints:
            constraints += self._canonicalize_constraint(constr)
        lazy, real = _get_lazy_and_real_constraints(constraints)
        feas_problem = problems.problem.Problem(Minimize(0), real)
        feas_problem._lazy_constraints = lazy

        objective = problem.objective.expr
        if objective.is_nonneg():
            t = Parameter(nonneg=True)
        elif objective.is_nonpos():
            t = Parameter(nonpos=True)
        else:
            t = Parameter()
        constraints += self._canonicalize_constraint(objective <= t)

        lazy, real = _get_lazy_and_real_constraints(constraints)
        param_problem = problems.problem.Problem(Minimize(0), real)
        param_problem._lazy_constraints = lazy
        param_problem._bisection_data = BisectionData(
            feas_problem, t, *tighten.tighten_fns(objective))
        return param_problem, InverseData(problem)

    def _canonicalize_tree(self, expr):
        canon_args, constrs = self._canon_args(expr)
        canon_expr, c = self.canonicalize_expr(expr, canon_args, canonicalize_params=False)
        constrs += c
        return canon_expr, constrs

    def _canon_args(self, expr) -> tuple[list[Any], list[Any]]:
        """Canonicalize arguments of an expression.

        Like Canonicalization.canonicalize_tree, but preserves signs.
        """
        canon_args = []
        constrs = []
        for arg in expr.args:
            canon_arg, c = self._canonicalize_tree(arg)
            if isinstance(canon_arg, Variable):
                if arg.is_nonneg():
                    canon_arg.attributes["nonneg"] = True
                elif arg.is_nonpos():
                    canon_arg.attributes["nonpos"] = True
            canon_args += [canon_arg]
            constrs += c
        return canon_args, constrs

    def _canonicalize_power(self, expr, bound, upper):
        """Canonicalize expr <= bound (upper) or bound <= expr (not upper).

        expr is a power z**p with p != 1. Every inequality between a power
        and a bound is lowered here, including those reached by inverting
        affine atoms such as a * z**p + b, which leave a constant
        expression as the bound.

        DQCP only reaches this with a scalar power that is monotone in z,
        so z lies on one branch: z >= 0, or z <= 0 when p is a power of
        two and z is nonpositive. Writing w = |z| on that branch, w**p is
        increasing in w for p > 0 and decreasing for p < 0, it is
        nonnegative, and w >= 0 is the power's domain.

        The inverse depends on the bound's value, not just its sign:
        a negative bound makes a lower bound redundant and an upper bound
        infeasible. The value of a parameter-free bound is used directly.
        A parameterized bound is used as is when it is nonnegative and
        p > 0, where the inverse below is exact for every value;
        otherwise the constraint is made lazy and lowered from the
        parameters' values at solve time. A vector bound on a scalar power
        is reduced to its tightest entry, so a parameterized vector bound
        is always lazy.

        The domain of z is kept separately from the value bound, so it is
        not lost when the bound is redundant; see _domain_constraints.
        """
        p = _power_exponent(expr)
        if bound.parameters():
            if p > 0 and bound.is_nonneg() and bound.is_scalar():
                root = power(bound, 1 / p)
            else:
                return [self._lazy_constraint(
                    lambda: self._canonicalize_power(
                        expr, Constant(bound.value), upper),
                    bound)]
        else:
            value = np.asarray(bound.value, dtype=float)
            value = value.min() if upper else value.max()
            if upper and (value < 0 or (p < 0 and value <= 0)):
                # w**p is nonnegative, and positive when p < 0
                return [False]
            if not upper and value <= 0:
                # every point of the domain satisfies the bound
                root = None
            else:
                root = Constant(value ** (1 / p))

        z = expr.args[0]
        nonpos_branch = p > 1 and expr.is_decr(0) and not expr.is_incr(0)
        # w = |z| on the branch; the root bounds w from above when the power
        # is increasing and bounds expr from above, or when it is decreasing
        # and bounds expr from below
        w_upper = upper == (p > 0)
        constrs = []
        if root is not None:
            if nonpos_branch:
                constrs.append(z >= -root if w_upper else z <= -root)
            else:
                constrs.append(z <= root if w_upper else z >= root)
        # The domain of expr, including its own z >= 0 (z >= 1 for an
        # integer-valued z when p < 0) and the domains of every atom inside
        # z, collected the same way whether or not expr is itself nested.
        domain = _tree_domain(expr)
        lowered = [c for constr in constrs
                   for c in self._canonicalize_constraint(constr)]
        return lowered + self._domain_constraints(domain)

    def _canonicalize_rounding(self, expr, bound, upper):
        """Canonicalize expr <= bound (upper) or bound <= expr (not upper).

        expr is ceil(y) or floor(y). Two of the four inequalities are exact
        in y: ceil(y) <= t iff y <= floor(t), and floor(y) >= t iff
        y >= ceil(t). The other two are strict: ceil(y) >= t iff
        y > ceil(t) - 1, and floor(y) <= t iff y < floor(t) + 1. DCP has no
        strict inequalities, so their closures are used, which accept the
        boundary point. When y is itself integer-valued, the strict forms
        are exactly y >= ceil(t) and y <= floor(t). The result does not
        depend on how an equivalent bound is written, e.g. 1 or 0.5.
        """
        y = expr.args[0]
        integer = _is_integer_valued(y)
        if isinstance(expr, ceil):
            if upper:
                constr = y <= floor(bound)
            else:
                constr = (ceil(bound) if integer else ceil(bound) - 1) <= y
        elif upper:
            constr = y <= (floor(bound) if integer else floor(bound) + 1)
        else:
            constr = ceil(bound) <= y
        return self._canonicalize_constraint(constr)

    def _domain_constraints(self, constrs):
        """Canonicalize domain constraints of an inner expression.

        A constraint that holds for every value of its expression, given
        the expression's sign, is skipped. A constraint that is not DQCP,
        such as maximum(x, -x) >= 0, is also skipped, as before: its set
        is not convex in general, so DQCP cannot represent it.
        """
        lowered = []
        for constr in constrs:
            if isinstance(constr, Inequality):
                lhs, rhs = constr.args
                if (lhs.is_constant() and not lhs.parameters()
                        and rhs.is_nonneg() and np.all(lhs.value <= 0)):
                    continue
                if (rhs.is_constant() and not rhs.parameters()
                        and lhs.is_nonpos() and np.all(rhs.value >= 0)):
                    continue
            if not constr.is_dqcp():
                continue
            lowered += self._canonicalize_constraint(constr)
        return lowered

    def _lazy_constraint(self, make_constrs, bound):
        """Returns a lazy constraint that is lowered once bound has a value.

        make_constrs returns the lowered constraints, using bound's value
        at the time it is called.
        """
        def lazy_constr():
            if bound.value is None:
                return False
            return make_constrs()
        return lazy_constr

    def _canonicalize_constraint(self, constr):
        """Recursively canonicalize a constraint.

        The DQCP grammar has expresions of the form

            INCR* QCVX DCP

        and

            DECR* QCCV DCP

        ie, zero or more real/scalar increasing (or decreasing) atoms, composed
        with a quasiconvex (or quasiconcave) atom, composed with DCP
        expressions.

        The monotone functions are inverted by applying their inverses to
        both sides of a constraint. The QCVX (QCCV) atom is lowered by
        replacing it with its sublevel (superlevel) set. The DCP
        expressions are canonicalized via graph implementations.
        """
        if constr.is_dcp():
            canon_constr, aux_constr = self.canonicalize_tree(constr, canonicalize_params=False)
            return [canon_constr] + aux_constr

        lhs = constr.args[0]
        rhs = constr.args[1]

        if isinstance(constr, Inequality):
            # taking inverses can yield +/- infinity; this is handled here.
            # only constant sides are checked; the value of a side with
            # variables is left over from an earlier solve
            lhs_val = np.array(lhs.value if lhs.is_constant() else 0.)
            rhs_val = np.array(rhs.value if rhs.is_constant() else 0.)
            if np.all(lhs_val == -np.inf) or np.all(rhs_val == np.inf):
                # constraint is redundant
                return [True]
            elif np.any(lhs_val == np.inf) or np.any(rhs_val == -np.inf):
                # constraint is infeasible
                return [False]

        # canonicalize lhs <= rhs
        # either lhs or rhs is quasiconvex (and not convex)
        assert isinstance(constr, Inequality)

        # short-circuit zero-valued expressions to simplify inverse logic;
        # a side that is already a constant is left alone, since replacing
        # it with 0 would recurse forever
        if lhs.is_zero() and not isinstance(lhs, Constant):
            return self._canonicalize_constraint(0 <= rhs)
        if rhs.is_zero() and not isinstance(rhs, Constant):
            return self._canonicalize_constraint(lhs <= 0)

        if lhs.is_quasiconvex() and not lhs.is_convex():
            # quasiconvex <= constant
            assert rhs.is_constant(), rhs
            if _is_power(lhs):
                return self._canonicalize_power(lhs, rhs, upper=True)
            if isinstance(lhs, (ceil, floor)):
                return self._canonicalize_rounding(lhs, rhs, upper=True)
            if inverse.invertible(lhs):
                # Apply inverse to both sides of constraint.
                rhs = inverse.inverse(lhs)(rhs)
                idx = lhs._non_const_idx()[0]
                expr = lhs.args[idx]
                if lhs.is_incr(idx):
                    return self._canonicalize_constraint(expr <= rhs)
                assert lhs.is_decr(idx)
                return self._canonicalize_constraint(expr >= rhs)
            elif isinstance(lhs, (maximum, max_atom)):
                # Lower maximum.
                return [c for arg in lhs.args
                        for c in self._canonicalize_constraint(arg <= rhs)]
            else:
                # Replace quasiconvex atom with a sublevel set.
                canon_args, aux_args_constr = self._canon_args(lhs)
                sublevel_set = sets.sublevel(lhs.copy(canon_args), t=rhs)
                return sublevel_set + aux_args_constr

        # constant <= quasiconcave
        assert rhs.is_quasiconcave()
        assert lhs.is_constant()
        if _is_power(rhs):
            return self._canonicalize_power(rhs, lhs, upper=False)
        if isinstance(rhs, (ceil, floor)):
            return self._canonicalize_rounding(rhs, lhs, upper=False)
        if inverse.invertible(rhs):
            # Apply inverse to both sides of constraint.
            lhs = inverse.inverse(rhs)(lhs)
            idx = rhs._non_const_idx()[0]
            expr = rhs.args[idx]
            if rhs.is_incr(idx):
                return self._canonicalize_constraint(lhs <= expr)
            assert rhs.is_decr(idx)
            return self._canonicalize_constraint(lhs >= expr)
        elif isinstance(rhs, (minimum, min_atom)):
            # Lower minimum.
            return [c for arg in rhs.args
                    for c in self._canonicalize_constraint(lhs <= arg)]
        else:
            # Replace quasiconcave atom with a superlevel set.
            canon_args, aux_args_constr = self._canon_args(rhs)
            superlevel_set = sets.superlevel(rhs.copy(canon_args), t=lhs)
            return superlevel_set + aux_args_constr
