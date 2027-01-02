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
import warnings

import numpy as np
import scipy.sparse as sp

import cvxpy.error as error
import cvxpy.problems as problems
import cvxpy.settings as s
from cvxpy.problems.objective import Minimize
from cvxpy.reductions.solution import failure_solution

# Constraint violation allowed in a point returned at a solver's iteration limit.
_USER_LIMIT_FEAS_TOL = 1e-4
# Relative width of the final interval up to which a solution is returned as
# inaccurate. The width bounds how far the solution can be from optimal.
_INACCURATE_GAP_TOL = 1e-3


def _lower_problem(problem):
    """Evaluates lazy constraints."""
    return problems.problem.Problem(
            Minimize(0),
            problem.constraints + [c() for c in problem._lazy_constraints])


def _solve(problem, solver) -> None:
    with warnings.catch_warnings():
        # TODO(akshayka): Try to emit DPP problems in Dqcp2Dcp
        warnings.filterwarnings('ignore', message=r'.*DPP.*')
        try:
            problem.solve(solver=solver)
        except error.SolverError:
            warnings.warn(
                "Solver failed, attempting to continue bisection.",
                RuntimeWarning
            )
            problem._status = s.SOLVER_ERROR


def _infeasible(problem) -> bool:
    return problem is None or problem.status in (s.INFEASIBLE,
                                                 s.INFEASIBLE_INACCURATE)


def _feasible(problem) -> bool:
    if problem.status == s.USER_LIMIT:
        # The solver stopped early, so its last iterate might be missing or not
        # feasible.
        for var in problem.variables():
            value = var.value
            if value is None:
                return False
            if not np.all(np.isfinite(value.data if sp.issparse(value) else value)):
                return False
            # var.project does not round if var also has a structural attribute.
            if var.attributes['boolean'] or var.attributes['integer']:
                value = np.atleast_1d(value.toarray() if sp.issparse(value) else value)
            if var.attributes['boolean']:
                entries = value[var._discrete_numpy_index(var.boolean_idx)]
                if not np.allclose(entries, np.round(np.clip(entries, 0, 1)),
                                   rtol=0, atol=_USER_LIMIT_FEAS_TOL):
                    return False
            if var.attributes['integer']:
                entries = value[var._discrete_numpy_index(var.integer_idx)]
                if not np.allclose(entries, np.round(entries),
                                   rtol=0, atol=_USER_LIMIT_FEAS_TOL):
                    return False
        # Recovered values are not guaranteed to respect variable attributes.
        constraints = problem.constraints + [
            constr for var in problem.variables() for constr in var.domain]
        return all(constr.value(tolerance=_USER_LIMIT_FEAS_TOL) for constr in constraints)
    return problem.status in s.SOLUTION_PRESENT


# TODO(akshayka): Eliminate the need for reconstructing the problem
# (via _lower_problem). Right now, some constraints are lazy, namely the
# callable constraints, because for certain values of the parameters they
# become invalidated. Either support lazy constraints that do not need
# recompilation, or (if possible) find rewritings that 'just work'.
def _find_bisection_interval(problem, t, solver=None, low=None, high=None,
                             max_iters=100):
    """Finds an interval for bisection."""
    if low is None:
        low = 0 if t.is_nonneg() else -1
    if high is None:
        high = 0 if t.is_nonpos() else 1

    infeasible_low = t.is_nonneg()
    feasible_high = t.is_nonpos()
    for _ in range(max_iters):
        if not feasible_high:
            t.value = high
            lowered = _lower_problem(problem)
            _solve(lowered, solver)
            if _infeasible(lowered):
                low = high
                high = high * 2 if high != 0 else 1
                continue
            elif _feasible(lowered):
                feasible_high = True
            else:
                raise error.SolverError(
                    "Solver failed with status %s" % lowered.status)

        if not infeasible_low:
            t.value = low
            lowered = _lower_problem(problem)
            _solve(lowered, solver=solver)
            if _infeasible(lowered):
                infeasible_low = True
            elif _feasible(lowered):
                high = low
                low = low * 2 if low != 0 else -1
                continue
            else:
                raise error.SolverError(
                    "Solver failed with status %s" % lowered.status)

        if infeasible_low and feasible_high:
            return low, high

    raise error.SolverError(
            "Unable to find suitable interval for bisection; "
            "your problem may be unbounded..")


def _bisect(problem, solver, t, low, high, tighten_lower, tighten_higher,
            eps=1e-6, verbose=False, max_iters=100):
    """Bisect `problem` on the parameter `t`."""

    verbose_freq = 5
    soln = None
    # Lower end of the subinterval from which the query point is drawn.
    # Solver failures move it toward `high`, the feasible end of the
    # bracket, so a failing query point is never retried verbatim.
    query_low = low
    for i in range(max_iters):
        assert low <= high
        if soln is not None and (high - low) <= eps:
            # the previous iteration might have been infeasible, but
            # the tighten* functions might have narrowed the interval
            # to the optimal value in the previous iteration (hence the
            # soln is not None check)
            return soln, low, high
        query_pt = (query_low + high) / 2.0
        if verbose and i % verbose_freq == 0:
            print("(iteration %d) lower bound: %0.6f" % (i, low))
            print("(iteration %d) upper bound: %0.6f" % (i, high))
            print("(iteration %d) query point: %0.6f " % (i, query_pt))
        t.value = query_pt
        lowered = _lower_problem(problem)
        _solve(lowered, solver=solver)

        if _infeasible(lowered):
            if verbose and i % verbose_freq == 0:
                print("(iteration %d) query was infeasible.\n" % i)
            low = tighten_lower(query_pt)
            query_low = low
        elif _feasible(lowered):
            if verbose and i % verbose_freq == 0:
                print("(iteration %d) query was feasible. %s)\n" %
                      (i, lowered.solution))
            soln = lowered.solution
            high = tighten_higher(query_pt)
            query_low = low
        else:
            if query_pt == high:
                raise error.SolverError(
                    "Solver failed at every query point between the "
                    "current bisection bounds; unable to make progress.")
            warnings.warn(
                "Solver failed at iteration %d, querying a point closer to "
                "the feasible end of the interval." % i,
                RuntimeWarning
            )
            if verbose:
                print("(iteration %d) solver failed, perturbing query "
                      "point.\n" % i)
            query_low = query_pt
            continue
    if soln is not None and high - low <= _INACCURATE_GAP_TOL * max(1, abs(high)):
        # Solvers often fail just below the optimal value, which can keep the
        # interval wider than eps. It still shows that soln is nearly optimal.
        soln.status = s.OPTIMAL_INACCURATE
        return soln, low, high
    raise error.SolverError("Max iters hit during bisection.")


def bisect(problem, solver=None, low=None, high=None, eps: float = 1e-6, verbose: bool = False,
           max_iters: int = 100, max_iters_interval_search: int = 100):
    """Bisection on a one-parameter family of DCP problems.

    Bisects on a one-parameter family of DCP problems emitted by `Dqcp2Dcp`.

    Parameters
    ------
    problem : Problem
        problem emitted by Dqcp2Dcp
    solver : Solver
        solver to use for bisection
    low : float
        lower bound for bisection (optional)
    high : float
        upper bound for bisection (optional)
    eps : float
        terminate bisection when width of interval is < eps
    verbose : bool
        whether to print verbose output related to the bisection
    max_iters : int
        the maximum number of iterations to run bisection; if the interval
        is then wider than eps but still narrow, the status of the solution
        is optimal_inaccurate

    Returns
    -------
    A Solution object.
    """
    if not hasattr(problem, '_bisection_data'):
        raise ValueError("`bisect` only accepts problems emitted by Dqcp2Dcp.")

    feas_problem, t, tighten_lower, tighten_higher = problem._bisection_data
    if verbose:
        print("\n******************************************************"
              "**************************\n"
              "Preparing to bisect problem\n\n%s\n" % _lower_problem(problem))

    lowered_feas = _lower_problem(feas_problem)
    _solve(lowered_feas, solver)
    if _infeasible(lowered_feas):
        if verbose:
            print("Problem is infeasible.")
        return failure_solution(s.INFEASIBLE)

    if low is None or high is None:
        if verbose:
            print("Finding interval for bisection ...")
        low, high = _find_bisection_interval(problem, t, solver, low, high,
                                             max_iters_interval_search)
    if verbose:
        print("initial lower bound: %0.6f" % low)
        print("initial upper bound: %0.6f\n" % high)

    soln, low, high = _bisect(
        problem, solver, t, low, high, tighten_lower, tighten_higher,
        eps, verbose, max_iters)
    soln.opt_val = (low + high) / 2.0
    if verbose:
        print("Bisection completed, with lower bound %0.6f and upper bound "
              "%0.7f\n******************************************"
              "**************************************\n"
              % (low, high))
    return soln

