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
from cvxpy import problems
from cvxpy.constraints.constraint import Constraint
from cvxpy.expressions import cvxtypes
from cvxpy.expressions.constants.callback_param import CallbackParam
from cvxpy.reductions.reduction import Reduction
from cvxpy.utilities import scopes


def _make_callback_param(expr) -> CallbackParam:
    """Wrap a variable-free parametric subtree in a CallbackParam.

    Preserves sign, complex/imag, and matrix symmetry/definiteness attributes
    so downstream atoms and canonicalizers keep seeing them.
    """
    kwargs: dict[str, bool] = {}
    if expr.is_imag():
        kwargs["imag"] = True
    elif expr.is_complex():
        kwargs["complex"] = True
    else:
        kwargs["nonneg"] = expr.is_nonneg()
        kwargs["nonpos"] = expr.is_nonpos()
    if expr.ndim == 2 and expr.shape[0] == expr.shape[1]:
        # Leaf allows at most one of PSD, NSD, symmetric, hermitian.
        if expr.is_psd():
            kwargs["PSD"] = True
        elif expr.is_nsd():
            kwargs["NSD"] = True
        elif expr.is_symmetric():
            kwargs["symmetric"] = True
        elif expr.is_hermitian():
            kwargs["hermitian"] = True
    return CallbackParam(
        callback=lambda e=expr: e.value,
        shape=expr.shape,
        **kwargs,
    )


def _fold_constraint(c: Constraint) -> Constraint:
    """Fold non-affine variable-free parametric subtrees inside a constraint."""
    args = [_fold_expr(arg) for arg in c.args]
    if all(new is old for new, old in zip(args, c.args)):
        return c
    # get_data() carries the constraint id, so duals map back.
    return c._copy_label(type(c)(*args, *(c.get_data() or [])))


def _fold_problem(problem):
    """Fold non-affine variable-free parametric subtrees inside a Problem."""
    if problem.objective.parameters():
        folded_obj_expr = _fold_expr(problem.objective.expr)
        if folded_obj_expr is problem.objective.expr:
            objective = problem.objective
        else:
            objective = type(problem.objective)(folded_obj_expr)
    else:
        objective = problem.objective

    constraints = [_fold_constraint(c) for c in problem.constraints]
    if (objective is problem.objective
            and all(new is old for new, old in zip(constraints, problem.constraints))):
        return problem
    return problems.problem.Problem(objective, constraints)


def _fold_expr(expr):
    """Replace maximal non-affine variable-free parametric subtrees.

    Such a subtree (e.g. ``power(t, 2)``, ``floor(t)``, ``log_det(P)``)
    becomes a ``CallbackParam`` evaluating it on each access. Parameter-affine
    subtrees (a bare ``Parameter``, ``2 * p + A``) stay symbolic.
    """
    if not expr.parameters():
        return expr
    # indicator.args holds Constraint objects rather than Expressions, and a
    # variable-free indicator can evaluate to +inf when infeasible -- fold
    # inside its constraints instead of collapsing the indicator itself.
    if isinstance(expr, cvxtypes.indicator()):
        new_constrs = [_fold_constraint(c) for c in expr.args]
        if all(new is old for new, old in zip(new_constrs, expr.args)):
            return expr
        return expr.copy(new_constrs)
    # PartialProblem.args holds an inner Problem whose args are
    # [objective, constraints_list]; recurse via _fold_problem.
    if isinstance(expr, cvxtypes.partial_problem()):
        inner = _fold_problem(expr.args[0])
        if inner is expr.args[0]:
            return expr
        return expr.copy([inner])
    if not expr.variables():
        with scopes.dpp_scope():
            if expr.is_affine():
                return expr
        return _make_callback_param(expr)
    new_args = [_fold_expr(arg) for arg in expr.args]
    if all(new is old for new, old in zip(new_args, expr.args)):
        return expr
    return expr.copy(new_args)


class CallbackParamFold(Reduction):
    """Fold non-affine parametric-constant subtrees into CallbackParams.

    Runs before canonicalization on chains where parameters stay symbolic
    across solves: canonicalizing such subtrees would be unsound there
    (``x <= power(t, 2)`` would epigraph-relax vacuously), and unlike
    ``EvalParams`` the folded values refresh per solve, so compiled programs
    stay cacheable.
    """

    def accepts(self, problem) -> bool:
        return True

    def apply(self, problem):
        return _fold_problem(problem), []

    def invert(self, solution, inverse_data):
        return solution
