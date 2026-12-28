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

import cvxpy.atoms as atoms
from cvxpy.expressions.constants.constant import Constant
from cvxpy.expressions.expression import Expression
from cvxpy.problems.objective import Maximize, Minimize
from cvxpy.transforms import indicator


def weighted_sum(objectives: list[Minimize | Maximize], weights) -> Minimize | Maximize:
    """Combines objectives as a weighted sum.

    Args:
      objectives: A list of Minimize/Maximize objectives.
      weights: A vector of weights.

    Returns:
      A Minimize/Maximize objective.
    """
    if len(objectives) != len(weights):
        raise ValueError("Number of objectives and weights must match.")
    if len(objectives) == 0:
        raise ValueError("objectives must be non-empty.")
    num_objs = len(objectives)
    return sum(objectives[i]*weights[i] for i in range(num_objs))


def targets_and_priorities(
  objectives: list[Minimize | Maximize],
  priorities,
  targets,
  limits=None,
  off_target: float = 1e-5
) -> Minimize | Maximize:
    """
    Combines objectives with penalties within a range between target and limit.

    For nonnegative priorities, each Minimize objective i has value

        off_target*objectives[i] when objectives[i] < targets[i]

        (priorities[i]-off_target)*objectives[i] when targets[i] <= objectives[i] <= limits[i]

        +infinity when objectives[i] > limits[i]

    and each Maximize objective i has value

        off_target*objectives[i] when objectives[i] > targets[i]

        (priorities[i]-off_target)*objectives[i] when targets[i] >= objectives[i] >= limits[i]

        -infinity when objectives[i] < limits[i]

    A negative priority flips the objective sense, i.e., we
    use -objectives[i], -targets[i], and -limits[i] with abs(priorities[i]).

    Args:
      objectives: A list of Minimize/Maximize objectives.
      priorities: The weight within the trange.
      targets: The start (end) of penalty for Minimize (Maximize)
      limits: Optional hard end (start) of penalty for Minimize (Maximize)
      off_target: Penalty outside of target.

    Returns:
      A Minimize/Maximize objective.

    Raises:
      ValueError: If the scalarized objective is neither convex nor concave.
    """
    assert len(objectives) == len(priorities), "Number of objectives and priorities must match."
    assert len(objectives) == len(targets), "Number of objectives and targets must match."
    if limits is not None:
        assert len(objectives) == len(limits), "Number of objectives and limits must match."

    assert off_target >= 0, "The off_target argument must be nonnegative."

    num_objs = len(objectives)
    new_objs: list[Minimize | Maximize] = []
    obj_types = set()
    for i in range(num_objs):
        obj, tar, lim = objectives[i], targets[i], limits[i] if limits is not None else None
        if priorities[i] < 0:
            obj, tar, lim = -obj, -tar, -lim if lim is not None else None

        sign = 1 if isinstance(obj, Minimize) else -1
        obj_types.add(type(obj))

        delta = sign*(obj.args[0] - tar)
        expr = sign*(abs(priorities[i]) - off_target)*atoms.pos(delta)
        expr += off_target*obj.args[0]
        if limits is not None:
            expr += sign*indicator([sign*obj.args[0] <= sign*lim])
        new_objs.append(expr)
    obj_expr = sum(new_objs)

    # When all objectives agree on direction, respect that direction
    # rather than relying solely on curvature (which can be ambiguous
    # for affine expressions, e.g. when priority <= off_target).
    if obj_types == {Minimize}:
        if obj_expr.is_convex():
            return Minimize(obj_expr)
        raise ValueError("Scalarized objective is not convex.")
    elif obj_types == {Maximize}:
        if obj_expr.is_concave():
            return Maximize(obj_expr)
        raise ValueError("Scalarized objective is not concave.")
    else:
        if obj_expr.is_convex():
            return Minimize(obj_expr)
        elif obj_expr.is_concave():
            return Maximize(obj_expr)
        raise ValueError("Scalarized objective is neither convex nor concave.")

def max(objectives: list[Minimize | Maximize], weights) -> Minimize:
    """Combines objectives as max of weighted terms.

    Args:
      objectives: A list of Minimize/Maximize objectives.
      weights: A vector of weights.

    Returns:
      A Minimize objective.
    """
    if len(objectives) != len(weights):
        raise ValueError("Number of objectives and weights must match.")
    if len(objectives) == 0:
        raise ValueError("objectives must be non-empty.")
    num_objs = len(objectives)
    expr = atoms.maximum(*[(objectives[i]*weights[i]).args[0] for i in range(num_objs)])
    return Minimize(expr)


def log_sum_exp(
  objectives: list[Minimize | Maximize], weights, gamma: float = 1.0
) -> Minimize:
    """Combines objectives as log_sum_exp of weighted terms.


    The objective takes the form
        log(sum_{i=1}^n exp(gamma*weights[i]*objectives[i]))/gamma
    As gamma goes to 0, log_sum_exp approaches weighted_sum. As gamma goes to infinity,
    log_sum_exp approaches max.

    Args:
      objectives: A list of Minimize/Maximize objectives.
      weights: A vector of weights.
      gamma: Parameter interpolating between weighted_sum and max.

    Returns:
      A Minimize objective.
    """
    if len(objectives) != len(weights):
        raise ValueError("Number of objectives and weights must match.")
    if len(objectives) == 0:
        raise ValueError("objectives must be non-empty.")
    gamma_value = gamma
    if isinstance(gamma, Constant) and gamma.shape == ():
        gamma_value = gamma.value
    # Symbolic gamma, such as a positive Parameter, cannot be compared strictly.
    if not isinstance(gamma_value, Expression) and not (gamma_value > 0):
        raise ValueError("gamma must be positive.")
    num_objs = len(objectives)
    terms = [(objectives[i]*weights[i]).args[0] for i in range(num_objs)]
    expr = atoms.log_sum_exp(gamma*atoms.vstack(terms))/gamma
    return Minimize(expr)
