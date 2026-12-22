from cvxpy.error import ParameterError
from cvxpy.expressions.constants.constant import Constant
from cvxpy.expressions.constants.parameter import Parameter
from cvxpy.expressions.expression import Expression
from cvxpy.expressions.variable import Variable
from cvxpy.reductions.reduction import Reduction


def _as_constant(expr):
    value = expr.value
    if value is None:
        raise ParameterError("Problem contains unspecified parameters.")
    return Constant(value)


def replace_params_with_consts(expr, id_objects=None):
    if id_objects is None:
        id_objects = {}
    if isinstance(expr, list):
        return [replace_params_with_consts(elem, id_objects) for elem in expr]
    if not expr.parameters():
        return expr
    if isinstance(expr, Parameter):
        return _as_constant(expr)
    if isinstance(expr, Variable) and id(expr) not in id_objects:
        # A variable's parameters occur in its bounds, outside args.
        attrs = expr.attributes.copy()
        attrs["bounds"] = [
            _as_constant(b) if isinstance(b, Expression) else b for b in attrs["bounds"]
        ]
        var = Variable(expr.shape, name=expr.name(), var_id=expr.id, **attrs)
        var.save_value(expr.value)
        id_objects[id(expr)] = expr._copy_label(var)
    args = [replace_params_with_consts(arg, id_objects) for arg in expr.args]
    return expr.copy(args, id_objects=id_objects)


class EvalParams(Reduction):
    """Replaces symbolic parameters with their constant values."""

    def accepts(self, problem) -> bool:
        return True

    def apply(self, problem):
        """Replace parameters with constant values.

        Parameters
        ----------
        problem : Problem
            The problem whose parameters should be evaluated.

        Returns
        -------
        Problem
            A new problem where the parameters have been converted to constants.

        Raises
        ------
        ParameterError
            If the ``problem`` has unspecified parameters (i.e., a parameter
            whose value is None).
        """
        return replace_params_with_consts(problem), []

    def invert(self, solution, inverse_data):
        """Returns a solution to the original problem given the inverse_data.
        """
        return solution
