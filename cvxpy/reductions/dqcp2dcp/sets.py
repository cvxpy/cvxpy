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

import numpy as np
import scipy.sparse as sp

from cvxpy import atoms
from cvxpy.atoms.affine import binary_operators as bin_op
from cvxpy.atoms.affine.concatenate import Concatenate
from cvxpy.atoms.affine.diag import diag_vec
from cvxpy.atoms.affine.hstack import Hstack
from cvxpy.atoms.affine.promote import promote
from cvxpy.atoms.affine.reshape import reshape
from cvxpy.atoms.affine.upper_tri import upper_tri
from cvxpy.atoms.affine.vec import vec
from cvxpy.atoms.affine.vstack import Vstack
from cvxpy.constraints.psd import PSD
from cvxpy.expressions.constants.parameter import Parameter
from cvxpy.expressions.variable import Variable


# Sublevel sets for quasiconvex atoms.
#
# In the below functions, False is a placeholder for an infeasible
# constraint (one that cannot be represented in a DCP way), and True
# is a placeholder for the absence of a constraint
def dist_ratio_sub(expr, t):
    x = expr.args[0]
    a = expr.a
    b = expr.b

    def sublevel_set():
        if t.value is None or t.value > 1:
            return False
        tsq = t.value**2
        return ((1-tsq)*atoms.sum_squares(x) -
                atoms.matmul(2*(a-tsq*b), x) + atoms.sum_squares(a) -
                tsq*atoms.sum_squares(b)) <= 0
    return [sublevel_set]


def mul_sup(expr, t):
    x, y = expr.args
    if x.is_nonneg() and y.is_nonneg():
        return [x >= t * atoms.inv_pos(y)]
    elif x.is_nonpos() and y.is_nonpos():
        return [-x >= t * atoms.inv_pos(-y)]
    else:
        raise ValueError("Incorrect signs.")


def mul_sub(expr, t):
    x, y = expr.args
    if x.is_nonneg() and y.is_nonpos():
        return [y <= t * atoms.inv_pos(x)]
    elif x.is_nonpos() and y.is_nonneg():
        return [x <= t * atoms.inv_pos(y)]
    else:
        raise ValueError("Incorrect signs.")


def ratio_sup(expr, t):
    x, y = expr.args
    if y.is_nonneg():
        return [x >= t * y]
    elif y.is_nonpos():
        return [x <= t * y]
    else:
        raise ValueError("The denominator's sign must be known.")


def ratio_sub(expr, t):
    x, y = expr.args
    if y.is_nonneg():
        return [x <= t * y]
    elif y.is_nonpos():
        return [x >= t * y]
    else:
        raise ValueError("The denominator's sign must be known.")


def length_sub(expr, t):
    arg = expr.args[0]
    if isinstance(t, Parameter):
        def sublevel_set():
            if t.value is None or t.value < 0:
                return False
            if t.value >= arg.size:
                return True
            return arg[int(atoms.floor(t).value):] == 0
        return [sublevel_set]
    else:
        return [arg[int(atoms.floor(t).value):] == 0]


def sign_sup(expr, t):
    x = expr.args[0]

    def superlevel_set():
        if t.value is None:
            return False
        if t.value <= -1:
            return True
        elif t.value <= 1:
            return x >= 0
        else:
            return False
    return [superlevel_set]


def sign_sub(expr, t):
    x = expr.args[0]

    def sublevel_set():
        if t.value is None:
            return False
        if t.value >= 1:
            return True
        elif t.value >= -1:
            return x <= 0
        else:
            return False
    return [sublevel_set]


def gen_lambda_max_sub(expr, t):
    return [expr.args[0] == expr.args[0].T,
            expr.args[1] >> 0,
            (t * expr.args[1] - expr.args[0] >> 0)]


def condition_number_sub(expr, t):
    A = expr.args[0]
    n = A.shape[0]
    u = Variable(pos=True)

    prom_ut = promote(u * t, (n,))
    prom_u = promote(u, (n,))
    tmp_expr1 = A - diag_vec(prom_u)
    tmp_expr2 = diag_vec(prom_ut) - A

    return [upper_tri(A) == upper_tri(A.T),
            PSD(A),
            PSD(tmp_expr1),
            PSD(tmp_expr2)]


def _has_nonneg_tail(x_flat) -> bool:
    """Return True if x_flat[1:] is statically known to be nonnegative."""
    if x_flat[1:].is_nonneg():
        return True
    if isinstance(x_flat, reshape):
        return _has_nonneg_tail(x_flat.args[0])
    if isinstance(x_flat, (Hstack, Vstack, Concatenate)):
        offset = 0
        for arg in x_flat.args:
            size = arg.size
            if offset >= 1:
                if not arg.is_nonneg():
                    return False
            elif size > 1:
                arg_flat = reshape(arg, (size,), order="F") if arg.ndim > 1 else arg
                if not _has_nonneg_tail(arg_flat):
                    return False
            offset += size
        return offset >= 2
    return False


def _bernstein_mobius_matrix(n: int, a: float) -> np.ndarray:
    """Matrix mapping monomial coefficients of p(u) = sum_{i=0}^n x_i u^i to
    the degree-n Bernstein coefficients b_j = ([t^j] q(t)) / C(n, j) of the
    Mobius-transformed polynomial q(t) = (t + 1)^n * p((a * t + 1) / (t + 1)).

    All entries lie in [0, 1] for any a in [0, 1].
    """
    M = np.zeros((n + 1, n + 1), dtype=float)
    for i in range(n + 1):
        v = np.array([1.0])
        for step in range(1, i + 1):
            w = np.arange(step + 1, dtype=float) / step
            v_new = np.zeros(step + 1, dtype=float)
            v_new[:-1] += (1.0 - w[:-1]) * v
            v_new[1:] += w[1:] * a * v
            v = v_new
        for step in range(i + 1, n + 1):
            w = np.arange(step + 1, dtype=float) / step
            v_new = np.zeros(step + 1, dtype=float)
            v_new[:-1] += (1.0 - w[:-1]) * v
            v_new[1:] += w[1:] * v
            v = v_new
        M[:, i] = v
    return M


def _bernstein_gram_matrix(n: int, k: int, shift: int) -> sp.csc_array:
    """Sparse matrix mapping vec(Q, order='F') for Q in S^{k+1} to the
    degree-n Bernstein coefficients of t^shift * z_k(t)^T Q z_k(t), where
    z_k(t)_p = C(k, p) * t^p.

    Every nonzero entry equals C(k, p) * C(k, q) / C(n, p + q + shift) in (0, 1].
    """
    dim = k + 1
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lg_k = math.lgamma(k + 1)
    lg_n = math.lgamma(n + 1)
    for q in range(dim):
        lg_cq = lg_k - math.lgamma(q + 1) - math.lgamma(k - q + 1)
        for p in range(dim):
            j = p + q + shift
            lg_cp = lg_k - math.lgamma(p + 1) - math.lgamma(k - p + 1)
            lg_cn = lg_n - math.lgamma(j + 1) - math.lgamma(n - j + 1)
            rows.append(j)
            cols.append(p + q * dim)
            vals.append(math.exp(lg_cp + lg_cq - lg_cn))
    return sp.csc_array((vals, (rows, cols)), shape=(n + 1, dim * dim))


def irr_sup(expr, t):
    """Closed superlevel set {x | PV(x, r) >= 0 for all r in [0, t]} for IRR(x).

    Uses an exact single-inequality LP form when x[1:] is known nonnegative
    (so PV(x, r) is nonincreasing in r >= 0), a two-inequality LP form when
    n = 1, and an exact Markov-Lukacs sum-of-squares SDP representation in the
    Bernstein-Mobius basis for general cash flows (n >= 2).
    """
    x = expr.args[0]
    x_flat = reshape(x, (x.size,), order="F") if x.ndim > 1 else x
    n = x.size - 1
    nonneg_tail = _has_nonneg_tail(x_flat)

    rhs = None
    if not nonneg_tail and n >= 2:
        # Via u = (a * t + 1) / (t + 1), p_x(u) >= 0 on [a, 1] iff
        # q(t) = (t + 1)^n p_x((a * t + 1) / (t + 1)) >= 0 on [0, inf),
        # iff q(t) = U(t) + t * V(t) with U, V sums of squares of degrees
        # <= 2 * k1 and <= 2 * k2 respectively (Markov-Lukacs).
        k1 = n // 2
        k2 = (n - 1) // 2
        A1 = _bernstein_gram_matrix(n, k1, shift=0)
        A2 = _bernstein_gram_matrix(n, k2, shift=1)
        Q1 = Variable((k1 + 1, k1 + 1), PSD=True)
        Q2 = Variable((k2 + 1, k2 + 1), PSD=True)
        rhs = (
            atoms.matmul(A1, vec(Q1, order="F"))
            + atoms.matmul(A2, vec(Q2, order="F"))
        )

    def superlevel_set():
        value = t.value
        if value is None or np.any(np.isnan(value)):
            return False
        # Broadcasting scalar IRR against an array hurdle gives one inequality
        # per threshold, which is equivalent to enforcing the maximum threshold.
        t_val = float(np.max(value))
        if t_val == -np.inf:
            return True
        if t_val <= 0.0:
            return atoms.sum(x_flat) >= 0
        a = 0.0 if np.isinf(t_val) else 1.0 / (1.0 + t_val)
        if nonneg_tail:
            discounts = np.power(a, np.arange(n + 1))
            return atoms.matmul(discounts, x_flat) >= 0
        if n == 1:
            return atoms.matmul(np.array([[1.0, 1.0], [1.0, a]]), x_flat) >= 0
        M = _bernstein_mobius_matrix(n, a)
        return atoms.matmul(M, x_flat) == rhs

    if t.parameters():
        return [superlevel_set]
    return [superlevel_set()]


SUBLEVEL_SETS = {
    atoms.multiply: mul_sub,
    bin_op.DivExpression: ratio_sub,
    atoms.length: length_sub,
    atoms.sign: sign_sub,
    atoms.dist_ratio: dist_ratio_sub,
    atoms.gen_lambda_max: gen_lambda_max_sub,
    atoms.condition_number: condition_number_sub,
}


SUPERLEVEL_SETS = {
    atoms.multiply: mul_sup,
    bin_op.DivExpression: ratio_sup,
    atoms.sign: sign_sup,
    atoms.IRR: irr_sup,
}


def sublevel(expr, t):
    """Return the t-level sublevel set for `expr`.

    Returned as a constraint phi_t(x) <= 0, where phi_t(x) is convex.
    """
    try:
        return SUBLEVEL_SETS[type(expr)](expr, t)
    except KeyError:
        raise RuntimeError(
                f"The {type(expr)} atom is not yet supported in DQCP. Please "
                "file an issue here: https://github.com/cvxpy/cvxpy/issues")


def superlevel(expr, t):
    """Return the t-level superlevel set for `expr`.

    Returned as a constraint phi_t(x) >= 0, where phi_t(x) is concave.
    """
    try:
        return SUPERLEVEL_SETS[type(expr)](expr, t)
    except KeyError:
        raise RuntimeError(
                f"The {type(expr)} atom is not yet supported in DQCP. Please "
                "file an issue here: https://github.com/cvxpy/cvxpy/issues")
