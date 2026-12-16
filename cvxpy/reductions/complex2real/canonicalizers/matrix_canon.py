"""
Copyright 2013 Steven Diamond, 2022 the CVXPY Authors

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

from cvxpy.atoms import (
    bmat,
    lambda_sum_largest,
    log_det,
    normNuc,
    quantum_rel_entr,
    reshape,
    symmetric_wrap,
    tr_inv,
    von_neumann_entr,
    vstack,
)
from cvxpy.atoms.affine.wraps import nsd_wrap, psd_wrap
from cvxpy.constraints.exponential import OpRelEntrConeQuad
from cvxpy.expressions.constants.constant import Constant
from cvxpy.expressions.expression import Expression


def _complete_complex_pair(real: Expression | None,
                           imag: Expression | None) -> tuple[Expression, Expression]:
    """Complete a (real, imaginary) matrix pair in which at most one half is
    None, replacing the missing half with a zero matrix shaped like the other.
    """
    if real is None:
        assert imag is not None, "real and imaginary parts cannot both be None"
        return Constant(np.zeros(imag.shape)), imag
    if imag is None:
        return real, Constant(np.zeros(real.shape))
    return real, imag


def expand_complex(real_part: Expression | None,
                   imag_part: Expression | None):
    """
    We expand the matrix A to B = [[Re(A), -Im(A)], [Im(A), Re(A)]].

    The resulting matrix has special structure if A is Hermitian.
    Specifically, if x is an eigenvector of A, then [Re(x), Im(x)]
    and [Im(x), -Re(x)] are eigenvectors of B with same eigenvalue.
    Therefore, the eigenvalues of B are the same as those of A,
    repeated twice.
    """
    real_part, imag_part = _complete_complex_pair(real_part, imag_part)
    matrix = bmat([[real_part, -imag_part],
                   [imag_part, real_part]])
    if real_part.is_symmetric() and imag_part.is_skew_symmetric():
        matrix = symmetric_wrap(matrix)
    return matrix


def expand_and_reapply(expr: Expression,
                       real_part: Expression | None,
                       imag_part: Expression | None):
    if imag_part is None:
        # A weird code path to hit.
        matrix = real_part
    else:
        matrix = expand_complex(real_part, imag_part)
    return expr.copy([matrix])


def hermitian_canon(expr: Expression,
                    real_args: list[Expression | None],
                    imag_args: list[Expression | None], real2imag):
    """Canonicalize functions that take a Hermitian matrix.
    """
    assert len(real_args) == 1 and len(imag_args) == 1
    expr_canon = expand_and_reapply(expr, real_args[0], imag_args[0])
    return expr_canon, None


def trace_canon(expr: Expression,
                real_args: list[Expression | None],
                imag_args: list[Expression | None], real2imag):
    if real_args[0] is None:
        real_part = None
    else:
        real_part = expr.copy([real_args[0]])
    if (imag_args[0] is None) or expr.is_hermitian():
        imag_part = None
    else:
        imag_part = expr.copy([imag_args[0]])
    return real_part, imag_part


def spectral_sum_canon(expr: normNuc | log_det | tr_inv,
                       real_args: list[Expression | None],
                       imag_args: list[Expression | None], real2imag):
    """Canonicalize a sum over eigenvalues, sum_i f(lambda_i), of a Hermitian matrix.

    Used for normNuc, log_det and tr_inv. The real 2n x 2n embedding of an n x n
    Hermitian matrix has each of its eigenvalues twice, so the atom applied to the
    embedding is twice the atom of the Hermitian matrix.
    """
    # Divide by two because each eigenvalue is repeated twice.
    real, imag = hermitian_canon(expr, real_args, imag_args, real2imag)
    if imag_args[0] is not None:
        real /= 2
    return real, imag


def lambda_sum_largest_canon(expr: lambda_sum_largest,
                             real_args: list[Expression | None],
                             imag_args: list[Expression | None], real2imag):
    """Canonicalize sum of k largest eigenvalues with Hermitian matrix input.
    """
    real, imag = hermitian_canon(expr, real_args, imag_args, real2imag)
    if imag_args[0] is not None:
        # The Hermitian dilation repeats each eigenvalue twice, so sum the
        # 2k largest eigenvalues and divide by two. A real argument is left
        # untouched by hermitian_canon, so k must not be doubled for it.
        real.k *= 2
        real /= 2
    return real, imag


def von_neumann_entr_canon(expr: von_neumann_entr,
                           real_args: list[Expression | None],
                           imag_args: list[Expression | None], real2imag):
    """
    The von Neumann entropy of X is sum(entr(eigvals(X)).
    Each eigenvalue of X appears twice as an eigenvalue of the Hermitian dilation of X.
    """
    canon_expr = expand_and_reapply(expr, real_args[0], imag_args[0])
    if imag_args[0] is not None:
        canon_expr /= 2
    return canon_expr, None


def quantum_rel_entr_canon(expr: quantum_rel_entr,
                           real_args: list[Expression | None],
                           imag_args: list[Expression | None], real2imag):
    """Transform Hermitian input for quantum_rel_entr into equivalent
    symmetric input for quantum_rel_entr.
    """
    no_imag = all(ia is None for ia in imag_args)
    if no_imag:
        return expr.copy(real_args), None
    assert all(ra is not None for ra in real_args)
    expanded_X = expand_complex(real_args[0], imag_args[0])
    expanded_Y = expand_complex(real_args[1], imag_args[1])
    canon_expr = expr.copy([expanded_X, expanded_Y])
    canon_expr = canon_expr / 2
    return canon_expr, None


def op_rel_entr_cone_canon(expr: OpRelEntrConeQuad,
                           real_args: list[Expression | None],
                           imag_args: list[Expression | None], real2imag):
    """Transform Hermitian input for OpRelEntrConeQuad into equivalent
    symmetric input for OpRelEntrConeQuad
    """
    must_expand = any(a is not None for a in imag_args)
    if must_expand:
        X_dilation = expand_complex(real_args[0], imag_args[0])
        Y_dilation = expand_complex(real_args[1], imag_args[1])
        Z_dilation = expand_complex(real_args[2], imag_args[2])
        canon_expr = expr.copy([X_dilation, Y_dilation, Z_dilation])
    else:
        canon_expr = expr.copy(real_args)
    return [canon_expr], None


def at_least_2D(expr: Expression):
    """Upcast 0D and 1D to 2D.
    """
    if expr.ndim < 2:
        return reshape(expr, (expr.size, 1), order='F')
    else:
        return expr

def quad_canon(expr,
               real_args: list[Expression | None],
               imag_args: list[Expression | None], real2imag):
    """Convert quad_form to real.
    """
    if imag_args[0] is None:
        vec = real_args[0]
        matrix = real_args[1]
    elif real_args[0] is None:
        vec = imag_args[0]
        matrix = real_args[1]
    else:
        vec = vstack([at_least_2D(real_args[0]),
                      at_least_2D(imag_args[0])])
        mat_real, mat_imag = _complete_complex_pair(real_args[1], imag_args[1])
        matrix = bmat([[mat_real, -mat_imag],
                       [mat_imag, mat_real]])

        if expr.args[1].is_psd():
            matrix = psd_wrap(matrix)
        elif expr.args[1].is_nsd():
            matrix = nsd_wrap(matrix)

    return expr.copy([vec, matrix]), None


def quad_over_lin_canon(expr,
                        real_args: list[Expression | None],
                        imag_args: list[Expression | None], real2imag):
    """Convert quad_over_lin to real.
    """
    if imag_args[0] is None:
        matrix = real_args[0]
    else:
        matrix = bmat([real_args[0], imag_args[0]])
    return expr.copy([matrix, real_args[1]]), None


def matrix_frac_canon(expr,
                      real_args: list[Expression | None],
                      imag_args: list[Expression | None], real2imag):
    """Convert matrix_frac to real.
    """
    if real_args[0] is None:
        real_args[0] = np.zeros(imag_args[0].shape)
    if imag_args[0] is None:
        imag_args[0] = np.zeros(real_args[0].shape)
    vec = vstack([at_least_2D(real_args[0]),
                  at_least_2D(imag_args[0])])
    mat_real, mat_imag = _complete_complex_pair(real_args[1], imag_args[1])
    matrix = bmat([[mat_real, -mat_imag],
                   [mat_imag, mat_real]])
    return expr.copy([vec, matrix]), None
