"""
Copyright 2017 Robin Verschueren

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
import scipy.sparse as sp

from cvxpy import problems
from cvxpy import settings as s
from cvxpy.atoms.affine.upper_tri import vec_to_upper_tri
from cvxpy.atoms.quad_form import QuadForm
from cvxpy.constraints import (
    PSD,
    SOC,
    Equality,
    OpRelEntrConeQuad,
    Zero,
)
from cvxpy.constraints.constraint import Constraint
from cvxpy.expressions import cvxtypes
from cvxpy.expressions.constants import Constant
from cvxpy.expressions.variable import Variable
from cvxpy.lin_ops import lin_utils as lu
from cvxpy.reductions import InverseData, Solution
from cvxpy.reductions.complex2real.canonicalizers import (
    CANON_METHODS as elim_cplx_methods,
)
from cvxpy.reductions.complex2real.canonicalizers import (
    Complex2RealCanonMethods,
    assign_param_part,
)
from cvxpy.reductions.complex2real.canonicalizers.psd_canon import (
    complex_psd_matrix,
)
from cvxpy.reductions.reduction import Reduction


def accepts(problem) -> bool:
    leaves = problem.variables() + problem.parameters() + problem.constants()
    return any(leaf.is_complex() for leaf in leaves)


def exact_imag_constants(expr) -> dict:
    """Map constants that is_imag() accepts despite a nonzero real part to both parts."""
    return {const: (Constant(const.value.real), Constant(const.value.imag))
            for const in expr.constants()
            if const.is_imag() and not Constant(const.value.real).is_zero()}


class Complex2Real(Reduction):
    """Lifts complex numbers to a real representation.

    For DPP (Disciplined Parameterized Programming) support, this reduction
    tracks complex parameter mappings in canon_methods._parameters. At solve
    time, the real/imaginary parameter values are set from the original
    complex parameter values.
    """

    UNIMPLEMENTED_COMPLEX_DUALS = (SOC, OpRelEntrConeQuad)

    def __init__(self) -> None:
        super().__init__()
        # Stateful canonicalizers for tracking complex parameter mappings.
        # Set in apply() to enable DPP for complex parameters.
        self.canon_methods = None

    def accepts(self, problem) -> bool:
        return accepts(problem)

    @property
    def var_id_map(self):
        if self.canon_methods is None:
            return {}
        result = {}
        for orig, (real_var, imag_var) in self.canon_methods._variables.items():
            ids = []
            if real_var is not None:
                ids.append(real_var.id)
            if imag_var is not None:
                ids.append(imag_var.id)
            if ids:
                result[orig.id] = ids
        return result

    @property
    def param_id_map(self):
        if self.canon_methods is None:
            return {}
        result = {}
        for orig, (real_param, imag_param) in self.canon_methods._parameters.items():
            ids = []
            if real_param is not None:
                ids.append(real_param.id)
            if imag_param is not None:
                ids.append(imag_param.id)
            if ids:
                result[orig.id] = ids
        return result

    def update_parameters(self, problem) -> None:
        """Update real/imag parameter values from complex parameters.

        Called at solve time in the DPP fast path. Complex parameters are
        split into real/imag parameter pairs during canonicalization; this
        method sets their values from the original complex parameter values.

        For Hermitian parameters, the imaginary part uses a compact
        representation (strict upper triangle only), so we extract those
        elements from the skew-symmetric imaginary part. Sparse parameters
        pass on only their stored entries.
        """
        if self.canon_methods is None:
            return
        for param in problem.parameters():
            if param in self.canon_methods._parameters:
                real_param, imag_param = self.canon_methods._parameters[param]
                if real_param is not None:
                    assign_param_part(real_param, param, imag=False)
                if imag_param is not None:
                    if param.is_hermitian():
                        # Hermitian: extract strict upper triangle of imaginary part
                        n = param.shape[0]
                        imag_full = np.imag(param.value)
                        imag_param.value = imag_full[np.triu_indices(n, k=1)]
                    else:
                        assign_param_part(imag_param, param, imag=True)

    def var_backward(self, del_vars):
        """Split complex gradients into real/imag gradients for backward diff.

        Transforms from outer (original complex) var IDs to inner
        (real/imag) var IDs.
        """
        if self.canon_methods is None:
            return del_vars
        result = dict(del_vars)
        for orig, (real_var, imag_var) in self.canon_methods._variables.items():
            if orig.id in result:
                complex_grad = result.pop(orig.id)
                if real_var is not None:
                    result[real_var.id] = np.real(complex_grad)
                if imag_var is not None:
                    imag_grad = np.imag(complex_grad)
                    if orig.is_hermitian():
                        n = orig.shape[0]
                        # Extract strict upper triangle from skew-symmetric
                        result[imag_var.id] = imag_grad[np.triu_indices(n, k=1)]
                    else:
                        result[imag_var.id] = imag_grad
        return result

    def var_forward(self, dvars):
        """Combine real/imag deltas into complex deltas for forward diff.

        Transforms from inner (real/imag) var IDs to outer (original complex)
        var IDs.
        """
        if self.canon_methods is None:
            return dvars
        result = dict(dvars)
        for orig, (real_var, imag_var) in self.canon_methods._variables.items():
            real_delta = 0.0
            imag_delta = 0.0
            if real_var is not None and real_var.id in result:
                real_delta = result.pop(real_var.id)
            if imag_var is not None and imag_var.id in result:
                imag_delta = result.pop(imag_var.id)
                if orig.is_hermitian():
                    # Expand compact strict upper triangle to skew-symmetric
                    n = orig.shape[0]
                    full_imag = np.zeros((n, n))
                    full_imag[np.triu_indices(n, k=1)] = np.asarray(
                        imag_delta).flatten()
                    full_imag = full_imag - full_imag.T
                    imag_delta = full_imag
            combined = real_delta + 1j * imag_delta
            if isinstance(combined, np.ndarray) or combined != 0.0:
                result[orig.id] = combined
        return result

    def param_backward(self, dparams):
        """Combine real/imag gradients into complex gradient for backward diff.

        For complex param -> (real_param, imag_param), we compute:
        param.gradient = dL/d(real_param) + 1j * dL/d(imag_param)

        This follows PyTorch's convention for complex gradients, treating the
        complex parameter as a pair of independent real parameters. This is
        the gradient needed for gradient descent (p -= lr * p.gradient).

        Note: This is NOT the Wirtinger derivative. For Wirtinger calculus,
        dL/dz = (dL/da - j*dL/db)/2 for z = a + jb.

        For Hermitian parameters, the imaginary gradient is stored in compact
        form (strict upper triangle) and must be expanded to skew-symmetric.
        """
        if self.canon_methods is None:
            return dparams
        result = dict(dparams)
        for param, (real_param, imag_param) in self.canon_methods._parameters.items():
            grad = 0.0
            if real_param is not None and real_param.id in result:
                grad = grad + result.pop(real_param.id)
            if imag_param is not None and imag_param.id in result:
                imag_grad = result.pop(imag_param.id)
                if param.is_hermitian():
                    n = param.shape[0]
                    full_imag_grad = np.zeros((n, n))
                    full_imag_grad[np.triu_indices(n, k=1)] = imag_grad
                    full_imag_grad = full_imag_grad - full_imag_grad.T
                    grad = grad + 1j * full_imag_grad
                else:
                    grad = grad + 1j * imag_grad
            # Parts with a diag attribute have SciPy sparse gradients.
            if isinstance(grad, np.ndarray) or sp.issparse(grad) or grad != 0.0:
                result[param.id] = grad
        return result

    def param_forward(self, param_deltas):
        """Split complex deltas into real/imag deltas for forward diff.

        For complex param -> (real_param, imag_param), we split the
        complex perturbation into its real and imaginary components:
        real_param.delta = Re(param.delta), imag_param.delta = Im(param.delta)

        This treats the complex parameter as a pair of independent real
        parameters, consistent with the backward pass convention.

        For Hermitian parameters, the imaginary delta is extracted as the
        strict upper triangle of the skew-symmetric imaginary part.
        """
        if self.canon_methods is None:
            return param_deltas
        result = dict(param_deltas)
        for param, (real_param, imag_param) in self.canon_methods._parameters.items():
            if param.id in result:
                delta = np.asarray(result.pop(param.id), dtype=np.complex128)
                if real_param is not None:
                    result[real_param.id] = np.real(delta)
                if imag_param is not None:
                    imag_delta = np.imag(delta)
                    if param.is_hermitian():
                        n = param.shape[0]
                        result[imag_param.id] = imag_delta[np.triu_indices(n, k=1)]
                    else:
                        result[imag_param.id] = imag_delta
        return result

    def apply(self, problem):
        # Create fresh stateful canonicalizers for this problem.
        # This enables DPP by tracking the mapping from complex parameters
        # to their real/imaginary parameter pairs.
        self.canon_methods = Complex2RealCanonMethods()

        inverse_data = InverseData(problem)
        real2imag = {var.id: lu.get_id() for var in problem.variables()
                     if var.is_complex()}
        constr_dict = {cons.id: lu.get_id() for cons in problem.constraints
                       if cons.is_complex()}
        real2imag.update(constr_dict)
        inverse_data.real2imag = real2imag

        leaf_map = {}
        real_obj, imag_obj = self.canonicalize_tree(
            problem.objective, inverse_data.real2imag, leaf_map)
        assert imag_obj is None

        constrs = []
        for constraint in problem.constraints:
            # real2imag maps variable id to a potential new variable
            # created for the imaginary part.
            real_constrs, imag_constrs = self.canonicalize_tree(
                constraint, inverse_data.real2imag, leaf_map)
            if isinstance(real_constrs, list):
                constrs.extend(real_constrs)
            elif isinstance(real_constrs, Constraint):
                constrs.append(real_constrs)
            if isinstance(imag_constrs, list):
                constrs.extend(imag_constrs)
            elif isinstance(imag_constrs, Constraint):
                constrs.append(imag_constrs)

        for orig_expr, canon_expr in leaf_map.items():
            if not isinstance(orig_expr, Variable):
                continue

            if not orig_expr.is_complex():
                continue

            attrs = orig_expr.attributes

            if not (attrs.get("PSD") or attrs.get("NSD")):
                continue

            real_part, imag_part = canon_expr

            if real_part is None or imag_part is None:
                continue

            block_mat = complex_psd_matrix(real_part, imag_part)

            if attrs.get("PSD"):
                constrs.append(PSD(block_mat))
            elif attrs.get("NSD"):
                constrs.append(PSD(-block_mat))

        new_problem = problems.problem.Problem(real_obj,
                                               constrs)
        return new_problem, inverse_data

    def invert(self, solution, inverse_data):
        pvars = {}
        dvars = {}
        if solution.status in s.SOLUTION_PRESENT:
            #
            #   Primal variables
            #
            for vid, var in inverse_data.id2var.items():
                if var.is_real():
                    # Purely real variables — not in _variables, ID unchanged
                    pvars[vid] = solution.primal_vars[vid]
                elif var in self.canon_methods._variables:
                    real_var, imag_var = self.canon_methods._variables[var]
                    if var.is_imag():
                        # Purely imaginary variables
                        pvars[vid] = 1j*solution.primal_vars[imag_var.id]
                    elif var.is_hermitian():
                        # Hermitian variables
                        pvars[vid] = solution.primal_vars[real_var.id]
                        if imag_var is not None and \
                                imag_var.id in solution.primal_vars:
                            imag_val = solution.primal_vars[imag_var.id]
                            imag_val = vec_to_upper_tri(imag_val, True).value
                            imag_val -= imag_val.T
                            pvars[vid] = pvars[vid] + 1j*imag_val
                    else:
                        # General complex variables
                        pvars[vid] = solution.primal_vars[real_var.id]
                        if imag_var.id in solution.primal_vars:
                            imag_val = solution.primal_vars[imag_var.id]
                            pvars[vid] = pvars[vid] + 1j*imag_val
            if solution.dual_vars:
                #
                #   Dual variables
                #
                for cid, cons in inverse_data.id2cons.items():
                    if cons.is_real():
                        dvars[cid] = solution.dual_vars[cid]
                    elif isinstance(cons, PSD):
                        # Suppose we have a constraint con_x = (X >> 0) where X = A + iB is
                        # Hermitian (A symmetric, B skew-symmetric).
                        #
                        # When imag(X) is present, psd_canon maps X to the real symmetric
                        # dilation:
                        #     Y := [A, -B]
                        #          [B,  A]
                        # and the constraint con_y = (Y >> 0) stored under cid (even if
                        # cons.is_imag() is True).
                        #
                        # For any real symmetric dual D = [[D11, D12], [D21, D22]] >> 0 of
                        # con_y (D12 = D21^T; in general D11 != D22 and D21 != -D12), the
                        # inner product is:
                        #     <D, Y> = tr((D11 + D22) A) + tr((D12 - D21) B)
                        #            = Re(<(D11 + D22) + i*(D21 - D12), A + i*B>).
                        # The exact adjoint is therefore:
                        #     Z = (D11 + D22) + 1j*(D21 - D12),
                        # which is guaranteed Hermitian and PSD whenever D is real symmetric
                        # PSD (Z = W^H D W with W = [I; -i*I]).
                        #
                        # If the imaginary part canonicalized to None, complex_psd_matrix
                        # returned the undilated n x n real matrix directly.
                        n = cons.args[0].shape[0]
                        dual = solution.dual_vars[cid]
                        if dual is None or dual.shape == (n, n):
                            dvars[cid] = dual
                        else:
                            dvars[cid] = (
                                (dual[:n, :n] + dual[n:, n:])
                                + 1j * (dual[n:, :n] - dual[:n, n:])
                            )
                    elif cons.is_imag():
                        imag_id = inverse_data.real2imag[cid]
                        dvars[cid] = 1j*solution.dual_vars[imag_id]
                    # All cases that follow are for complex-valued constraints:
                    #   1. check equality constraints.
                    #   2. check if a constraint is known to lack a complex dual implementation
                    #   3. raise an error
                    elif isinstance(cons, (Equality, Zero)):
                        imag_id = inverse_data.real2imag[cid]
                        if imag_id in solution.dual_vars:
                            dvars[cid] = solution.dual_vars[cid] + \
                                1j*solution.dual_vars[imag_id]
                        else:
                            dvars[cid] = solution.dual_vars[cid]
                    elif isinstance(cons, self.UNIMPLEMENTED_COMPLEX_DUALS):
                        # TODO: implement dual variable recovery
                        pass
                    else:
                        raise Exception("Unknown constraint type.")

        return Solution(solution.status, solution.opt_val, pvars, dvars,
                        solution.attr)

    def canonicalize_tree(self, expr, real2imag, leaf_map):
        # TODO don't copy affine expressions?
        if type(expr) == cvxtypes.partial_problem():
            raise NotImplementedError()
        else:
            real_args = []
            imag_args = []
            for idx, arg in enumerate(expr.args):
                if idx == 1 and isinstance(expr, QuadForm):
                    # Scaling in P can make real parts that is_imag() ignores significant.
                    leaf_map = {**leaf_map, **exact_imag_constants(arg)}
                real_arg, imag_arg = self.canonicalize_tree(arg, real2imag, leaf_map)
                real_args.append(real_arg)
                imag_args.append(imag_arg)
            real_out, imag_out = self.canonicalize_expr(expr, real_args,
                                                        imag_args, real2imag,
                                                        leaf_map)
        return real_out, imag_out

    def canonicalize_expr(self, expr, real_args, imag_args, real2imag, leaf_map):
        # Use stateful canon_methods (enables DPP for complex parameters).
        # canon_methods is set in apply() before this method is called.
        canon_methods = self.canon_methods if self.canon_methods is not None else elim_cplx_methods
        if type(expr) in canon_methods:
            # Only canonicalize a variable/constant/parameter once.
            if len(expr.args) == 0 and expr in leaf_map:
                return leaf_map[expr]
            result = canon_methods[type(expr)](expr, real_args, imag_args, real2imag)
            if len(expr.args) == 0:
                leaf_map[expr] = result
            return result
        else:
            # Products of imaginary constants are real but can carry a negligible imaginary part.
            assert all(v is None or arg.is_real() for arg, v in zip(expr.args, imag_args))
            real_out = expr.copy(real_args)
            return real_out, None
