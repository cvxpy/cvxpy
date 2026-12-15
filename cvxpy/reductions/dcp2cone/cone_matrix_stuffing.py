"""
Copyright 2013 Steven Diamond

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
from __future__ import annotations

import abc
from typing import Literal, NamedTuple, TypedDict, overload

import numpy as np
import scipy.sparse as sp

import cvxpy.settings as s
from cvxpy.constraints import (
    PSD,
    SOC,
    Equality,
    ExpCone,
    Inequality,
    NonNeg,
    PowCone3D,
    PowConeND,
    SvecPSD,
    Zero,
)
from cvxpy.cvxcore.python import canonInterface
from cvxpy.expressions.variable import Variable
from cvxpy.lin_ops.lin_op import CONSTANT_ID
from cvxpy.problems.objective import Minimize
from cvxpy.problems.param_prob import ParamProb
from cvxpy.reductions import InverseData, Solution, cvx_attr2constr
from cvxpy.reductions.matrix_stuffing import (
    MatrixStuffing,
    _has_parametric_bounds,
    extract_bounds_tensor,
    extract_lower_bounds,
    extract_mip_idx,
    extract_upper_bounds,
)
from cvxpy.reductions.parameter_maps import StuffedTensor, prepare_tensor
from cvxpy.reductions.parameter_transforms import pack_param_vec
from cvxpy.reductions.solvers.solving_chain_utils import get_canon_backend
from cvxpy.reductions.utilities import (
    ReducedMat,
    are_args_affine,
    group_constraints,
    lower_equality,
    lower_ineq_to_nonneg,
)
from cvxpy.utilities.coeff_extractor import CoeffExtractor


class DirectConeExtras(TypedDict, total=False):
    psd_k: int
    alpha: float
    alphas: list[float]
    dim2: int


class DirectCone(NamedTuple):
    """A cone on a subvector of x, with its original constraint's dual ID.

    PSD indices address unscaled upper-triangle entries in column-major
    order. Solvers recover duals in the removed constraint's svec scaling.
    """

    kind: Literal['nonneg', 'soc', 'psd_triangle', 'exp', 'power', 'gen_power']
    indices: list[int]
    constr_id: int
    extras: DirectConeExtras


class ConeDims:
    """Summary of cone dimensions present in constraints.

    Constraints must be formatted as dictionary that maps from
    constraint type to a list of constraints of that type.

    Attributes
    ----------
    zero : int
        The dimension of the zero cone.
    nonneg : int
        The dimension of the non-negative cone.
    exp : int
        The number of 3-dimensional exponential cones.
    soc : list of int
        A list of the second-order cone dimensions.
    psd : list of int
        A list of the positive semidefinite cone dimensions, where the
        dimension of the PSD cone of k by k matrices is k.
    """

    EQ_DIM = s.EQ_DIM
    LEQ_DIM = s.LEQ_DIM
    EXP_DIM = s.EXP_DIM
    SOC_DIM = s.SOC_DIM
    PSD_DIM = s.PSD_DIM
    P3D_DIM = 'p3'
    PND_DIM = 'pnd'

    def __init__(self, constr_map) -> None:
        self.zero = int(sum(c.size for c in constr_map[Zero]))
        self.nonneg = int(sum(c.size for c in constr_map[NonNeg]))
        self.exp = int(sum(c.num_cones() for c in constr_map[ExpCone]))
        self.soc = [int(dim) for c in constr_map[SOC] for dim in c.cone_sizes()]
        psd_constrs = constr_map.get(PSD, []) + constr_map.get(SvecPSD, [])
        self.psd = [int(dim) for c in psd_constrs for dim in c.cone_sizes()]
        p3d = []
        if constr_map[PowCone3D]:
            p3d = np.concatenate([c.alpha.value for c in constr_map[PowCone3D]]).tolist()
        self.p3d = p3d

        pnd = []
        if constr_map[PowConeND]:
            alphas = []
            for c in constr_map[PowConeND]:
                a = c.alpha.value
                if a.ndim == 1:
                    a = a[:, np.newaxis]
                alphas.append(a.T)
            pnd = np.concatenate(alphas).tolist()
        self.pnd = pnd

    def __repr__(self) -> str:
        return "(zero: {0}, nonneg: {1}, exp: {2}, soc: {3}, psd: {4}, p3d: {5}, pnd: {6})".format(
            self.zero, self.nonneg, self.exp, self.soc, self.psd, self.p3d, self.pnd)

    def __str__(self) -> str:
        """String representation.
        """
        return ("%i equalities, %i inequalities, %i exponential cones, \n"
                "SOC constraints: %s, PSD constraints: %s,\n"
                " 3d power cones %s, %s.") % (self.zero,
                                          self.nonneg,
                                          self.exp,
                                          self.soc,
                                          self.psd,
                                          self.p3d,
                                          self.pnd)

    def __getitem__(self, key):
        if key == self.EQ_DIM:
            return self.zero
        elif key == self.LEQ_DIM:
            return self.nonneg
        elif key == self.EXP_DIM:
            return self.exp
        elif key == self.SOC_DIM:
            return self.soc
        elif key == self.PSD_DIM:
            return self.psd
        elif key == self.P3D_DIM:
            return self.p3d
        elif key == self.PND_DIM:
            return self.pnd
        else:
            raise KeyError(key)


def order_cone_constraints(constraints):
    """Sort lowered constraints into CVXPY's standard cone order.

    Zero, NonNeg, SOC, PSD, SvecPSD, ExpCone, PowCone3D, PowConeND.
    """
    constr_map = group_constraints(constraints)
    return constr_map[Zero] + constr_map[NonNeg] + \
        constr_map[SOC] + constr_map.get(PSD, []) + \
        constr_map.get(SvecPSD, []) + constr_map[ExpCone] + \
        constr_map[PowCone3D] + constr_map[PowConeND]


class ConeProg(ParamProb):
    """The structure of a stuffed cone program, without its data.

    minimize   q'x  + d + [(1/2)x'Px]
    subject to cone_constr1(A_1*x + b_1, ...)
               ...
               cone_constrK(A_i*x + b_i, ...)

    This is the surface every conic and QP solver interface consumes: the
    stuffed variable, the cone constraints and their dimensions, and the
    variable/parameter index maps. How ``(q, d, A, b, P)`` are obtained is left
    to the subclass -- :class:`ParamConeProg` multiplies DPP parameter tensors,
    while the DIFFENGINE backend's program re-evaluates the expression trees.
    """

    def __init__(self, x,
                 variables,
                 var_id_to_col,
                 constraints,
                 parameters,
                 param_id_to_col,
                 formatted: bool = False,
                 lower_bounds: np.ndarray | None = None,
                 upper_bounds: np.ndarray | None = None,
                 ) -> None:
        # The variable
        self.x = x
        # Lower and upper bounds for the variable, if present.
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds

        self.constraints = constraints
        self.constr_size = sum([c.size for c in constraints])
        self.constr_map = group_constraints(constraints)
        self.cone_dims = ConeDims(self.constr_map)
        self.parameters = parameters
        self.param_id_to_col = param_id_to_col
        self.id_to_param = {p.id: p for p in self.parameters}
        self.param_id_to_size = {p.id: p.size for p in self.parameters}
        self.total_param_size = sum([p.size for p in self.parameters])

        # TODO technically part of inverse data.
        self.variables = variables
        self.var_id_to_col = var_id_to_col
        self.id_to_var = {v.id: v for v in self.variables}

        # whether this cone prog has been formatted for a solver
        self.formatted = formatted
        # Constraints routed to a solver's direct-cone API. Only
        # ExtractDirectCones fills these, on a ParamConeProg.
        self.dir_cones: list[DirectCone] = []

    def is_mixed_integer(self) -> bool:
        """Is the problem mixed-integer?"""
        return self.x.attributes['boolean'] or \
            self.x.attributes['integer']

    @property
    @abc.abstractmethod
    def has_quad_obj(self) -> bool:
        """Does the objective have a quadratic term?"""
        raise NotImplementedError()

    @abc.abstractmethod
    def with_row_layout(self, perm):
        """Return this program with a signed row permutation applied.

        ``perm`` is ``(new_row, sign)`` as returned by
        :func:`~cvxpy.reductions.cone_format.restruct_permutation`, indexed by
        the *old* row: row ``i`` becomes row ``new_row[i]``, scaled by
        ``sign[i]``. ``None`` means there are no constraints, so there is
        nothing to apply.

        The layout is derived by the ``ConeFormat`` reduction, which is
        structural; applying it lands here, because how a program stores its
        constraint data is its own business -- a program that owns a
        re-extractable form can restructure itself rather than be rebuilt as
        an ordinary one.
        """
        raise NotImplementedError()

    def split_solution(self, sltn, active_vars=None):
        """Splits the solution into individual variables.
        """
        if active_vars is None:
            active_vars = [v.id for v in self.variables]
        sltn_dict = {}
        for var_id, col in self.var_id_to_col.items():
            if var_id in active_vars:
                var = self.id_to_var[var_id]
                value = sltn[col:var.size+col]
                sltn_dict[var_id] = np.reshape(value, var.shape, order='F')
        return sltn_dict

    def split_adjoint(self, del_vars=None):
        """Adjoint of split_solution.
        """
        var_vec = np.zeros(self.x.size)
        for var_id, delta in del_vars.items():
            var = self.id_to_var[var_id]
            col = self.var_id_to_col[var_id]
            var_vec[col:col + var.size] = delta.flatten(order='F')
        return var_vec


def _permute_rows(A, new_row, sign):
    """Apply a signed row permutation to a stuffed parameter tensor.

    The tensor stacks the ``x.size + 1`` columns of ``[A | b]`` vertically, so
    tensor row ``i + m*j`` holds concrete row ``i`` of column ``j``: scattering
    row ``i`` to ``new_row[i]`` shifts every one of its stored values by the
    same amount. Returns ``A`` untouched when there is nothing to apply.
    """
    m = new_row.shape[0]
    shift = new_row - np.arange(m)
    moves = shift.any()
    if not moves and (sign > 0).all():
        return A
    A = A.tocsc(copy=True)
    row = A.indices % m
    if moves:
        # Shifting, rather than recomputing new_row[i] + m*j, keeps the
        # arithmetic in the index dtype, which scipy requires to match indptr.
        A.indices = A.indices + shift.astype(A.indices.dtype)[row]
        # Shifting rows leaves each column's indices out of ascending order.
        A.sort_indices()
    A.data = A.data * sign[row]
    return A


# TODO(akshayka): unit tests
class ParamConeProg(ConeProg):
    """A cone program whose data is a linear map of the parameter vector.

    The parameter-to-data tensors q, A and P are produced by DPP
    canonicalization; ``apply_parameters`` multiplies them by the current
    parameter vector. The constant offsets d and b are the last column of
    q and A.
    """
    def __init__(self, q, x, A,
                 variables,
                 var_id_to_col,
                 constraints,
                 parameters,
                 param_id_to_col,
                 P=None,
                 formatted: bool = False,
                 lower_bounds: np.ndarray | None = None,
                 upper_bounds: np.ndarray | None = None,
                 lb_tensor=None,
                 ub_tensor=None,
                 dir_cones: list[DirectCone] | None = None,
                 ) -> None:
        super().__init__(x, variables, var_id_to_col, constraints,
                         parameters, param_id_to_col, formatted=formatted,
                         lower_bounds=lower_bounds, upper_bounds=upper_bounds)
        # The problem data tensors; q is for the objective, and A for
        # the problem data matrix.
        self.q = q
        self.A = A
        self.P = P
        # Form a reduced representation of A and P, for faster application
        # of parameters.
        self.reduced_A = ReducedMat(self.A, self.x.size)
        self.reduced_P = ReducedMat(self.P, self.x.size, quad_form=True)
        # Sparse tensors for parametric bounds (param_vec -> bounds_vec).
        self.lb_tensor = lb_tensor
        self.ub_tensor = ub_tensor

        self.dir_cones: list[DirectCone] = dir_cones if dir_cones is not None else []

    def with_row_layout(self, perm):
        return ParamConeProg(
            self.q,
            self.x,
            self.A if perm is None else _permute_rows(self.A, *perm),
            self.variables,
            self.var_id_to_col,
            self.constraints,
            self.parameters,
            self.param_id_to_col,
            P=self.P,
            formatted=True,
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            lb_tensor=self.lb_tensor,
            ub_tensor=self.ub_tensor,
            dir_cones=self.dir_cones,
        )

    @property
    def has_quad_obj(self) -> bool:
        """Does the objective have a quadratic term?"""
        return self.P is not None

    def param_vec(self) -> np.ndarray:
        """The current parameter values, packed without the constant.

        This is the vector the parameter maps of the solver interfaces act
        on. Unset parameters contribute NaN, as in ``apply_parameters``, so
        that data can be compiled before values are assigned.
        """
        param_id_to_col = {pid: col for pid, col in self.param_id_to_col.items()
                           if pid != CONSTANT_ID}
        values = {}
        for pid in param_id_to_col:
            value = self.id_to_param[pid].value
            values[pid] = np.full(self.param_id_to_size[pid], np.nan) if value is None \
                else value
        return pack_param_vec(values, param_id_to_col, self.param_id_to_size,
                              self.total_param_size)

    def input_tensors(self) -> tuple[int, StuffedTensor | None, StuffedTensor | None,
                                     StuffedTensor | None]:
        """The stuffed tensors, reduced to their nonzero rows (cached).

        Returns ``(n_params, q, A, P)`` with the tensors as
        :class:`~cvxpy.reductions.parameter_maps.StuffedTensor` objects (or
        ``None``). Each tensor has ``n_params + 1`` columns, the last holding
        the constant offset. ``A`` stacks the ``[A | b]`` entries in Fortran
        order; ``q`` stacks ``q`` and ``d``.
        """
        cache = self.__dict__.get('_input_tensors')
        if cache is None:
            A, P = prepare_tensor(self.A), prepare_tensor(self.P)
            cache = (self.total_param_size, prepare_tensor(self.q), A, P)
            self._input_tensors = cache
            # TRANSITIONAL: interfaces that evaluate parameter maps do not
            # call apply_parameters(), which used to fill these caches.
            # CVXPYlayers still reads them, so fill them from the same work.
            # Remove once nothing outside apply_parameters() reads
            # reduced_A/reduced_P.
            if A is not None:
                self.reduced_A.cache_reduced(A.nonzero_rows, A.reduced)
            if P is not None:
                self.reduced_P.cache_reduced(P.nonzero_rows, P.reduced)
        return cache

    # Returns (q, d, A, b): objective vector, offset, constraint matrix, rhs.
    @overload
    def apply_parameters(self, id_to_param_value=None, zero_offset: bool = False,
                         keep_zeros: bool = False,
                         quad_obj: Literal[False] = False
                         ) -> tuple[np.ndarray, np.ndarray, sp.csc_array, np.ndarray]: ...

    # With quad_obj=True, also returns the quadratic-objective matrix P first.
    @overload
    def apply_parameters(self, id_to_param_value=None, zero_offset: bool = False,
                         keep_zeros: bool = False,
                         quad_obj: Literal[True] = ...
                         ) -> tuple[sp.csc_array, np.ndarray, np.ndarray,
                                    sp.csc_array, np.ndarray]: ...

    def apply_parameters(self, id_to_param_value=None, zero_offset: bool = False,
                         keep_zeros: bool = False, quad_obj: bool = False):
        """Returns A, b after applying parameters (and reshaping).

        Args:
          id_to_param_value: (optional) dict mapping parameter ids to values.
          zero_offset: (optional) if True, zero out the constant offset in the
                       parameter vector.
          keep_zeros: (optional) if True, store explicit zeros in A where
                        parameters are affected.
          quad_obj: (optional) if True, include quadratic objective term.
        """
        self.reduced_A.cache(keep_zeros)

        def param_value(idx):
            return (np.array(self.id_to_param[idx].value) if id_to_param_value
                    is None else id_to_param_value[idx])

        param_vec = canonInterface.get_parameter_vector(
            self.total_param_size,
            self.param_id_to_col,
            self.param_id_to_size,
            param_value,
            zero_offset=zero_offset)
        q, d = canonInterface.get_matrix_from_tensor(
            self.q, param_vec, self.x.size, with_offset=True)
        q = q.toarray().flatten()
        A, b = self.reduced_A.get_matrix_from_tensor(param_vec, with_offset=True)

        # Apply parametric bounds tensors if present.
        if self.lb_tensor is not None:
            if param_vec is None:
                # No parameters: tensor is just the constant column.
                self.lower_bounds = self.lb_tensor.toarray().flatten()
            else:
                self.lower_bounds = np.asarray(
                    self.lb_tensor @ param_vec).flatten()
        if self.ub_tensor is not None:
            if param_vec is None:
                self.upper_bounds = self.ub_tensor.toarray().flatten()
            else:
                self.upper_bounds = np.asarray(
                    self.ub_tensor @ param_vec).flatten()

        if quad_obj:
            self.reduced_P.cache(keep_zeros)
            P, _ = self.reduced_P.get_matrix_from_tensor(param_vec, with_offset=False)
            return P, q, d, A, np.atleast_1d(b)
        else:
            return q, d, A, np.atleast_1d(b)

    def apply_param_jac(self, delc, delA, delb, active_params=None):
        """Multiplies by Jacobian of parameter mapping.

        Assumes delA is sparse.

        Returns:
            A dictionary param.id -> dparam
        """
        if self.has_quad_obj:
            raise ValueError("Can't apply Jacobian with a quadratic objective.")

        if active_params is None:
            active_params = {p.id for p in self.parameters}

        del_param_vec = delc @ self.q[:-1]
        flatdelA = delA.reshape((np.prod(delA.shape), 1), order='F')
        delAb = sp.vstack([flatdelA, sp.csc_array(delb[:, None])])

        one_gig_of_doubles = 125000000
        if delAb.shape[0] < one_gig_of_doubles:
            # fast path: if delAb is small enough, just materialize it
            # in memory because sparse-matrix @ dense vector is much faster
            # than sparse @ sparse
            del_param_vec += np.squeeze(self.A.T.dot(delAb.toarray()))
        else:
            # slow path.
            # TODO: make this faster by intelligently operating on the
            # sparse matrix data / making use of reduced_A
            del_param_vec += np.squeeze((delAb.T @ self.A).toarray())
        del_param_vec = np.squeeze(del_param_vec)

        param_id_to_delta_param = {}
        for param_id, col in self.param_id_to_col.items():
            if param_id in active_params:
                param = self.id_to_param[param_id]
                size = self.param_id_to_size[param_id]
                delta = del_param_vec[col:col + size]
                param_id_to_delta_param[param_id] = np.reshape(
                    delta, param.shape, order='F')
        return param_id_to_delta_param


class ConeMatrixStuffing(MatrixStuffing):
    """Construct matrices for linear cone problems.

    Linear cone problems are assumed to have a linear objective and cone
    constraints which may have zero or more arguments, all of which must be
    affine.
    """
    CONSTRAINTS = 'ordered_constraints'

    def __init__(self, quad_obj: bool = False, canon_backend: str | None = None):
        # Assume a quadratic objective?
        self.quad_obj = quad_obj
        self.canon_backend = canon_backend

    def accepts(self, problem):
        valid_obj_curv = (self.quad_obj and problem.objective.expr.is_quadratic()) or \
            problem.objective.expr.is_affine()
        return (type(problem.objective) == Minimize
                and valid_obj_curv
                and not cvx_attr2constr.convex_attributes(problem.variables())
                and are_args_affine(problem.constraints)
                and problem.is_dpp())

    def stuffed_objective(self, problem, extractor):
        # concatenate all variables in one vector
        boolean, integer = extract_mip_idx(problem.variables())
        x = Variable(extractor.x_length, boolean=boolean, integer=integer)
        if self.quad_obj:
            # extract to 0.5 * x.T * P * x + q.T * x + r
            expr = problem.objective.expr.copy()
            params_to_P, params_to_c = extractor.quad_form(expr)
            # Handle 0.5 factor.
            params_to_P = 2*params_to_P
        else:
            # Extract to c.T * x + r; c is represented by a ma
            params_to_c = extractor.affine(problem.objective.expr)
            params_to_P = None
        return params_to_P, params_to_c, x

    def apply(self, problem):
        inverse_data = InverseData(problem)
        # Lower equality and inequality to Zero and NonNeg.
        cons = []
        for con in problem.constraints:
            if isinstance(con, Equality):
                con = lower_equality(con)
            elif isinstance(con, Inequality):
                con = lower_ineq_to_nonneg(con)
            elif isinstance(con, SOC) and con.axis == 1:
                con = SOC(con.args[0], con.args[1].T, axis=0,
                          constr_id=con.constr_id)
            elif isinstance(con, PowCone3D) and con.args[0].ndim > 1:
                x, y, z = con.args
                alpha = con.alpha
                con = PowCone3D(x.flatten(order='F'),
                                y.flatten(order='F'),
                                z.flatten(order='F'),
                                alpha.flatten(order='F'),
                                constr_id=con.constr_id)
            elif isinstance(con, PowConeND) and con.axis == 1:
                alpha = con.alpha.T
                W = con.W.T
                con = PowConeND(W, con.z.flatten(order='F'),
                                alpha,
                                axis=0,
                                constr_id=con.constr_id)
            elif isinstance(con, ExpCone) and con.args[0].ndim > 1:
                x, y, z = con.args
                con = ExpCone(x.flatten(order='F'), y.flatten(order='F'), z.flatten(order='F'),
                              constr_id=con.constr_id)
            cons.append(con)
        if self.canon_backend == s.DIFFENGINE_CANON_BACKEND:
            # Local import: cone_program imports ConeProg from this module.
            from cvxpy.reductions.solvers.nlp_solvers.diff_engine.cone_program import (
                stuff_cone_program,
            )
            new_prob, inverse_data = stuff_cone_program(
                problem, cons, inverse_data, self.quad_obj)
            self._cons_id_map = inverse_data.cons_id_map
            return new_prob, inverse_data
        # Need to check that intended canonicalization backend still works.
        lowered_con_problem = problem.copy([problem.objective, cons])
        canon_backend = get_canon_backend(lowered_con_problem, self.canon_backend)
        # Form the constraints
        extractor = CoeffExtractor(inverse_data, canon_backend)
        params_to_P, params_to_c, flattened_variable = self.stuffed_objective(
            problem, extractor)
        ordered_cons = order_cone_constraints(cons)
        inverse_data.cons_id_map = {con.id: con.id for con in ordered_cons}
        self._cons_id_map = inverse_data.cons_id_map

        inverse_data.constraints = ordered_cons
        # Batch expressions together, then split apart.
        expr_list = [arg for c in ordered_cons for arg in c.args]
        params_to_problem_data = extractor.affine(expr_list)

        inverse_data.minimize = type(problem.objective) == Minimize
        variables = problem.variables()
        if _has_parametric_bounds(variables):
            lb_tensor = extract_bounds_tensor(
                variables, flattened_variable.size,
                inverse_data.param_to_size, inverse_data.param_id_map,
                canon_backend, which='lower')
            ub_tensor = extract_bounds_tensor(
                variables, flattened_variable.size,
                inverse_data.param_to_size, inverse_data.param_id_map,
                canon_backend, which='upper')
            lower_bounds = None  # will be computed from tensor
            upper_bounds = None
        else:
            lb_tensor = ub_tensor = None
            lower_bounds = extract_lower_bounds(variables, flattened_variable.size)
            upper_bounds = extract_upper_bounds(variables, flattened_variable.size)
        new_prob = ParamConeProg(
            params_to_c,
            flattened_variable,
            params_to_problem_data,
            variables,
            inverse_data.var_offsets,
            ordered_cons,
            problem.parameters(),
            inverse_data.param_id_map,
            P=params_to_P,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            lb_tensor=lb_tensor,
            ub_tensor=ub_tensor,
        )
        return new_prob, inverse_data

    def invert(self, solution, inverse_data):
        """Retrieves a solution to the original problem"""
        var_map = inverse_data.var_offsets
        con_map = inverse_data.cons_id_map
        # Flip sign of opt val if maximize.
        opt_val = solution.opt_val
        if solution.status not in s.ERROR and not inverse_data.minimize:
            opt_val = -solution.opt_val

        # Remap dual variables if dual exists (problem is convex).
        dual_vars = {}
        if solution.dual_vars is not None:
            for old_con, new_con in con_map.items():
                con_obj = inverse_data.id2cons[old_con]
                shape = con_obj.shape
                dual_value = solution.dual_vars.get(new_con)
                # TODO rationalize Exponential.
                if dual_value is None:
                    continue
                if shape == () or isinstance(con_obj, (ExpCone, SOC)) or \
                        (isinstance(con_obj, PSD) and con_obj.num_cones() > 1):
                    dual_vars[old_con] = dual_value
                else:
                    dual_vars[old_con] = np.reshape(dual_value, shape, order="F")

        primal_vars = {}
        if solution.status not in s.SOLUTION_PRESENT:
            return Solution(solution.status, opt_val, primal_vars, dual_vars, solution.attr)

        # Split vectorized variable into components.
        x_opt = list(solution.primal_vars.values())[0]
        for var_id, offset in var_map.items():
            shape = inverse_data.var_shapes[var_id]
            size = np.prod(shape, dtype=int)
            primal_vars[var_id] = np.reshape(x_opt[offset: offset + size], shape, order="F")

        return Solution(solution.status, opt_val, primal_vars, dual_vars,
                        solution.attr)
