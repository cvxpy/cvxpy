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
import numpy as np
import pytest
import scipy.sparse as sp

import cvxpy as cp
import cvxpy.settings as s
from cvxpy.cvxcore.python.canonInterface import reduce_problem_data_tensor
from cvxpy.reductions.dcp2cone.cone_matrix_stuffing import ParamConeProg
from cvxpy.reductions.parameter_maps import (
    AffineSparseMatrix,
    ParameterMaps,
    StuffedTensor,
)
from cvxpy.reductions.parameter_transforms import pack_param_vec
from cvxpy.reductions.solvers.defines import INSTALLED_SOLVERS

# Interfaces whose apply() evaluates parameter maps.
CONVERTED = [cp.CLARABEL, cp.SCS, cp.COSMO, cp.DIFFCP]
# The name each interface gives the linear objective term.
OBJECTIVE_KEY = {cp.CLARABEL: 'q', cp.COSMO: 'q', cp.SCS: 'c', cp.DIFFCP: 'c'}
# Interfaces that take a quadratic objective, and so have a ``P`` input.
QUADRATIC = [cp.CLARABEL, cp.SCS, cp.COSMO]


def _require(solver: str) -> None:
    if solver not in INSTALLED_SOLVERS:
        pytest.skip(f"{solver} is not installed.")


def _dense(value) -> np.ndarray:
    return value.toarray() if sp.issparse(value) else np.asarray(value)


def _compile(problem: cp.Problem, solver: str):
    """Compile ``problem``; return its data, program, maps and evaluated inputs."""
    data, chain, inverse_data = problem.get_problem_data(solver)
    param_prog = data[s.PARAM_PROB]
    maps = chain.solver.cached_parameter_maps(param_prog)
    values = maps.evaluate(param_prog.param_vec())
    return data, inverse_data, param_prog, maps, values


def _lp() -> cp.Problem:
    """An LP with parameters in the objective, the matrix and the offset."""
    rng = np.random.default_rng(0)
    x = cp.Variable(3)
    A = cp.Parameter((2, 3), value=rng.standard_normal((2, 3)))
    b = cp.Parameter(2, value=rng.standard_normal(2))
    c = cp.Parameter(3, value=rng.standard_normal(3))
    return cp.Problem(cp.Minimize(c @ x + cp.norm(x, 1) + 2),
                      [A @ x <= b, x >= -1, cp.sum(x) == b[0]])


def _qp() -> cp.Problem:
    """A QP whose quadratic term is scaled by a parameter."""
    x = cp.Variable(3)
    w = cp.Parameter(3, nonneg=True, value=np.array([1.0, 2.0, 0.5]))
    p = cp.Parameter(3, value=np.array([1.0, -2.0, 0.3]))
    return cp.Problem(cp.Minimize(cp.sum_squares(cp.multiply(w, x)) + p @ x
                                  + cp.square(x[0] + x[1])),
                      [x >= -1, cp.sum(x) == 1])


def _socp() -> cp.Problem:
    """A second-order cone program with a parametric cone argument."""
    x, t = cp.Variable(3), cp.Variable()
    F = cp.Parameter((3, 3), value=np.arange(9.0).reshape(3, 3) / 4 + np.eye(3))
    g = cp.Parameter(3, value=np.array([0.5, -1.0, 2.0]))
    return cp.Problem(cp.Minimize(t), [cp.SOC(t, F @ x + g), cp.sum(x) == 1, x <= 2])


PROBLEMS = {'lp': (_lp, CONVERTED), 'qp': (_qp, QUADRATIC), 'socp': (_socp, CONVERTED)}
CASES = [(name, solver) for name, (_, solvers) in PROBLEMS.items() for solver in solvers]


@pytest.mark.parametrize("name, solver", CASES)
def test_inputs_match_apply_parameters(name: str, solver: str) -> None:
    """The evaluated maps are the data the interface used to build.

    Compiles a parametrized LP, QP and SOCP for each converted interface and
    evaluates the interface's parameter maps at the current parameter values.
    ``ParamConeProg.apply_parameters``, which the converted interfaces no
    longer call, gives an independent reference: the maps must reproduce its
    objective, offset, and (negated) constraint matrix and right-hand side,
    and the upper triangle of its ``P``. The same values must be what
    ``apply`` stored in the problem data and the inverse data.
    """
    _require(solver)
    problem = PROBLEMS[name][0]()
    data, inverse_data, param_prog, maps, values = _compile(problem, solver)

    if param_prog.has_quad_obj:
        P, c, d, A, b = param_prog.apply_parameters(quad_obj=True)
    else:
        P, (c, d, A, b) = None, param_prog.apply_parameters()
    reference = {OBJECTIVE_KEY[solver]: c, 'd': np.atleast_1d(d),
                 'A': -_dense(A), 'b': np.asarray(b)}
    if P is not None:
        reference['P'] = np.triu(_dense(P))
    elif solver in (cp.CLARABEL, cp.COSMO):
        # Clarabel always takes a P.
        reference['P'] = np.zeros((c.size, c.size))

    assert set(values) == set(reference)
    for key, expected in reference.items():
        np.testing.assert_allclose(_dense(values[key]), expected, atol=1e-10, err_msg=key)

    data_keys = problem._cache.solving_chain.solver.PARAMETER_MAPS_DATA_KEYS
    for key, data_key in data_keys.items():
        if key == 'P' and not param_prog.has_quad_obj:
            # Clarabel's maps always have a P, but the data only if quadratic.
            assert s.P not in data
        elif key in values:
            np.testing.assert_array_equal(_dense(data[data_key]), _dense(values[key]))
    assert inverse_data[-1][s.OFFSET] == values['d'][0]


@pytest.mark.parametrize("solver", CONVERTED)
def test_re_solve_with_new_parameter_values(solver: str) -> None:
    """A DPP re-solve evaluates the cached maps at the new values.

    Solves a small parametrized QP (an LP for DIFFCP, which has no quadratic
    objective), changes the parameter, and solves again. The second solve
    must reuse the compiled program and the very same ``ParameterMaps``
    object, and must return the solution for the new value, which is known
    in closed form: the projection of ``p`` onto the nonnegative orthant, or
    for the LP the lower bound ``p``.
    """
    _require(solver)
    x = cp.Variable(2)
    p = cp.Parameter(2, value=np.ones(2))
    objective = cp.sum(x) if solver == cp.DIFFCP else cp.sum_squares(x - p)
    constraints = [x >= p] if solver == cp.DIFFCP else [x >= 0]
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=solver)
    np.testing.assert_allclose(x.value, [1.0, 1.0], atol=1e-3)

    param_prog = problem._cache.param_prog
    interface = type(problem._cache.solving_chain.solver)
    maps = param_prog._parameter_maps_cache[interface]
    assert isinstance(maps, ParameterMaps)

    p.value = np.array([2.0, -1.0])
    problem.solve(solver=solver)
    assert problem._cache.param_prog is param_prog
    assert param_prog._parameter_maps_cache[interface] is maps
    expected = [2.0, -1.0] if solver == cp.DIFFCP else [2.0, 0.0]
    np.testing.assert_allclose(x.value, expected, atol=1e-3)


def test_structure_is_value_independent() -> None:
    """A parametric entry stays structural when its value is zero.

    The constraint ``p * x[0] + x[1] >= 1`` has a matrix entry that is zero
    for ``p = 0``. The evaluated ``A`` must still store it (four entries in
    total with the bound ``x >= 0``), so that the structure is the same for
    every parameter value. Only ``A`` depends on ``p``, so it must be the
    only input whose map has a nonzero matrix.
    """
    _require(cp.CLARABEL)
    x = cp.Variable(2)
    p = cp.Parameter(value=0.0)
    problem = cp.Problem(cp.Minimize(cp.sum(x)), [p * x[0] + x[1] >= 1, x >= 0])
    _, _, _, maps, values = _compile(problem, cp.CLARABEL)
    assert values['A'].nnz == 4
    assert {name for name, (M, _) in maps.maps.items() if M.nnz} == {'A'}
    structure = maps.structures['A']
    assert structure.format == 'csc'
    assert structure.shape == (3, 2)


def test_unset_parameters_evaluate_to_nan() -> None:
    """Data can be compiled before parameter values are assigned.

    Compiles a problem whose objective parameter has no value. As with
    ``apply_parameters``, the inputs that depend on the parameter are NaN
    and the others are unaffected.
    """
    _require(cp.SCS)
    x = cp.Variable(2)
    p = cp.Parameter(2)
    problem = cp.Problem(cp.Minimize(p @ x), [x >= 0, cp.sum(x) == 1])
    data, _, _, _, _ = _compile(problem, cp.SCS)
    assert np.all(np.isnan(data[s.C]))
    assert not np.any(np.isnan(data[s.B]))
    assert not np.any(np.isnan(data[s.A].data))


def test_param_jacobian_is_map_transpose() -> None:
    """``apply_param_jac`` agrees with the transposed parameter maps.

    For a parametrized LP compiled for DIFFCP, random perturbations of ``c``,
    of the stored values of ``A``, and of ``b`` are pulled back to the
    parameters in two ways: by multiplying with the transposes of the map
    matrices, and by ``ParamConeProg.apply_param_jac``, which differentiation
    through the solve uses. Both must give the same gradient for every
    parameter. This also checks that the maps' structure of ``A`` covers
    every entry a parameter can change.
    """
    _require(cp.DIFFCP)
    rng = np.random.default_rng(2)
    problem = _lp()
    _, _, param_prog, maps, values = _compile(problem, cp.DIFFCP)
    dc = rng.standard_normal(values['c'].size)
    db = rng.standard_normal(values['b'].size)
    structure = maps.structures['A']
    dA_vals = rng.standard_normal(structure.indices.size)
    grad = maps.maps['c'][0].T @ dc + maps.maps['A'][0].T @ dA_vals + maps.maps['b'][0].T @ db
    # The interface's ``A`` is the negated stuffed matrix, as in Problem.backward.
    expected = param_prog.apply_param_jac(dc, -structure.assemble(dA_vals), db)
    for param in param_prog.parameters:
        col = param_prog.param_id_to_col[param.id]
        np.testing.assert_allclose(grad[col:col + param.size],
                                   np.ravel(expected[param.id], order='F'), atol=1e-12)


def test_reduced_matrix_cache_is_filled() -> None:
    """Building the maps fills the ``reduced_A``/``reduced_P`` caches.

    Converted interfaces do not call ``apply_parameters``, which used to
    fill these caches, yet code outside CVXPY still reads them. After
    compiling a QP for a converted interface, both caches must hold exactly
    what ``ReducedMat.cache`` computes on a fresh program with the same
    tensors.
    """
    _require(cp.CLARABEL)
    _, _, param_prog, _, _ = _compile(_qp(), cp.CLARABEL)
    fresh = ParamConeProg(param_prog.q, param_prog.x, param_prog.A, param_prog.variables,
                          param_prog.var_id_to_col, param_prog.constraints,
                          param_prog.parameters, param_prog.param_id_to_col, P=param_prog.P)
    fresh.reduced_A.cache()
    fresh.reduced_P.cache()
    for name in ('reduced_A', 'reduced_P'):
        filled, expected = getattr(param_prog, name), getattr(fresh, name)
        assert filled.reduced_mat is not None
        np.testing.assert_array_equal(filled.reduced_mat.toarray(),
                                      expected.reduced_mat.toarray())
        for got, want in zip(filled.problem_data_index, expected.problem_data_index):
            np.testing.assert_array_equal(got, want)


def test_program_without_tensors_keeps_legacy_apply() -> None:
    """A program that re-extracts its matrices has no parameter maps.

    With ``canon_backend='DIFFENGINE'`` the compiled program is not a
    ``ParamConeProg`` and has no parameter tensors. A converted interface
    must report ``NotImplemented`` for it and fall back to
    ``apply_parameters``, so the problem still solves and re-solves to the
    known solution ``x = max(p, 0)``.
    """
    _require(cp.CLARABEL)
    x = cp.Variable(2)
    p = cp.Parameter(2, value=np.array([1.0, -2.0]))
    problem = cp.Problem(cp.Minimize(cp.sum_squares(x - p)), [x >= 0])
    data, chain, _ = problem.get_problem_data(
        cp.CLARABEL, canon_backend=s.DIFFENGINE_CANON_BACKEND)
    param_prog = data[s.PARAM_PROB]
    assert not isinstance(param_prog, ParamConeProg)
    assert chain.solver.cached_parameter_maps(param_prog) is NotImplemented

    problem.solve(solver=cp.CLARABEL, canon_backend=s.DIFFENGINE_CANON_BACKEND)
    np.testing.assert_allclose(x.value, [1.0, 0.0], atol=1e-6)
    p.value = np.array([-1.0, 3.0])
    problem.solve(solver=cp.CLARABEL, canon_backend=s.DIFFENGINE_CANON_BACKEND)
    np.testing.assert_allclose(x.value, [0.0, 3.0], atol=1e-6)


def test_unconverted_interface_reports_not_implemented() -> None:
    """An interface without parameter maps keeps its own ``apply``.

    HIGHS does not override ``get_parameter_maps``. Its cached maps must be
    the ``NotImplemented`` sentinel, stored on the compiled program so the
    query is not repeated on a re-solve.
    """
    _require(cp.HIGHS)
    x = cp.Variable(2)
    p = cp.Parameter(2, value=np.array([1.0, -2.0]))
    problem = cp.Problem(cp.Minimize(cp.sum(x)), [x >= p])
    data, chain, _ = problem.get_problem_data(cp.HIGHS)
    param_prog = data[s.PARAM_PROB]
    assert chain.solver.cached_parameter_maps(param_prog) is NotImplemented
    assert param_prog._parameter_maps_cache[type(chain.solver)] is NotImplemented


def test_pack_param_vec() -> None:
    """``pack_param_vec`` places each value at its column, in Fortran order.

    Packs a matrix, a SciPy sparse matrix and a scalar at shuffled column
    offsets and compares with the vector written out by hand. A missing
    value must raise ``ValueError``.
    """
    values = {1: np.array([[1.0, 2.0], [3.0, 4.0]]),
              2: sp.csc_array(np.array([[0.0, 5.0]])),
              3: 6.0}
    cols, sizes = {1: 3, 2: 0, 3: 2}, {1: 4, 2: 2, 3: 1}
    np.testing.assert_array_equal(pack_param_vec(values, cols, sizes, 7),
                                  [0.0, 5.0, 6.0, 1.0, 3.0, 2.0, 4.0])
    values[3] = None
    with pytest.raises(ValueError, match="Parameter 3 has no value"):
        pack_param_vec(values, cols, sizes, 7)


def test_to_structure_orders_entries_and_rejects_duplicates() -> None:
    """``to_structure`` orders the entries for the requested format.

    A 2 x 3 matrix is given by three COO entries in neither CSC nor CSR
    order, each with a constant value and its own parameter. Assembling the
    values from the returned structure must reproduce the matrix in both
    formats, and row ``k`` of the returned map must belong to stored entry
    ``k``. Two entries at the same position must raise ``ValueError``.
    """
    rows, cols, const = [1, 0, 0], [2, 0, 2], np.array([10.0, 20.0, 30.0])
    mat = AffineSparseMatrix((2, 3), rows, cols, sp.eye_array(3, format='csr'), const)
    dense = np.zeros((2, 3))
    dense[rows, cols] = const
    for fmt in ('csc', 'csr'):
        structure, M, v = mat.to_structure(fmt)
        assembled = structure.assemble(v)
        assert assembled.format == fmt
        np.testing.assert_array_equal(assembled.toarray(), dense)
        # Entry k depends on the parameter whose constant it carries.
        np.testing.assert_array_equal(M.toarray() @ const, v)

    duplicate = AffineSparseMatrix((2, 2), [1, 1], [0, 0], sp.csr_array((2, 1)), [1.0, 2.0])
    with pytest.raises(ValueError, match="duplicate"):
        duplicate.to_structure()


def test_stuffed_tensor_matches_legacy_reduction() -> None:
    """``StuffedTensor`` keeps the rows ``reduce_problem_data_tensor`` keeps.

    The tensor of a 3 x 2 matrix with offset has explicit zeros, duplicates
    that cancel, and empty rows. Both reductions drop stored zeros before
    summing duplicates, so cancelled entries remain as explicit zeros in
    both. The nonzero rows, the per-column counts and the reduced matrix
    must all agree.
    """
    n_var, n_constr, n_cols = 2, 3, 2
    rows = [0, 0, 1, 4, 4, 5, 7]
    cols = [0, 1, 0, 1, 1, 0, 1]
    data = [1.0, 0.0, 2.0, 1.0, -1.0, 3.0, 4.0]
    tensor = sp.csc_array((data, (rows, cols)), shape=((n_var + 1) * n_constr, n_cols))
    new = StuffedTensor(tensor)
    legacy, indices, indptr, _ = reduce_problem_data_tensor(tensor.copy(), n_var)
    np.testing.assert_array_equal(new.nonzero_rows % n_constr, indices)
    np.testing.assert_array_equal(
        np.bincount(new.nonzero_rows // n_constr, minlength=n_var + 1), np.diff(indptr))
    np.testing.assert_array_equal(new.reduced.toarray(), legacy.toarray())
    assert new.reduced.nnz == sp.csr_array(legacy).nnz
