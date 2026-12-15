import warnings

import numpy as np
import qdldl
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sparla
from scipy.sparse import csc_array

import cvxpy.settings as settings


def orth(V, tol=1e-12):
    """Return a matrix whose columns are an orthonormal basis for range(V)"""
    Q, R, p = la.qr(V, mode='economic', pivoting=True)
    # ^ V[:, p] == Q @ R.
    rank = np.count_nonzero(np.sum(np.abs(R) > tol, axis=1))
    Q = Q[:, :rank].reshape((V.shape[0], rank))  # ensure 2-dimensional
    return Q


def onb_for_orthogonal_complement(V):
    """
    Let U = the orthogonal complement of range(V).

    This function returns an array Q whose columns are
    an orthonormal basis for U. It requires that dim(U) > 0.
    """
    n = V.shape[0]
    Q1 = orth(V)
    rank = Q1.shape[1]
    assert n > rank
    if np.iscomplexobj(V):
        P = np.eye(n) - Q1 @ Q1.conj().T
    else:
        P = np.eye(n) - Q1 @ Q1.T
    Q2 = orth(P)
    return Q2


def is_diagonal(A):
    if sp.issparse(A):
        off_diagonal_elements = A - sp.diags_array(A.diagonal())
        off_diagonal_elements = off_diagonal_elements.toarray()
    elif isinstance(A, np.ndarray):
        off_diagonal_elements = A - np.diag(np.diag(A))
    else:
        raise ValueError("Unsupported matrix type.")

    return np.allclose(off_diagonal_elements, 0)


# Above this order the warning about the cost of the dense PSD check is emitted.
_PSTRF_WARN_ORDER = 5000

_PSTRF_FUNCTIONS = {
    np.float64: la.lapack.dpstrf,
    np.float32: la.lapack.spstrf,
    np.complex128: la.lapack.zpstrf,
    np.complex64: la.lapack.cpstrf,
}


def is_psd_within_tol(A, tol):
    """
    Return True if we can certify that A is PSD (up to tolerance "tol").

    First we check if A is PSD according to the Gershgorin Circle Theorem.

    If Gershgorin is inconclusive, then we use an iterative method (from ARPACK,
    as called through SciPy) to estimate extremal eigenvalues of certain shifted
    versions of A. The shifts are chosen so that the signs of those eigenvalues
    tell us the signs of the eigenvalues of A.

    If there are numerical issues then it's possible that this function returns
    False even when A is PSD. If you know that you're in that situation, then
    you should replace A by

        A = cvxpy.atoms.affine.wraps.psd_wrap(A).

    Parameters
    ----------
    A : Union[np.ndarray, sp.sparray]
        Symmetric (or Hermitian) NumPy ndarray or SciPy sparse array.

    tol : float
        Nonnegative. Something very small, like 1e-10.
    """

    if gershgorin_psd_check(A, tol):
        return True

    # For a Hermitian matrix, a diagonal entry is a coordinate Rayleigh quotient.
    if sp.issparse(A) and np.any(A.diagonal().real < -tol):
        return False

    if is_diagonal(A):
        if isinstance(A, csc_array):
            return np.all(A.data >= -tol)
        else:
            min_diag_entry = np.min(np.diag(A))
            return min_diag_entry >= -tol

    if isinstance(A, np.ndarray):
        # A dense matrix is certified with a pivoted Cholesky factorization, which reveals
        # the rank in one pass and costs O(n^3) with a small constant. The iterative solver
        # below needs an O(n^2) solve per iteration and can take thousands of iterations on
        # (nearly) singular matrices.
        if A.shape[0] >= _PSTRF_WARN_ORDER:
            warnings.warn(
                'Certifying a dense matrix of order 5000 or more as positive semidefinite is '
                'slow. If you know that the matrix is PSD, wrap it with cvxpy.psd_wrap to skip '
                'the check; see the psd_wrap documentation.',
                stacklevel=2,
            )
        pstrf = _PSTRF_FUNCTIONS.get(A.dtype.type)
        if pstrf is None:
            return bool(np.all(np.linalg.eigvalsh(A) >= -tol))
        try:
            _, _, _, info = pstrf(A)
        except (np.linalg.LinAlgError, ValueError):
            info = 1
        if info == 0:
            return True
        # A singular PSD matrix also stops the factorization with a non-positive pivot, so
        # fall back to an exact eigenvalue check rather than rejecting it.
        return bool(np.all(np.linalg.eigvalsh(A) >= -tol))

    # A diagonal entry A[i, i] = e_i^H A e_i is an upper bound on the smallest
    # eigenvalue of A, so a diagonal entry below -tol certifies that A is not PSD
    # without an eigensolve.
    if np.min(A.diagonal().real) < -tol:
        return False

    def _raise_arpack_no_convergence(e):
        message = """
        CVXPY note: This failure was encountered while trying to certify
        that a matrix is positive semi-definite (see [1] for a definition).
        In rare cases, this method fails for numerical reasons even when the matrix is
        positive semi-definite. If you know that you're in that situation, you can
        replace the matrix A by cvxpy.psd_wrap(A).

        [1] https://en.wikipedia.org/wiki/Definite_matrix
        """

        error_with_note = f"{str(e)}\n\n{message}"
        raise sparla.ArpackNoConvergence(error_with_note, e.eigenvalues, e.eigenvectors)

    def ritz_certifies_not_psd(vectors):
        # For any nonzero v, the Ritz value v^H A v / v^H v is an upper bound on
        # the smallest eigenvalue of A. A Ritz value below -tol therefore
        # certifies that A is not PSD even if v is a poor eigenvector. The margin
        # is a conservative allowance for rounding error in computing v^H A v, so
        # quotients only marginally below -tol are not treated as witnesses.
        if vectors is None:
            return False
        vectors = np.asarray(vectors)
        if vectors.ndim == 1:
            vectors = vectors.reshape(-1, 1)
        if vectors.ndim != 2 or vectors.shape[0] != A.shape[0]:
            return False
        n = A.shape[0]
        abs_A = abs(A)
        for v in vectors.T:
            if not np.all(np.isfinite(v)):
                continue
            norm_sq = np.vdot(v, v).real
            if norm_sq == 0:
                continue
            ritz = np.vdot(v, A @ v).real / norm_sq
            eps = np.finfo(np.asarray(ritz).dtype).eps
            margin = 2 * n * eps * np.vdot(np.abs(v), abs_A @ np.abs(v)).real / norm_sq
            if ritz < -tol - margin:
                return True
        return False

    def SA_eigsh(sigma=None):
        """Return (eigenvalues, eigenvectors), or None if A is certified not PSD."""

        # Check for default_rng in np.random module (new API)
        if hasattr(np.random, 'default_rng'):
            g = np.random.default_rng(123)
        else:  # fallback to legacy RandomState
            g = np.random.RandomState(123)

        n = A.shape[0]
        v0 = g.normal(loc=0.0, scale=1.0, size=n)

        # With sigma, the returned eigenvalue w[i] is the one where
        # 1/(w[i] - sigma) is minimized.
        #
        # If A - sigma*I is PSD, then w[i] should be equal to the largest
        # eigenvalue of A.
        #
        # If A - sigma*I is not PSD, then w[i] should be the largest eigenvalue
        # of A where w[i] - sigma < 0.
        #
        # We should only call this function with sigma < 0. In this case, if
        # A - sigma*I is not PSD then A is not PSD, and w[i] < -abs(sigma) is
        # a negative eigenvalue of A. If A - sigma*I is PSD, then we obviously
        # have that the smallest eigenvalue of A is >= sigma.
        kwargs = {'k': 1, 'which': 'SA', 'v0': v0, 'return_eigenvectors': True}
        if sigma is not None:
            kwargs['sigma'] = sigma
        try:
            return sparla.eigsh(A, **kwargs)
        except sparla.ArpackNoConvergence as e:
            # Even without convergence, a partial Ritz vector may prove that A
            # is not PSD. Otherwise this is a numerical issue and we can't
            # certify that A is PSD.
            if ritz_certifies_not_psd(e.eigenvectors):
                return None
            _raise_arpack_no_convergence(e)

    result = SA_eigsh(-tol)  # might return np.NaN, or raise exception
    if result is None:
        return False
    ev, evec = result

    if np.isnan(ev).any():
        # will be NaN if A has an eigenvalue which is exactly -tol
        # (We might also hit this code block for other reasons.)
        temp = tol - np.finfo(A.dtype).eps
        result = SA_eigsh(-temp)
        if result is None:
            return False
        ev, evec = result

    # ARPACK can report convergence in shift-invert mode even when the returned
    # eigenpair is too inaccurate to decide whether the eigenvalue is below
    # -tol. In that case, retry without shift-invert. The residual bounds the
    # distance from the approximate eigenvalue to some exact eigenvalue of A.
    def eigenpair_is_accurate():
        eigval = ev[0]
        eigvec = evec[:, 0]
        residual = np.linalg.norm(A @ eigvec - eigval * eigvec)
        matrix_norm = sparla.norm(A, ord=np.inf)
        eps = np.finfo(np.asarray(eigval).real.dtype).eps
        residual_tol = np.sqrt(eps) * max(matrix_norm, 1.0)
        return (
            np.isfinite(residual)
            and residual <= residual_tol
            and residual <= abs(eigval + tol)
        )

    if not eigenpair_is_accurate():
        if ritz_certifies_not_psd(evec):
            return False
        result = SA_eigsh()
        if result is None:
            return False
        ev, evec = result
        if not eigenpair_is_accurate():
            if ritz_certifies_not_psd(evec):
                return False
            error = sparla.ArpackNoConvergence(
                "ARPACK returned an inaccurate eigenpair.", ev, evec
            )
            _raise_arpack_no_convergence(error)

    return np.all(ev >= -tol)


def gershgorin_psd_check(A, tol):
    """
    Use the Gershgorin Circle Theorem

        https://en.wikipedia.org/wiki/Gershgorin_circle_theorem

    As a sufficient condition for A being PSD with tolerance "tol".

    The computational complexity of this function is O(nnz(A)).

    Parameters
    ----------
    A : Union[np.ndarray, sp.sparray]
        Symmetric (or Hermitian) NumPy ndarray or SciPy sparse array.

    tol : float
        Nonnegative. Something very small, like 1e-10.

    Returns
    -------
    True if A is PSD according to the Gershgorin Circle Theorem.
    Otherwise, return False.
    """
    if sp.issparse(A):
        diag = A.diagonal()
        if np.any(diag < -tol):
            return False
        A_shift = A - sp.diags_array(diag)
        A_shift = np.abs(A_shift)
        radii = np.array(A_shift.sum(axis=0)).ravel()
        return np.all(diag - radii >= -tol)
    elif isinstance(A, np.ndarray):
        diag = np.diag(A)
        if np.any(diag < -tol):
            return False
        A_shift = A - np.diag(diag)
        A_shift = np.abs(A_shift)
        radii = A_shift.sum(axis=0)
        return np.all(diag - radii >= -tol)
    else:
        raise ValueError()


class SparseCholeskyMessages:

    ASYMMETRIC = 'Input matrix is not symmetric to within provided tolerance.'
    INDEFINITE = 'Input matrix is neither positive nor negative definite.'
    FACTORIZATION_FAILED = 'Cholesky factorization failed.'
    NOT_CONST = 'The only allowed Expression inputs are Constant objects.'
    NOT_SPARSE = 'Non-Expression inputs must be SciPy sparse matrices.'
    NOT_REAL = 'Input matrix must be real.'


def _symmetric_triangle(P, lower: bool):
    """Copy the referenced triangle of ``P`` into a full symmetric matrix."""
    A = np.asarray(P)
    if lower:
        tri = np.tril(A)
        return tri + np.conjugate(np.tril(tri, -1)).T
    tri = np.triu(A)
    return tri + np.conjugate(np.triu(tri, 1)).T


def _factors_match(sym, diag_vals, lu) -> bool:
    """Whether ``lu @ diag(diag_vals) @ lu.H`` reproduces ``sym``."""
    recon = (lu * diag_vals) @ (lu.conj().T if np.iscomplexobj(lu) else lu.T)
    diff = np.linalg.norm(recon - sym)
    scale = np.linalg.norm(sym)
    return diff <= 1e-8 * max(scale, 1.0)


def dense_ldl_decomp(P, lower: bool = True, check_finite: bool = True):
    """Bunch-Kaufman LDL of a dense symmetric matrix, with 2x2 blocks resolved.

    Returns ``(diag_vals, lu)`` such that ``P = lu @ diag(diag_vals) @ lu.T``,
    where ``lu`` is the row-permuted (unit) triangular factor returned by
    ``scipy.linalg.ldl`` and any 2x2 blocks in ``D`` have been diagonalized
    via ``eigh`` (with the corresponding pair of columns of ``lu`` rotated
    to absorb the block's eigenvectors).  Used as a shared building block
    by :func:`sparse_cholesky` (when its QDLDL path fails) and
    :func:`cvxpy.atoms.quad_form.decomp_quad`.

    LAPACK's blocked Bunch-Kaufman (``?LASYF``) can return a stale nonzero
    pivot for a singular matrix once the order exceeds the panel size
    (65 with the usual block size of 64). ``scipy.linalg.ldl`` only rejects
    ``info < 0``, so those factors do not reconstruct ``P``. When that
    happens this falls back to ``numpy.linalg.eigh``, which still provides
    ``P = lu @ diag(diag_vals) @ lu.T``.
    """
    lu, d, _perm = la.ldl(P, lower=lower, check_finite=check_finite)
    sub_diag = np.diag(d, -1)
    block_starts = np.nonzero(sub_diag)[0]
    diag_vals = np.real(np.diag(d)).copy()
    if block_starts.size:
        bs = block_starts
        idx = bs[:, None] + np.arange(2)[None, :]
        blocks = d[idx[:, :, None], idx[:, None, :]]
        eigvals, eigvecs = np.linalg.eigh(blocks)
        diag_vals[bs] = eigvals[:, 0]
        diag_vals[bs + 1] = eigvals[:, 1]
        lu_i = lu[:, bs].copy()
        lu_ip1 = lu[:, bs + 1].copy()
        lu[:, bs] = lu_i * eigvecs[:, 0, 0] + lu_ip1 * eigvecs[:, 1, 0]
        lu[:, bs + 1] = lu_i * eigvecs[:, 0, 1] + lu_ip1 * eigvecs[:, 1, 1]
    sym = _symmetric_triangle(P, lower)
    if not _factors_match(sym, diag_vals, lu):
        diag_vals, lu = np.linalg.eigh(sym)
        diag_vals = np.real(diag_vals)
    return diag_vals, lu


def _dense_ldl_factor(A, tol):
    """Fallback factor via dense pivoted LDL (Bunch-Kaufman, ``scipy.linalg.ldl``).

    Used when QDLDL cannot factor the matrix — either because it throws
    "not quasi-definite" (singular leading minors), or because it returns
    near-zero pivots paired with huge L entries whose dropped contribution
    is non-negligible.  Returns ``(sign, L, p)`` matching the
    ``sparse_cholesky`` contract.
    """
    A_dense = A.toarray() if sp.issparse(A) else np.asarray(A)
    n = A_dense.shape[0]
    diag_vals, lu = dense_ldl_decomp(A_dense, lower=True, check_finite=False)
    scale = np.max(np.abs(diag_vals)) if diag_vals.size else 0.0
    if scale == 0:
        return 1.0, sp.csr_array((n, 0)), np.arange(n)
    d_rel = diag_vals / scale
    pos = d_rel > tol
    neg = d_rel < -tol
    if pos.any() and neg.any():
        raise ValueError(SparseCholeskyMessages.INDEFINITE)
    if pos.any():
        sign = 1.0
        L = lu[:, pos] * np.sqrt(diag_vals[pos])
    else:
        sign = -1.0
        L = lu[:, neg] * np.sqrt(-diag_vals[neg])
    return sign, sp.csr_array(L), np.arange(n)


def _qdldl_residual_norm(A, sign, L, p):
    """Frobenius norm of (sign * A - L[p, :] @ L[p, :].T), used to validate
    QDLDL's factorization when zero-pivot columns were dropped."""
    Lp = L[p, :]
    resid = sign * A - (Lp @ Lp.T)
    if sp.issparse(resid):
        resid = resid.toarray()
    return np.linalg.norm(resid)


def sparse_cholesky(A, sym_tol=settings.CHOL_SYM_TOL, assume_psd=False):
    """
    The input matrix A must be real and symmetric. If A is positive (semi)definite
    then QDLDL will be used to compute its sparse LDL factorization with fill-reducing
    ordering, which is then converted to Cholesky form with zero-pivot columns dropped.
    If A is negative (semi)definite, then the analogous operation will be applied to -A.

    If factorization succeeds, then we return (sign, L, p) where sign is +1.0
    for positive (semi)definite or -1.0 for negative (semi)definite, L is an
    n-by-k matrix in CSR-format (where k = rank(A)), and p is a permutation
    vector so that (L[p, :]) @ (L[p, :]).T == sign * A within numerical precision.

    We raise a ValueError if QDLDL's factorization reveals indefiniteness or if
    we certify indefiniteness before calling QDLDL. While checking for
    indefiniteness, we also check that
     ||A - A'||_Fro / sqrt(n) <= sym_tol, where n is the order of the matrix.

    QDLDL is designed for quasi-definite matrices; on rank-deficient PSD/NSD
    inputs it can either throw "not quasi-definite" or silently return tiny
    pivots paired with huge L entries whose contribution to ``L D L.T`` is
    non-negligible.  Both modes trigger a fallback to a dense pivoted LDL
    (``scipy.linalg.ldl``) factorization.
    """
    import cvxpy.expressions.cvxtypes as cvxtypes

    if isinstance(A, cvxtypes.expression()):
        if not isinstance(A, cvxtypes.constant()):
            raise ValueError(SparseCholeskyMessages.NOT_CONST)
        A = A.value

    if not sp.issparse(A):
        raise ValueError(SparseCholeskyMessages.NOT_SPARSE)
    if np.iscomplexobj(A):
        raise ValueError(SparseCholeskyMessages.NOT_REAL)

    if not assume_psd:
        # check that we're symmetric
        symdiff = A - A.T
        sz = symdiff.data.size
        if sz > 0 and la.norm(symdiff.data) > sym_tol * (sz**0.5):
            raise ValueError(SparseCholeskyMessages.ASYMMETRIC)
        # check a necessary condition for positive/negative semidefiniteness.
        d = A.diagonal()
        maybe_psd = np.all(d >= 0)
        maybe_nsd = np.all(d <= 0)
        if not (maybe_psd or maybe_nsd):
            raise ValueError(SparseCholeskyMessages.INDEFINITE)

    n = A.shape[0]

    # QDLDL cannot handle rows/columns that are entirely zero (it fails with
    # "Matrix not properly upper-triangular"). Detect zero-diagonal entries
    # and reduce to the nonzero submatrix. For a PSD/NSD matrix, zero diagonal
    # implies all-zero row/column; we validate this before reducing.
    diag = A.diagonal()
    nonzero_idx = np.flatnonzero(diag)
    if nonzero_idx.size == 0:
        # All-zero matrix: return n-by-0 factor.
        return 1.0, sp.csr_array((n, 0)), np.arange(n)
    if nonzero_idx.size < n:
        # Validate that zero-diagonal rows are truly all-zero. If not, the
        # matrix is indefinite (e.g. [[1, 2], [2, 0]]).
        zero_idx = np.setdiff1d(np.arange(n), nonzero_idx)
        if A[zero_idx, :].nnz > 0:
            raise ValueError(SparseCholeskyMessages.INDEFINITE)
        # Reduce to the nonzero submatrix, factorize, then expand back.
        A_sub = A[np.ix_(nonzero_idx, nonzero_idx)]
        sign, L_sub, p_sub = sparse_cholesky(A_sub, sym_tol, assume_psd=True)
        # Expand L_sub back to L (n-by-k) by inserting zero rows.
        k = L_sub.shape[1]
        L_expanded = sp.lil_array((n, k))
        L_expanded[nonzero_idx, :] = L_sub[p_sub, :]
        L_expanded = sp.csr_array(L_expanded)
        return sign, L_expanded, np.arange(n)

    # QDLDL expects upper triangular CSC format
    A_upper = sp.csc_array(sp.triu(A, format='csc'))

    tol = settings.CHOL_ZERO_PIVOT_TOL

    try:
        solver = qdldl.Solver(A_upper, upper=True)
        L_unit, D, p = solver.factors()
    except RuntimeError:
        # QDLDL refused to factorize (typically "not quasi-definite" on
        # rank-deficient PSD/NSD inputs, or AMD / elimination-tree
        # failures).  Fall back to dense pivoted LDL.
        return _dense_ldl_factor(A, tol)

    # QDLDL returns: A[p,:][:,p] = (I + L) @ diag(D) @ (I + L).T
    # Determine sign from D: all D >= 0 means PSD, all D <= 0 means NSD.
    scale = np.max(np.abs(D))
    if scale == 0:
        # All pivots are zero — zero matrix.
        return 1.0, sp.csr_array((n, 0)), np.arange(n)

    is_psd = np.all(D >= -tol * scale)
    is_nsd = np.all(D <= tol * scale)
    if not (is_psd or is_nsd):
        raise ValueError(SparseCholeskyMessages.INDEFINITE)

    sign = 1.0 if is_psd else -1.0

    # Build L_chol = (I + L_unit) @ diag(sqrt(|D|)), keeping only columns
    # where |D| is significantly nonzero to get an n-by-rank(A) factor.
    abs_D = np.abs(D)
    mask = abs_D > tol * scale
    sqrt_D_vals = np.sqrt(np.maximum(abs_D[mask], 0))
    I_plus_L = sp.eye_array(n, format='csr') + sp.csr_array(L_unit)
    L_chol = I_plus_L[:, mask] @ sp.diags_array(sqrt_D_vals, format='csr')
    L_chol = sp.csr_array(L_chol)

    # QDLDL's permutation p satisfies A[p,:][:,p] = L_full @ L_full.T.
    # The caller expects L_out[p_out, :] @ L_out[p_out, :].T == sign * A,
    # so we need p_out = argsort(p) (the inverse permutation).
    p_inv = np.argsort(p)

    # If we dropped any columns (rank-deficient case), QDLDL may have
    # paired tiny pivots with huge L entries whose D[j]*L[:,j]L[:,j].T
    # contribution is non-negligible; the masked product then differs
    # from sign*A by O(1).  Validate, and fall back to dense LDL if so.
    if not mask.all():
        A_norm = la.norm(A.data) if A.nnz else 0.0
        residual_tol = np.sqrt(tol) * (A_norm + 1.0)
        if _qdldl_residual_norm(A, sign, L_chol, p_inv) > residual_tol:
            return _dense_ldl_factor(A, tol)

    return sign, L_chol, p_inv
