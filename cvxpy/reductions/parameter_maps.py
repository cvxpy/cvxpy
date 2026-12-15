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

Affine maps from the compiled parameter vector to solver inputs.

A DPP problem compiles to a program whose data is affine in its parameters.
A parameter map expresses one solver input this way: a sparse matrix ``M``
and a constant vector ``v`` such that ``M @ param_vec + v`` is that input,
in the solver's own format. For a sparse matrix input the map produces the
stored values, and a :class:`MatrixStructure` gives their positions.

``param_vec`` packs the values of the compiled program's parameters (see
:func:`~cvxpy.reductions.parameter_transforms.pack_param_vec`). These are
the parameters left after the reductions have run, so they differ from the
problem's own parameters wherever a reduction declares parameter transforms
(:mod:`cvxpy.reductions.parameter_transforms`): the transforms turn
parameters into other parameters, and the maps here turn the result into
solver inputs.

This module holds the data types and the linear-algebra plumbing that the
solver interfaces use to build their maps. It depends on NumPy/SciPy only.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

# A SciPy sparse matrix or array, in any format.
SparseMatrix = sp.sparray | sp.spmatrix


@dataclass
class MatrixStructure:
    """Sparsity structure of a sparse solver input.

    The input's affine map produces its stored values in this order.
    """
    format: Literal["csc", "csr"]
    shape: tuple[int, int]
    indices: np.ndarray
    indptr: np.ndarray

    def assemble(self, data: np.ndarray) -> sp.csc_array | sp.csr_array:
        cls = sp.csc_array if self.format == "csc" else sp.csr_array
        return cls((data, self.indices, self.indptr), shape=self.shape)


def _scale_csr_rows(M: SparseMatrix, s: np.ndarray) -> sp.csr_array:
    """``diag(s) @ M`` for a CSR matrix, without a sparse product."""
    M = sp.csr_array(M, copy=True)
    M.data *= np.repeat(s, np.diff(M.indptr))
    return M


class AffineVector:
    """A dense vector ``M @ param_vec + v``."""

    def __init__(self, M: SparseMatrix, v: npt.ArrayLike) -> None:
        self.M = sp.csr_array(M)
        self.v = np.asarray(v, dtype=float)

    @property
    def size(self) -> int:
        return self.v.size

    def take(self, idx: npt.ArrayLike) -> AffineVector:
        idx = np.asarray(idx, dtype=np.int64)
        return AffineVector(self.M[idx], self.v[idx])

    @staticmethod
    def constant(v: npt.ArrayLike, n_params: int) -> AffineVector:
        v = np.asarray(v, dtype=float).ravel()
        return AffineVector(sp.csr_array((v.size, n_params)), v)

    @staticmethod
    def concat(vecs: Sequence[AffineVector], n_params: int) -> AffineVector:
        if not vecs:
            return AffineVector.constant(np.zeros(0), n_params)
        return AffineVector(sp.vstack([x.M for x in vecs], format='csr'),
                            np.concatenate([x.v for x in vecs]))


class AffineSparseMatrix:
    """A sparse matrix whose stored values are ``M @ param_vec + v``.

    Entries are kept in COO form (``rows``, ``cols``); ``M`` has one row per
    entry. The structure never depends on parameter values, so entries that
    evaluate to zero for particular values stay present. Each ``(row, col)``
    position holds at most one entry: :func:`tensor_matrix_block` produces
    unique entries and the other methods only drop or rescale them.
    """

    def __init__(self, shape: tuple[int, int], rows: npt.ArrayLike, cols: npt.ArrayLike,
                 M: SparseMatrix, v: npt.ArrayLike) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self.rows = np.asarray(rows, dtype=np.int64)
        self.cols = np.asarray(cols, dtype=np.int64)
        self.M = sp.csr_array(M)
        self.v = np.asarray(v, dtype=float)

    def row_block(self, start: int, stop: int) -> AffineSparseMatrix:
        """Rows ``start:stop``, renumbered from zero (entry order is kept)."""
        keep = np.flatnonzero((self.rows >= start) & (self.rows < stop))
        return AffineSparseMatrix((stop - start, self.shape[1]), self.rows[keep] - start,
                                  self.cols[keep], self.M[keep], self.v[keep])

    def scale_rows(self, s: npt.ArrayLike) -> AffineSparseMatrix:
        """Scale matrix row ``i`` by ``s[i]``."""
        s = np.asarray(s, dtype=float)[self.rows]
        return AffineSparseMatrix(self.shape, self.rows, self.cols,
                                  _scale_csr_rows(self.M, s), s * self.v)

    def triu(self) -> AffineSparseMatrix:
        keep = np.flatnonzero(self.rows <= self.cols)
        return AffineSparseMatrix(self.shape, self.rows[keep], self.cols[keep],
                                  self.M[keep], self.v[keep])

    def to_structure(self, fmt: Literal["csc", "csr"] = "csc"
                     ) -> tuple[MatrixStructure, sp.csr_array, np.ndarray]:
        """Order the entries for ``fmt``; return ``(structure, M, v)``."""
        major, minor = (self.cols, self.rows) if fmt == "csc" else (self.rows, self.cols)
        n_major, n_minor = (self.shape[1], self.shape[0]) if fmt == "csc" else self.shape
        key = major * n_minor + minor
        if np.all(key[1:] > key[:-1]):
            # Already ordered, as entries extracted from a stuffed tensor
            # are for CSC.
            order = slice(None)
        else:
            order = np.argsort(key, kind='stable')
            sorted_key = key[order]
            if np.any(sorted_key[1:] == sorted_key[:-1]):
                raise ValueError("AffineSparseMatrix has duplicate (row, col) entries.")
        indptr = np.zeros(n_major + 1, dtype=np.int64)
        np.cumsum(np.bincount(major, minlength=n_major), out=indptr[1:])
        structure = MatrixStructure(fmt, self.shape, minor[order].astype(np.int64), indptr)
        return structure, self.M[order], self.v[order]


class StuffedTensor:
    """A stuffed parameter tensor, reduced to its nonzero rows.

    The tensor has one row per entry of a (flattened) problem-data matrix,
    which can be far more rows than nonzeros, so everything here is linear
    in the number of nonzeros. It has ``n_params + 1`` columns, the last
    holding the constant offset.

    ``nonzero_rows`` lists the tensor rows with a nonzero coefficient, in
    increasing order, and row ``k`` of the CSR matrix ``reduced`` is tensor
    row ``nonzero_rows[k]``. This is the representation ``ReducedMat``
    caches.
    """

    def __init__(self, tensor: SparseMatrix) -> None:
        coo = sp.coo_array(tensor)
        keep = coo.data != 0
        row, col, data = coo.row[keep].astype(np.int64), coo.col[keep], coo.data[keep]
        if np.any(row[1:] < row[:-1]):
            order = np.argsort(row, kind='stable')
            row, col, data = row[order], col[order], data[order]
        new_row = np.empty(row.size, dtype=bool)
        new_row[:1] = True
        np.not_equal(row[1:], row[:-1], out=new_row[1:])
        starts = np.flatnonzero(new_row)
        self.nonzero_rows = row[starts]
        indptr = np.append(starts, row.size).astype(np.int64)
        self.reduced = sp.csr_array((data, col, indptr),
                                    shape=(self.nonzero_rows.size, coo.shape[1]))
        self.reduced.sum_duplicates()
        n_params = coo.shape[1] - 1
        # The parameter columns and the constant column, split once.
        self.linear = self.reduced[:, :n_params]
        self.constant = self.reduced[:, [n_params]].toarray().ravel()

    def row_range(self, start: int, stop: int
                  ) -> tuple[np.ndarray, sp.csr_array, np.ndarray]:
        """``(rows, M, v)`` for the nonzero rows in ``start:stop``."""
        lo, hi = np.searchsorted(self.nonzero_rows, [start, stop])
        return self.nonzero_rows[lo:hi], self.linear[lo:hi], self.constant[lo:hi]


def prepare_tensor(tensor: SparseMatrix | None) -> StuffedTensor | None:
    """Wrap a stuffed parameter tensor for block extraction."""
    return None if tensor is None else StuffedTensor(tensor)


def tensor_matrix_block(tensor: StuffedTensor | None, n_rows: int, n_cols: int,
                        n_params: int) -> AffineSparseMatrix:
    """The ``n_rows x n_cols`` matrix in the leading rows of a stuffed tensor.

    The tensor has one row per matrix entry, in Fortran order. Only rows
    with a nonzero coefficient become structural entries; they come out in
    CSC order.
    """
    if tensor is None or n_rows * n_cols == 0:
        return AffineSparseMatrix((n_rows, n_cols), [], [], sp.csr_array((0, n_params)), [])
    flat, M, v = tensor.row_range(0, n_rows * n_cols)
    return AffineSparseMatrix((n_rows, n_cols), flat % n_rows, flat // n_rows, M, v)


def tensor_vector_block(tensor: StuffedTensor | None, start: int, stop: int,
                        n_params: int) -> AffineVector:
    """Rows ``start:stop`` of a stuffed tensor, as a dense affine vector."""
    if tensor is None or stop == start:
        return AffineVector.constant(np.zeros(stop - start), n_params)
    rows, M, v = tensor.row_range(start, stop)
    # Scatter the nonzero rows into the dense block.
    counts = np.zeros(stop - start + 1, dtype=np.int64)
    counts[rows - start + 1] = np.diff(M.indptr)
    M_full = sp.csr_array((M.data, M.indices, np.cumsum(counts)),
                          shape=(stop - start, n_params))
    v_full = np.zeros(stop - start)
    v_full[rows - start] = v
    return AffineVector(M_full, v_full)


@dataclass
class ParameterMaps:
    """The affine maps from ``param_vec`` to one solver interface's inputs."""
    maps: dict[str, tuple[sp.csr_array, np.ndarray]] = field(default_factory=dict)
    structures: dict[str, MatrixStructure] = field(default_factory=dict)

    def add_vector(self, name: str, vec: AffineVector) -> None:
        self.maps[name] = (vec.M, vec.v)

    def add_matrix(self, name: str, mat: AffineSparseMatrix,
                   fmt: Literal["csc", "csr"] = "csc") -> None:
        structure, M, v = mat.to_structure(fmt)
        self.maps[name] = (M, v)
        self.structures[name] = structure

    def evaluate(self, param_vec: np.ndarray) -> dict[str, np.ndarray | sp.sparray]:
        """Evaluate every input at ``param_vec``; sparse inputs are assembled."""
        values = {}
        for name, (M, v) in self.maps.items():
            data = M @ param_vec + v if M.shape[1] else v.copy()
            structure = self.structures.get(name)
            values[name] = data if structure is None else structure.assemble(data)
        return values
