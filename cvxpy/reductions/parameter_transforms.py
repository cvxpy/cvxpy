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

Parameter transformations performed by reductions.

Some reductions replace the parameters of the problem they receive by new
parameters whose values are functions of the old ones: ``Dgp2Dcp`` takes
logarithms, ``Complex2Real`` splits complex parameters into real and
imaginary parts, and ``CvxAttr2Constr`` gathers the free entries of
structured parameters. Each reduction declares these functions as a list of
:class:`ParameterTransform` entries, which the DPP fast path evaluates to
update the new parameters before a re-solve.

The parameters that remain after all reductions are the compiled program's
parameters; :func:`pack_param_vec` packs their values into the vector the
solver interfaces' parameter maps act on.

This module depends on NumPy/SciPy only, so every reduction can import it.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import scipy.sparse as sp


class ParameterTransformKind(Enum):
    GATHER = "gather"
    LOG = "log"
    REAL = "real"
    IMAG = "imag"


@dataclass
class ParameterTransform:
    """One parameter transformation performed by a reduction.

    ``target = op(source)``. ``LOG``, ``REAL`` and ``IMAG`` act elementwise and
    preserve shape. ``GATHER`` returns the vector ``source_flat[indices]``,
    where ``source_flat`` is the source value flattened in Fortran order, or,
    for a source with a ``sparsity`` attribute, the vector of its stored
    entries in CVXPY's sparse-index order.
    """
    source_id: int
    target_id: int
    kind: ParameterTransformKind
    indices: np.ndarray | None = None  # Required only for GATHER.


def transform_source_value(param):
    """The value of ``param`` as the parameter transformations consume it.

    Sparse parameters contribute their stored entries; every other parameter
    contributes its (dense or SciPy-sparse) value. ``None`` if unset.
    """
    if param.sparse_idx is not None:
        return None if param._value is None else np.asarray(param._value)
    return param.value


def apply_parameter_transform(transform: ParameterTransform, value):
    """Evaluate a single transformation with NumPy/SciPy."""
    kind = transform.kind
    if kind == ParameterTransformKind.GATHER:
        if sp.issparse(value):
            rows, cols = np.unravel_index(transform.indices, value.shape, order='F')
            return np.asarray(sp.csr_array(value)[rows, cols]).ravel()
        return np.asarray(value).ravel(order='F')[transform.indices]
    if sp.issparse(value):
        value = value.toarray()
    if kind == ParameterTransformKind.LOG:
        return np.log(value)
    if kind == ParameterTransformKind.REAL:
        return np.real(value)
    if kind == ParameterTransformKind.IMAG:
        return np.imag(value)
    raise ValueError(f"Unknown parameter transform kind {kind}.")


def evaluate_parameter_transforms(transforms, values: dict[int, Any]) -> dict[int, Any]:
    """Evaluate ``transforms`` in order, starting from ``values``.

    ``values`` maps parameter IDs to values (see :func:`transform_source_value`).
    Returns a new dict that additionally holds every target, including
    intermediate IDs. A ``None`` source yields a ``None`` target.
    """
    values = dict(values)
    for t in transforms:
        src = values.get(t.source_id)
        values[t.target_id] = None if src is None else apply_parameter_transform(t, src)
    return values


def update_transformed_parameters(transforms, params: dict[int, Any]) -> None:
    """Assign the targets of ``transforms`` from their sources, in place.

    ``params`` maps IDs to the ``Parameter`` objects a reduction owns, sources
    and targets alike. IDs without a ``Parameter`` are intermediate values.
    Targets whose source is unset are left untouched.
    """
    targets = {t.target_id for t in transforms}
    values = {pid: transform_source_value(p) for pid, p in params.items()
              if pid not in targets}
    values = evaluate_parameter_transforms(transforms, values)
    for pid in targets:
        param = params.get(pid)
        value = values.get(pid)
        if param is None or value is None:
            continue
        if param.sparse_idx is not None:
            # The value holds the stored entries.
            param.value_sparse = sp.coo_array((value, param.sparse_idx), shape=param.shape)
        else:
            param.value = np.reshape(value, param.shape, order='F')


def pack_param_vec(values: dict[int, Any], param_id_to_col: dict[int, int],
                   param_id_to_size: dict[int, int], total_param_size: int) -> np.ndarray:
    """Pack compiled parameter values into ``param_vec`` (no constant sentinel)."""
    param_vec = np.zeros(total_param_size)
    for pid, col in param_id_to_col.items():
        value = values[pid]
        if value is None:
            raise ValueError(f"Parameter {pid} has no value.")
        if sp.issparse(value):
            # A parameter without a sparsity attribute may hold a SciPy
            # sparse value.
            value = value.toarray()
        size = param_id_to_size[pid]
        param_vec[col:col + size] = np.asarray(value, dtype=float).ravel(order='F')
    return param_vec
