"""
Copyright 2025, the CVXPY developers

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
import sparsediffpy as sd
from scipy import sparse

import cvxpy.settings as s


def normalize_shape(shape):
    """Represent scalars and one-dimensional CVXPY arrays as rows."""
    return (1,) * (2 - len(shape)) + tuple(shape)


def reshape(node, shape):
    return node if node.shape == shape else sd.reshape(node, *shape)


def chain_add(children):
    """Sum a long list without introducing a deep expression tree."""
    if len(children) == 1:
        return children[0]
    mid = len(children) // 2
    return chain_add(children[:mid]) + chain_add(children[mid:])


def matrix_data(value):
    """Preserve sparse constants, including dense-stored low-density matrices."""
    if not sparse.issparse(value):
        value = np.asarray(value, dtype=float)
        if np.count_nonzero(value) >= s.SPARSE_DENSITY_THRESHOLD * value.size:
            return value
    value = sparse.csr_array(value)
    if (value.data == 0).any():
        value = value.copy()
        value.eliminate_zeros()
    return value


def build_var_dict(inverse_data):
    return {i: sd.Variable(*normalize_shape(shape))
            for i, shape in inverse_data.var_shapes.items()}


def build_param_dict(parameters):
    params = {}
    for p in parameters:
        value = p.value
        if sparse.issparse(value):
            value = value.toarray()
        params[p.id] = sd.Parameter(*normalize_shape(p.shape), value=value)
    return params
