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
import functools
from collections.abc import Callable
from typing import TypeVar

from cvxpy.utilities import scopes

R = TypeVar("R")
T = TypeVar("T")


def lazyprop(func):
    """Wraps a property so it is lazily evaluated."""

    @property
    @functools.wraps(func)
    def _lazyprop(self):
        # Build cache key suffix based on active scopes
        suffix = ''
        if scopes.dpp_scope_active():
            suffix += '_dpp'
        if scopes.quad_form_dpp_scope_active():
            suffix += '_qfdpp'
        attr_name = '_lazy' + suffix + '_' + func.__name__

        try:
            return getattr(self, attr_name)
        except AttributeError:
            setattr(self, attr_name, func(self))
        return getattr(self, attr_name)
    return _lazyprop


def _cache_key(args, kwargs):
    # Fast path: avoid creating tuple from empty kwargs (common case)
    if kwargs:
        key = args + tuple(kwargs.items())
    else:
        key = args
    if scopes.dpp_scope_active():
        key = ('__dpp_scope_active__',) + key
    if scopes.quad_form_dpp_scope_active():
        key = ('__quad_form_dpp_scope_active__',) + key
    if scopes.ignore_variable_bounds.get():
        key = ('__ignore_variable_bounds__',) + key
    return key


def compute_once(func: Callable[[T], R]) -> Callable[[T], R]:
    """Computes an instance method caches the result.

    A result is stored for each unique combination of arguments and
    keyword arguments. Similar to functools.lru_cache, except this works
    decorator works for instance methods (functools.lru_cache decorates
    functions, not methods; using it on a method leaks memory.)

    This decorator should not be used when there are an unbounded or very
    large number of argument and keyword argument combinations.
     """
    cache_name = func.__name__ + '__cache__'

    @functools.wraps(func)
    def _compute_once(self, *args, **kwargs) -> R:
        # Use __dict__ directly to avoid hasattr/getattr overhead
        cache = self.__dict__.get(cache_name)
        if cache is None:
            cache = {}
            self.__dict__[cache_name] = cache
        key = _cache_key(args, kwargs)
        if key in cache:
            return cache[key]
        result = func(self, *args, **kwargs)
        cache[key] = result
        return result
    return _compute_once
