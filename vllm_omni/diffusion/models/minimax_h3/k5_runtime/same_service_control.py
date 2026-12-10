# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Use the same prepared rank-local service on both sides of a comparison."""

import os
from contextlib import contextmanager
from contextvars import ContextVar

_features = ContextVar("k5_formal_features", default=None)


def enabled(name):
    selected = _features.get()
    if selected is not None:
        return name in selected
    return os.getenv(name) == "1"


@contextmanager
def request_features(selected):
    token = _features.set(None if selected is None else frozenset(selected))
    try:
        yield
    finally:
        _features.reset(token)
