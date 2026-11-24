"""Finite-group fixtures with a common formal local base.

Character operations require a coherent group identification, while Weil
sums may retain independent Galois contexts over one base. The fixtures
provide real Sage groups and opaque base objects to test these contracts;
they do not assert or certify local Galois realizations.

The make_context fixture returns a factory for contexts with group() and
base_field() methods. Each test receives its own default base object.

EXAMPLES:

The fixtures are loaded automatically by pytest from code/::

    sage -python -m pytest -q
"""

from types import SimpleNamespace

import pytest


# -----------------------------------------------------------------------------
# Helper functions and fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def make_context():
    """Supply independent group contexts over one shared fake local base."""
    base = object()

    def make(group, base_field=base):
        return SimpleNamespace(
            group=lambda: group, base_field=lambda: base_field
        )

    return make
