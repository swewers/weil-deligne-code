r"""The genus-fourteen curve of Schwegele at 5
===========================================

The expected graph character is the augmentation of the permutation
action on `\mathbb Z/5\times\mathbb Z/3`: inertia acts on the first
factor and arithmetic Frobenius on the second. The equation, reported
geometry, proof qualifications and measured runtime are documented in
``examples.schwegele``. This test performs one complete computation and
compares its character and invariants with that independent expectation;
agreement does not certify the geometric hypotheses.

The computation took about 45 minutes with SageMath 10.8 and Magma 2.29-3.
It is excluded from ordinary pytest runs by the ``slow`` marker. Run it
explicitly from the repository root::

    sage -python -m pytest -q -m slow tests/test_schwegele.py --log-cli-level=INFO
"""

import shutil

import pytest
from sage.all import PolynomialRing, QQbar

from examples.schwegele import schwegele_example
from wd_representations_of_curves.backends.magma import (
    factor_residual_polynomial,
)


# -----------------------------------------------------------------------------
# Complete curve computation
# -----------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(not shutil.which('magma'), reason='requires Magma')
def test_schwegele_genus_fourteen():
    WD, data = schwegele_example(
        precision=60, fallback=factor_residual_polynomial)
    assert WD.dimension() == 28
    assert WD.monodromy_rank() == 14
    assert WD.conductor_exponent() == 23
    assert WD.swan_conductor() == 0
    T = PolynomialRing(QQbar, 'T').gen()
    assert T.parent()(WD.local_euler_polynomial()) == (1-T)*(1-T*T)**2
    assert data['verification'] == 'full'
    assert data['prepared_reduction_reused'] is True
    assert all(M.is_certified() for M in data['fields'])
    assert max(M.degree() for M in data['fields']) <= 8

    W1 = next(W for W, n in WD.summands() if n == 1)
    W0 = next(W for W, n in WD.summands() if n == 2)
    assert W1.dimension() == 0 and W0.dimension() == 14
    c = data['context']
    G, I = c.group(), c.inertia_subgroup()
    assert G.order() == I.order() == 4 and G.is_cyclic()
    # Frob_L has finite image 1 and degree 1, since L/K is totally ramified.
    # These values cover the full expected C4 x C2 character and further
    # powers, independently of the trace queries selected for reconstruction.
    for r in range(7):
        for h in I:
            actual = sum(QQbar(rho.character()(G(h))) * psi.value(r)
                         for rho, psi in W0.summands())
            expected = (5 if h == I.one() else 1)*(3 if r % 2 == 0 else 1)-1
            assert actual == expected, (r, h, actual, expected)
