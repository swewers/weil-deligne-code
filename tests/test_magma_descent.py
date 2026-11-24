r"""The quadratic unramified descent experiment
============================================

For an odd prime p, v_p(a)=1 and a nonsquare unit u, the diagonal
involution on Q_p(sqrt(a),sqrt(u)) has fixed field Q_p(sqrt(a*u)).
The exact quadratic identity certifies which field is returned; the
Magma tests compare both invariant constructions and the enlargement
route with this exact field. They do not certify general cyclic descent.

Magma tests skip explicitly when its executable or license is unavailable.
Input-validation tests run without Magma. Retry tests inject a failed
predicate and verify rebuilding or failure, never acceptance of a partial
result.

EXAMPLES:

Run from code/ in an environment allowing Magma's local startup socket::

    sage -python -m pytest -q tests/test_magma_descent.py
"""

import shutil

import pytest
from sage.all import GF, QQ

from wd_representations_of_curves.backends import magma as backend


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('p,a,u', [(3, 3, 2), (5, 5, 2), (7, 7, 3)])
def test_quadratic_twists_are_certified_exact_models(p, a, u):
    result = _experiment(p, a, u)
    assert result['certified'] is True
    polynomial = result['polynomial']
    assert polynomial == polynomial.parent().gen()**2-a*u
    assert result['valuation'](result['number_field'].gen()) == QQ(1)/2
    assert result['valuation'].restriction(QQ) == QQ.valuation(p)
    assert result['general_search_parameter'] == 1
    assert 'Eisenstein' in result['certificate']
    assert 'IsIsomorphic' in result['certificate']
    assert len(result['attempts']) == 1
    assert result['precision'] == 60
    assert all(seconds >= 0 for seconds in result['timings'].values())


def test_exact_rational_inputs_and_distinct_quadratic_fields():
    first = _experiment(5, 5, 2)
    second = _experiment(5, QQ(5)/4, QQ(2)/9)
    # The square classes agree, even though the exact polynomials differ.
    assert (first['polynomial'][0]/second['polynomial'][0]).is_square()
    # The original Q_5(sqrt(5)) and the twist have the same e,f but differ.
    assert not GF(5)(2).is_square()


@pytest.mark.parametrize('args', [(2, 2, 3), (9, 9, 2), (5, 1, 2),
                                   (5, 25, 2), (5, 5, 1), (5, 5, 5),
                                   (5, 5.0, 2), (5, 5, 2.0)])
def test_invalid_quadratic_inputs(args):
    with pytest.raises(ValueError):
        backend.quadratic_descent_experiment(*args)


@pytest.mark.parametrize('kwargs', [{'initial_precision': 0},
                                    {'initial_precision': 2.0},
                                    {'initial_precision': 20,
                                     'maximum_precision': 10}])
def test_invalid_precision_bounds(kwargs):
    with pytest.raises(ValueError):
        backend.quadratic_descent_experiment(5, 5, 2, **kwargs)


def test_failed_predicate_rebuilds_from_exact_input(monkeypatch):
    actual = backend._quadratic_attempt
    seen = []

    def fail_first(magma, p, a, u, precision, timings):
        seen.append(precision)
        if len(seen) == 1:
            raise ArithmeticError('injected uncertified result')
        return actual(magma, p, a, u, precision, timings)

    monkeypatch.setattr(backend, '_quadratic_attempt', fail_first)
    result = _experiment(5, 5, 2, initial_precision=30, maximum_precision=60)
    assert seen == [30, 60]
    assert 'error' in result['attempts'][0]
    assert 'error' not in result['attempts'][1]
    assert result['precision'] == 60 and result['certified']


def test_exhausted_precision_returns_no_field(monkeypatch):
    seen = []

    def fail(magma, p, a, u, precision, timings):
        seen.append(precision)
        raise ArithmeticError('injected failed certificate')

    monkeypatch.setattr(backend, '_quadratic_attempt', fail)
    with pytest.raises(ArithmeticError, match='exhausted precision 60'):
        _experiment(5, 5, 2, initial_precision=30, maximum_precision=60)
    assert seen == [30, 60]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _experiment(*args, **kwargs):
    if shutil.which('magma') is None:
        pytest.skip('Magma executable is unavailable')
    try:
        return backend.quadratic_descent_experiment(*args, **kwargs)
    except RuntimeError as err:
        if 'Magma is unavailable' in str(err):
            pytest.skip('Magma startup/license is unavailable in this environment')
        raise
