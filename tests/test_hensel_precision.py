r"""Finite-precision Hensel diagnostics
==================================

In E=Q_5(c,a), c^4=2 and a^2=5, the involution negating both
generators fixes ac. Its polynomial T^4-50 has an independent exact
certificate. Numerical Hensel inequalities alone do not identify that
involution or certify the errors of the transported action.

These tests compare independent precision runs, distinguish finite zeros,
exercise division and basis losses, and deliberately fail the numerical
conditions. Magma tests skip explicitly if startup is unavailable.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q tests/test_hensel_precision.py
"""

import shutil

import pytest
from sage.all import QQ, infinity

from wd_representations_of_curves.backends import magma as backend


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('precision', [8, 12, 24])
def test_hensel_observations_and_exact_reference(precision):
    d = _diagnostics(precision)
    x = d['reference_polynomial'].parent().gen()
    assert d['reference_polynomial'] == x**4-50
    assert d['reference_certified'] and not d['certified']
    assert 'number_field' not in d and d['missing_guarantee']
    case = d['cases']['original']
    assert case['numerical_conditions'] == (True, True, True)
    assert case['derivative']['valuation'] == QQ(3)/2
    assert case['residual']['valuation'] > 3
    assert case['invariance']['valuation'] > QQ(3)/2
    for record in case.values():
        if isinstance(record, dict):
            assert record['absolute_ramification_index'] == 2
            assert record['valuation'] <= record['absolute_precision']


def test_finite_zero_and_precision_loss():
    probes = _diagnostics(12)['probes']
    assert probes['literal_zero']['absolute_precision'] == infinity
    for name in ('cancelled', 'weak_zero'):
        assert probes[name]['weakly_zero']
        assert probes[name]['valuation'] == probes[name]['absolute_precision']
        assert probes[name]['valuation'] < infinity
    assert probes['weak_zero']['valuation'] == QQ(7)/2
    assert probes['unit']['absolute_precision'] == 8
    for name in ('division', 'diagonal_solution'):
        assert probes[name]['valuation'] == -3
        assert probes[name]['absolute_precision'] == 5
        assert probes[name]['relative_precision'] == 8
    assert probes['scaled_coordinate']['absolute_precision'] == (
        probes['restriction_coordinate']['absolute_precision']-3)
    # A ramified coercion doubles raw units, not precision in v(5)=1 units.
    assert probes['coerced_coordinate']['absolute_precision'] == (
        probes['restriction_coordinate']['absolute_precision'])
    assert probes['minimal_polynomial_constant']['valuation'] == 2
    # Depending on the presentation, this can be a nonzero last digit
    # or a weak zero. Neither upgrades the diagnostic to a certificate.
    assert probes['coordinate_error']['valuation'] <= (
        probes['restriction_coordinate']['absolute_precision'])


def test_wrong_inputs_and_insufficient_precision():
    d = _diagnostics(12)
    cases = d['cases']
    assert cases['wrong_polynomial']['numerical_conditions'] == (
        True, False, True)
    assert cases['wrong_involution']['numerical_conditions'] == (
        True, True, False)
    assert cases['insufficient_residual']['numerical_conditions'] == (
        True, False, True)
    assert cases['unresolved_derivative']['numerical_conditions'] == (
        False, False, False)
    # The identity passes the inequalities but has the wrong order/action.
    assert cases['identity']['numerical_conditions'] == (True, True, True)
    assert not d['certified']


def test_recalculation_does_not_transport_an_unidentified_action():
    low, high = _diagnostics(8), _diagnostics(24)
    assert low['reference_polynomial'] == high['reference_polynomial']
    assert low['action_data']['original_labels'] == (
        high['action_data']['original_labels'])
    for key in ('residual', 'derivative', 'invariance'):
        assert low['cases']['original'][key]['absolute_precision'] < (
            high['cases']['original'][key]['absolute_precision'])
    assert not low['certified'] and not high['certified']


def test_insufficient_construction_precision():
    with pytest.raises((ArithmeticError, RuntimeError)):
        _diagnostics(2)


@pytest.mark.parametrize('precision', [0, 1, 12.0])
def test_invalid_precision(precision):
    with pytest.raises(ValueError):
        backend.hensel_precision_diagnostics(precision)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _diagnostics(precision):
    if shutil.which('magma') is None:
        pytest.skip('Magma executable is unavailable')
    try:
        return backend.hensel_precision_diagnostics(precision)
    except RuntimeError as err:
        if 'Magma is unavailable' in str(err):
            pytest.skip('Magma startup/license is unavailable in this environment')
        raise
