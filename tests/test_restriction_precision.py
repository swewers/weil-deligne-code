r"""Certified errors in a ramified power basis
==========================================

Let L/W be totally ramified of degree four, with uniformizer alpha.
The four power-basis terms have distinct valuation classes modulo four.
This gives sharp coordinate bounds from a certified error in L. For
F=W(alpha^2), the same argument bounds the restriction of a tame action.

Exact tests establish the lemma and root-based input certificates without
Magma. Separate optional tests use the original numerical restriction.
The known coordinates (0,-1) enter only as an independent reference.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q tests/test_restriction_precision.py
"""

import shutil
from copy import deepcopy

import pytest
from sage.all import NumberField, PolynomialRing, QQ, Zmod, infinity

from wd_representations_of_curves.backends import magma as backend


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('N', [-5, 0, 1, 2, 3, 4, 46])
def test_sharp_power_basis_bounds(N):
    t = PolynomialRing(QQ, 't').gen()
    L = NumberField(t**4-5, 'alpha')
    v = QQ.valuation(5).extensions(L)[0]
    bounds = backend.quartic_coordinate_error_bounds(N)
    x = sum(QQ(5)**b*L.gen()**i for i, b in enumerate(bounds))
    assert 4*v(x) == N
    for i, b in enumerate(bounds):
        assert 4*b+i >= N
        assert 4*(b-1)+i < N
    assert backend.quartic_coordinate_error_bounds(infinity) == (infinity,)*4


@pytest.mark.parametrize('n', [8, 12, 24])
def test_exact_input_certificate_and_reference(n):
    d = backend.certify_restriction_representatives(_exact_data(n), 0)
    assert d['input_certified'] and d['coordinates_certified']
    assert d['coordinate_bounds'] == (n, n-1)
    assert d['input_bounds_raw'] == (4*n-2, 4*n-2)
    assert d['reference_coordinate_errors'] == (infinity, n-1)
    assert d['residual_raw'] == infinity
    assert d['unused_residual_coordinates'] == (0, 0)
    assert d['transported_bound'] == n-QQ(1)/2
    assert d['reference_transport_error'] >= d['transported_bound']
    assert d['normalizations']['e_E_over_F'] == 1
    assert not d['hensel_certified'] and d['remaining']


def test_rescaled_basis_loses_three_coefficient_digits():
    data = _exact_data(12)
    plain = backend.certify_restriction_representatives(data, 0)
    scaled = backend.certify_restriction_representatives(data, 3)
    assert scaled['coordinate_bounds'] == (12, 8)
    assert scaled['reference_coordinate_errors'] == (infinity, 8)
    assert scaled['transported_bound'] == plain['transported_bound']


def test_reported_precision_cannot_establish_a_bound():
    data = _exact_data(12)
    data['reported'] = dict(image_raw=10000)
    d = backend.certify_restriction_representatives(data, 0)
    assert d['coordinate_bounds'] == (12, 11)
    data['basis'] = [[0, 0]]*4
    with pytest.raises(ArithmeticError, match='input precision'):
        backend.certify_restriction_representatives(data, 0)


@pytest.mark.parametrize('fault', ['root', 'action', 'field', 'common_field'])
def test_reject_unjustified_identifications(fault):
    data = _exact_data(12)
    if fault == 'root':
        data['alpha'][0] = [1, 0]
    elif fault == 'action':
        data['alpha_image'] = deepcopy(data['alpha'])
    elif fault == 'field':
        data['L_polynomial'][0] = [-10, 0]
    else:
        data['b0'] = [1, 0]
    with pytest.raises(ArithmeticError):
        backend.certify_restriction_representatives(data, 0)


def test_unused_coordinate_residual_is_not_ignored():
    data = _exact_data(12)
    data['image'][3] = [5**6, 0]
    d = backend.certify_restriction_representatives(data, 0)
    assert d['combined_bound_raw'] == 27
    assert d['coordinate_bounds'] == (7, 7)
    assert d['unused_residual_coordinates'][1] == 5**6


@pytest.mark.parametrize('precision,scale', [(8, 0), (12, 0), (24, 0), (12, 3)])
def test_original_magma_restriction(precision, scale):
    d = _experiment(precision, scale)
    assert d['certified'] and d['transport_certified']
    assert not d['hensel_certified']
    for bound, error in zip(d['coordinate_bounds'],
                            d['reference_coordinate_errors']):
        assert error >= bound
    assert d['coordinate_bounds'][1] >= precision-1-scale
    assert d['reference_transport_error'] >= d['transported_bound']
    assert d['reported']['relative_ramification'] == 1


@pytest.mark.parametrize('kwargs', [dict(precision=1), dict(precision=12.0),
                                    dict(basis_scale=-1)])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        backend.restriction_precision_experiment(**kwargs)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _exact_data(n):
    # Exact representatives with deliberately lost final digits; root
    # isolation, not a declared precision, establishes their input balls.
    unit = Zmod(5**n)(-1).sqrt()
    if unit % 5 != 2:
        unit = -unit
    alpha_unit = 5**(n-1)-1
    beta_unit = int(-unit)
    zero = [0, 0]
    alpha = [zero, [alpha_unit, 0], zero, zero]
    beta = [zero, [beta_unit, 0], zero, zero]
    b = [[2, 1], zero, zero, zero]
    a = [zero, zero, [1, 0], zero]
    y = [zero, zero, [alpha_unit, 0], zero]
    return dict(W_polynomial=[2, 4, 1],
                L_polynomial=[[-5, 0], zero, zero, zero, [1, 0]],
                alpha=alpha, alpha_image=beta, b=b, b_image=deepcopy(b),
                basis=a, image=y, q_scaled=[zero, [alpha_unit, 0]],
                b0=[2, 1], V_polynomial=[[-2, -1], zero, [1, 0]],
                transport=[[zero, zero], [[alpha_unit, 0], zero]])


def _experiment(precision, scale):
    if shutil.which('magma') is None:
        pytest.skip('Magma executable is unavailable')
    try:
        return backend.restriction_precision_experiment(
            precision, basis_scale=scale)
    except RuntimeError as err:
        if 'Magma is unavailable' in str(err):
            pytest.skip('Magma startup/license is unavailable in this environment')
        raise
