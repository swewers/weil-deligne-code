r"""Hensel certificates for a specified quartic fixed field
======================================================

Let E=Q_5(a,c), a^2=5, c^4=2. The involution negating a and c
is identified by the original tame inertia action and arithmetic
Frobenius squared. Certified generator errors propagate to the actual
cyclic average; the Hensel inequalities then identify its fixed field.

Synthetic exact centers test finite root bounds, conversion errors,
and incorrect actions independently of Magma. Live tests use the
original numerical construction at three precisions.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q tests/test_hensel_certificate.py
"""

import shutil
from copy import deepcopy

import pytest
from sage.all import NumberField, PolynomialRing, QQ, infinity

from wd_representations_of_curves.backends import magma as backend
from test_restriction_precision import _exact_data


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('n', [8, 12, 24])
def test_root_isolation_and_complete_certificate(n):
    data, restriction, E = _data(n)
    d = backend.certify_hensel_representatives(data, restriction)
    assert d['hensel_certified'], d.get('remaining')
    assert d['frobenius_bound'] == n
    assert d['c_input_bound'] == n
    assert d['common_field_bound'] == n
    assert d['ramified_bound'] == n-QQ(1)/2
    assert d['cyclic_average_bound'] == n-QQ(1)/2
    assert d['action_bounds']['invariant'] == n-QQ(1)/2
    assert d['derivative_valuation'] == QQ(3)/2
    assert d['hensel_conditions'] == (True, True, True)
    assert d['quantity_error_bounds'][:2] == (infinity, infinity)
    assert d['fixed_field_degree'] == 4
    assert d['local_degree_E'] == 2*d['fixed_field_degree']
    assert d['automorphism_order'] == 2
    assert d['valuation'](5) == d['ambient_valuation'](5) == 1
    assert d['number_field'].gen()**4 == 50
    assert d['invariant'] != E.gen()*E(E.base_field().gen())
    assert d['reference_invariance_valuation'] >= d['hensel_lower_bounds'][1]


def test_product_and_polynomial_propagation():
    data, restriction, E = _data(8)
    _, v, centers, frobenius = backend.certify_frobenius_representatives(data)
    a, c = E.gen(), E(E.base_field().gen())
    z = 1+5*a+25*c+a*c
    expression, bound = backend.substitution_with_error_bound(
        z, centers['transport'], centers['frobenius_c'],
        restriction['transported_bound'], frobenius['frobenius_bound'], v)
    assert bound == QQ(15)/2
    exact_image = 1-5*a-25*c+a*c
    assert v(expression-exact_image) >= bound
    # Nonintegral coefficients reduce the inherited error bound.
    _, divided_bound = backend.substitution_with_error_bound(
        z/125, centers['transport'], centers['frobenius_c'],
        restriction['transported_bound'], frobenius['frobenius_bound'], v)
    assert divided_bound == bound-3


@pytest.mark.parametrize('fault', ['identity', 'wrong_c_root', 'wrong_b',
                                    'nonroot', 'wrong_presentation'])
def test_incorrect_root_or_action_is_rejected(fault):
    data, restriction, E = _data(12)
    a, c = E.gen(), E(E.base_field().gen())
    if fault == 'identity':
        # Even exact zero residuals cannot compensate for a wrong action.
        data['frobenius_c'] = _coordinates(c)
        data['invariant'] = _coordinates(a*c)
        data['invariant_image'] = _coordinates(a*c)
        data['invariance'] = _coordinates(E.zero())
        data['polynomial_residual'] = _coordinates(E.zero())
        data['derivative'] = _coordinates(4*(a*c)**3)
        v = QQ.valuation(5).extensions(E)[0]
        assert v((a*c)**4-50) > 2*v(4*(a*c)**3)
        assert v(a*c-a*c) > v(4*(a*c)**3)
    elif fault == 'wrong_c_root':
        data['c'] = _coordinates(-c)
    elif fault == 'wrong_b':
        data['frobenius_b'] = _coordinates(-c**2)
    elif fault == 'nonroot':
        data['frobenius_c'] = _coordinates(E.one())
    else:
        data['V_polynomial'][0] = [2, 1]
    d = backend.certify_hensel_representatives(data, restriction)
    assert d['restriction_certified'] and not d['hensel_certified']
    assert not d['frobenius_certified']
    assert 'number_field' not in d and d['remaining']


@pytest.mark.parametrize('fault', ['polynomial', 'degree', 'invariance',
                                    'residual', 'derivative', 'average'])
def test_failed_hensel_hypotheses_retain_partial_certificates(fault):
    data, restriction, E = _data(12)
    a, c = E.gen(), E(E.base_field().gen())
    if fault == 'polynomial':
        data['polynomial'][0] += 1
    elif fault == 'degree':
        # The same simple root satisfies Hensel for this wrong-degree P.
        t = PolynomialRing(QQ, 't').gen()
        P = (t**4-50)*(t-1)
        data['polynomial'] = P.list()
        _, _, centers, _ = backend.certify_frobenius_representatives(data)
        z = centers['invariant']
        data['polynomial_residual'] = _coordinates(P(z))
        data['derivative'] = _coordinates(P.derivative()(z))
    elif fault == 'invariance':
        # An error at d=3/2 gives equality, not the strict inequality.
        _, _, centers, _ = backend.certify_frobenius_representatives(data)
        data['invariant_image'] = _coordinates(centers['invariant']+5*a)
        data['invariance'] = _coordinates(5*a)
    elif fault == 'residual':
        data['invariant'] = _coordinates(a*c+a**3)
    elif fault == 'derivative':
        data['derivative'] = _coordinates(E.zero())
    else:
        data['invariant'] = _coordinates(E.one())
    d = backend.certify_hensel_representatives(data, restriction)
    assert d['frobenius_certified']
    assert not d['hensel_certified'] and d['remaining']
    assert 'number_field' not in d
    if fault == 'invariance':
        assert d['hensel_lower_bounds'][1] == QQ(3)/2
        assert d['hensel_conditions'] == (True, True, False)
    if fault == 'degree':
        assert d['hensel_conditions'] == (True, True, True)
        assert 'local degree' in d['remaining']


def test_basis_conversion_error_is_included():
    data, restriction, E = _data(12)
    _, _, centers, _ = backend.certify_frobenius_representatives(data)
    data['invariant_image'] = _coordinates(centers['invariant_image']+5**4)
    d = backend.certify_hensel_representatives(data, restriction)
    assert d['hensel_certified']
    assert d['action_bounds']['invariant'] == 4
    assert d['quantity_error_bounds'][2] == 4


def test_insufficient_generator_precision_and_recomputation():
    data, restriction, _ = _data(12)
    low = deepcopy(restriction)
    low['transported_bound'] = QQ(1)/2
    d = backend.certify_hensel_representatives(data, low)
    assert d['frobenius_certified'] and not d['action_certified']
    assert 'insufficient generator accuracy' in d['remaining']
    high = backend.certify_hensel_representatives(data, restriction)
    assert high['hensel_certified']


@pytest.mark.parametrize('n', [8, 12, 24])
def test_original_numerical_average(n):
    d = _experiment(n)
    assert d['certified'] and d['hensel_certified']
    assert d['reference_certified'] and d['action_identified']
    assert d['hensel_conditions'] == (True, True, True)
    assert d['derivative_valuation'] == QQ(3)/2
    assert d['frobenius_bound'] >= n-1
    assert d['hensel_lower_bounds'][1] >= n-QQ(1)/2
    assert d['subgroup'] == dict(J='tau^2', g='tau', frobenius_degree=2)


def test_low_working_precision():
    with pytest.raises((ArithmeticError, RuntimeError)):
        _experiment(2)


@pytest.mark.parametrize('n', [3, 5, 6])
def test_working_precision_threshold(n):
    d = _experiment(n)
    assert d['hensel_certified'] == (n >= 6)
    if n < 6:
        assert d['restriction_certified'] and d['frobenius_certified']
        assert 'number_field' not in d
        assert 'Hensel inequalities' in d['remaining']


@pytest.mark.parametrize('n', [0, 1, 12.0])
def test_invalid_precision(n):
    with pytest.raises(ValueError):
        backend.hensel_fixed_field_experiment(n)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _data(n):
    data = _exact_data(n)
    restriction = backend.certify_restriction_representatives(data, 0)
    t = PolynomialRing(QQ, 't').gen()
    W = NumberField(t**2+4*t+2, 'w')
    t = PolynomialRing(W, 't').gen()
    V = W.extension(t**2-(W.gen()+2), 'c')
    t = PolynomialRing(V, 't').gen()
    E = V.extension(t**2-5, 'a')
    a, c = E.gen(), E(V.gen())
    image_a, image_c = (5**(n-1)-1)*a, (5**n-1)*c
    seed = a*c
    seed_image = image_a*image_c
    z = (seed+seed_image)/2+5**n*a
    image_z = sum(E(q)*image_a**i*image_c**j
                  for i, row in enumerate(z.list())
                  for j, q in enumerate(row.list()))
    for key, value in dict(c=(1+5**n)*c, frobenius_c=image_c,
                           frobenius_b=c**2+5**n, seed=seed,
                           seed_image=seed_image, invariant=z,
                           invariant_image=image_z,
                           polynomial_residual=z**4-50,
                           derivative=4*z**3, invariance=image_z-z).items():
        data[key] = _coordinates(value)
    data['polynomial'] = [-50, 0, 0, 0, 1]
    return data, restriction, E


def _coordinates(z):
    return [[list(x) for x in row] for row in z]


def _experiment(n):
    if shutil.which('magma') is None:
        pytest.skip('Magma executable is unavailable')
    try:
        return backend.hensel_fixed_field_experiment(n)
    except RuntimeError as err:
        if 'Magma is unavailable' in str(err):
            pytest.skip('Magma startup/license is unavailable in this environment')
        raise
