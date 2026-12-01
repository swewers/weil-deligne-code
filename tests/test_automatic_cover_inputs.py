"""Exact equation input for automatic admissible reduction."""

import shutil
from unittest.mock import patch

import pytest
from sage.all import FunctionField, GF, NumberField, PolynomialRing, QQ

from wd_representations_of_curves.automatic_covers import (
    superelliptic_equation, weil_deligne_from_superelliptic,
    weil_deligne_from_admissible_cover, prepare_resolved_admissible_cover,
)
from wd_representations_of_curves import compute
from wd_representations_of_curves.backends.magma import (
    factor_residual_polynomial,
)


@pytest.mark.parametrize('n', [True, 2.0, QQ(3)/2, '3'])
def test_exponent_requires_exact_integer(n):
    x = PolynomialRing(QQ, 'x').gen()
    with pytest.raises(TypeError, match='exact integer'):
        superelliptic_equation(QQ.valuation(5), x+1, n)


@pytest.mark.parametrize('n', [-1, 0, 1])
def test_exponent_at_least_two(n):
    x = PolynomialRing(QQ, 'x').gen()
    with pytest.raises(ValueError, match='at least two'):
        superelliptic_equation(QQ.valuation(5), x+1, n)


@pytest.mark.parametrize('f', [0, 1, QQ(3)])
def test_constant_polynomial_rejected(f):
    R = PolynomialRing(QQ, 'x')
    with pytest.raises(ValueError, match='nonconstant'):
        superelliptic_equation(QQ.valuation(5), R(f), 2)


def test_wrong_polynomial_parent_and_wild_exponent():
    R = PolynomialRing(QQ, 'x'); x = R.gen()
    bad = [x/R(2*x+1), PolynomialRing(GF(5), 'x').gen(),
           PolynomialRing(QQ, ['x', 'y']).gen()]
    for f in bad:
        with pytest.raises(TypeError, match='univariate polynomial'):
            superelliptic_equation(QQ.valuation(5), f, 2)
    with pytest.raises(ValueError, match='prime to'):
        weil_deligne_from_superelliptic(QQ.valuation(2), x+1, 2)


@pytest.mark.parametrize('f,n', [(lambda x: 2*x**2, 2),
                                (lambda x: (x+1)**6*(x-1)**3, 3)])
def test_non_geometrically_integral_kummer_equations(f, n):
    x = PolynomialRing(QQ, 'x').gen()
    with pytest.raises(ValueError, match='geometrically integral'):
        superelliptic_equation(QQ.valuation(5), f(x), n)


def test_multiplier_repeated_factors_and_coordinate_are_retained():
    x = PolynomialRing(QQ, 'x').gen()
    f = 7*(x/5-2)**2*(x/5+1)**3
    eq = superelliptic_equation(QQ.valuation(5), f, 2)
    X = eq.base_ring()
    assert X.variable_name() == 'x'
    assert eq == eq.parent().gen()**2-X(f)
    assert eq[0] == -X(f) and eq.degree() == 2
    y = PolynomialRing(QQ, 'y').gen()
    eq = superelliptic_equation(QQ.valuation(5), y+1, 2)
    assert eq.parent().variable_name() == 'z'
    assert eq.base_ring().variable_name() == 'y'


def test_preparation_input_allows_number_fields_but_arithmetic_is_over_qq():
    t = PolynomialRing(QQ, 't').gen()
    K = NumberField(t*t-5, 'a')
    x = PolynomialRing(K, 'x').gen()
    equation = superelliptic_equation(K.valuation(5), x+1, 2)
    assert equation.base_ring().constant_base_field() is K
    with pytest.raises(NotImplementedError, match='K=QQ'):
        weil_deligne_from_admissible_cover(K.valuation(5), equation)


def test_invalid_verification_rejected_before_preparation():
    X = FunctionField(QQ, 'x')
    y = PolynomialRing(X, 'y').gen()
    with pytest.raises(ValueError, match='verification'):
        weil_deligne_from_admissible_cover(
            QQ.valuation(5), y*y-X.gen(), verification='automatic')


@pytest.mark.skipif(not shutil.which('magma'), reason='requires Magma')
def test_report_max_quartic_residue_tower_handoff():
    # The report's small genus-one example, not its genus-14 computation.
    X = FunctionField(QQ, 'report_max_quartic_x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    try:
        WD, data = weil_deligne_from_admissible_cover(
            QQ.valuation(5), (y*y-2)**2-x*(x-5), precision=60,
            verification='full', fallback=factor_residual_polynomial)
    except RuntimeError as error:
        if 'Magma is unavailable' in str(error):
            pytest.skip(str(error))
        raise
    assert WD.dimension() == 2
    assert data['verification'] == 'full'
    assert data['prepared_reduction_reused']


@pytest.mark.skipif(not shutil.which('magma'), reason='requires Magma')
def test_automatic_tame_resolution_checks_the_constructed_final_fibres():
    X = FunctionField(QQ, 'x')
    y = PolynomialRing(X, 'y').gen()
    d = prepare_resolved_admissible_cover(QQ.valuation(5), y**3-5*X.gen())
    assert d['splitting']['field'].degree() == 1
    assert d['initial_fibre']['source_multiplicities'] == (3,)
    assert d['initial_fibre']['m'] == 3
    assert d['resolving']['relative_ramification_index'] == 3
    assert d['resolving']['field'].is_certified()
    assert d['resolved_fibre']['source_multiplicities'] == (1,)
    assert d['resolved_fibre']['target_multiplicities'] == (1,)
    assert d['resolved_fibre']['resolution_check']['passed']
    assert d['model'].function_field() is X
    assert all(C.valuation_extension().domain().constant_base_field() is QQ
               for C in d['components'])


@pytest.mark.skipif(not shutil.which('magma'), reason='requires Magma')
@pytest.mark.parametrize('verification', ['full', 'candidate'])
def test_automatic_source_fibre_handoff_preserves_verification(verification):
    X = FunctionField(QQ, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    with patch.object(compute, 'base_change_components',
                      wraps=compute.base_change_components) as components, \
            patch.object(compute, 'lift_outgoing_branches',
                         wraps=compute.lift_outgoing_branches) as branches:
        WD, data = weil_deligne_from_admissible_cover(
            QQ.valuation(5), y*y-x*(x-1), verification=verification)
    assert WD.dimension() == 0
    assert data['verification'] == verification
    assert data['prepared_reduction_reused'] is (verification == 'full')
    assert components.call_count == branches.call_count == (verification != 'full')
    M, = data['fields']
    prepared = data['automatic']['resolving']['field']
    assert prepared.is_certified()
    if verification == 'full':
        assert M is prepared
    else:
        assert not M.is_certified()


@pytest.mark.skipif(not shutil.which('magma'), reason='requires Magma')
def test_automatic_nontrivial_resolving_extension_reuses_source_fibre():
    # y^3=5x is a rational curve whose original source component has
    # multiplicity three. Its resolving extension is genuinely ramified.
    X = FunctionField(QQ, 'x')
    y = PolynomialRing(X, 'y').gen()
    with patch.object(compute, 'base_change_components',
                      wraps=compute.base_change_components) as components, \
            patch.object(compute, 'lift_outgoing_branches',
                         wraps=compute.lift_outgoing_branches) as branches, \
            patch.object(compute, 'reduction_degrees',
                         wraps=compute.reduction_degrees) as graph_degrees:
        WD, data = weil_deligne_from_admissible_cover(
            QQ.valuation(5), y**3-5*X.gen())
    d = data['automatic']
    M = d['resolving']['field']
    source = d['resolved_fibre']['source_components']
    assert M.degree() > 1 and M.ramification_index() == 3
    assert M.is_certified() and data['verification'] == 'full'
    assert d['initial_fibre']['source_multiplicities'] == (3,)
    assert d['resolved_fibre']['source_multiplicities'] == (1,)
    assert WD.dimension() == 0 and data['prepared_reduction_reused']
    assert any(field is M for field in data['fields'])
    assert any(call.args[0] is source for call in graph_degrees.call_args_list)
    assert all(C.valuation_extension().field_model() is M for C in source)
    assert all(call.args[1] is not M for call in components.call_args_list)
    assert all(all(C.valuation_extension().field_model() is not M
                   for C in call.args[1]) for call in branches.call_args_list)
    assert components.call_count == branches.call_count == len(data['fields'])-1
    assert any(field is M and compute._reduction_key(H)
               == compute._reduction_key(M.subgroup())
               for H, field in data['queries'])
