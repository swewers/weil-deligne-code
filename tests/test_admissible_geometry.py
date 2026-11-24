"""Branch markings, actual residue inclusions and relative multiplicities."""

import pytest
from sage.all import FunctionField, GaussValuation, GF, NumberField, QQ
from sage.all import PolynomialRing

from wd_representations_of_curves.admissible_reduction import (
    branch_locus_marking, check_admissible_resolution,
    component_residue_degrees, geometric_integrality_check,
    normalized_admissible_fibre, prepare_admissible_cover,
    residue_inclusion_degrees,
)
from wd_representations_of_curves.covers import cover_components


def equation_ring():
    X = FunctionField(QQ, 'x')
    return X, X.gen(), PolynomialRing(X, 'y').gen()


def test_discriminant_square_keeps_every_branch_factor():
    X, x, y = equation_ring()
    f = x**4+2*x+2
    marking, data = branch_locus_marking(y**3-7*f**2)
    assert X(marking) == f
    assert data['discriminant'] == -27*(7*f**2)**2
    assert data['branch_locus_status'] == 'proven_superset'
    assert data['includes_infinity']
    assert not data['auxiliary_points']


def test_marking_includes_poles_leading_zeros_and_auxiliary_points():
    X, x, y = equation_ring()
    equation = (x-3)*y**2-7/(x-2)
    marking, data = branch_locus_marking(equation)
    assert X(marking) == (x-3)*(x-2)
    assert data['leading_coefficient'] == x-3
    marking, data = branch_locus_marking(y*y-x)
    assert X(marking) == x*(x-1)
    assert data['auxiliary_points'] == (QQ(1),)


def test_actual_inseparable_inclusion_despite_separable_presentation():
    X, x, y = equation_ring()
    F = X.extension(y*y-x, 'y')
    v = X.valuation(GaussValuation(X._ring, QQ.valuation(2)))
    C, = cover_components(F.coerce_map_from(X), [v])
    assert C.function_field().is_separable()
    data = component_residue_degrees(C)
    assert data['degree'] == data['inseparable_degree'] == 2
    assert data['separable_degree'] == 1
    assert data['parameter_image'].derivative() == 0
    assert data['inclusion'] is C.residue_embedding(X)
    with pytest.raises(ValueError, match='actual component residue inclusion'):
        prepare_admissible_cover(QQ.valuation(2), y*y-x)


def test_actual_inclusion_with_nontrivial_separable_upper_presentation():
    A = FunctionField(GF(2), 't')
    X = FunctionField(GF(2), 'u')
    u = X.gen()
    z = PolynomialRing(X, 'z').gen()
    D = X.extension(z*z+z+u, 'z')
    assert D.is_separable()
    data = residue_inclusion_degrees(A.hom([D(u*u)]))
    assert data['degree'] == 4
    assert data['separable_degree'] == data['inseparable_degree'] == 2


def test_residue_degrees_keep_finite_constant_extension():
    A = FunctionField(GF(2), 't')
    X = FunctionField(GF(2), 'u')
    z = PolynomialRing(X, 'z').gen()
    # The declared constants F2 are not full; the residue curve has F4.
    D = X.extension(z*z+z+1, 'z')
    data = residue_inclusion_degrees(A.hom([D(X.gen()**2)]))
    assert data['degree'] == 4
    assert data['separable_degree'] == data['inseparable_degree'] == 2
    # The same extension with full constants explicitly in the presentation.
    E = FunctionField(GF(4, 'a'), 'u')
    data = residue_inclusion_degrees(A.hom([E.gen()**2]))
    assert data['degree'] == 4
    assert data['separable_degree'] == data['inseparable_degree'] == 2


def test_absolute_irreducibility_rejects_new_geometric_constants():
    X, x, y = equation_ring()
    equation = y*y-2*x*x
    assert equation.is_irreducible()
    with pytest.raises(ValueError, match='not geometrically integral'):
        geometric_integrality_check(equation)
    with pytest.raises(ValueError, match='not geometrically integral'):
        prepare_admissible_cover(QQ.valuation(5), equation)


@pytest.mark.parametrize('n,expected', [(2, 1), (3, 3)])
def test_multiplicity_relative_to_ramified_new_constants(n, expected):
    X, x, y = equation_ring()
    data = prepare_admissible_cover(QQ.valuation(5), y**n-5*x)
    before = normalized_admissible_fibre(data, QQ, QQ.valuation(5))
    assert before['source_multiplicities'] == (n,)
    T = PolynomialRing(QQ, 'T').gen()
    L0 = NumberField(T*T-5, 'a')
    after = normalized_admissible_fibre(data, L0, L0.valuation(5))
    assert after['target_multiplicities'] == (1,)
    assert after['source_multiplicities'] == (expected,)
    assert after['m'] == expected
    if n == 2:
        assert check_admissible_resolution(after) is after
        assert after['resolution_check']['passed']
    else:
        with pytest.raises(ValueError, match='source fibre is not reduced'):
            check_admissible_resolution(after)


def test_twist_nonmonic_equation_scaled_lower_coordinate_and_maps():
    X, x, y = equation_ring()
    # Original parameter u=5*x has branch points u=0,1. Both the constant
    # twist 5/3 and the original coordinate survive in the cover equation.
    equation = 3*y*y-5*(5*x)*(5*x-1)
    data = prepare_admissible_cover(QQ.valuation(5), equation)
    assert data['equation'] == equation
    assert data['F_Y'].polynomial() == equation.monic()
    assert data['model'].parameter() == 5*x
    assert data['model'].root_valuation()(x) == -1
    C, = data['components']
    w = C.valuation_extension()
    assert w.embedding(X)(x) == data['F_Y'](x)
    rho = C.residue_embedding(X)
    _, inverse = C.isomorphisms(X)
    v = w.source_valuation()
    for z in rho.domain().gens():
        assert rho(z) == C.reduce(w.embedding(X)(v.lift(inverse(z))))
    fibre = normalized_admissible_fibre(data, QQ, QQ.valuation(5))
    assert fibre['source_multiplicities'] == (2,)


def test_non_kummer_equation_and_number_field_geometry():
    X, x, y = equation_ring()
    data = prepare_admissible_cover(QQ.valuation(5), y**3+y-x*x)
    assert data['F_Y'].genus() == 1
    assert data['residue_checks'][0]['degree'] == 3
    fibre = normalized_admissible_fibre(data, QQ, QQ.valuation(5))
    assert check_admissible_resolution(fibre)['resolution_check']['passed']
    T = PolynomialRing(QQ, 'T').gen()
    K = NumberField(T*T-2, 'a')
    X = FunctionField(K, 'x')
    y = PolynomialRing(X, 'y').gen()
    data = prepare_admissible_cover(K.valuation(3), y*y-X.gen())
    assert data['base'][0] is K
    assert data['integrality_check']['passed']


def test_geometry_input_validation():
    X, x, y = equation_ring()
    with pytest.raises(TypeError, match='univariate polynomial'):
        prepare_admissible_cover(QQ.valuation(5), x)
    with pytest.raises(ValueError, match='degree at least two'):
        prepare_admissible_cover(QQ.valuation(5), y-x)
    with pytest.raises(ValueError, match='irreducible'):
        prepare_admissible_cover(QQ.valuation(5), y*y-x*x)
    with pytest.raises(ValueError, match='nonzero discriminant'):
        branch_locus_marking((y-x)**2)
