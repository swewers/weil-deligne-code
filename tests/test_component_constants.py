r"""Full constants and genera of arithmetic components
==================================================

An integral arithmetic component over `k_M` need not be geometrically
connected. Its function field has a full finite constant field `k_w`,
with a specified inclusion of `k_M`. Genus is measured over `k_w`;
the sum of geometric genera over `k_M` has the extra factor `[k_w:k_M]`.

The tests use actual arithmetic component objects. They check exact embeddings,
coordinate inverses, noncanonical choices, and both splitting and
nonsplitting unramified changes. Smooth cubic and hyperelliptic models
provide independent genus predictions. The long-chain residue remains
supported even though its original lower residue map is inseparable.
Unsupported native arithmetic must raise rather than guess constants.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_component_constants.py
"""

import shutil

import pytest
from sage.all import EllipticCurve, FunctionField, GaussValuation
from sage.all import PolynomialRing, QQ

from geometry_fixtures import (
    CONSTANT_FIXTURES as FIXTURES, check_constant_maps, constant_fixture,
)
from wd_representations_of_curves.local_fields import (
    FixedFieldResult, LocalFieldModel,
)
from wd_representations_of_curves.reduction import (
    base_change_components, reduction_degrees,
)
from wd_representations_of_curves.residue_fields import model_over_full_constants
from wd_representations_of_curves.residual_factorization import _generators


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('hidden_constants', [False, True])
def test_report_max_genus_zero_constant_degree(hidden_constants):
    # Both reductions have genus zero, but their constant degrees differ.
    # With hidden constants, y-x is a square root of 2 in the residue field.
    name = 'report_max_hidden_x' if hidden_constants else 'report_max_conic_x'
    X = FunctionField(QQ, name)
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    f = (y-x)**2-2-5*x if hidden_constants else y*y-x*x-2
    F = X.extension(f, 'y')
    v_K = QQ.valuation(5)
    v = X.valuation(GaussValuation(X._ring, v_K)).extension(F)
    C, = base_change_components([v], QQ, v_K)
    assert reduction_degrees([C], []) == ([2 if hidden_constants else 1], [])
    assert C.genus() == 0


@pytest.mark.parametrize('name', FIXTURES)
def test_constants_and_genus_on_components(name, components):
    d, cs, expected = components(name)
    original = [(C.valuation_extension(), C.function_field(), C.isomorphisms(),
                 C.residue_embedding(d['F'])) for C in cs]
    assert sorted((C.field_of_constants_degree(), C.genus())
                  for C in cs) == expected
    for C, (w, D, maps, rho) in zip(cs, original):
        check_constant_maps(C)
        assert C.valuation_extension() is w
        assert C.function_field() is D
        assert C.isomorphisms() == maps
        assert C.residue_embedding(d['F']) is rho
        assert C.field_of_constants() is C.field_of_constants()
        assert C.field_of_constants_embedding() is C.field_of_constants_embedding()
        assert C.constant_base_field_inclusion() is C.constant_base_field_inclusion()
        assert C.function_field_over_constants() is C.function_field_over_constants()


@pytest.mark.parametrize('prefix', ['constants', 'positive'])
def test_unramified_splitting_and_nonsplitting(prefix, components):
    first = 'constants_trivial' if prefix == 'constants' else 'positive_constants'
    d0, (C,), _ = components(first)
    assert C.field_of_constants_degree() == 2
    assert C.field_of_constants().cardinality() == 25
    for suffix, count, degree in [('split', 2, 1), ('cubic', 1, 2)]:
        d, cs, _ = components(prefix+'_'+suffix)
        assert len(cs) == count
        assert all(D.field_of_constants_degree() == degree for D in cs)
        assert all(D.genus() == C.genus() for D in cs)
        assert sum(D.field_of_constants_degree()*D.genus() for D in cs) == 2*C.genus()
        _, from_C = C.isomorphisms()
        alpha = C.field_of_constants_embedding()(C.field_of_constants().gen())
        for D in cs:
            to_source, _ = D.isomorphisms(d0['F'])
            rho = D.residue_embedding(d0['F'])
            image = rho(to_source(from_C(alpha)))
            # Transport to the full-constant model and recover a constant.
            to_G, from_G = D.isomorphisms_over_constants()
            a = D.field_of_constants()(to_G(image))
            assert from_G(D.function_field_over_constants()(a)) == image
            assert D.field_of_constants_embedding()(a) == image


@pytest.mark.parametrize('name', ['positive_constants', 'positive_split',
                                  'positive_cubic'])
def test_positive_genus_with_full_constants(name, components):
    d, cs, _ = components(name)
    for C in cs:
        w = C.valuation_extension()
        x, y = d['F'](d['X'].gen()), d['curve_y']
        alpha = C.reduce(w.embedding(d['F'])(y*y-x**3-x))
        to_G, _ = C.isomorphisms_over_constants()
        k = C.field_of_constants()
        a = k(to_G(alpha))
        assert a*a == 2
        E = EllipticCurve(k, [1, a])
        assert E.discriminant() != 0
        assert C.genus() == E.genus() == 1
        G = C.function_field_over_constants()
        assert G.degree() == 2
        assert to_G(C.reduce(w.embedding(d['F'])(y)))**2 == (
            to_G(C.reduce(w.embedding(d['F'])(x)))**3
            + to_G(C.reduce(w.embedding(d['F'])(x))) + a)


def test_long_chain_and_inseparable_residue_map(components):
    d, (C,), _ = components('upper_obstruction')
    assert C.valuation_extension().residue_field().polynomial().derivative() == 0
    assert C.function_field().is_separable()
    assert C.field_of_constants().cardinality() == 256
    assert C.field_of_constants_degree() == 8
    assert C.genus() == 0
    w = C.valuation_extension()
    B = w.domain().base_field()
    lower = C.residue_embedding(B)
    G = C.function_field_over_constants()
    to_G, _ = C.isomorphisms_over_constants()
    image = to_G(lower(lower.domain().gen()))
    assert image.derivative() == 0
    assert image not in C.field_of_constants()
    assert G.degree() == 1
    check_constant_maps(C)


@pytest.mark.parametrize('shift', [1, 2])
def test_changed_separating_coordinates(shift, components):
    _, (original,), _ = components('positive_constants')
    d, expected = constant_fixture('positive_constants', shift=shift)
    C, = base_change_components([d['vY']], d['M'], d['vM'])
    assert [(C.field_of_constants_degree(), C.genus())] == expected
    assert C.field_of_constants_degree() == original.field_of_constants_degree()
    assert C.genus() == original.genus()
    check_constant_maps(C)


def test_changed_finite_constant_coordinates(components):
    _, (C,), _ = components('positive_constants')
    k, D = C.field_of_constants(), C.function_field()
    rho = C.field_of_constants_embedding()
    sigma = k.hom([k.gen()**k.characteristic()], k)
    G, forward, inverse = model_over_full_constants(D, k, rho*sigma)
    assert inverse(G(k.gen())) == rho(sigma(k.gen())) != rho(k.gen())
    assert G.genus() == C.genus() == 1
    for z in _generators(D):
        assert inverse(forward(z)) == z
    for z in _generators(G):
        assert forward(inverse(z)) == z
    assert C.field_of_constants_embedding() is rho


@pytest.mark.parametrize('certified', [False, True])
def test_constant_queries_preserve_fixed_field_status(certified):
    a = PolynomialRing(QQ, 'a').gen()
    model = LocalFieldModel(5, a*a-5)
    field = FixedFieldResult(model, object(), certified, {'fixture': 'constants'})
    F = FunctionField(QQ, 'x')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    C, = base_change_components([v], field)
    check_constant_maps(C)
    assert C.genus() == 0
    assert C.valuation_extension().field_model() is field
    assert C.valuation_extension().field_verification() == (
        'full' if certified else 'candidate')


def test_unsupported_full_constants_are_not_guessed(monkeypatch):
    d, _ = constant_fixture('positive_constants')
    C, = base_change_components([d['vY']], d['M'], d['vM'])

    def unsupported(*args, **kwds):
        raise NotImplementedError('native exact constant-field obstruction')

    monkeypatch.setattr(C.function_field(), 'exact_constant_field', unsupported)
    with pytest.raises(NotImplementedError, match='full constants') as error:
        C.field_of_constants()
    assert 'native exact constant-field obstruction' in str(error.value.__cause__)
    with pytest.raises(NotImplementedError, match='full constants'):
        C.genus()


def test_optional_nonrational_constants_and_genus():
    if not shutil.which('magma'):
        pytest.skip('optional Magma executable unavailable')
    from wd_representations_of_curves.backends.magma import (
        factor_residual_polynomial,
    )

    def fallback(f):
        try:
            return factor_residual_polynomial(f)
        except RuntimeError as error:
            if 'Magma is unavailable' in str(error):
                pytest.skip(str(error))
            raise

    d, expected = constant_fixture('nonrational', fallback)
    cs = base_change_components([d['vY']], d['M'], d['vM'], fallback=fallback)
    assert [(C.field_of_constants_degree(), C.genus()) for C in cs] == expected
    for C in cs:
        check_constant_maps(C)


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def components():
    data = {}

    def get(name):
        if name not in data:
            d, expected = constant_fixture(name)
            cs = base_change_components([d['vY']], d['M'], d['vM'])
            data[name] = d, cs, expected
        return data[name]
    return get
