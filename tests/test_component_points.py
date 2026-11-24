r"""Projective points and Frobenius on normalized arithmetic components
===================================================================

An arithmetic component with constant degree `d` contributes no points
or fixed geometric components at degrees not divisible by `d`. At the
other degrees all conjugate components contribute. The counts concern
the smooth projective normalization, so points at infinity are included.
The geometric trace is `(1+q^a)c_a-P_a`; the arithmetic trace is its
quotient by `q^a`, for the specified arithmetic base cardinality `q`.

These tests use actual component valuations and retained constant-field
maps. Independent elliptic traces and direct finite-field enumeration
check the counts, including a connected curve without rational points.
They compare splitting and nonsplitting unramified changes and feed
actual counts to the existing weight-one reconstruction, without new arithmetic
or representation-theoretic oracles. Optional Magma serves only the
existing nonrational valuation fixture. The positive_cubic point-count
regression is marked slow; run it explicitly with ``-m slow``.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_component_points.py
"""

import shutil

import pytest
from sage.all import (
    CyclicPermutationGroup, EllipticCurve, FunctionField, GF, GaussValuation,
    NumberField, PolynomialRing, QQ, RR, ZZ,
)

from geometry_fixtures import (
    constant_fixture,
)
from geometry_fixtures import (
    point_fixture,
)
from wd_representations_of_curves.galois_data import GaloisContext
from wd_representations_of_curves.local_fields import (
    FixedFieldResult, LocalFieldModel,
)
from wd_representations_of_curves.reduction import (
    base_change_components, normalized_fibre_counts,
)
from wd_representations_of_curves.residue_fields import model_over_full_constants
from wd_representations_of_curves.weight_one import (
    weight_one_frobenius_trace, weight_one_representation,
)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('name,degree', [('split_trivial', 1),
                                       ('constants_trivial', 2),
                                       ('upper_obstruction', 8)])
def test_rational_components_and_zero_degrees(name, degree, components):
    _, cs, powers = components(name)
    C, = cs
    q = C.constant_base_field().cardinality()
    assert C.field_of_constants_degree() == degree
    for a in powers:
        fixed = degree if a % degree == 0 else 0
        c, points = normalized_fibre_counts(cs, a)
        assert c == fixed
        assert points == fixed*(q**a+1)
        assert c in ZZ and points in ZZ
        assert weight_one_frobenius_trace(q, [(degree, 0)], points, a) == 0
    if name == 'upper_obstruction':
        f = C.valuation_extension().residue_field().polynomial()
        assert f.derivative() == 0
        assert normalized_fibre_counts(cs, 8) == (8, 2056)


@pytest.mark.parametrize('name,trace', [('good_trivial', -3), ('good_elliptic', 1)])
def test_elliptic_traces_in_both_conventions(name, trace, components):
    _, cs, powers = components(name)
    C, = cs
    q = C.constant_base_field().cardinality()
    h = lambda x: x**3+x+1 if name == 'good_trivial' else x**3+3*x+2
    for a in powers:
        field = GF(q**a, 'z')
        count = _hyperelliptic_points(field, h)
        c, points = normalized_fibre_counts(cs, a)
        expected_trace = _elliptic_power_sum(q, trace, a)
        assert c == 1 and points == count == q**a+1-expected_trace
        assert (1+q**a)*c-points == expected_trace
        assert weight_one_frobenius_trace(q, [(1, 1)], points, a) == (
            QQ(expected_trace)/q**a)
    if name == 'good_elliptic':
        assert [C.number_of_rational_points(a) for a in (1, 2)] == [5, 35]


def test_elliptic_reduction_over_unramified_quadratic_base():
    # The curve descends to F_5 with trace 1. Over F_25 its trace is
    # 1^2-2*5=-9, and over F_625 it is (-9)^2-2*25=31.
    t = PolynomialRing(QQ, 't').gen()
    K = NumberField(t*t-2, 'a')
    vK = K.valuation(5)
    X = FunctionField(K, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y*y-x**3-3*x-2, 'y')
    v = X.valuation(GaussValuation(X._ring, vK)).extension(F)
    cs = base_change_components([v], K, vK)
    C, = cs
    assert C.constant_base_field().cardinality() == 25
    assert C.field_of_constants_degree() == 1 and C.genus() == 1
    assert normalized_fibre_counts(cs, 1) == (1, 35)
    assert normalized_fibre_counts(cs, 2) == (1, 595)
    assert weight_one_frobenius_trace(25, [(1, 1)], 35, 1) == QQ(-9)/25


def test_positive_genus_extra_constants(components):
    d, (C,), powers = components('positive_constants')
    w = C.valuation_extension()
    x, y = d['F'](d['X'].gen()), d['curve_y']
    alpha = C.reduce(w.embedding(d['F'])(y*y-x**3-x))
    to_G, _ = C.isomorphisms_over_constants()
    k = C.field_of_constants()
    a0 = k(to_G(alpha))
    assert a0*a0 == 2
    E = EllipticCurve(k, [1, a0])
    assert E.cardinality() == 17
    assert _hyperelliptic_points(k, lambda x: x**3+x+a0) == 17
    for a in powers:
        c, points = normalized_fibre_counts([C], a)
        geometric = 2*_elliptic_power_sum(25, 9, a//2) if a % 2 == 0 else 0
        assert c == (2 if a % 2 == 0 else 0)
        assert points == (5**a+1)*c-geometric
        assert weight_one_frobenius_trace(5, [(2, 1)], points, a) == (
            QQ(geometric)/5**a)
    assert C.number_of_rational_points(2) == 34  # Includes both conjugates.


@pytest.mark.parametrize('name,extension_degree', [
    ('positive_split', 2),
    pytest.param('positive_cubic', 3, marks=pytest.mark.slow),
])
def test_unramified_change_compatibility(name, extension_degree, components):
    _, original, _ = components('positive_constants')
    _, changed, powers = components(name)
    assert sum(C.field_of_constants_degree()*C.genus() for C in changed) == 2
    q = changed[0].constant_base_field().cardinality()
    assert q == 5**extension_degree
    for a in powers:
        count = normalized_fibre_counts(changed, a)
        expected = normalized_fibre_counts(original, extension_degree*a)
        assert count == expected
        pairs = [(C.field_of_constants_degree(), C.genus()) for C in changed]
        original_trace = weight_one_frobenius_trace(
            5, [(2, 1)], expected[1], extension_degree*a)
        assert weight_one_frobenius_trace(q, pairs, count[1], a) == original_trace


@pytest.mark.parametrize('name', ['genus_two', 'pointless'])
def test_genus_two_and_projective_points_at_infinity(name, components):
    _, (C,), powers = components(name)
    q = C.constant_base_field().cardinality()
    assert C.genus() == 2 and C.field_of_constants_degree() == 1
    for a in powers:
        field = GF(q**a, 'z')
        if name == 'genus_two':
            expected = _hyperelliptic_points(field, lambda x: x**5+x+1)
        else:
            expected = _hyperelliptic_points(
                field, lambda x: 2*(x**3-x)**2+2, even_leading=field(2))
        assert C.number_of_rational_points(a) == expected
    if name == 'pointless':
        assert normalized_fibre_counts([C], 1) == (1, 0)
        field = GF(9, 'z')
        affine = sum(_square_roots(2*(x**3-x)**2+2) for x in field)
        assert C.number_of_rational_points(2) == affine+2


def test_disjoint_union_and_weight_one_reconstruction(components):
    _, (C,), _ = components('good_elliptic')
    _, (D,), _ = components('constants_trivial')
    for a in (1, 2, 3, 4):
        c, points = normalized_fibre_counts([C, D], a)
        assert c == 1+(2 if a % 2 == 0 else 0)
        assert points == (C.number_of_rational_points(a)
                          + D.number_of_rational_points(a))
        assert weight_one_frobenius_trace(5, [(1, 1), (2, 0)], points, a) == (
            QQ(_elliptic_power_sum(5, 1, a))/5**a)
    group = CyclicPermutationGroup(1)
    context = GaloisContext(object(), group, group, group.one())
    W = weight_one_representation(
        context, 5, lambda J: [(1, 1)],
        lambda r, h: ([(1, 1)], C.number_of_rational_points(r)))
    assert W.dimension() == 2
    for r in (1, 2, 3, 4):
        for sign in (1, -1):
            value = sum(rho.character()(group.one())
                        * psi.frobenius_value()**(sign*r)
                        for rho, psi in W.summands())
            expected = _elliptic_power_sum(5, 1, r)
            if sign == 1:
                expected = QQ(expected)/5**r
            assert value == expected


@pytest.mark.parametrize('shift', [1, 2])
def test_coordinate_independence(shift, components):
    _, (original,), _ = components('positive_constants')
    d, _ = constant_fixture('positive_constants', shift=shift)
    C, = base_change_components([d['vY']], d['M'], d['vM'])
    assert [C.number_of_rational_points(a) for a in (1, 2, 3, 4)] == [
        original.number_of_rational_points(a) for a in (1, 2, 3, 4)]
    k = C.field_of_constants()
    rho = C.field_of_constants_embedding()
    sigma = k.hom([k.gen()**5], k)
    G, _, _ = model_over_full_constants(C.function_field(), k, rho*sigma)
    assert 2*G.number_of_rational_places(1) == C.number_of_rational_points(2)
    assert C.field_of_constants_embedding() is rho


@pytest.mark.parametrize('bad', [0, -1, QQ(1)/2, 1.0, RR(1), GF(5)(1), None])
def test_invalid_extension_degree(bad, components):
    _, cs, _ = components('constants_trivial')
    with pytest.raises(ValueError):
        cs[0].number_of_rational_points(bad)
    with pytest.raises(ValueError):
        cs[0].frobenius_component_count(bad)
    with pytest.raises(ValueError):
        normalized_fibre_counts(cs, bad)


def test_invalid_collections_and_distinct_arithmetic_bases(components):
    with pytest.raises(ValueError, match='nonempty'):
        normalized_fibre_counts([])
    with pytest.raises(TypeError, match='ComponentResidueField'):
        normalized_fibre_counts([object()])
    _, cs, _ = components('good_unramified')
    _, ds, _ = components('pointless')
    with pytest.raises(ValueError, match='same exact field and place'):
        normalized_fibre_counts(cs+ds)
    F = FunctionField(QQ, 't')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    a = PolynomialRing(QQ, 'a').gen()
    M, N = NumberField(a*a-2, 'a'), NumberField(a*a-3, 'b')
    C, = base_change_components([v], M, M.valuation(5))
    D, = base_change_components([v], N, N.valuation(5))
    assert C.constant_base_field().cardinality() == 25
    assert D.constant_base_field().cardinality() == 25
    with pytest.raises(ValueError, match='same exact field and place'):
        normalized_fibre_counts([C, D])
    M = NumberField(a*a-6, 'c')
    places = QQ.valuation(5).extensions(M)
    for place in places:
        with pytest.raises(ValueError, match='unique place'):
            base_change_components([v], M, place)


@pytest.mark.parametrize('certified', [False, True])
def test_queries_preserve_provenance(certified):
    a = PolynomialRing(QQ, 'a').gen()
    model = LocalFieldModel(5, a*a-5)
    field = FixedFieldResult(model, object(), certified, {'fixture': 'points'})
    F = FunctionField(QQ, 'x')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    C, = base_change_components([v], field)
    w, D, maps = C.valuation_extension(), C.function_field(), C.isomorphisms()
    rho = C.constant_base_field_embedding()
    assert normalized_fibre_counts([C], 2) == (1, 26)
    assert C.valuation_extension() is w and C.function_field() is D
    assert C.isomorphisms() == maps
    assert C.constant_base_field_embedding() is rho
    assert w.field_model() is field
    assert w.field_verification() == ('full' if certified else 'candidate')


def test_only_full_constant_model_is_counted(monkeypatch, components):
    _, (C,), _ = components('positive_constants')
    G = C.function_field_over_constants()
    assert G is not C.function_field()

    def unsupported(*args, **kwargs):
        raise NotImplementedError('point counting unavailable in test model')

    monkeypatch.setattr(C.function_field(), 'number_of_rational_places',
                        unsupported)
    assert C.number_of_rational_points(2) == 34
    monkeypatch.setattr(G, 'number_of_rational_places', unsupported)
    assert C.number_of_rational_points(1) == 0
    with pytest.raises(NotImplementedError, match='full constants') as error:
        C.number_of_rational_points(2)
    assert 'unavailable in test model' in str(error.value.__cause__)


def test_optional_nonrational_point_counts():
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

    d, _ = point_fixture('nonrational', fallback)
    C, = base_change_components([d['vY']], d['M'], d['vM'], fallback=fallback)
    # q = y^2-(x^3-x), z = q/3 has z^2+z+x=0 in the residue.
    # Eliminating x and dividing y by z-1 gives y'^2=2z^4+z^3+z.
    # This squarefree quartic has two rational points at infinity over F_9.
    field = GF(9, 'z')
    expected = _hyperelliptic_points(
        field, lambda z: 2*z**4+z**3+z, even_leading=field(2))
    assert C.field_of_constants_degree() == 1 and C.genus() == 1
    assert C.number_of_rational_points() == expected


# -----------------------------------------------------------------------------
# Fixtures and helpers
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def components():
    data = {}

    def get(name):
        if name not in data:
            d, powers = point_fixture(name)
            cs = base_change_components([d['vY']], d['M'], d['vM'])
            data[name] = d, cs, powers
        return data[name]
    return get


def _square_roots(a):
    return 1 if a == 0 else 2 if a.is_square() else 0


def _hyperelliptic_points(k, h, even_leading=None):
    infinity = 1 if even_leading is None else _square_roots(k(even_leading))
    return infinity+sum(_square_roots(h(x)) for x in k)


def _elliptic_power_sum(q, trace, a):
    previous, current = 2, trace
    for _ in range(1, a):
        previous, current = current, trace*current-q*previous
    return current
