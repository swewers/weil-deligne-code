r"""Arithmetic closed points in normalized base-change fibres
========================================================

An outgoing branch is supplied as a component valuation together with
a closed-point valuation on its residue field. Its inverse image under
normalized base change is the set of extensions of that point to every
component above it. Ramification and inseparability affect the valuation
normalization, but never repeat a point in this set.

These tests use exact component fields and the actual residue maps.
Independent polynomial factorization and elliptic coordinates check
splitting, retained nonrational points and fibres at infinity. Prime-ideal
tests must distinguish points sharing a local uniformizer. Successive
unramified extensions use retained coordinate maps and agree with a
direct extension. Degree queries include the full constants once and
respect the specified arithmetic base; no graph incidence is inferred.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_branches.py
"""

import shutil

import pytest
from sage.all import (
    FunctionField, GaussValuation, NumberField, PolynomialRing, QQ,
)
from sage.rings.valuation.trivial_valuation import TrivialValuation

from geometry_fixtures import (
    BRANCH_FIXTURES as FIXTURES, branch_fixture,
)
from wd_representations_of_curves.covers import cover_components
from wd_representations_of_curves.local_fields import (
    FixedFieldResult, LocalFieldModel,
)
from wd_representations_of_curves.reduction import (
    base_change_components, frobenius_fixed_counts, lift_outgoing_branches,
    reduction_degrees,
)
from wd_representations_of_curves.residual_factorization import _generators


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('unramified', [False, True])
def test_constant_inclusion_in_a_quotient_point_residue(unramified):
    T = PolynomialRing(QQ, 'T').gen()
    K = NumberField(T*T+T+1, 'a') if unramified else QQ
    X = FunctionField(K, 'x')
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y*y+y-X.gen(), 'y')
    v = X.valuation(GaussValuation(X._ring, K.valuation(2)))
    C, = cover_components(F.coerce_map_from(X), [v])
    D = v.residue_field()
    t, a = D.gen(), D.constant_base_field().gen()
    prime = t+a if unramified else t*t+t+1
    b, = lift_outgoing_branches([(v, D.valuation(prime))], [C])
    # Both fibres have a quotient field over F_4 as their raw residue.
    raw = b.valuation().residue_field()
    assert raw.cardinality() == 16 and raw.base_ring().cardinality() == 4
    rho = b.constant_base_field_embedding()
    assert rho.codomain() is raw is b.residue_field()
    k = C.constant_base_field()
    for z in k:
        assert rho(z) == b.valuation().reduce(C.constant_base_field_embedding()(z))
    assert b.absolute_degree() == (2 if unramified else 4)
    assert b.frobenius_fixed_count(4) == b.absolute_degree()


@pytest.mark.parametrize('name', FIXTURES)
def test_complete_branch_fibres(name, fixtures):
    d, branch, expected, cs = fixtures(name)
    lifts = lift_outgoing_branches([branch], cs)
    q = cs[0].constant_base_field().cardinality()
    assert sorted(b.valuation().residue_field().cardinality() for b in lifts) == [
        q**degree for degree in expected]
    assert len(lifts) == len(expected)
    component_degrees, branch_degrees = reduction_degrees(cs, lifts)
    assert sorted(branch_degrees) == expected
    for a in (1, 2, 3, 4):
        assert frobenius_fixed_counts(cs, lifts, a) == (
            sum(C.frobenius_component_count(a) for C in cs),
            sum(b.frobenius_fixed_count(a) for b in lifts))
        assert sum(b.frobenius_fixed_count(a) for b in lifts) == sum(
            degree for degree in expected if a % degree == 0)
    for b in lifts:
        assert b.source_branch() is branch
        assert b.component() in cs
        assert b.component().valuation_extension().source_valuation() is branch[0]
        assert b.residue_embedding() is b.component().residue_embedding(d['F'])
        assert b.source_isomorphisms() == b.component().isomorphisms(d['F'])
        i = b.constant_base_field_embedding()
        j = b.component().constant_base_field_embedding()
        assert i.domain() is j.domain()
        assert i.codomain() is b.residue_field()
        assert i(i.domain().gen()) == b.valuation().reduce(j(i.domain().gen()))
        to_D, _ = b.source_isomorphisms()
        v, w = branch[1], b.valuation()
        for z in _generators(v.domain()) + [v.uniformizer()]:
            assert w(b.residue_embedding()(to_D(z))) == v(z)
            if z != -1:
                f = (z*z+z+1)/(z+1)
                assert w(b.residue_embedding()(to_D(f))) == v(f)
    # The defectless formula is weighted by ramification; the point set is not.
    field_degree = 1 if name in ('constants_split', 'positive_split') else 2
    source_size = branch[1].residue_field().cardinality()
    for C in cs:
        ef = sum(branch[1].value_group().gen()/b.valuation().value_group().gen()
                 * b.residue_field().cardinality().log(source_size)
                 for b in lifts if b.component() is C)
        assert ef == field_degree


@pytest.mark.parametrize('name', ['rational_split', 'rational_nonsplit'])
def test_independent_rational_factorization(name, fixtures):
    _, branch, _, cs = fixtures(name)
    C, = cs
    k = C.constant_base_field()
    t = PolynomialRing(k, 't').gen()
    f = t*t-2 if name == 'rational_split' else t**3+t+1
    lifts = lift_outgoing_branches([branch], cs)
    assert len(lifts) == len(f.factor())
    assert sorted(b.place().degree() for b in lifts) == sorted(
        h.degree() for h, _ in f.factor())


def test_uniformizer_zeros_do_not_identify_a_branch(fixtures):
    d, branch, _, cs = fixtures('elliptic_selected')
    C, = cs
    D = branch[1].domain()
    x, y = D(D.rational_function_field().gen()), D.gen()
    sign = branch[1].reduce(y)
    assert sign in (1, -1) and len(x.zeros()) == 2
    b, = lift_outgoing_branches([branch], cs)
    to_D, _ = b.source_isomorphisms()
    image = b.residue_embedding()(to_D(y-D(sign)))
    assert b.valuation()(image) > 0
    assert b.valuation()(b.residue_embedding()(to_D(y+D(sign)))) == 0


@pytest.mark.parametrize('name', ['ramified_single', 'inseparable',
                                 'inseparable_nonrational', 'inseparable_infinity'])
def test_ramification_has_no_point_multiplicity(name, fixtures):
    _, branch, _, cs = fixtures(name)
    b, = lift_outgoing_branches([branch], cs)
    D = b.residue_embedding().domain()
    t = D.gen()
    image = b.residue_embedding()(t)
    if name.startswith('inseparable'):
        assert image.derivative() == 0  # Both field models are separable.
        assert D is D.rational_function_field()
        assert image.parent() is image.parent().rational_function_field()
    pi = branch[1].uniformizer()
    image_pi = b.residue_embedding()(b.source_isomorphisms()[0](pi))
    assert image_pi.valuation(b.place()) == 2
    assert b.valuation()(image_pi) == 1
    assert b.valuation().value_group().gen() == QQ(1)/2


@pytest.mark.parametrize('scale', [QQ(1)/2, QQ(3)])
def test_normalization_and_set_theoretic_duplicates(scale, fixtures):
    _, branch, _, cs = fixtures('rational_split')
    scaled = (branch[0], branch[1].scale(scale))
    lifts = lift_outgoing_branches([scaled, branch, scaled], cs+cs)
    assert len(lifts) == 2
    assert reduction_degrees(cs+cs, lifts+lifts) == ([1], [1, 1])
    for b in lifts:
        assert b.source_branch() is scaled
        pi = scaled[1].uniformizer()
        assert b.valuation()(b.residue_embedding()(pi)) == scaled[1](pi)


def test_constant_embeddings_select_different_points(fixtures):
    d, _, _, cs = fixtures('constants_split')
    D = d['vY'].residue_field()
    B = D.rational_function_field()
    t, alpha = B.gen(), D.gen()
    bar_v, = [v for v in B.valuation(t*t-2).extensions(D)
              if v(D(t)-alpha) > 0]
    lifts = lift_outgoing_branches([(d['vY'], bar_v)], cs)
    assert len(lifts) == 2
    images = []
    for b in lifts:
        to_D, _ = b.source_isomorphisms()
        coordinate = b.residue_embedding()(to_D(D(t)))
        constant = b.residue_embedding()(to_D(alpha))
        assert b.valuation()(coordinate-constant) > 0
        assert b.valuation()(coordinate+constant) == 0
        images.append(constant)
    assert images[0] == -images[1] and images[0] != images[1]


@pytest.mark.parametrize('extra_constants,degree', [(False, 2), (False, 3),
                                                   (True, 2), (True, 3)])
def test_further_unramified_base_change(extra_constants, degree):
    F = FunctionField(QQ, 'x')
    x = F._ring.gen()
    gv = GaussValuation(F._ring, QQ.valuation(5))
    v = F.valuation(gv.augmentation(x*x-2, 1) if extra_constants else gv)
    a = PolynomialRing(QQ, 'a').gen()
    M = NumberField(a*a-5, 'a')
    b = PolynomialRing(M, 'b').gen()
    N = M.extension(b*b-2 if degree == 2 else b**3+b+1, 'b')
    vM, vN = M.valuation(5), M.valuation(5).extension(N)
    D = v.residue_field()
    t = D.gen()
    bar_v = D.valuation(t if extra_constants else t*t-2)
    C, = base_change_components([v], M, vM)
    first = lift_outgoing_branches([(v, bar_v)], [C])
    staged_cs = base_change_components(
        [C.valuation_extension().valuation()], N, vN)
    staged = lift_outgoing_branches(first, staged_cs)
    direct_cs = base_change_components([v], N, vN)
    direct = lift_outgoing_branches([(v, bar_v)], direct_cs)
    assert len(staged) == len(direct) == (2 if degree == 2 else 1)
    assert reduction_degrees(staged_cs, staged) == reduction_degrees(
        direct_cs, direct)
    for a in (1, 2, 3):
        assert frobenius_fixed_counts(staged_cs, staged, a) == (
            frobenius_fixed_counts([C], first, degree*a))
    for A in staged:
        assert A.source_branch() in first
        matches = [B for B in direct
                   if A.component().valuation_extension().valuation()
                   == B.component().valuation_extension().valuation()
                   and A.place() == B.place()]
        B, = matches
        prior = A.source_branch()
        _, from_C = C.isomorphisms()
        to_A, _ = A.source_isomorphisms()
        for z in _generators(bar_v.domain()) + [bar_v.uniformizer()]:
            initial = prior.residue_embedding()(prior.source_isomorphisms()[0](z))
            image = A.residue_embedding()(to_A(from_C(initial)))
            direct_image = B.residue_embedding()(B.source_isomorphisms()[0](z))
            assert image == direct_image
            assert A.valuation()(image) == B.valuation()(image) == bar_v(z)


@pytest.mark.parametrize('certified', [False, True])
def test_fixed_field_status_is_retained(certified):
    a = PolynomialRing(QQ, 'a').gen()
    model = LocalFieldModel(5, a*a-5)
    field = FixedFieldResult(model, object(), certified, {'fixture': 'branches'})
    F = FunctionField(QQ, 'x')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    C, = base_change_components([v], field)
    D = v.residue_field()
    b, = lift_outgoing_branches([(v, D.valuation(D.gen()))], [C])
    assert b.component() is C
    w = b.component().valuation_extension()
    assert w.field_model() is field
    assert w.field_verification() == ('full' if certified else 'candidate')
    assert reduction_degrees([C], [b]) == ([1], [1])
    assert w.field_model() is field


def test_empty_and_invalid_inputs(fixtures):
    d, branch, _, cs = fixtures('rational_split')
    assert lift_outgoing_branches([], cs) == ()
    with pytest.raises(ValueError, match='nonempty'):
        lift_outgoing_branches([branch], [])
    with pytest.raises(TypeError, match='ComponentResidueField'):
        lift_outgoing_branches([branch], [object()])
    for bad in [object(), TrivialValuation(branch[1].domain())]:
        with pytest.raises(ValueError, match='nontrivial discrete'):
            lift_outgoing_branches([(branch[0], bad)], cs)
    wrong = d['F'].valuation(GaussValuation(d['F']._ring, QQ.valuation(3)))
    with pytest.raises(ValueError, match='no component'):
        lift_outgoing_branches([(wrong, branch[1])], cs)
    H = FunctionField(branch[1].domain().constant_base_field(), 'other')
    with pytest.raises(ValueError, match='raw residue field'):
        lift_outgoing_branches([(branch[0], H.valuation(H.gen()))], cs)
    _, _, _, other = fixtures('inseparable')
    with pytest.raises(ValueError, match='same source, target'):
        lift_outgoing_branches([branch], cs+other)


def test_native_failure_is_not_an_empty_fibre(monkeypatch, fixtures):
    import wd_representations_of_curves.reduction as reduction
    _, branch, _, cs = fixtures('elliptic_selected')

    def unsupported(P):
        raise NotImplementedError('native valuation construction unavailable')

    monkeypatch.setattr(reduction, 'valuation_at_place', unsupported)
    with pytest.raises(NotImplementedError, match='native valuation construction'):
        lift_outgoing_branches([branch], cs)


def test_optional_nonrational_lifting():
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

    d, branch, expected = branch_fixture('nonrational', fallback)
    cs = base_change_components([d['vY']], d['M'], d['vM'], fallback=fallback)
    bs = lift_outgoing_branches([branch], cs)
    assert sorted(b.absolute_degree() for b in bs) == expected == [1]
    for b in bs:
        to_source, _ = b.component().isomorphisms(d['F'])
        pi = to_source(branch[1].uniformizer())
        assert b.valuation()(b.residue_embedding()(pi)) == (
            branch[1](branch[1].uniformizer()))


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def fixtures():
    retained = {}

    def get(name):
        if name not in retained:
            d, branch, expected = branch_fixture(name)
            cs = base_change_components([d['vY']], d['M'], d['vM'])
            retained[name] = d, branch, expected, cs
        return retained[name]
    return get
