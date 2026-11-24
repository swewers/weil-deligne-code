r"""Normalized cover models and inverse images of outgoing branches
==============================================================

For a finite cover, every extension of a component valuation belongs
to the normalized model over the original local field. On its residue
curves, outgoing branches pull back as a set of closed points, preserving
their arithmetic residue fields and ignoring ramification multiplicities.

The genuine rational model in ``finite_covers`` has three components and
two branches, independently predicted from its equations. Its two source
orientations check both finite and infinite residue points. The good
elliptic example has no branches. Separate diagnostic points for the
cover `y^2=x` test splitting, nonrational points and inseparability;
these points are not claimed to be outgoing branches of a curve model.
Negative tests distinguish supplied geometric assertions from computed
degree/restriction checks, and preserve the coordinator's certification.

EXAMPLES:

Run from code/; the complete WD cases explicitly select Magma::

    sage -python -m pytest -q -p no:cacheprovider tests/test_covers.py
"""

import shutil
from unittest.mock import Mock, patch

import pytest
from sage.all import FunctionField, GaussValuation, NumberField, PolynomialRing, QQ

from examples.finite_covers import cover_example, cover_fixture
from examples.elliptic_curves import multiplicative_fixture
from examples.genus_four import section5_1_fixture
from wd_representations_of_curves import covers
from wd_representations_of_curves.galois_data import LocalGaloisData
from wd_representations_of_curves.models_of_projective_line import (
    ModelOfProjectiveLine,
)
from wd_representations_of_curves.reduction import lift_outgoing_branches


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def oracle():
    if not shutil.which('magma'):
        pytest.skip('the explicitly selected local oracle requires Magma')
    return LocalGaloisData(5, PolynomialRing(QQ, 't').gen())


@pytest.mark.parametrize('orientation', ['outward', 'inward'])
def test_actual_branches_for_both_orientations(orientation):
    base, i, V, B = cover_fixture('rational', orientation)
    cs = covers.cover_components(i, V+[V[0]])
    assert len(cs) == 3
    assert [C.genus() for C in cs] == [0, 0, 0]
    bs = lift_outgoing_branches(B+B, cs)
    assert len(bs) == 2 and [b.absolute_degree() for b in bs] == [1, 1]
    assert [b.frobenius_fixed_count(3) for b in bs] == [1, 1]
    # Outward branches lie on different components, inward ones on the conic.
    assert (bs[0].component() is bs[1].component()) == (orientation == 'inward')
    for C in cs:
        w = C.valuation_extension()
        v = w.source_valuation()
        assert w.domain() is i.codomain()
        assert w.restriction(i.domain()) is v
        assert w.valuation().restriction(i.domain()) == v
        assert w.embedding(i.domain()) is i
        assert w.restriction(QQ) == base[1]
        assert w.field_model() is None and w.field_verification() == 'supplied'
        assert w.restriction_certificate()['kind'] == 'cover'
        rho = C.residue_embedding(i.domain())
        to_D, from_D = C.isomorphisms(i.domain())
        for z in rho.domain().gens():
            assert rho(z) == C.reduce(i(v.lift(from_D(z))))
        assert C.constant_base_field_embedding().domain().cardinality() == 5
    for b in bs:
        bv = b.source_branch()[1]
        pi = b.source_isomorphisms()[0](bv.uniformizer())
        assert b.valuation()(b.residue_embedding()(pi)) == bv(bv.uniformizer())


@pytest.mark.parametrize('p,poly,degrees,step', [
    (5, 'x-1', [1, 1], 1),
    (5, 'x-2', [2], 1),
    (5, 'x^2+x+1', [2, 2], 1),
    (5, 'x', [1], QQ(1)/2),
    (5, '1/x', [1], QQ(1)/2),
    (2, 'x', [1], QQ(1)/2),
    (2, 'x^2+x+1', [2], QQ(1)/2),
    (2, '1/x', [1], QQ(1)/2),
])
def test_closed_fibres_including_inseparable(p, poly, degrees, step):
    i, v = _quadratic_cover(p)
    C, = covers.cover_components(i, [v])
    D = v.residue_field()
    point = D.valuation(D(poly))
    bs = lift_outgoing_branches([(v, point)], [C])
    assert sorted(b.absolute_degree() for b in bs) == degrees
    assert all(b.valuation().value_group().gen() == step for b in bs)
    assert all(b.valuation()(b.residue_embedding()(D(poly))) == 1 for b in bs)
    if p == 2:
        # Normalization makes the curve separable, not the cover residue map.
        E = C.function_field()
        assert E.is_separable()
        assert C.residue_embedding(i.domain())(D.gen()) == C.reduce(
            i.codomain().gen())**2


def test_component_ramification_and_extra_constants():
    for rhs, e, f, constants in [('5*x', 2, 1, 1), ('2+5*x', 1, 2, 2)]:
        i, v = _quadratic_cover(5, rhs)
        C, = covers.cover_components(i, [v])
        w = C.valuation_extension()
        assert (w.ramification_index(), w.residue_degree()) == (e, f)
        assert C.field_of_constants_degree() == constants
        D = v.residue_field()
        b, = lift_outgoing_branches([(v, D.valuation(D.gen()))], [C])
        assert b.absolute_degree() == constants
        assert b.constant_base_field_embedding().domain().cardinality() == 5


def test_identity_cover():
    base, i, V, B = cover_fixture('rational')
    X = i.domain()
    cs = covers.cover_components(X.coerce_map_from(X), V)
    bs = lift_outgoing_branches(B, cs)
    assert len(cs) == 2 and len(bs) == 1


@pytest.mark.parametrize('c,q', [(2, 25), (5, 5)])
def test_cover_and_branch_maps_over_number_field(c, q):
    # y^2=x is rational, and x=1 has the two rational preimages y=+/-1.
    a = PolynomialRing(QQ, 'a').gen()
    K = NumberField(a*a-c, 'a')
    vK = K.valuation(5)
    X = FunctionField(K, 'x')
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y*y-X.gen(), 'y')
    v = X.valuation(GaussValuation(X._ring, vK))
    C, = covers.cover_components(F.coerce_map_from(X), [v])
    w = C.valuation_extension()
    assert (w.ramification_index(), w.residue_degree()) == (1, 2)
    assert w.restriction(K) == vK and w.embedding(K)(K.gen()) == F(K.gen())
    assert C.constant_base_field().cardinality() == q
    assert C.genus() == 0 and C.field_of_constants_degree() == 1
    D = v.residue_field()
    bs = lift_outgoing_branches([(v, D.valuation(D.gen()-1))], [C])
    assert sorted(b.absolute_degree() for b in bs) == [1, 1]
    model = ModelOfProjectiveLine([v])
    # Check the cover adapter's exact handoff independently of the
    # supplied Galois backend, which is intentionally restricted to QQ_p.
    with patch.object(covers, 'weil_deligne_representation',
                      return_value=(Mock(dimension=lambda: 0), {})) as core:
        _compute((K, vK), F.coerce_map_from(X), model, object())
    assert core.call_args.args[0] == (K, vK)
    assert core.call_args.args[2][0].restriction(K) == vK


def test_cover_rejects_multiple_constant_places():
    a = PolynomialRing(QQ, 'a').gen()
    K = NumberField(a*a-6, 'a')
    X = FunctionField(K, 'x')
    for vK in QQ.valuation(5).extensions(K):
        v = X.valuation(GaussValuation(X._ring, vK))
        with pytest.raises(ValueError, match='unique place'):
            covers.cover_components(X.coerce_map_from(X), [v])


@pytest.mark.parametrize('name', ['rational', 'elliptic'])
def test_complete_cover_examples(oracle, name):
    fallback = lambda f: f.factor()
    with patch.object(covers, 'weil_deligne_representation_of_cover',
                      wraps=covers.weil_deligne_representation_of_cover) as adapter:
        result = cover_example(name, fallback=fallback)
    assert adapter.call_args.kwargs['fallback'] is fallback
    assert result['verification'] == 'full'


def test_exact_handoff_to_existing_coordinator():
    base, i, V, B = cover_fixture('rational')
    model = ModelOfProjectiveLine(V)
    oracle, root = object(), object()
    result = Mock(dimension=lambda: 0), {'verification': 'candidate'}
    with patch.object(covers, 'weil_deligne_representation',
                      return_value=result) as core:
        WD, data = _compute(base, i, model, oracle,
                            verification='candidate', root_choice=root)
    args, kw = core.call_args
    assert args[0] is base and args[1] is i.codomain() and args[4] is oracle
    assert args[3] is data['cover']['branches']
    assert all(w is C.valuation_extension().valuation()
               for w, C in zip(args[2], data['cover']['components']))
    assert kw == dict(invariant_orientation=True, verification='candidate',
                      fallback=None, root_choice=root)
    assert WD.dimension() == 0 and data['verification'] == 'candidate'
    assert data['dimension_check'] == dict(genus=0, dimension=0, passed=True)
    assert data['cover']['geometry_status'] == 'supplied'
    assert data['cover']['inclusion'] is i
    assert data['cover']['model'] is model
    assert set(model.outgoing_branches()) == set(B)


def test_candidate_status_and_ramified_full_certificate(oracle):
    d = _cover_input()
    WD, data = _compute(*d, oracle, verification='candidate')
    assert WD.dimension() == 0 and data['verification'] == 'candidate'
    assert all(M.verification() == 'candidate' for M in data['fields'])
    t = PolynomialRing(QQ, 't').gen()
    ramified = LocalGaloisData(5, t*t-5)
    WD, data = _compute(*d, ramified)
    assert WD.dimension() == 0 and data['verification'] == 'full'
    assert all(M.is_certified() for M in data['fields'])


@pytest.mark.parametrize('value', [False, None])
def test_branch_separation_required_by_theorem_route(value):
    with pytest.raises(ValueError, match='separates_branch_locus'):
        _compute(None, None, None, None, separates_branch_locus=value)


@pytest.mark.parametrize('value', [1, 'yes'])
def test_invalid_separation_value(value):
    with pytest.raises(TypeError, match='separates_branch_locus'):
        _compute(None, None, None, None, geometry='supplied',
                 separates_branch_locus=value)


@pytest.mark.parametrize('geometry', [None, True, 'automatic'])
def test_geometric_contract_required(geometry):
    with pytest.raises(ValueError, match='geometry'):
        _compute(None, None, None, None, geometry=geometry)


def test_assertions_have_no_implicit_default():
    with pytest.raises(TypeError, match='geometry'):
        covers.weil_deligne_representation_of_cover(None, None, None, None)


@pytest.mark.parametrize('separation', [False, None, True])
def test_supplied_geometry_has_no_separation_requirement(separation):
    with patch.object(covers, 'weil_deligne_representation',
                      return_value=(Mock(dimension=lambda: 0), {})):
        _, data = _compute(*_cover_input(), None, geometry='supplied',
                           separates_branch_locus=separation)
    assert data['cover']['separates_branch_locus'] is separation
    assert data['cover']['geometry'] == 'supplied'
    assert data['cover']['geometry_status'] == 'supplied'
    assert data['cover']['target_check']['centered']


def test_dimension_mismatch_is_reported():
    with patch.object(covers, 'weil_deligne_representation',
                      return_value=(Mock(dimension=lambda: 2), {})):
        with pytest.raises(ValueError, match='WD dimension 2.*genus is 0'):
            _compute(*_cover_input(), None, geometry='supplied',
                     separates_branch_locus=False)


@pytest.mark.parametrize('hypothesis', [None, True, 'admissible'])
def test_missing_cover_hypothesis(hypothesis):
    with pytest.raises(ValueError, match='ass:phi'):
        _compute(None, None, None, None, cover_hypothesis=hypothesis)


@pytest.mark.parametrize('model', [None, [], ()])
def test_missing_model(model):
    with pytest.raises(TypeError, match='ModelOfProjectiveLine'):
        _compute(None, None, model, None)


def test_invalid_degree_assertion():
    i, v = _quadratic_cover(2)
    X = i.domain()
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y**3-X.gen(), 'y')
    with pytest.raises(ValueError, match='degree exceeds'):
        model = ModelOfProjectiveLine([v])
        _compute((QQ, QQ.valuation(2)), F.coerce_map_from(X), model, None)


@pytest.mark.parametrize('hypothesis', ['galois', 'tame_galois_closure'])
def test_other_section_four_assertions_retained(hypothesis):
    with patch.object(covers, 'weil_deligne_representation',
                      return_value=(Mock(dimension=lambda: 0), {})):
        _, data = _compute(*_cover_input(), None,
                           cover_hypothesis=hypothesis)
    assert data['cover']['cover_hypothesis'] == hypothesis


def test_wrong_inclusion_or_presentation():
    i, v = _quadratic_cover(5)
    X, F = i.domain(), i.codomain()
    with pytest.raises(NotImplementedError, match='canonical'):
        covers.cover_components(X.hom([F(X.gen()+1)], F), [v])
    Z = FunctionField(QQ, 'other_x')
    with pytest.raises(NotImplementedError, match='identical source'):
        covers.cover_components(Z.hom([F(X.gen())], F), [v])
    z = PolynomialRing(F, 'z').gen()
    tower = F.extension(z*z-F.gen(), 'z')
    with pytest.raises(NotImplementedError, match='simple cover'):
        covers.cover_components(X.hom([tower(X.gen())], tower), [v])


def test_invalid_component_inputs():
    base, i, V, B = cover_fixture('rational')
    with pytest.raises(ValueError, match='nonempty'):
        covers.cover_components(i, [])
    with pytest.raises(ValueError, match='domain'):
        covers.cover_components(i, [base[1]])
    v3 = i.domain().valuation(GaussValuation(i.domain()._ring, QQ.valuation(3)))
    with pytest.raises(ValueError, match='constant restriction'):
        covers.cover_components(i, V+[v3])
    with pytest.raises(ValueError, match='supplied base'):
        _compute(base, i, ModelOfProjectiveLine([v3]), None)
    S = FunctionField(QQ, 'other_x')
    model = ModelOfProjectiveLine([S.valuation(GaussValuation(S._ring, base[1]))])
    with pytest.raises(ValueError, match='source function field'):
        _compute(base, i, model, None)


@pytest.mark.parametrize('geometry', ['branch_separating', 'supplied'])
def test_incomplete_target_rejected_before_normalization(geometry):
    base, i, V, B = section5_1_fixture()
    g = GaussValuation(i.domain()._ring, base[1])
    model = ModelOfProjectiveLine([i.domain().valuation(g), V[1]])
    with patch.object(covers, 'cover_components') as normalize:
        with pytest.raises(ValueError, match='not potentially semistable'):
            _compute(base, i, model, None, geometry=geometry,
                     cover_hypothesis='tame_galois_closure')
    normalize.assert_not_called()


@pytest.mark.parametrize('fixture', [
    lambda: cover_fixture('rational'), lambda: cover_fixture('elliptic'),
    lambda: multiplicative_fixture(5), lambda: multiplicative_fixture(3),
    section5_1_fixture,
])
def test_computed_branches_agree_with_hand_supplied_points(fixture):
    base, i, V, B = fixture()
    model = ModelOfProjectiveLine(V)
    assert model.function_field() is i.domain()
    assert model.check()['centered']
    assert set(model.outgoing_branches()) == set(B)


def test_reducible_cover_equation():
    i, v = _quadratic_cover(5, 'x^2')
    with pytest.raises(ValueError, match='irreducible'):
        covers.cover_components(i, [v])


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _cover_input():
    base, i, V, B = cover_fixture('rational')
    return base, i, ModelOfProjectiveLine(V)


def _compute(*args, **kw):
    assertions = dict(cover_hypothesis='degree_at_most_p',
                      geometry='branch_separating', separates_branch_locus=True)
    assertions.update(kw)
    return covers.weil_deligne_representation_of_cover(*args, **assertions)


def _quadratic_cover(p, rhs='x'):
    X = FunctionField(QQ, 'x')
    y = PolynomialRing(X, 'y').gen()
    F = X.extension(y*y-X(rhs), 'y')
    v = X.valuation(GaussValuation(X._ring, QQ.valuation(p)))
    return F.coerce_map_from(X), v
