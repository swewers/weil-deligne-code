r"""Curve cohomology from a supplied semistable model
==================================================

The elliptic curve `y^2=x^3+3x+2` has good reduction over `\mathbb Q_5`.
Its smooth model has one component, no outgoing branches and trivial
graph cohomology. Its geometric Frobenius polynomial is `T^2-T+5`,
so the arithmetic polynomial is `T^2-T/5+1/5` and monodromy vanishes.
The projective line supplies the zero-dimensional cohomology case.

These tests exercise the actual curve coordinator, independently check
the elliptic answer, and inspect reuse of exact field and reduction
objects. Candidate status and rejection of uncertified backend results are tested
separately. No synthetic marked points are used to claim a curve model.

EXAMPLES:

Run from code/; tests using the local oracle explicitly require Magma::

    sage -python -m pytest -q -p no:cacheprovider tests/test_compute.py
"""

import shutil
import logging
from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sage.all import (
    FunctionField, GaussValuation, PolynomialRing, QQ, QQbar, SymmetricGroup,
)

from geometry_fixtures import (
    point_fixture,
)
from examples.good_reduction import good_reduction_example
from wd_representations_of_curves import compute
from wd_representations_of_curves.galois_data import (
    GaloisContext, LocalGaloisData, OpenGaloisSubgroup,
)
from wd_representations_of_curves.local_fields import LocalFieldModel, FixedFieldResult


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def curve():
    d, _ = point_fixture('good_elliptic')
    return d


@pytest.fixture(scope='module')
def oracle():
    if not shutil.which('magma'):
        pytest.skip('the explicitly selected local oracle requires Magma')
    return LocalGaloisData(5, PolynomialRing(QQ, 't').gen())


def test_independent_elliptic_verification(oracle):
    fallback = lambda f: f.factor()
    with patch.object(compute, 'weil_deligne_representation',
                      wraps=compute.weil_deligne_representation) as coordinator:
        report = good_reduction_example(fallback=fallback)
    assert coordinator.call_args.kwargs['fallback'] is fallback
    assert report['dimension'] == 2
    assert report['verification'] == 'full'
    assert report['points'] == [5, 35, 140, 595]
    assert report['field_residue_degrees'] == [1, 2]


def test_reductions_shared_across_weights_and_degrees(curve, oracle):
    with patch.object(compute, 'base_change_components',
                      wraps=compute.base_change_components) as components, \
            patch.object(compute, 'lift_outgoing_branches',
                         wraps=compute.lift_outgoing_branches) as branches, \
            patch.object(oracle, 'fixed_field',
                         wraps=oracle.fixed_field) as fields:
        WD, data = _compute(curve, oracle)
    assert components.call_count == branches.call_count == fields.call_count == 2
    assert all(call.kwargs['verification'] == 'full'
               for call in fields.call_args_list)
    assert data['context'] is oracle.galois_context()
    assert WD.base_field() is data['context'].base_field()
    M1, M2 = data['fields']
    assert [M for H, M in data['queries']] == [M1, M1, M1, M2]
    assert [M.residue_degree() for M in data['fields']] == [1, 2]
    assert all(M.is_certified() for M in data['fields'])
    assert all(H.context() is data['context'] for H, M in data['queries'])
    assert all(call.args[1] is M for call, M in
               zip(components.call_args_list, data['fields']))
    assert oracle.diagnostics()['galois_computations'] == 1


def test_candidate_provenance_is_retained(curve, oracle):
    WD, data = _compute(curve, oracle, verification='candidate')
    assert WD.dimension() == 2
    assert data['verification'] == 'candidate'
    T = PolynomialRing(QQ, 'T').gen()
    assert WD.local_euler_polynomial() == 1-T+5*T*T
    assert WD.conductor_exponent() == WD.swan_conductor() == 0
    assert all(not M.is_certified() for M in data['fields'])
    assert all(M.verification() == 'candidate' for M in data['fields'])
    assert all(M.subgroup().context() is data['context'] for M in data['fields'])


def test_ramified_resolving_field_has_full_certificate(curve, oracle):
    t = PolynomialRing(QQ, 't').gen()
    ramified = LocalGaloisData(5, t*t-5)
    WD, data = _compute(curve, ramified)
    assert WD.dimension() == 2 and data['verification'] == 'full'
    assert all(M.is_certified() for M in data['fields'])


def test_full_request_rejects_uncertified_backend_result(curve, oracle):
    original = oracle.fixed_field
    with patch.object(oracle, 'fixed_field',
                      side_effect=lambda H, **kw: original(
                          H, verification='candidate')):
        with pytest.raises(ArithmeticError, match='uncertified field'):
            _compute(curve, oracle)


def test_genus_zero_needs_no_frobenius_queries(oracle):
    F = FunctionField(QQ, 'z')
    vK = QQ.valuation(5)
    v = F.valuation(GaussValuation(F._ring, vK))
    with patch.object(compute, 'normalized_fibre_counts',
                      side_effect=AssertionError('no point query needed')):
        WD, data = compute.weil_deligne_representation(
            (QQ, vK), F, [v], [], oracle, invariant_orientation=True)
    assert WD.dimension() == 0
    assert len(data['fields']) == 1 and len(data['queries']) == 2
    assert [W.dimension() for W, n in WD.summands()] == [0, 0]


@pytest.mark.parametrize('c,q,e', [(2, 25, 1), (5, 5, 2)])
@pytest.mark.parametrize('prepared', [False, True])
def test_projective_line_over_nonrational_base(c, q, e, prepared):
    # The identity resolving extension suffices for the smooth P^1 model.
    # Its only queried fixed field is K itself, so no arithmetic backend
    # or unproved fixed-field identification is needed in this test.
    t = PolynomialRing(QQ, 't').gen()
    model = LocalFieldModel(5, t*t-c)
    K, vK = model.number_field(), model.valuation()
    G = SymmetricGroup(1)
    context = GaloisContext(model, G, G, G.one())

    class IdentityOracle:
        def galois_context(self):
            return context

        def fixed_field(self, H, *, verification):
            assert H.index() == 1
            return FixedFieldResult(model, H, True, {'identity_extension': True})

    F = FunctionField(K, 'z')
    v = F.valuation(GaussValuation(F._ring, vK))
    oracle = IdentityOracle()
    seed = _seed(F, [v], [], oracle) if prepared else None
    WD, data = compute.weil_deligne_representation(
        (K, vK), F, [v], [], oracle, invariant_orientation=True,
        prepared_reduction=seed)
    assert WD.dimension() == 0 and data['verification'] == 'full'
    assert WD.base_field() is model
    assert len(data['fields']) == 1 and len(data['queries']) == 2
    M, = data['fields']
    assert M.number_field() is K and M.valuation() == vK
    assert M.valuation().residue_field().cardinality() == q
    assert M.ramification_index() == e
    assert data['prepared_reduction_reused'] is prepared


def test_prepared_reduction_matches_unseeded_and_avoids_reconstruction(curve, oracle):
    seed = _seed(curve['F'], [curve['vY']], [], oracle)
    expected, ordinary = _compute(curve, oracle)
    with patch.object(compute, 'base_change_components',
                      wraps=compute.base_change_components) as components, \
            patch.object(compute, 'lift_outgoing_branches',
                         wraps=compute.lift_outgoing_branches) as branches, \
            patch.object(oracle, 'fixed_field', wraps=oracle.fixed_field) as fields:
        actual, data = _compute(curve, oracle, prepared_reduction=seed)
    assert components.call_count == branches.call_count == fields.call_count == 1
    assert actual.dimension() == expected.dimension()
    assert actual.local_euler_polynomial() == expected.local_euler_polynomial()
    assert actual.conductor_exponent() == expected.conductor_exponent()
    assert actual.swan_conductor() == expected.swan_conductor()
    assert [(W.dimension(), n) for W, n in actual.summands()] == [
        (W.dimension(), n) for W, n in expected.summands()]
    assert data['prepared_reduction_reused'] and data['verification'] == 'full'
    assert data['fields'][0] is seed['field']
    assert data['fields'][0].subgroup() is seed['subgroup']
    assert len(data['queries']) == len(ordinary['queries'])
    for (H, M), (J, _) in zip(data['queries'], ordinary['queries']):
        assert H.context() is seed['context']
        assert compute._reduction_key(H) == compute._reduction_key(J)
        assert compute._reduction_key(H) == compute._reduction_key(M.subgroup())


@pytest.fixture
def prepared_line():
    # The identity fixed field is exact without an arithmetic backend.
    t = PolynomialRing(QQ, 't').gen()
    M = LocalFieldModel(5, t)
    G = SymmetricGroup(1)
    context = GaloisContext(M, G, G, G.one())

    class IdentityOracle:
        def galois_context(self):
            return context

        def fixed_field(self, H, *, verification):
            assert H.index() == 1
            return FixedFieldResult(M, H, verification == 'full',
                                    {'identity_extension': True})

    F = FunctionField(QQ, 'seed_z')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    return _seed(F, [v], [], IdentityOracle())


def test_report_max_prepared_reduction_accepts_callable_maps(prepared_line):
    # Isolate the handoff contract without a Galois backend or tower algebra.
    # residue_function_field also returns such composed plain callables.
    d = dict(prepared_line)
    C = copy(d['components'][0])
    C._restrictions = dict(C._restrictions)
    i, forward, inverse = C._restrictions[d['F']]
    C._restrictions[d['F']] = (
        i, lambda z: forward(z), lambda z: inverse(z))
    d['components'] = (C,)
    WD, data = _compute_seed(d, prepared_reduction=d)
    assert WD.dimension() == 0
    assert data['prepared_reduction_reused']
    assert data['verification'] == 'full'


def test_query_logging_reports_prepared_and_cached_reductions(prepared_line,
                                                            caplog):
    with caplog.at_level(logging.INFO, logger='wd_representations_of_curves'):
        WD, data = _compute_seed(prepared_line,
                                 prepared_reduction=prepared_line)
    assert WD.dimension() == 0
    assert len(data['queries']) == 2
    assert 'query 1: index=1 residue_degree=1 reuse=prepared' in caplog.text
    assert 'query 2: index=1 residue_degree=1 reuse=cached' in caplog.text
    assert 'reduction degrees' in caplog.text
    assert 'constants and genera' in caplog.text
    assert 'graph splitting degree over L=1; quotient degree=1' in caplog.text
    assert 'weight zero reconstructed from 0 Frobenius queries' in caplog.text


@pytest.mark.parametrize('round_trip', [False, True])
def test_report_max_callable_maps_still_check_generators(prepared_line,
                                                        round_trip):
    d = dict(prepared_line)
    C = copy(d['components'][0])
    C._restrictions = dict(C._restrictions)
    i, forward, inverse = C._restrictions[d['F']]
    sigma = i.domain().hom(-i.domain().gen())
    # With both maps changed, the round trip works, but lift--embed--reduce
    # must still detect the unchanged (now incompatible) embedding i.
    backward = ((lambda z: inverse(sigma(z))) if round_trip
                else (lambda z: inverse(z)))
    C._restrictions[d['F']] = i, lambda z: sigma(forward(z)), backward
    d['components'] = (C,)
    with pytest.raises(ValueError, match='incompatible residue maps'):
        _compute_seed(d, prepared_reduction=d)


@pytest.mark.parametrize('kind', [
    'other_parent', 'noncallable', 'domain_only', 'wrong_domain',
    'wrong_codomain', 'not_a_map',
])
def test_prepared_reduction_rejects_invalid_coordinate_maps(prepared_line,
                                                           kind):
    d = dict(prepared_line)
    C = copy(d['components'][0])
    C._restrictions = dict(C._restrictions)
    i, forward, inverse = C._restrictions[d['F']]
    raw = C.valuation_extension().restriction(d['F']).residue_field()
    if kind == 'other_parent':
        mapping = QQ
    elif kind == 'noncallable':
        mapping = SimpleNamespace(domain=lambda: raw,
                                  codomain=lambda: i.domain())
    elif kind == 'not_a_map':
        mapping = 42
    else:
        mapping = lambda z: forward(z)
        mapping.domain = lambda: QQ if kind == 'wrong_domain' else raw
        if kind != 'domain_only':
            mapping.codomain = (lambda: QQ if kind == 'wrong_codomain'
                                else i.domain())
    C._restrictions[d['F']] = i, mapping, inverse
    d['components'] = (C,)
    with pytest.raises(ValueError, match='incompatible residue maps'):
        _compute_seed(d, prepared_reduction=d)


@pytest.mark.parametrize('change,match', [
    ('curve', 'different curve'), ('valuations', 'component/branch inputs'),
    ('branches', 'component/branch inputs'), ('oracle', 'oracle/context'),
    ('context', 'oracle/context'), ('subgroup', 'subgroup provenance'),
    ('candidate', 'certified field'), ('place', 'field/place'),
    ('field', 'field/place'), ('components', 'normalized components'),
    ('duplicate_component', 'duplicate components'),
    ('component_model', 'components/place'), ('component_place', 'components/place'),
    ('restriction', 'restriction evidence'), ('embedding', 'embeddings'),
    ('residue_embedding', 'residue maps'), ('missing_maps', 'residue maps'),
    ('lifted_branches', 'lifted branches'),
])
def test_prepared_reduction_rejects_incompatible_data(prepared_line, change, match):
    seed = prepared_line
    d = dict(seed)
    if change == 'curve':
        d['F'] = FunctionField(QQ, 'other_seed_z')
    elif change in ('valuations', 'components'):
        d[change] = ()
    elif change == 'branches':
        D = seed['valuations'][0].residue_field()
        d['branches'] = ((seed['valuations'][0], D.valuation(D.gen())),)
    elif change == 'oracle':
        d['oracle'] = copy(seed['oracle'])
    elif change == 'context':
        G = SymmetricGroup(1)
        d['context'] = GaloisContext(seed['context'].base_field(), G, G, G.one())
    elif change == 'subgroup':
        G = seed['context'].inertia_subgroup()
        d['subgroup'] = seed['context'].inertia_fixed_subgroup(G.subgroup([]))
    elif change == 'candidate':
        d['field'] = FixedFieldResult(seed['field'], seed['subgroup'], False, {})
    elif change in ('place', 'field'):
        t = PolynomialRing(QQ, 't').gen()
        M = LocalFieldModel(3, t) if change == 'place' else LocalFieldModel(5, t*t-5)
        d['field'] = FixedFieldResult(M, seed['subgroup'], True, {})
    elif change == 'duplicate_component':
        d['components'] = seed['components']*2
    elif change == 'lifted_branches':
        d['lifted_branches'] = (object(),)
    else:
        C = copy(seed['components'][0])
        w = copy(C.valuation_extension())
        C._extension = w
        d['components'] = (C,)
        if change == 'component_model':
            w._model = None
        elif change == 'component_place':
            w._constant = QQ.valuation(3)
        elif change == 'restriction':
            w._evidence = dict(w._evidence, signatures=((1,),))
        elif change == 'embedding':
            w._maps = dict(w._maps)
            w._maps[seed['F']] = seed['F'].hom(-w.domain().gen())
        elif change == 'missing_maps':
            C._restrictions = {}
        elif change == 'residue_embedding':
            C._restrictions = dict(C._restrictions)
            i, forward, inverse = C._restrictions[seed['F']]
            C._restrictions[seed['F']] = (
                i.domain().hom(-i.codomain().gen()), forward, inverse)
    with patch.object(compute, 'base_change_components',
                      side_effect=AssertionError('must not normalize')), \
            patch.object(compute, 'lift_outgoing_branches',
                         side_effect=AssertionError('must not lift branches')), \
            patch.object(seed['oracle'], 'fixed_field',
                         side_effect=AssertionError('must reject before querying')):
        with pytest.raises(ValueError, match=match):
            _compute_seed(seed, prepared_reduction=d)


def test_prepared_reduction_cannot_change_candidate_contract(prepared_line):
    with pytest.raises(ValueError, match='requires full verification'):
        _compute_seed(prepared_line, verification='candidate',
                      prepared_reduction=prepared_line)
    _, data = _compute_seed(prepared_line, verification='candidate')
    assert data['verification'] == 'candidate'
    assert not data['prepared_reduction_reused']


def test_unused_prepared_reduction_is_not_reported_as_queried(prepared_line):
    d = dict(prepared_line)
    Q = d['context'].finite_quotient(2)
    H = OpenGaloisSubgroup(Q, Q.group())
    M = d['oracle'].fixed_field(H, verification='full')
    d.update(subgroup=H, field=M,
             components=compute.base_change_components(d['valuations'], M))
    _, data = _compute_seed(d, prepared_reduction=d)
    assert not data['prepared_reduction_reused']
    assert all(field is not M for field in data['fields'])
    assert len(data['fields']) == 1 and len(data['queries']) == 2


def test_prepared_reduction_rejects_wrong_curve_even_with_matching_inputs(prepared_line):
    d = dict(prepared_line)
    F = FunctionField(QQ, 'different_seed_curve')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    d.update(F=F, valuations=(v,))
    with pytest.raises(ValueError, match='components/place'):
        _compute_seed(d, prepared_reduction=d)


def test_prepared_reduction_rejects_missing_and_repeated_branch_lifts(prepared_line):
    # These are point-lifting consistency tests, not assertions that adding
    # a marked point constructs a semistable curve graph.
    d = dict(prepared_line)
    v, = d['valuations']
    D = v.residue_field()
    d['branches'] = ((v, D.valuation(D.gen())),)
    b, = compute.lift_outgoing_branches(d['branches'], d['components'])
    for lifts, message in [((), 'incompatible lifted'),
                           ((b, b), 'duplicate lifted')]:
        d['lifted_branches'] = lifts
        with pytest.raises(ValueError, match=message):
            _compute_seed(d, prepared_reduction=d)


@pytest.mark.parametrize('orientation', [False, None, 1])
def test_orientation_must_be_asserted(orientation):
    with pytest.raises(ValueError, match='full G-invariant orientation'):
        compute.weil_deligne_representation(
            (QQ, QQ.valuation(5)), None, [], [], None,
            invariant_orientation=orientation)


def test_orientation_is_required():
    with pytest.raises(TypeError, match='invariant_orientation'):
        compute.weil_deligne_representation(None, None, [], [], None)


@pytest.mark.parametrize('verification', [None, 'automatic'])
def test_invalid_verification(verification):
    with pytest.raises(ValueError, match='verification'):
        compute.weil_deligne_representation(
            (QQ, QQ.valuation(5)), None, [], [], None,
            invariant_orientation=True, verification=verification)


def test_unsupported_base():
    with pytest.raises(NotImplementedError, match='number field'):
        compute.weil_deligne_representation(
            (QQbar, None), None, [], [], None, invariant_orientation=True)


def test_actual_galois_oracle_required(curve):
    with pytest.raises(TypeError, match='fixed-field oracle'):
        _compute(curve, object())


def test_wrong_base_valuation(curve, oracle):
    for vK in (QQ.valuation(3), QQ.valuation(5).scale(2)):
        with pytest.raises(ValueError, match='base valuation differs'):
            compute.weil_deligne_representation(
                (QQ, vK), curve['F'], [curve['vY']], [], oracle,
                invariant_orientation=True)


def test_wrong_curve_or_component_domain(curve, oracle):
    F = curve['F']
    with pytest.raises(TypeError, match='Sage function field'):
        compute.weil_deligne_representation(
            (QQ, curve['vM']), QQ, [], [], oracle, invariant_orientation=True)
    for valuations in ([], [curve['vY'].restriction(F.base_field())]):
        with pytest.raises(ValueError, match='component valuations on F'):
            compute.weil_deligne_representation(
                (QQ, curve['vM']), F, valuations, [], oracle,
                invariant_orientation=True)


def test_branch_source_must_belong_to_the_model(curve, oracle):
    F = FunctionField(QQ, 'z')
    v = F.valuation(GaussValuation(F._ring, QQ.valuation(5)))
    D = v.residue_field()
    with pytest.raises(ValueError, match='no component lies above'):
        compute.weil_deligne_representation(
            (QQ, curve['vM']), curve['F'], [curve['vY']],
            [(v, D.valuation(D.gen()))], oracle, invariant_orientation=True)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _compute(d, oracle, **kwds):
    return compute.weil_deligne_representation(
        (QQ, d['vM']), d['F'], iter([d['vY']]), iter([]), oracle,
        invariant_orientation=True, **kwds)


def _seed(F, valuations, branches, oracle):
    context = oracle.galois_context()
    H = context.inertia_fixed_subgroup(context.inertia_subgroup().subgroup([]))
    M = oracle.fixed_field(H, verification='full')
    cs = compute.base_change_components(valuations, M)
    bs = compute.lift_outgoing_branches(branches, cs)
    return dict(oracle=oracle, context=context, F=F,
                valuations=tuple(valuations), branches=tuple(branches),
                subgroup=H, field=M, components=cs, lifted_branches=bs)


def _compute_seed(d, **kwds):
    F = d['F']
    return compute.weil_deligne_representation(
        (F.constant_base_field(), d['context'].base_field().valuation()),
        F, d['valuations'], d['branches'], d['oracle'],
        invariant_orientation=True, **kwds)
