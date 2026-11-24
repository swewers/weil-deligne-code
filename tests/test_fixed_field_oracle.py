r"""Fixed fields from actual local Galois data
==========================================

The fixed field of an open subgroup of Gal(L^nr/Q_p) has degree r[I:J],
ramification index [I:J], and residue degree r. These tests use the
public oracle on actual local extensions. Independent exact Mac Lane
factorization checks compare its models with known fields. Full mode also
checks a Hensel certificate identifying the original subgroup action;
candidate mode retains its explicit conditional status.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q tests/test_fixed_field_oracle.py
"""

import shutil
from unittest.mock import patch

import pytest
from sage.all import PolynomialRing, QQ, Qp, ZZ

from wd_representations_of_curves.galois_data import (
    GaloisContext, LocalGaloisData, OpenGaloisSubgroup,
)
from wd_representations_of_curves.local_fields import (
    FixedFieldResult, LocalFieldModel,
)
from wd_representations_of_curves.backends import magma as backend

x = PolynomialRing(QQ, 'x').gen()


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def quadratic():
    return _data(5, x**2-5)


@pytest.fixture(scope='module')
def cubic():
    return _data(7, x**6-7)


@pytest.fixture(scope='module')
def mixed():
    return _data(5, (x**4-5)*(x**2-2))


@pytest.fixture
def fresh_quadratic():
    d = _data(5, x**2-5)
    try:
        yield d
    finally:
        d._backend.magma.quit()


def test_quadratic_twist_and_shared_action(quadratic):
    d = quadratic
    c = d.galois_context()
    assert c.group().order() == c.inertia_subgroup().order() == 2
    H = c.frobenius_subgroup(1, c.group().gen())
    twisted = _query(d, H)
    assert _isomorphic(twisted, x**2-10)
    assert not _isomorphic(twisted, x**2-5)
    ordinary = _query(d, c.frobenius_subgroup(1, c.group().one()))
    assert ordinary.diagnostics()['method'] == 'subgroup_trace'
    assert _isomorphic(ordinary, x**2-5)
    again = _query(d, H)
    assert again.defining_polynomial() == twisted.defining_polynomial()
    assert d.galois_context() is c
    assert d.diagnostics()['galois_computations'] == 1
    assert again.diagnostics()['galois_computations'] == 1


def test_cubic_twists_and_original_subgroups(cubic):
    d = cubic
    c = d.galois_context()
    G = c.group()
    tau = next(g for g in G if g.order() == 6)
    J = G.subgroup([tau**3])
    Hs = [_open(c, J, 1, tau**i) for i in (1, 2)]
    fields = [_query(d, H) for H in Hs]
    assert Hs[0].subgroup() != Hs[1].subgroup()
    matches = [[_isomorphic(M, P) for P in (x**3-14, x**3-28)]
               for M in fields]
    # The selected generator of C6 is not canonically oriented.
    assert sorted(matches) == [[False, True], [True, False]]
    assert all(not _isomorphic(M, x**3-7) for M in fields)
    assert all(M.diagnostics()['cyclic_order'] == 3 for M in fields)
    original = _query(d, c.inertia_fixed_subgroup(J))
    assert _isomorphic(original, x**3-7)
    assert d.diagnostics()['galois_computations'] == 1


@pytest.mark.parametrize('r', [1, 2])
def test_common_unramified_intersection(mixed, r):
    d = mixed
    c = d.galois_context()
    G, I = c.group(), c.inertia_subgroup()
    assert (G.order(), I.order()) == (8, 4)
    tau = next(g for g in I if g.order() == 4)
    # The orbit of size four consists of the roots of x^4-5.
    orbit = next(o for o in G.orbits() if len(o) == 4)
    delta = next(g for g in G if g not in I
                 and all(g(i) == i for i in orbit))
    H = _open(c, I.subgroup([tau**2]), r, delta**r*G(tau))
    M = _query(d, H)
    assert (M.degree(), M.residue_degree()) == (2*r, r)
    assert _isomorphic(M, x**2-10 if r == 1 else x**4-50)
    assert M.diagnostics()['method'] == (
        'subgroup_trace' if r == 1 else 'cyclic_descent')


def test_nonconjugate_intermediate_subgroups(mixed):
    d = mixed
    c = d.galois_context()
    G = c.group()
    subgroups = [J for J in G.conjugacy_classes_subgroups() if J.order() == 4]
    fields = [_query(d, _preimage(c, J)) for J in subgroups]
    assert len(fields) == 3
    reference = (x**2-2, x**2-5, x**2-10)
    matches = [[_isomorphic(M, P) for P in reference] for M in fields]
    assert sorted(matches) == [[False, False, True],
                               [False, True, False], [True, False, False]]
    assert len({frozenset(M.subgroup().subgroup()) for M in fields}) == 3
    assert d.diagnostics()['galois_computations'] == 1


@pytest.mark.parametrize('r', [1, 2, 3, 4])
def test_unramified_full_certificate(mixed, r):
    d = mixed
    c = d.galois_context()
    H = _open(c, c.inertia_subgroup(), r, c.frobenius()**r)
    M = d.fixed_field(H)
    _check_model(M, H)
    assert M.is_certified() and M.verification() == 'full'
    assert (M.degree(), M.residue_degree()) == (r, r)
    assert M.diagnostics()['certificate'] == (
        'uniqueness of the unramified extension')
    candidate = d.fixed_field(H, verification='candidate')
    assert not candidate.is_certified()
    assert d.diagnostics()['galois_computations'] == 1


def test_integer_frobenius_degree_not_reduced(quadratic):
    c = quadratic.galois_context()
    h = c.group().one()
    fields = [_query(quadratic, c.frobenius_subgroup(r, h)) for r in (1, 3)]
    assert [M.degree() for M in fields] == [2, 6]
    assert [M.residue_degree() for M in fields] == [1, 3]
    assert _isomorphic(fields[1], x**6+30*x**4+225*x**2-1125)


def test_same_open_subgroup_in_larger_quotient(quadratic):
    c = quadratic.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    Q = H.quotient()
    R = c.finite_quotient(2*Q.modulus())
    B = R.group().subgroup([h for h in R.group()
                           if Q.element(R.image(h), R.degree(h)) in H.subgroup()])
    other = OpenGaloisSubgroup(R, B)
    first, second = _query(quadratic, H), _query(quadratic, other)
    assert first.defining_polynomial() == second.defining_polynomial()
    assert first.subgroup() is H and second.subgroup() is other


def test_nonabelian_wild_splitting_field():
    P = x**8+4*x**7+12*x**6+22*x**5+33*x**4+34*x**3+28*x**2+14*x+7
    d = _data(2, P)
    c = d.galois_context()
    G = c.group()
    assert G.order() == 24 and not G.is_abelian()
    # A point stabilizer fixes a root of the supplied irreducible polynomial.
    H = _preimage(c, G.stabilizer(1))
    M = _query(d, H)
    assert M.degree() == 8
    assert _isomorphic(M, P)
    assert not H.subgroup().is_normal(H.quotient().group())
    # Query a second subgroup without recomputing the original action.
    _query(d, c.inertia_fixed_subgroup(c.inertia_subgroup()))
    assert d.diagnostics()['galois_computations'] == 1


def test_invalid_context_and_verification(quadratic, mixed):
    c = quadratic.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    with pytest.raises(ValueError, match='different Galois context'):
        mixed.fixed_field(H, verification='candidate')
    with pytest.raises(TypeError, match='OpenGaloisSubgroup'):
        quadratic.fixed_field(c.group())
    with pytest.raises(ValueError, match='verification'):
        quadratic.fixed_field(H, verification='consistency')
    assert quadratic.fixed_field(H).is_certified()
    # Invalid requests have not replaced the published context.
    assert quadratic.galois_context() is c
    _query(quadratic, H)


def test_subgroup_from_equal_but_distinct_context(quadratic):
    c = quadratic.galois_context()
    other = GaloisContext(c.base_field(), c.group(), c.inertia_subgroup(),
                          c.frobenius())
    with pytest.raises(ValueError, match='different Galois context'):
        quadratic.fixed_field(other.frobenius_subgroup(1, c.group().one()))


def test_wrong_candidate_and_unresolved_place(fresh_quadratic, monkeypatch):
    quadratic = fresh_quadratic
    c = quadratic.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    monkeypatch.setattr(quadratic._backend, '_lift', lambda timings: x**2-2)
    with pytest.raises(ArithmeticError, match='degree/e/f'):
        quadratic.fixed_field(H, verification='candidate')
    monkeypatch.setattr(quadratic._backend, '_lift', lambda timings: x**2-6)
    with pytest.raises(ArithmeticError, match='several places'):
        quadratic.fixed_field(H, verification='candidate')


def test_ramified_candidate_mode_remains_explicit(quadratic):
    c = quadratic.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    M = quadratic.fixed_field(H, verification='candidate')
    assert not M.is_certified() and M.verification() == 'candidate'
    assert not M.diagnostics()['subgroup_identification_certified']
    assert 'hensel' not in M.diagnostics()


def test_wrong_field_with_correct_degree_and_ramification(
        fresh_quadratic, monkeypatch):
    quadratic = fresh_quadratic
    c = quadratic.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    # The requested twist is Q_5(sqrt(10)); Q_5(sqrt(5)) has the same e,f.
    monkeypatch.setattr(quadratic._backend, '_lift', lambda timings: x**2-5)
    with pytest.raises(ArithmeticError, match='root isolation'):
        quadratic.fixed_field(H)
    assert quadratic.galois_context() is c


def test_failed_certificate_is_not_downgraded(fresh_quadratic, monkeypatch):
    quadratic = fresh_quadratic
    c = quadratic.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    def fail(*args):
        raise ArithmeticError('injected certificate failure')
    monkeypatch.setattr(backend, 'certify_fixed_field', fail)
    with pytest.raises(ArithmeticError, match='certificate failure'):
        quadratic.fixed_field(H)
    assert quadratic.galois_context() is c


def test_search_exhaustion_keeps_context(fresh_quadratic, monkeypatch):
    quadratic = fresh_quadratic
    c = quadratic.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    monkeypatch.setattr(quadratic._backend, 'search_limit', 1)
    with pytest.raises(ArithmeticError, match='construction failed'):
        quadratic.fixed_field(H, verification='candidate')
    assert quadratic.galois_context() is c
    assert quadratic.diagnostics()['galois_computations'] == 1


def test_initial_retry_precedes_context_publication(monkeypatch):
    _available()
    original = backend._LocalGaloisBackend._run
    def fail_first(self, stage, command, timings):
        if stage == 'galois_group' and self.precision == 12:
            raise ArithmeticError('injected initial precision failure')
        return original(self, stage, command, timings)
    monkeypatch.setattr(backend._LocalGaloisBackend, '_run', fail_first)
    d = _data(5, x**2-5, precision=12, maximum_precision=24)
    assert [a['precision'] for a in d.diagnostics()['attempts']] == [12, 24]
    assert d.diagnostics()['galois_computations'] == 2
    c = d.galois_context()
    assert _isomorphic(_query(d, c.frobenius_subgroup(1, c.group().gen())),
                       x**2-10)


def test_insufficient_precision():
    d = _data(7, x**6-7, precision=4)
    c = d.galois_context()
    with pytest.raises(ArithmeticError):
        d.fixed_field(c.frobenius_subgroup(1, c.group().gen()),
                      verification='candidate')
    assert d.diagnostics()['galois_computations'] == 1


def test_diagnostics_are_independent_copies(quadratic):
    d = quadratic.diagnostics()
    d['galois_computations'] = 99
    assert quadratic.diagnostics()['galois_computations'] == 1
    c = quadratic.galois_context()
    M = _query(quadratic, c.frobenius_subgroup(1, c.group().gen()))
    d = M.diagnostics()
    d['timings'].clear()
    assert M.diagnostics()['timings']


def test_repeated_fixed_field_reuses_certificate_and_exact_model(
        fresh_quadratic):
    d = fresh_quadratic
    c = d.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    other = c.frobenius_subgroup(1, c.group().gen())
    assert other is not H and other.quotient() is not H.quotient()
    with patch.object(d._backend, 'fixed_field',
                      wraps=d._backend.fixed_field) as calls, \
            patch.object(backend, 'certify_fixed_field',
                         wraps=backend.certify_fixed_field) as certificates:
        first = _query(d, H)
        second = _query(d, other)
        again = _query(d, H)
    assert calls.call_count == certificates.call_count == 1
    assert first is not second and first is not again
    assert first.subgroup() is H and second.subgroup() is other
    assert second.number_field() is first.number_field()
    assert second.valuation() is first.valuation()
    assert second.base_embedding() == first.base_embedding()
    assert second.defining_polynomial() == first.defining_polynomial()
    assert second.generator_scale() == first.generator_scale()
    assert second.diagnostics()['hensel'] == first.diagnostics()['hensel']
    assert not first.diagnostics()['cache_hit']
    assert second.diagnostics()['cache_hit']
    assert second.diagnostics()['construction_timings'] == (
        first.diagnostics()['timings'])
    assert set(second.diagnostics()['timings'].values()) == {0.0}
    assert d.diagnostics()['fixed_field_cache_hits'] == 2


def test_fixed_field_cache_distinguishes_same_modulus_equal_index_subgroups(
        fresh_quadratic):
    d = fresh_quadratic
    c = d.galois_context()
    Q = c.finite_quotient(2)
    Hs = [OpenGaloisSubgroup(Q, Q.group().subgroup([Q.element(g, 1)]))
          for g in (c.group().one(), c.group().gen())]
    assert Hs[0].index() == Hs[1].index()
    with patch.object(d._backend, 'fixed_field',
                      wraps=d._backend.fixed_field) as calls:
        fields = [_query(d, H) for H in Hs]
    assert calls.call_count == 2
    assert all(not M.diagnostics()['cache_hit'] for M in fields)
    assert _isomorphic(fields[0], x**2-5)
    assert _isomorphic(fields[1], x**2-10)


def test_fixed_field_cache_keeps_quotient_moduli_separate(fresh_quadratic):
    d = fresh_quadratic
    c = d.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    Q = H.quotient()
    R = c.finite_quotient(2*Q.modulus())
    B = R.group().subgroup([h for h in R.group()
                           if Q.element(R.image(h), R.degree(h))
                           in H.subgroup()])
    other = OpenGaloisSubgroup(R, B)
    with patch.object(d._backend, 'fixed_field',
                      wraps=d._backend.fixed_field) as calls:
        first, second = _query(d, H), _query(d, other)
    assert calls.call_count == 2
    assert not second.diagnostics()['cache_hit']
    assert _isomorphic(first, second.defining_polynomial())


@pytest.mark.parametrize('modes', [('candidate', 'full'), ('full', 'candidate')])
def test_fixed_field_cache_separates_verification_modes(fresh_quadratic, modes):
    d = fresh_quadratic
    c = d.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    with patch.object(d._backend, 'fixed_field',
                      wraps=d._backend.fixed_field) as calls, \
            patch.object(backend, 'certify_fixed_field',
                         wraps=backend.certify_fixed_field) as certificates:
        initial = [d.fixed_field(H, verification=mode) for mode in modes]
        repeats = [d.fixed_field(H, verification=mode) for mode in modes]
    assert calls.call_count == 2 and certificates.call_count == 1
    for mode, first, repeated in zip(modes, initial, repeats):
        assert first.verification() == repeated.verification() == mode
        assert not first.diagnostics()['cache_hit']
        assert repeated.diagnostics()['cache_hit']
        assert ('hensel' in repeated.diagnostics()) == (mode == 'full')


@pytest.mark.parametrize('precision', [60, 120])
def test_fixed_field_cache_does_not_cross_oracles(fresh_quadratic, precision):
    first = fresh_quadratic
    c = first.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    _query(first, H)
    second = _data(5, x**2-5, precision=precision)
    try:
        other = second.galois_context()
        with patch.object(second._backend, 'fixed_field',
                          wraps=second._backend.fixed_field) as calls:
            M = _query(second, other.frobenius_subgroup(
                1, other.group().gen()))
            with pytest.raises(ValueError, match='different Galois context'):
                second.fixed_field(H)
        assert calls.call_count == 1
        assert not M.diagnostics()['cache_hit']
        assert M.diagnostics()['precision'] == precision
        assert second.diagnostics()['fixed_field_cache_hits'] == 0
    finally:
        second._backend.magma.quit()


@pytest.mark.parametrize('failure', [ArithmeticError, KeyboardInterrupt])
def test_fixed_field_cache_retains_only_successful_results(
        fresh_quadratic, failure):
    d = fresh_quadratic
    c = d.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    fixed_field = d._backend.fixed_field
    attempts = []

    def fail_once(*args):
        attempts.append(args)
        if len(attempts) == 1:
            raise failure('injected interrupted construction')
        return fixed_field(*args)

    with patch.object(d._backend, 'fixed_field', side_effect=fail_once):
        with pytest.raises(failure, match='interrupted construction'):
            d.fixed_field(H)
        assert d.diagnostics()['fixed_field_cache_hits'] == 0
        result = _query(d, H)
        repeated = _query(d, H)
    assert len(attempts) == 2
    assert not result.diagnostics()['cache_hit']
    assert repeated.diagnostics()['cache_hit']


def test_fixed_field_cache_diagnostics_are_defensive(fresh_quadratic):
    d = fresh_quadratic
    c = d.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    first = _query(d, H)
    original = first.diagnostics()
    changed = first.diagnostics()
    changed['hensel']['generator_checks'][0]['root_action_certified'] = False
    changed['timings'].clear()
    hit = _query(d, H)
    changed_hit = hit.diagnostics()
    changed_hit['hensel']['root_bounds'] = ()
    changed_hit['construction_timings'].clear()
    repeated = _query(d, H)
    assert first.diagnostics() == original
    assert hit.diagnostics()['hensel'] == original['hensel']
    assert repeated.diagnostics()['hensel'] == original['hensel']
    assert repeated.diagnostics()['construction_timings'] == original['timings']
    changed_oracle = d.diagnostics()
    changed_oracle['fixed_field_cache_hits'] = -1
    assert d.diagnostics()['fixed_field_cache_hits'] == 2


@pytest.mark.parametrize('mode, defect', [
    ('full', 'verification status'), ('candidate', 'verification status'),
    ('full', 'subgroup'),
])
def test_fixed_field_cache_rejects_inconsistent_backend_result(
        fresh_quadratic, mode, defect):
    d = fresh_quadratic
    c = d.galois_context()
    H = c.frobenius_subgroup(1, c.group().gen())
    valid = d._backend.fixed_field(H, mode)
    if defect == 'subgroup':
        other = c.frobenius_subgroup(1, c.group().gen())
        invalid = FixedFieldResult(valid, other, valid.is_certified(),
                                   valid.diagnostics())
    else:
        invalid = FixedFieldResult(valid, H, not valid.is_certified(),
                                   valid.diagnostics())
    with patch.object(d._backend, 'fixed_field',
                      side_effect=[invalid, valid]) as calls:
        with pytest.raises(AssertionError, match=f'backend changed {defect}'):
            d.fixed_field(H, verification=mode)
        result = d.fixed_field(H, verification=mode)
        repeated = d.fixed_field(H, verification=mode)
    assert calls.call_count == 2
    assert result.subgroup() is H and repeated.subgroup() is H
    assert result.verification() == repeated.verification() == mode
    assert not result.diagnostics()['cache_hit']
    assert repeated.diagnostics()['cache_hit']


@pytest.mark.parametrize('p,poly', [(4, x**2-5), (5, x**2),
                                  (5, x.parent().zero()), (5, 5)])
def test_invalid_exact_input(p, poly):
    with pytest.raises((TypeError, ValueError)):
        LocalGaloisData(p, poly)


@pytest.mark.parametrize('kwds', [dict(precision=2), dict(precision=4.0),
                                 dict(search_limit=0),
                                 dict(precision=12, maximum_precision=8)])
def test_invalid_limits(kwds):
    with pytest.raises((TypeError, ValueError)):
        LocalGaloisData(5, x**2-5, **kwds)


def test_inexact_input_rejected():
    with pytest.raises(TypeError, match='exactly'):
        LocalGaloisData(5, PolynomialRing(Qp(5), 'z').gen()**2-5)


def test_exact_model_scaling_and_places():
    M = LocalFieldModel(5, x**2-QQ(2)/25)
    assert M.generator_scale() == 5
    assert M.defining_polynomial() == x**2-2
    assert M.residue_degree() == 2
    with pytest.raises(ValueError, match='several places'):
        LocalFieldModel(5, x**2-6)
    with pytest.raises(ValueError, match='reducible'):
        LocalFieldModel(5, x**2-1)


@pytest.mark.parametrize('precision,shift', [(60, 15), (120, 24)])
def test_nonintegral_coefficient_lift_preserves_absolute_accuracy(
        precision, shift):
    data = _data(2, x**2-2, precision=precision)
    arithmetic = data._backend
    coefficient = QQ(1)/(3*2**shift)
    arithmetic.magma.eval(f'source := x^2+({coefficient});')
    lifted = arithmetic._lift({})
    # Check the rational error exactly, independently of Magma precision labels.
    assert QQ.valuation(2)(lifted[0]-coefficient) >= precision//2


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _available():
    if shutil.which('magma') is None:
        pytest.skip('Magma executable unavailable')


def _data(p, polynomial, **kwds):
    _available()
    try:
        return LocalGaloisData(p, polynomial, **kwds)
    except RuntimeError as err:
        if 'Magma is unavailable' in str(err):
            pytest.skip(str(err))
        raise


def _open(c, J, r, g):
    Q = c.finite_quotient(r*g.order())
    B = Q.group().subgroup([Q.element(h, 0) for h in J.gens()]
                           + [Q.element(g, r)])
    return OpenGaloisSubgroup(Q, B)


def _preimage(c, J):
    Q = c.finite_quotient()
    return OpenGaloisSubgroup(Q, Q.group().subgroup(
        [h for h in Q.group() if Q.image(h) in J]))


def _query(d, H):
    M = d.fixed_field(H, verification='full')
    _check_model(M, H)
    assert M.is_certified() and M.verification() == 'full'
    assert M.diagnostics()['subgroup_identification_certified']
    if M.ramification_index() > 1:
        certificate = M.diagnostics()['hensel']
        assert certificate['certified']
        assert certificate['original_root_transport_certified']
        assert certificate['fixed_field_degree'] == H.index()
        assert certificate['group_order'] == certificate['local_degree']
        for record in certificate['generator_checks']:
            assert record['root_action_certified']
            if 'invariance_lower_bound' in record:
                assert (record['invariance_lower_bound']
                        > certificate['derivative_valuation'])
    return M


def _check_model(M, H):
    assert M.subgroup() is H
    assert M.defining_polynomial().base_ring() is QQ
    assert M.degree() == H.index()
    assert M.residue_degree() == H.residue_degree()
    assert M.ramification_index()*M.residue_degree() == M.degree()
    assert M.base_embedding()(M.prime()) == M.number_field()(M.prime())
    assert M.valuation().restriction(QQ) == M.base_valuation()
    assert M.valuation()(M.prime()) == 1
    assert len(M.base_valuation().extensions(M.number_field())) == 1
    assert ZZ(M.valuation().residue_field().cardinality()) == (
        M.prime()**H.residue_degree())


def _isomorphic(model, polynomial):
    assert polynomial.degree() == model.degree()
    approximants = model.valuation().mac_lane_approximants(
        polynomial.change_ring(model.number_field()),
        require_incomparability=True, require_maximal_degree=True)
    return any(a.phi().degree() == 1 for a in approximants)
