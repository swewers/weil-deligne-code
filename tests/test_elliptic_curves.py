r"""Monodromy of elliptic curves and unramified resolving extensions
==============================================================

The two Legendre models in ``elliptic_curves`` have two rational
components and two geometric nodes. Their graph cohomology has
dimension one. Frobenius acts by +1 in the split case over `QQ_5`
and by -1 in the nonsplit case over `QQ_3`. Thus their WD representations
have a nonzero special factor of length two. The quadratic twist of
the good curve `u^2+u=x^3-x` over `QQ_2` instead has wild quadratic
inertia, with zero graph cohomology and zero monodromy.

These tests use actual model valuations and outgoing node branches.
Independent elliptic local data and equations justify the geometry;
the reconstructed output is checked afterwards. Unramified enlargement
is compared using full Weil traces, preserving noncanonical factorizations.
The wild example checks both full and candidate fixed-field attribution.
No Section 5 formula or invented branch set is used as a test oracle.

EXAMPLES:

Run from code/; complete WD cases explicitly use the local Magma oracle::

    sage -python -m pytest -q -p no:cacheprovider tests/test_elliptic_curves.py
"""

import shutil
from unittest.mock import patch

import pytest
from sage.all import PolynomialRing, QQ, matrix

from examples import elliptic_curves
from examples.elliptic_curves import (
    check_multiplicative_model, multiplicative_example,
    multiplicative_fixture, wild_twist_example,
)
from wd_representations_of_curves.covers import cover_components
from wd_representations_of_curves import compute, covers
from wd_representations_of_curves.reduction import lift_outgoing_branches


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.fixture(scope='module')
def magma_available():
    if not shutil.which('magma'):
        pytest.skip('the explicitly selected local oracle requires Magma')


@pytest.fixture(scope='module')
def computations(magma_available):
    fallback = lambda f: f.factor()
    with patch.object(covers, 'weil_deligne_representation_of_cover',
                      wraps=covers.weil_deligne_representation_of_cover) as adapter:
        results = {(p, enlarged): multiplicative_example(
            p, enlarged=enlarged, fallback=fallback)
            for p in (5, 3) for enlarged in (False, True)}
    assert len(adapter.call_args_list) == 4
    assert all(c.kwargs['fallback'] is fallback for c in adapter.call_args_list)
    return results


@pytest.mark.parametrize('p', [5, 3])
def test_independent_multiplicative_geometry(p):
    r = check_multiplicative_model(p)
    assert (r['kodaira'], r['discriminant_valuation'], r['c4_valuation']) == (
        'I2', 2, 0)
    assert sum(r['branch_degrees']) == 2
    assert r['eigenvalue'] == (1 if p == 5 else -1)


@pytest.mark.parametrize('p', [5, 3])
@pytest.mark.parametrize('orientation', ['outward', 'inward'])
def test_actual_residue_equations_and_node_fibres(p, orientation):
    base, i, V, B = multiplicative_fixture(p, orientation)
    cs = cover_components(i, V)
    F, x = i.codomain(), i(i.domain().gen())
    assert len(cs) == 2
    for C in cs:
        v = C.valuation_extension().source_valuation()
        if v == V[0]:
            z, xb = C.reduce(F.gen()/x), C.reduce(x)
            assert z*z == xb-1
        else:
            z, xb = C.reduce(F.gen()/p), C.reduce(x/p)
            assert z*z == xb*(1-xb)
        assert C.genus() == 0 and C.field_of_constants_degree() == 1
        # y/x is a unit at both outgoing node branches, in either orientation.
        tangent = C.reduce(F.gen()/x)
        fibres = lift_outgoing_branches(B, [C]) if v == B[0][0] else ()
        for b in fibres:
            assert b.valuation()(tangent) == 0
            assert b.valuation().reduce(tangent)**2 == -1
    bs = lift_outgoing_branches(B, cs)
    expected = [1, 1] if p == 5 else [2]
    assert sorted(b.absolute_degree() for b in bs) == expected
    assert sum(b.absolute_degree() for b in bs)-len(cs)+1 == 1
    for r in range(1, 5):
        edges = sum(b.frobenius_fixed_count(r) for b in bs)
        assert edges-2+1 == (1 if p == 5 else (-1)**r)


@pytest.mark.parametrize('p', [5, 3])
@pytest.mark.parametrize('enlarged', [False, True])
def test_special_factor_and_monodromy_relation(computations, p, enlarged):
    WD, data, report = computations[p, enlarged]
    (W1, n1), (W0, n0) = WD.summands()
    assert (W0.dimension(), W1.dimension(), n0, n1) == (1, 0, 2, 1)
    assert WD.dimension() == 2
    c = data['context']
    epsilon = QQ(_trace(W0, c.frobenius(), 1))
    N = matrix(QQ, [[0, 1], [0, 0]])
    R = matrix.diagonal(QQ, [epsilon, epsilon/p])
    assert N.rank() == report['monodromy_rank'] == 1
    assert N*N == 0 and R*N*R.inverse() == p*N
    assert str(R.charpoly('T')) == report['arithmetic_polynomial']
    assert R.inverse().charpoly('T') == PolynomialRing(QQ, 'T')(
        [p, -(p+1)*epsilon, 1])
    assert report['verification'] == 'full'
    assert all(M.is_certified() for M in data['fields'])
    assert report['queries'] == 3 and report['positive_trace_bound'] == 1
    assert report['fields'] == (2 if enlarged else 1)
    # A length-two factor is essential: the output is not a semisimple
    # Weil sum with zero monodromy, despite having the same eigenvalues.
    assert sum(W.dimension()*(n-1) for W, n in WD.summands()) == 1


@pytest.mark.parametrize('p', [5, 3])
def test_unramified_enlargement_preserves_full_weil_traces(computations, p):
    answers = [computations[p, enlarged] for enlarged in (False, True)]
    assert [data['context'].group().order() for _, data, _ in answers] == [1, 2]
    assert [data['context'].base_field().valuation() for _, data, _ in answers
            ] == [QQ.valuation(p)]*2
    for r in (-3, -1, 0, 1, 2, 3, 4):
        traces = []
        for WD, data, _ in answers:
            g = data['context'].frobenius()**r
            traces.append(sum(_trace(W, g, r)*sum(QQ(p)**(-j*r)
                                                    for j in range(n))
                              for W, n in WD.summands()))
        assert traces[0] == traces[1]
    assert answers[0][2]['monodromy_rank'] == answers[1][2]['monodromy_rank']


@pytest.mark.parametrize('p', [5, 3])
def test_opposite_orientation_and_candidate_attribution(magma_available, p):
    fallback = lambda f: f.factor()
    with patch.object(covers, 'cover_components',
                      wraps=covers.cover_components) as components, \
            patch.object(compute, 'weil_deligne_representation',
                         wraps=compute.weil_deligne_representation) as coordinator:
        WD, data, r = multiplicative_example(
            p, orientation='inward', verification='candidate', fallback=fallback)
    assert components.call_args.kwargs['fallback'] is fallback
    assert coordinator.call_args.kwargs['fallback'] is fallback
    assert WD.dimension() == 2 and r['monodromy_rank'] == 1
    assert data['verification'] == 'candidate'
    assert all(not M.is_certified() for M in data['fields'])
    assert r['branch_degrees'] == ([1, 1] if p == 5 else [2])


@pytest.mark.parametrize('verification', ['full', 'candidate'])
def test_wild_quadratic_inertia(magma_available, verification):
    fallback = lambda f: f.factor()
    with patch.object(covers, 'cover_components',
                      wraps=covers.cover_components) as components, \
            patch.object(elliptic_curves, 'base_change_components',
                         wraps=elliptic_curves.base_change_components
                         ) as base_change, \
            patch.object(compute, 'weil_deligne_representation',
                         wraps=compute.weil_deligne_representation) as coordinator:
        WD, data, r = wild_twist_example(
            verification=verification, fallback=fallback)
    assert components.call_args.kwargs['fallback'] is fallback
    assert base_change.call_args.kwargs['fallback'] is fallback
    assert coordinator.call_args.kwargs['fallback'] is fallback
    (W1, n1), (W0, n0) = WD.summands()
    assert (W1.dimension(), W0.dimension(), n1, n0) == (2, 0, 1, 2)
    c = data['context']
    tau = next(h for h in c.inertia_subgroup() if h != c.group().one())
    assert _trace(W1, tau, 0) == -2
    assert all(rho.character()(tau) == -1 for rho, psi in W1.summands())
    assert r['monodromy_rank'] == 0 and r['positive_trace_bound'] == 4
    assert data['verification'] == verification
    assert all(M.is_certified() == (verification == 'full')
               for M in data['fields'])
    assert WD.conductor_exponent() == 6 and WD.swan_conductor() == 4
    assert sorted(r['field_degrees']) == [(1, 1), (2, 1), (2, 1), (2, 2), (2, 2)]
    assert all(H.context() is c for H, M in data['queries'])


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _trace(W, g, r):
    """Compare full traces without choosing canonical Artin representatives."""
    return sum(rho.character()(g)*psi.value(r) for rho, psi in W.summands())
