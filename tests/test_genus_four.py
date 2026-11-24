r"""The genus-four example and its two elliptic components
======================================================

For the supplied Section 5.1 model, the six edges and five geometric
components give graph cohomology of dimension two. Both elliptic
components must contribute to weight one, giving dimension four and
total WD dimension eight. These tests use the explicit source valuations
and branch supplied by the author, and the independent equations and
counts in ``genus_four``. The resolving extension is `K(sqrt(5))`, as in
Section 5.1. The residue equations, branch degrees and point counts are
checked computationally; semistability remains a supplied hypothesis.
Field attribution remains conditional in candidate mode.

EXAMPLES:

Run from code/; only the complete reconstruction requires Magma::

    sage -python -m pytest -q -p no:cacheprovider tests/test_genus_four.py
"""

import shutil
from unittest.mock import patch

import pytest
from sage.all import QQ

from examples.literature_benchmarks import benchmark_reference
from examples import genus_four
from examples.genus_four import (
    check_section5_1_model, section5_1_example, section5_1_fixture,
)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_supplied_inductive_valuations_and_outgoing_point():
    base, i, V, B = section5_1_fixture()
    x = i.domain().gen()
    assert base == (QQ, QQ.valuation(5))
    assert [(v(x), v(x*x+5)) for v in V] == [(QQ(1)/2, 1), (QQ(1)/2, 2)]
    assert all(v.domain() is i.domain() for v in V)
    assert len(B) == 1 and B[0][0] is V[0]
    D = V[0].residue_field()
    assert V[0].reduce(x*x/5) == D.gen()
    assert B[0][1] == D.valuation(D.gen()+1)
    assert i.codomain().degree() == 3


def test_resolved_components_and_independent_cubic_counts():
    fallback = lambda f: f.factor()
    with patch.object(genus_four, 'cover_components',
                      wraps=genus_four.cover_components) as components, \
            patch.object(genus_four, 'base_change_components',
                         wraps=genus_four.base_change_components) as base_change:
        r = check_section5_1_model(fallback=fallback)
    assert components.call_args.kwargs['fallback'] is fallback
    assert base_change.call_args.kwargs['fallback'] is fallback
    assert r['original_components'] == [(1, 0), (1, 1), (2, 0)]
    assert r['original_branches'] == [1, 2]
    assert r['resolved_components'] == [(1, 0), (1, 1), (1, 1), (2, 0)]
    assert r['resolved_branches'] == [1, 1, 2, 2]
    assert r['geometric_vertices'] == 5 and r['geometric_edges'] == 6
    assert r['elliptic_points'] == [6, 36, 126, 576]


@pytest.mark.skipif(not shutil.which('magma'), reason='requires local Magma oracle')
@pytest.mark.parametrize('verification', ['full', 'candidate'])
def test_complete_genus_four_representation_preserves_certification(verification):
    fallback = lambda f: f.factor()
    with patch.object(genus_four, 'check_section5_1_model',
                      wraps=genus_four.check_section5_1_model) as model_check, \
            patch.object(genus_four, 'weil_deligne_representation_of_cover',
                         wraps=genus_four.weil_deligne_representation_of_cover
                         ) as adapter:
        WD, data, r = section5_1_example(
            verification=verification, fallback=fallback)
    assert model_check.call_args.kwargs['fallback'] is fallback
    assert adapter.call_args.kwargs['fallback'] is fallback
    (W1, n1), (W0, n0) = WD.summands()
    assert (W1.dimension(), W0.dimension(), n1, n0) == (4, 2, 1, 2)
    reference = benchmark_reference('paper_5_1')
    expected = reference['expected']
    assert data['cover']['geometry'] == 'supplied'
    assert data['cover']['geometry_status'] == 'supplied'
    assert data['dimension_check']['genus'] == reference['genus'] == 4
    assert WD.dimension() == expected['wd_dimension'] == 8
    assert r['monodromy_rank'] == expected['monodromy_rank'] == 2
    assert WD.conductor_exponent() == expected['conductor']
    assert WD.swan_conductor() == expected['swan']
    assert (tuple(WD.local_euler_polynomial().list())
            == expected['local_euler_polynomial'])
    base, inclusion, values, branches = section5_1_fixture()
    assert data['cover']['model'].valuations() == tuple(values)
    assert data['cover']['model'].root_valuation() is values[0]
    assert set(data['cover']['model'].outgoing_branches()) == set(branches)
    assert r['inertia_traces'] == [[2, -2], [4, 0]]
    c = data['context']
    assert c.group().order() == c.inertia_subgroup().order() == 2
    h = next(h for h in c.inertia_subgroup() if h != c.group().one())
    assert all(rho.character()(h) == -1 for rho, psi in W0.summands())
    assert sorted(rho.character()(h) for rho, psi in W1.summands()) == [
        -1, -1, 1, 1]
    assert data['verification'] == r['verification'] == verification
    assert all(M.is_certified() == (verification == 'full')
               for M in data['fields'])
    assert all(H.context() is c for H, M in data['queries'])
    assert r['queries'] == 12 and r['fields'] == 5
    assert sorted(r['field_degrees']) == [(1, 1), (2, 1), (2, 1), (2, 2), (2, 2)]
    assert r['positive_requests'] == [4, 4]
    assert r['positive_trace_bounds'] == [4, 8]
