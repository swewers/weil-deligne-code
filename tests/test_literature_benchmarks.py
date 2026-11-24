"""Check the independent benchmark data, not the future WD pipeline.

The plain-Python tests validate the reference records. Sage tests build
exact inputs and independently check algebra and finite-field point
counts. A passing run is NOT a successful equation-to-WD benchmark run;
those tests must be added when the high-level interfaces exist.
"""

from copy import deepcopy

import pytest

from examples.literature_benchmarks import (
    benchmark_input, benchmark_names, benchmark_reference,
)


# -----------------------------------------------------------------------------
# Reference consistency: no production arithmetic or Sage needed
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('name', benchmark_names())
def test_reference_dimensions_and_provenance(name):
    r = benchmark_reference(name)
    e = r['expected']
    assert r['source'] and r['reference_notes']
    assert e['wd_dimension'] == 2*r['genus']
    assert e['weight_one_dimension'] + 2*e['weight_zero_dimension'] == 2*r['genus']
    assert e['monodromy_rank'] == e['weight_zero_dimension']
    assert sum(e['positive_component_genera'])*2 == e['weight_one_dimension']
    if 'resolved_source_edges' in e:
        vertices = len(e['resolved_source_component_genera'])
        assert e['resolved_source_edges'] - vertices + 1 == e['weight_zero_dimension']
    if r['mode'] == 'automatic_admissible':
        assert r['cover_degree'] % r['p'] != 0
        assert r['branch_separation_required'] is True
    else:
        assert r['cover_degree'] == r['p']
        assert r['branch_separation_required'] is False


def test_reference_dictionary_is_not_shared():
    r = benchmark_reference('paper_5_2')
    original = deepcopy(r)
    r['expected']['conductor'] = -1
    assert benchmark_reference('paper_5_2') == original


def test_unknown_benchmark_and_type():
    with pytest.raises(ValueError, match='unknown literature benchmark'):
        benchmark_reference('unknown')
    with pytest.raises(TypeError, match='identifier'):
        benchmark_reference(None)


def test_preparation_status_is_not_a_success_claim():
    assert len(benchmark_names()) == 9
    assert benchmark_reference('ossen_5_16')['resolving_status'] == 'missing'
    assert benchmark_reference('ossen_5_17')['resolving_status'] == (
        'source_construction_pending_model_resolution_check')
    assert benchmark_reference('paper_5_2')['resolving_status'] == (
        'author_supplied_geometry')


# -----------------------------------------------------------------------------
# Sage input checks and independent reference computations
# -----------------------------------------------------------------------------


@pytest.fixture
def sage():
    return pytest.importorskip('sage.all', reason='exact Sage input construction')


@pytest.mark.parametrize('name', benchmark_names())
def test_exact_benchmark_inputs(sage, name):
    data = benchmark_input(name)
    r = benchmark_reference(name)
    F, equation = data['F_X'], data['equation']
    assert F.constant_field() is sage.QQ
    assert data['base'] == (sage.QQ, sage.QQ.valuation(r['p']))
    assert equation.parent().base_ring() is F
    assert equation.degree() == r['cover_degree']
    assert equation.is_monic()
    assert equation.gcd(equation.derivative()).degree() == 0
    if r['mode'] == 'automatic_admissible':
        assert data['model'] is None and data['resolving_polynomial'] is None
    else:
        model = data['model']
        assert model.function_field() is F
        assert len(model.valuations()) == r['expected']['target_component_count']
        assert all(v.domain() is F for v in model.valuations())
        # This only checks the TARGET model, not its normalization in the cover.
        assert model.check()['centered']
    q = data['resolving_polynomial']
    if q is not None:
        assert q.base_ring() is sage.QQ and q.is_squarefree()


def test_section_5_2_keeps_the_author_supplied_smaller_model(sage):
    data = benchmark_input('paper_5_2')
    F = data['F_X']
    x = F.gen()
    values = data['model'].valuations()
    h = x**2 + 14*x + 11
    assert [v(h) for v in values] == [3, sage.QQ(7)/2, sage.QQ(11)/2]
    assert data['model'].root_valuation() is values[0]
    # Gauss has v(x+1)=0; all three supplied valuations have value 1/2.
    assert all(v(x+1) == sage.QQ(1)/2 for v in values)
    assert len(data['model'].outgoing_branches()) == 2
    assert data['reference']['branch_separation_required'] is False


def test_section_5_2_partial_marking_elimination(sage):
    R = sage.PolynomialRing(sage.QQ, 'T')
    T = R.gen()
    S = sage.PolynomialRing(R, 'x')
    x = S.gen()
    f = x**5 - 8*x**4 - 22*x**3 - 116*x**2 + 41*x - 4
    h = x**2 - 2*x - 5
    eliminated = R(h.resultant(T**2 - f))
    assert eliminated == T**4 + 3072*T**2 + 786432
    assert eliminated(16*T)/16**4 == T**4 + 12*T**2 + 12
    # Elimination verifies the field polynomial, not resolution of the model.


def test_ossen_5_16_uses_original_coordinate(sage):
    data = benchmark_input('ossen_5_16')
    F = data['F_X']
    x = F.gen()
    model = data['model']
    assert model.parameter() == 3*x
    assert [v(x) for v in model.valuations()] == [-sage.QQ(2)/5, 0]
    assert data['resolving_polynomial'] is None


def test_ossen_5_17_fibre_norm(sage):
    R = sage.PolynomialRing(sage.QQ, 'T')
    T = R.gen()
    S = sage.PolynomialRing(R, 'x')
    x = S.gen()
    F = T**3 + 3*x*T**2 - 3*T - 2*x**4 - x**2 - 1
    norm = R((x**2+1).resultant(F))
    assert norm == (T**3-3*T-2)**2 + 9*T**4
    q = benchmark_input('ossen_5_17')['resolving_polynomial']
    assert q == (T**4-3)*(T**2+1)*(T**3-3*T-1)*norm
    assert q.degree() == 15
    # This is the splitting polynomial from the source's construction;
    # no assertion about local extension degree or resolution is made here.


@pytest.mark.parametrize('constant, counts', [
    (0, (3, 5, 9, 17, 33, 113)),
    (1, (3, 13, 9, 17, 33, 49)),
])
def test_bdw_reference_residue_curves_by_direct_counting(sage, constant, counts):
    # The projective plane quartics z^3=u^4+u+c are smooth in char. 2;
    # they have exactly one point at infinity. Count without using any
    # production reduction, zeta, or WD routine.
    for degree, expected in enumerate(counts, start=1):
        k = sage.GF(2**degree, name='a')
        cubes = {}
        for z in k:
            cubes[z**3] = cubes.get(z**3, 0) + 1
        actual = 1 + sum(cubes.get(u**4+u+constant, 0) for u in k)
        assert actual == expected


def test_section_5_1_elliptic_curve_by_direct_counting(sage):
    # Smooth projective cubic z^3=u^3+4 over F_5. Points at infinity
    # are counted explicitly, including their splitting over extensions.
    for degree, expected in enumerate((6, 36, 126, 576), start=1):
        k = sage.GF(5**degree, name='a')
        cubes = {}
        for z in k:
            cubes[z**3] = cubes.get(z**3, 0) + 1
        actual = sum(cubes.get(u**3+4, 0) for u in k)
        actual += sum(z**3 == 1 for z in k)
        assert actual == expected
