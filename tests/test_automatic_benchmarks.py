"""Equation-to-WD acceptance tests against independent literature data.

The four expensive computations use no supplied model or resolving field.
Characters are compared on the faithful inertia quotient; auxiliary
splitting fields may be larger than the faithful cohomological action.
BDW Frobenius checks below locate matching operators in the Frobenius
coset. They do not identify the paper's named generators or prove the
complete labelled comparison, which remains an explicit limitation.
"""

import os
from pathlib import Path
import shutil

import pytest
from sage.all import (
    EllipticCurve, FunctionField, GF, PolynomialRing, QQ, QQbar,
)

from examples.elliptic_curves import _trace
from examples.good_reduction import good_reduction_example
from examples.literature_benchmarks import benchmark_input, benchmark_reference
from wd_representations_of_curves.automatic_covers import (
    weil_deligne_from_admissible_cover, weil_deligne_from_superelliptic,
)
from wd_representations_of_curves.weil_rep import (
    characteristic_polynomial_from_power_sums,
)


@pytest.fixture(scope='module', params=[
    'paper_5_1', 'bdw_3_1', 'bdw_3_2', 'bdw_3_3',
])
def automatic_benchmark(request):
    if not shutil.which('magma'):
        pytest.skip('automatic acceptance computations require Magma')
    name = request.param
    data = benchmark_input(name)
    assert data['model'] is None and data['resolving_polynomial'] is None
    f = data['F_X']._ring(-data['equation'][0])
    n = data['reference']['cover_degree']
    # Wild auxiliary fixed-field queries can lose enough source precision
    # that exact lifting rejects the default precision 60.
    # Increase working precision uniformly; all certificates remain full.
    WD, metadata = weil_deligne_from_superelliptic(
        data['base'][1], f, n, verification='full',
        fallback=_residual_fallback(), precision=240)
    return name, WD, metadata


@pytest.mark.slow
def test_automatic_literature_representation(automatic_benchmark):
    name, WD, metadata = automatic_benchmark
    assert metadata['verification'] == 'full'
    assert all(M.is_certified() for M in metadata['fields'])
    check_literature_representation(name, WD, metadata)


@pytest.mark.slow
@pytest.mark.parametrize('name', ['bdw_3_3', 'bdw_3_1'])
@pytest.mark.skipif(not shutil.which('magma'), reason='requires Magma')
def test_candidate_automatic_literature_representation(name):
    """Candidate identifications stay conditional after every comparison."""
    data = benchmark_input(name)
    assert data['model'] is None and data['resolving_polynomial'] is None
    f = data['F_X']._ring(-data['equation'][0])
    WD, metadata = weil_deligne_from_superelliptic(
        data['base'][1], f, 3, verification='candidate',
        fallback=_residual_fallback(), precision=240)
    check_candidate_status(metadata)
    check_literature_representation(name, WD, metadata)


def check_candidate_status(metadata):
    """Check certified automatic fields and conditional auxiliary fields."""
    assert metadata['verification'] == 'candidate'
    assert metadata['prepared_reduction_reused'] is False
    for name in ('splitting', 'resolving'):
        M = metadata['automatic'][name]['field']
        assert M.is_certified() and M.verification() == 'full'
    assert metadata['fields']
    for M in metadata['fields']:
        assert not M.is_certified() and M.verification() == 'candidate'
        diagnostics = M.diagnostics()
        assert diagnostics['subgroup_identification_certified'] is False
        assert 'hensel' not in diagnostics
        assert diagnostics['timings']['full_certification'] == 0
        exact = diagnostics['exact_checks']
        assert exact['degree'] == M.degree() == M.subgroup().index()
        assert exact['ramification_index'] == M.ramification_index()
        assert exact['residue_degree'] == M.residue_degree()
        assert exact['unique_place'] and exact['base_valuation_compatible']


def check_literature_representation(name, WD, metadata, checks=None):
    """Run reference-based mathematical comparisons in either explicit mode.

    ``checks`` records each completed group of assertions for bounded
    diagnostics. It does not change certification or reference values.
    """
    if checks is None:
        checks = {}
    reference = benchmark_reference(name)
    expected = reference['expected']
    automatic = metadata['automatic']
    resolved = automatic['resolved_fibre']['source_components']
    positive_genera = sorted(C.genus() for C in resolved if C.genus()
                            for _ in range(C.field_of_constants_degree()))
    assert tuple(positive_genera) == expected['positive_component_genera'], (
        'positive component genera', tuple(positive_genera),
        expected['positive_component_genera'])
    checks['positive_component_genera'] = tuple(positive_genera)
    assert automatic['splitting']['field'].is_certified()
    assert automatic['resolving']['field'].is_certified()
    assert metadata['cover']['geometry'] == 'automatic_admissible'
    assert metadata['cover']['geometry_status'] == 'checked'
    assert metadata['cover']['separates_branch_locus'] is True
    assert metadata['cover']['model'].function_field().constant_field() is QQ
    checks['automatic_geometry_and_certified_preparation'] = True
    assert metadata['dimension_check'] == dict(
        genus=reference['genus'], dimension=2*reference['genus'], passed=True)
    (W1, n1), (W0, n0) = WD.summands()
    assert (n1, n0) == (1, 2)
    assert W0.dimension() == expected['weight_zero_dimension']
    assert W1.dimension() == expected['weight_one_dimension']
    assert WD.dimension() == expected['wd_dimension']
    assert sum(W.dimension()*(n-1) for W, n in WD.summands()) == (
        expected['monodromy_rank'])
    checks['dimensions_and_monodromy'] = dict(
        W0=W0.dimension(), W1=W1.dimension(), WD=WD.dimension(),
        monodromy_rank=expected['monodromy_rank'])
    if expected['conductor'] is not None:
        assert WD.conductor_exponent() == expected['conductor']
    if expected['swan'] is not None:
        assert WD.swan_conductor() == expected['swan']
    if expected['local_euler_polynomial'] is not None:
        assert tuple(WD.local_euler_polynomial().list()) == (
            expected['local_euler_polynomial'])
    checks['available_conductor_swan_euler_expectations'] = {
        key: expected[key] for key in ('conductor', 'swan',
                                      'local_euler_polynomial')}

    context = metadata['context']
    I = context.inertia_subgroup()
    # A finite-order operator has trace equal to dimension precisely
    # when it acts trivially. This determines the actual character kernel.
    kernel = I.subgroup([
        h for h in I if all(_trace(W, h, 0) == W.dimension()
                           for W in (W0, W1))])
    assert kernel.is_normal(I)
    image = I.quotient(kernel)
    assert image.order() == expected['inertia_order_on_cohomology'], (
        'faithful inertia order', image.order(),
        expected['inertia_order_on_cohomology'])
    checks['faithful_inertia_order'] = image.order()

    if name == 'paper_5_1':
        _check_section51_traces(W0, W1, context)
        return

    dimensions = sorted(int(term['character'].degree())
                        for term in W1.character_terms()
                        for _ in range(term['multiplicity']))
    assert tuple(dimensions) == expected['irreducible_weil_dimensions'], (
        'irreducible Weil dimensions', tuple(dimensions),
        expected['irreducible_weil_dimensions'])
    checks['irreducible_weil_dimensions'] = tuple(dimensions)
    if name in ('bdw_3_1', 'bdw_3_3'):
        assert image.is_abelian()
        assert sorted(g.order() for g in image) == (
            [1] + [2]*3 + [3]*2 + [6]*6)
        checks['abelian_inertia_element_orders'] = True
    else:
        assert not image.is_abelian()
        wild = image.sylow_subgroup(2)
        assert wild.order() == 4 and wild.is_normal(image)
        assert all(g.order() in (1, 2) for g in wild)
        assert image.quotient(wild).is_cyclic()
        # Every element with faithful image of order nine is a generator
        # of a conjugate of the paper's cyclic subgroup <psi>. Primitive
        # ninth roots have the same characteristic polynomial for all
        # generator choices, so no character-table row is identified.
        ninth_roots = [h for h in I if h**9 in kernel
                       and h**3 not in kernel]
        assert ninth_roots
        for h in ninth_roots:
            P = characteristic_polynomial_from_power_sums(
                [_trace(W1, h**r, 0) for r in range(1, 7)])
            assert tuple(P.list()) == expected['psi_characteristic_polynomial']

    if name in ('bdw_3_1', 'bdw_3_3'):
        involutions = [h for h in I if h not in kernel and h*h in kernel]
        assert involutions
        assert all(_trace(W1, h, 0) == -2 for h in involutions)
        checks['involution_character_values'] = True
    if name == 'bdw_3_3':
        wild = I.sylow_subgroup(2)
        invariants = sum(_trace(W1, h, 0) for h in wild)/wild.order()
        assert invariants == expected['sylow_two_invariants_dimension']
        checks['sylow_two_invariants_dimension'] = invariants

        # Correction to BDW Example 3.3: on each tail v(x^4+1)=3,
        # so y/2 reduces to a C3-fixed coordinate. The central elliptic
        # component has the nontrivial C3 action. This predicts four
        # invariant dimensions, rather than the published zero.
        order_three = [h for h in I if h.order() == 3]
        assert len(order_three) == 2
        traces = tuple(_trace(W1, h, 0) for h in order_three)
        assert all(t == expected['tame_order_three_nontrivial_trace']
                   for t in traces), ('tame order-three traces', traces)
        tame_invariants = (W1.dimension() + sum(traces))/3
        assert (tame_invariants
                == expected['tame_order_three_invariants_dimension']), (
                    'tame order-three invariants', tame_invariants)
        checks['tame_order_three_nontrivial_traces'] = traces
        checks['tame_order_three_invariants_dimension'] = tame_invariants

    # The geometric operator in the source is the inverse of arithmetic
    # Frobenius. If P(T)=det(1-F_geo*T), then det(T-F_arith)=P(T)/P[-1].
    # We compare the whole coset: this leaves the identification of phi0
    # and of its named twist explicitly unresolved.
    actual_polynomials = [
        characteristic_polynomial_from_power_sums([
            _trace(W1, (context.frobenius()*h)**r, r)
            for r in range(1, 7)]) for h in I]
    residue = expected['residue_frobenius']
    # Compare polynomials over one exact coefficient field. Equal QQ and
    # QQbar coefficient tuples can have unequal hashes in Sage 10.8,
    # making mixed-parent set membership incorrectly return False.
    R = PolynomialRing(QQbar, 'T')
    coefficients = residue['det_one_minus_geometric_frobenius_T']
    arithmetic = R([QQ(a)/coefficients[-1] for a in coefficients])
    assert any(P == arithmetic for P in actual_polynomials), (
        'Frobenius coset', arithmetic, actual_polynomials)
    checks['frobenius_coset_polynomial'] = tuple(arithmetic.list())
    if 'twist_polynomial' in residue:
        coefficients = residue['twist_polynomial']
        arithmetic = R([QQ(a)/coefficients[-1] for a in coefficients])
        assert any(P == arithmetic for P in actual_polynomials), (
            'twisted Frobenius coset', arithmetic, actual_polynomials)
        checks['twist_frobenius_coset_polynomial'] = tuple(arithmetic.list())


@pytest.mark.slow
@pytest.mark.skipif(not shutil.which('magma'), reason='requires Magma')
def test_non_kummer_cubic_projection_matches_existing_good_elliptic_curve():
    # Swap the coordinates of the existing curve Y^2=X^3+3X+2.
    # The projection to Y is a degree-three cover with a nonzero linear
    # term, and its nonsquare discriminant gives geometric S3 monodromy.
    X = FunctionField(QQ, 'x')
    x = X.gen()
    y = PolynomialRing(X, 'y').gen()
    equation = y**3+3*y+2-x*x
    assert equation.is_irreducible()
    assert not equation.discriminant().is_square()
    discriminant = equation.discriminant().numerator()
    assert discriminant.degree() == 4
    assert discriminant.gcd(discriminant.derivative()).degree() == 0
    assert equation[1] == 3
    E = EllipticCurve(QQ, [3, 2])
    assert E.has_good_reduction(5)
    WD, data = weil_deligne_from_admissible_cover(
        QQ.valuation(5), equation, verification='full',
        fallback=_residual_fallback())
    report = good_reduction_example(verification='full')
    (W1, n1), (W0, n0) = WD.summands()
    assert (W1.dimension(), W0.dimension(), n1, n0) == (2, 0, 1, 2)
    assert WD.dimension() == report['dimension']
    assert str(WD.local_euler_polynomial()) == report['euler_polynomial']
    assert WD.conductor_exponent() == report['conductor'] == 0
    assert WD.swan_conductor() == report['swan'] == 0
    assert data['verification'] == 'full'
    assert data['automatic']['initial_fibre']['m'] == 1
    context = data['context']
    for r in range(1, 5):
        count = E.change_ring(GF(5**r, 'a')).cardinality()
        assert count == report['points'][r-1]
        for h in context.inertia_subgroup():
            assert _trace(W1, context.frobenius()**r*h, r) == (
                QQ(5**r+1-count)/5**r)


def _check_section51_traces(W0, W1, context):
    """Compare every inertia element and four mixed Frobenius powers."""
    for h in context.inertia_subgroup():
        sign = _trace(W0, h, 0)/2
        assert sign in (-1, 1)
        assert _trace(W1, h, 0) == 2*(1+sign)
        for r, count in enumerate((6, 36, 126, 576), start=1):
            g = context.frobenius()**r*h
            # For odd r both published traces vanish. For even r the
            # value of chi_ram(phi)^r is one for any Frobenius lift.
            assert _trace(W0, g, r) == sign*(1+(-1)**r)
            assert _trace(W1, g, r) == (
                (1+sign)*QQ(5**r+1-count)/5**r)


def _residual_fallback():
    """Use configured Julia when available, otherwise the required Magma."""
    project = Path(os.environ.get(
        'WD_OSCAR_PROJECT', '~/.local/share/wd-oscar')).expanduser()
    julia = shutil.which(os.environ.get('WD_OSCAR_JULIA', 'julia'))
    if julia and (project/'Project.toml').exists():
        from wd_representations_of_curves.backends.oscar import (
            factor_residual_polynomial,
        )
    else:
        from wd_representations_of_curves.backends.magma import (
            factor_residual_polynomial,
        )
    return factor_residual_polynomial
