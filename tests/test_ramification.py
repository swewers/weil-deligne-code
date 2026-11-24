r"""Lower ramification groups and wild conductors
==============================================

For lower groups `G_j`, Swan weights the codimension of invariants by
`|G_j|/|G_0|`. Repeated lower indices contribute separately. The
filtration must retain its inclusion in the representation's group.
These tests use synthetic characters and actual local splitting fields.
For the latter, permutation conductors are checked against independently
computed number-field discriminants. Candidate fixed-field attribution
is separate from this computation on the original splitting field.

EXAMPLES:

Run from code/; arithmetic tests are skipped without Magma::

    sage -python -m pytest -q -p no:cacheprovider tests/test_ramification.py
"""

import shutil

import pytest
from sage.all import (
    CyclicPermutationGroup, NumberField, PolynomialRing, QQ, SymmetricGroup,
)

from wd_representations_of_curves.artin_rep import ArtinRepresentation
from wd_representations_of_curves.galois_data import GaloisContext, LocalGaloisData
from wd_representations_of_curves.weil_rep import (
    UnramifiedCharacter, WeilRepresentation,
)
from wd_representations_of_curves.weil_deligne_rep import WeilDeligneRepresentation


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_weights_repeated_intervals_virtual_and_nonfaithful_characters():
    G = SymmetricGroup(3)
    P = G.subgroup([G('(1,2,3)')])
    c = GaloisContext(QQ.valuation(3), G, G, G.one(),
                     ramification_filtration=((0, G), (3, P)))
    rho = ArtinRepresentation(c, character_values=[2, 0, -1])
    sign = ArtinRepresentation(c, character_values=[1, -1, 1])
    # Three terms of weight 3/6, each with codimension two.
    assert rho.swan_conductor() == 3 and rho.conductor_exponent() == 5
    assert sign.swan_conductor() == 0 and sign.conductor_exponent() == 1
    assert (sign-rho).swan_conductor() == -3
    assert (sign-rho).conductor_exponent() == -4
    regular = ArtinRepresentation(c, character_values=[6, 0, 0])
    assert regular.swan_conductor() == 6
    assert regular.conductor_exponent() == 11


def test_independent_contexts_twists_and_special_factors():
    K, G = QQ.valuation(2), CyclicPermutationGroup(2)
    A = GaloisContext(K, G, G, G.one(), ramification_filtration=((1, G),))
    B = GaloisContext(K, G, G, G.one(), ramification_filtration=((2, G),))
    a = ArtinRepresentation(A, character_values=[1, -1])
    b = ArtinRepresentation(B, character_values=[2, 0])
    W = WeilRepresentation(K, [(a, UnramifiedCharacter(3)),
                              (b, UnramifiedCharacter(-2))])
    assert W.swan_conductor() == 3 and W.conductor_exponent() == 5
    WD = WeilDeligneRepresentation(K, [(W, 3)])
    assert WD.swan_conductor() == 9
    assert WD.conductor_exponent() == 3*5+2
    assert A.ramification_filtration() is A.ramification_filtration()


@pytest.mark.parametrize('case', ['negative', 'fractional', 'unordered',
                                 'equal', 'growing', 'nonnormal', 'G0',
                                 'wild', 'empty', 'trivial'])
def test_invalid_supplied_filtration(case):
    G = SymmetricGroup(3)
    P, H = G.subgroup([G('(1,2,3)')]), G.subgroup([G('(1,2)')])
    rows = {
        'negative': ((-1, G),), 'fractional': ((QQ(1)/2, G),),
        'unordered': ((2, G), (1, P)), 'equal': ((0, G), (1, G)),
        'growing': ((0, G), (1, P), (2, G)),
        'nonnormal': ((0, G), (1, H)), 'G0': ((1, P),),
        'wild': ((1, G),), 'empty': (), 'trivial': ((0, G), (1, G.subgroup([]))),
    }[case]
    c = GaloisContext(QQ.valuation(3), G, G, G.one(),
                     ramification_filtration=rows)
    with pytest.raises(ValueError):
        c.ramification_filtration()
    assert c._ramification_filtration is None


def test_nonintegral_swan_rejects_incompatible_breaks():
    G = CyclicPermutationGroup(4)
    P = G.subgroup([G.gen()**2])
    c = GaloisContext(QQ.valuation(2), G, G, G.one(),
                     ramification_filtration=((1, G), (2, P)))
    # Select a faithful character independently of character ordering.
    chi = next(chi for chi in G.irreducible_characters()
               if chi(G.gen()**2) == -1)
    rho = ArtinRepresentation(c, character_values=chi.values())
    with pytest.raises(ArithmeticError, match='nonintegral Swan'):
        rho.swan_conductor()


requires_magma = pytest.mark.skipif(not shutil.which('magma'),
                                    reason='requires local Magma oracle')


@requires_magma
@pytest.mark.parametrize('p, coefficients, breaks', [
    (2, [-2, 0, 1], [(2, 2)]),
    (5, [-5, 0, 1], [(0, 2)]),
    (5, [-2, 0, 1], []),
    (5, [10, 0, -7, 0, 1], [(0, 2)]),
    (2, [-2, -2, -1, 1, 1], [(2, 2)]),  # (x^2-2)(x^2+x+1)
])
def test_quadratic_tame_unramified_and_mixed(p, coefficients, breaks):
    d = LocalGaloisData(p, PolynomialRing(QQ, 'x')(coefficients))
    c = d.galois_context()
    original, phi = c.group(), c.frobenius()
    rows = c.ramification_filtration()
    assert [(b, H.order()) for b, H in rows] == breaks
    assert all(H.ambient_group() is original for _, H in rows)
    assert rows is c.ramification_filtration()
    assert c.group() is original and c.frobenius() == phi
    assert d.diagnostics()['galois_computations'] == 1
    if p == 2:
        chi = next(chi for chi in original.irreducible_characters()
                   if any(chi(h) != 1 for h in c.inertia_subgroup()))
        rho = ArtinRepresentation(c, character_values=chi.values())
        assert rho.swan_conductor() == 2 and rho.conductor_exponent() == 3
        assert NumberField(PolynomialRing(QQ, 't')([-2, 0, 1]), 'a') \
            .discriminant().valuation(2) == 3


@requires_magma
@pytest.mark.parametrize('p, degree', [(3, 3), (2, 4)])
def test_nonabelian_root_action_and_independent_discriminant(p, degree):
    x = PolynomialRing(QQ, 'x').gen()
    d = LocalGaloisData(p, x**degree-p)
    c = d.galois_context()
    G, I = c.group(), c.inertia_subgroup()
    assert not G.is_abelian()
    rows = c.ramification_filtration()
    data = d.diagnostics()['ramification']
    depths = {G(list(images)): depth for images, depth in data['depths']}
    assert set(depths) == set(I)-{G.one()}
    for j in range(rows[-1][0]+2):
        H = next((H for b, H in rows if j <= b), G.subgroup([]))
        assert set(H) == {G.one()} | {h for h, v in depths.items() if v >= j+1}
        assert H.is_normal(G)
    assert all(v < precision for (_, v), precision in
               zip(data['depths'], data['absolute_precisions']))
    assert sum(depths.values()) == data['different_exponent']
    # Root labels, not an abstract isomorphism, define this permutation module.
    chi = [sum(g(i) == i for i in G.domain())
           for g in G.conjugacy_classes_representatives()]
    rho = ArtinRepresentation(c, character_values=chi)
    independent = NumberField(x**degree-p, 'a').discriminant().valuation(p)
    assert rho.conductor_exponent() == independent
    assert d.diagnostics()['galois_computations'] == 1


@requires_magma
@pytest.mark.parametrize('replacement', [
    'ChangePrecision(action(rf_h)(rf_pi)-rf_pi,0)', 'L!0',
])
def test_insufficient_difference_precision_is_not_a_trivial_tail(
        monkeypatch, replacement):
    x = PolynomialRing(QQ, 'x').gen()
    d = LocalGaloisData(2, x*x-2)
    c = d.galois_context()
    G, phi = c.group(), c.frobenius()
    run = d._backend._run

    def truncate(stage, command, timings):
        # Lose all digits of the actual nonzero difference inside Magma.
        command = command.replace(
            'rf_delta := action(rf_h)(rf_pi)-rf_pi;',
            f'rf_delta := {replacement};')
        return run(stage, command, timings)

    monkeypatch.setattr(d._backend, '_run', truncate)
    rho = ArtinRepresentation(c, character_values=[1, -1])
    for query in (c.ramification_filtration, rho.swan_conductor,
                  rho.conductor_exponent):
        with pytest.raises(ArithmeticError, match='insufficient precision'):
            query()
    assert c._ramification_filtration is None
    assert c.group() is G and c.frobenius() == phi
    assert d.diagnostics()['galois_computations'] == 1
    monkeypatch.setattr(d._backend, '_run', run)
    assert rho.conductor_exponent() == 3
