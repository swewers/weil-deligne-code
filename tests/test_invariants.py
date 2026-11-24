r"""Euler polynomials and conductors of formal representations
===========================================================

Inertia averaging and geometric Frobenius power sums determine the
Euler polynomial. A special factor contributes one copy on the kernel
of monodromy, while its conductor includes the remaining copies.
These tests compare with permutation actions and explicit eigenvalues,
including nonlinear Artin characters and separate finite quotients.
Contexts are supplied finite-group data, not certified local realizations.

Wild inertia without a higher ramification filtration must not yield
a purported full conductor. Zero Swan is checked separately for tame
characters, including tame characters presented through a wild quotient.
Complete curve invariants are checked with the elliptic and genus-four examples.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q -p no:cacheprovider tests/test_invariants.py
"""

from types import SimpleNamespace

import pytest
from sage.all import (
    CyclicPermutationGroup, PolynomialRing, QQ, QQbar, SymmetricGroup,
)

from wd_representations_of_curves.artin_rep import ArtinRepresentation
from wd_representations_of_curves.galois_data import GaloisContext
from wd_representations_of_curves.weil_rep import (
    UnramifiedCharacter, WeilRepresentation,
)
from wd_representations_of_curves.weil_deligne_rep import WeilDeligneRepresentation


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('n', [1, 2, 4, 7])
def test_nonlinear_regular_character_and_special_length(n):
    G = SymmetricGroup(3)
    I = G.subgroup([G('(1,2,3)')])
    c = GaloisContext(QQ.valuation(5), G, I, G('(1,2)'))
    rho = ArtinRepresentation(c, character_values=[6, 0, 0])
    W = WeilRepresentation(c.base_field(), [(rho, UnramifiedCharacter(2))])
    WD = WeilDeligneRepresentation(c.base_field(), [(W, n)])
    T = PolynomialRing(QQbar, 'T').gen()
    # The six-point regular action has two inertia orbits, exchanged by phi.
    assert rho.inertia_invariant_dimension() == 2
    assert W.inertia_invariant_dimension() == 2
    assert W.local_euler_polynomial() == WD.local_euler_polynomial() == 1-T*T/4
    assert rho.conductor_exponent() == W.conductor_exponent() == 4
    assert WD.conductor_exponent() == 6*n-2
    assert WD.swan_conductor() == 0


def test_geometric_frobenius_and_noncanonical_twist():
    G = CyclicPermutationGroup(3)
    c = GaloisContext(object(), G, G.subgroup([]), G.gen())
    zeta = QQbar.zeta(3)
    powers = {G.gen()**j: j for j in range(3)}
    rho = ArtinRepresentation(c, character_values=[
        zeta**powers[g] for g in G.conjugacy_classes_representatives()])
    one = ArtinRepresentation(c, character_values=[1]*3)
    left = WeilRepresentation(c.base_field(), [(rho, UnramifiedCharacter(2))])
    right = WeilRepresentation(c.base_field(),
                               [(one, UnramifiedCharacter(2*zeta))])
    T = PolynomialRing(QQbar, 'U').gen()
    assert left.local_euler_polynomial('U') == 1-T/(2*zeta)
    assert left.local_euler_polynomial() == right.local_euler_polynomial()
    assert left.conductor_exponent() == right.conductor_exponent() == 0


def test_independent_contexts_and_repeated_roots():
    K = QQ.valuation(7)
    G, H = CyclicPermutationGroup(2), CyclicPermutationGroup(3)
    c = GaloisContext(K, G, G.subgroup([]), G.gen())
    d = GaloisContext(K, H, H, H.one())
    rho = ArtinRepresentation(c, character_values=[2, 0])
    sigma = ArtinRepresentation(d, character_values=[3, 0, 0])
    W = WeilRepresentation(K, [(rho, UnramifiedCharacter(2))]*2)
    V = WeilRepresentation(K, [(sigma, UnramifiedCharacter(QQ(1)/5))])
    A = WeilDeligneRepresentation(K, [(W, 2)])
    B = WeilDeligneRepresentation(K, [(V, 3)])
    T = PolynomialRing(QQbar, 'T').gen()
    assert (A+B).local_euler_polynomial() == (1-T*T/4)**2*(1-5*T)
    assert (A+B).local_euler_polynomial() == (
        A.local_euler_polynomial()*B.local_euler_polynomial())
    assert (A+B).conductor_exponent() == (
        A.conductor_exponent()+B.conductor_exponent()) == 12
    assert (A+B).swan_conductor() == 0


def test_nonlinear_character_without_invariants_has_euler_one():
    G = SymmetricGroup(3)
    I = G.subgroup([G('(1,2,3)')])
    c = GaloisContext(QQ.valuation(5), G, I, G('(1,2)'))
    rho = ArtinRepresentation(c, character_values=[2, 0, -1])
    W = WeilRepresentation(c.base_field(),
                           [(rho, UnramifiedCharacter(QQbar(2).sqrt()))])
    WD = WeilDeligneRepresentation(c.base_field(), [(W, 3)])
    assert W.inertia_invariant_dimension() == 0
    assert WD.local_euler_polynomial() == 1
    assert WD.conductor_exponent() == 6


def test_zero_objects_need_no_arithmetic_data():
    G, K = CyclicPermutationGroup(2), object()
    c = SimpleNamespace(group=lambda: G, base_field=lambda: K)
    rho = ArtinRepresentation(c, character_values=[0, 0])
    W = WeilRepresentation(K, [(rho, UnramifiedCharacter(3))])
    for V in (WeilRepresentation(K), W, WeilDeligneRepresentation(K),
              WeilDeligneRepresentation(K, [(W, 4)])):
        assert V.local_euler_polynomial() == 1
        assert V.local_euler_polynomial().base_ring() is QQbar
        assert V.conductor_exponent() == V.swan_conductor() == 0


def test_missing_inertia_is_not_assumed_trivial():
    G, K = CyclicPermutationGroup(1), object()
    c = SimpleNamespace(group=lambda: G, base_field=lambda: K)
    rho = ArtinRepresentation(c, [1])
    W = WeilRepresentation(K, [(rho, UnramifiedCharacter(1))])
    WD = WeilDeligneRepresentation(K, [(W, 2)])
    for op in (WD.local_euler_polynomial, WD.conductor_exponent,
               WD.swan_conductor):
        with pytest.raises(NotImplementedError, match='inertia subgroup'):
            op()


def test_missing_frobenius_is_explicit():
    G, K = CyclicPermutationGroup(1), object()
    c = SimpleNamespace(group=lambda: G, base_field=lambda: K,
                        inertia_subgroup=lambda: G)
    rho = ArtinRepresentation(c, [1])
    W = WeilRepresentation(K, [(rho, UnramifiedCharacter(1))])
    assert W.conductor_exponent() == 0
    with pytest.raises(NotImplementedError, match='Frobenius'):
        W.local_euler_polynomial()


def test_unknown_residue_characteristic_does_not_imply_tameness():
    G = CyclicPermutationGroup(2)
    c = GaloisContext(object(), G, G, G.one())
    rho = ArtinRepresentation(c, character_values=[1, -1])
    W = WeilRepresentation(c.base_field(), [(rho, UnramifiedCharacter(1))])
    assert W.local_euler_polynomial() == 1
    with pytest.raises(NotImplementedError, match='residue characteristic'):
        W.conductor_exponent()


def test_wild_contribution_cannot_be_replaced_by_tame_codimension():
    G = CyclicPermutationGroup(2)
    c = GaloisContext(QQ.valuation(2), G, G, G.one())
    rho = ArtinRepresentation(c, character_values=[1, -1])
    one = ArtinRepresentation(c, character_values=[1, 1])
    W = WeilRepresentation(c.base_field(), [(rho, UnramifiedCharacter(1))])
    U = WeilRepresentation(c.base_field(), [(one, UnramifiedCharacter(1))])
    WD = WeilDeligneRepresentation(c.base_field(), [(U, 2), (W, 3)])
    assert U.swan_conductor() == 0
    assert WD.local_euler_polynomial() == PolynomialRing(QQbar, 'T')([1, -1])
    for V in (rho, W, WD):
        for op in (V.swan_conductor, V.conductor_exponent):
            with pytest.raises(NotImplementedError, match='higher ramification'):
                op()


def test_tame_character_through_wild_context():
    G = CyclicPermutationGroup(6)
    c = GaloisContext(SimpleNamespace(prime=lambda: 2), G, G, G.one())
    powers = {G.gen()**j: j for j in range(6)}
    rho = ArtinRepresentation(c, character_values=[
        QQbar.zeta(3)**powers[g] for g in G.conjugacy_classes_representatives()])
    assert rho.inertia_invariant_dimension() == 0
    assert rho.swan_conductor() == 0 and rho.conductor_exponent() == 1


def test_virtual_zero_dimension_is_not_zero_swan_evidence():
    G = CyclicPermutationGroup(3)
    c = GaloisContext(QQ.valuation(3), G, G, G.one())
    powers = {G.gen()**j: j for j in range(3)}
    rho = ArtinRepresentation(c, character_values=[
        QQbar.zeta(3)**powers[g]-QQbar.zeta(3)**(-powers[g])
        for g in G.conjugacy_classes_representatives()])
    assert rho.dimension() == rho.inertia_invariant_dimension() == 0
    with pytest.raises(NotImplementedError, match='higher ramification'):
        rho.swan_conductor()


def test_virtual_tame_conductors_are_additive():
    G = CyclicPermutationGroup(2)
    c = GaloisContext(QQ.valuation(5), G, G, G.one())
    rho = ArtinRepresentation(c, character_values=[1, 1])
    sigma = ArtinRepresentation(c, character_values=[2, 0])
    assert (rho-sigma).conductor_exponent() == -1
    assert (rho-sigma).conductor_exponent() == (
        rho.conductor_exponent()-sigma.conductor_exponent())


def test_invalid_wild_inertia_identification_is_not_used():
    G = SymmetricGroup(3)
    c = GaloisContext(QQ.valuation(2), G, G, G.one())
    rho = ArtinRepresentation(c, character_values=[2, 0, -1])
    with pytest.raises(NotImplementedError, match='normal Sylow'):
        rho.swan_conductor()
