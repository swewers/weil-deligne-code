r"""Open subgroups of the local Galois fibre product
===============================================

For a finite group Gbar with inertia I and cyclic quotient of order f,
the quotient G_d has order |I|d. An open subgroup determines both its
inertia intersection and its full residue degree. Tests use exact finite
groups, independently enumerate fibre-product pairs, and compare
presentations in different moduli. No local realization is assumed.

EXAMPLES:

Run from code/::

    sage -python -m pytest -q tests/test_galois_subgroups.py
"""

import pytest
from sage.all import CyclicPermutationGroup, QQ, SymmetricGroup

from wd_representations_of_curves.galois_data import (
    GaloisContext, OpenGaloisSubgroup,
)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize('case', ['nonsplit', 'nonabelian', 'unramified'])
def test_frobenius_representatives_in_finite_quotients(case):
    if case == 'nonsplit':
        G = CyclicPermutationGroup(4)
        phi = G.gen()
        I = G.subgroup([phi**2])
    elif case == 'nonabelian':
        G = SymmetricGroup(3)
        I, phi = G, G('(1,2,3)')
    else:
        G = CyclicPermutationGroup(3)
        I, phi = G.subgroup([]), G.gen()
    c = GaloisContext(object(), G, I, phi)
    f = G.order() // I.order()
    for d in [f, 2*f, 3*f]:
        Q = c.finite_quotient(d)
        for r in range(1, 3*d+1):
            for h in I:
                r_0, h_0 = c.frobenius_representative(r, h, d)
                assert 1 <= r_0 <= d and h_0 in I
                assert Q.element(phi**r * G(h), r) == Q.element(
                    phi**r_0 * G(h_0), r_0)
                assert c.frobenius_representative(r_0, h_0, d) == (r_0, h_0)


def test_frobenius_representative_requires_inertia_correction():
    G = CyclicPermutationGroup(4)
    I = G.subgroup([G.gen()**2])
    c = GaloisContext(object(), G, I, G.gen())
    assert c.frobenius_representative(3, I.one(), 2) == (1, I.gen())
    assert c.frobenius_representative(4, I.one(), 2) == (2, I.gen())
    # Equal quotient elements do not imply equality of the auxiliary fields.
    assert c.frobenius_subgroup(3, I.one()).index() == 6
    assert c.frobenius_subgroup(1, I.gen()).index() == 2


@pytest.mark.parametrize('r,d', [(0, 2), (-1, 2), (QQ(1)/2, 2),
                              (1.0, 2), (1, 0), (1, -2), (1, 3), (1, 2.0)])
def test_frobenius_representative_rejects_invalid_degrees(r, d):
    G = CyclicPermutationGroup(4)
    I = G.subgroup([G.gen()**2])
    c = GaloisContext(object(), G, I, G.gen())
    with pytest.raises(ValueError):
        c.frobenius_representative(r, I.one(), d)


def test_frobenius_representative_rejects_element_outside_inertia():
    G = CyclicPermutationGroup(4)
    I = G.subgroup([G.gen()**2])
    c = GaloisContext(object(), G, I, G.gen())
    with pytest.raises(ValueError, match='inertia'):
        c.frobenius_representative(1, G.gen(), 2)


@pytest.mark.parametrize('d', [2, 4, 6])
def test_nonsplit_c4_quotient_is_fibre_product(d):
    G = CyclicPermutationGroup(4)
    I = G.subgroup([G.gen()**2])
    context = GaloisContext(object(), G, I, G.gen())
    Q = context.finite_quotient(d)
    assert Q.context() is context
    assert Q.group().order() == 2*d
    for a in range(4):
        for r in range(d):
            if (a-r) % 2:
                with pytest.raises(ValueError, match='incompatible'):
                    Q.element(G.gen()**a, r)
            else:
                x = Q.element(G.gen()**a, r)
                assert Q.image(x) == G.gen()**a
                assert Q.degree(x) == r
    # For d=2 the group is C4, not the semidirect product I x C2.
    if d == 2:
        assert Q.group().is_cyclic()


@pytest.mark.parametrize('r', [1, 2, 3, 6])
def test_procyclic_subgroup_degree_and_trivial_inertia(r):
    G = SymmetricGroup(3)
    I = G.subgroup([G('(1,2,3)')])
    context = GaloisContext(object(), G, I, G('(1,2)'))
    for h in I:
        H = context.frobenius_subgroup(r, h)
        Q = H.quotient()
        J, residue_degree, g, s = H.descent_parameters()
        assert residue_degree == r and J.order() == 1
        assert H.index() == 3*r
        assert Q.element(context.frobenius()**r * G(h), r) in H.subgroup()
        assert g == context.frobenius()**r * G(h)
        assert s == g.order()
        assert (r*s) % 2 == 0


def test_same_finite_image_different_integer_degree():
    G = CyclicPermutationGroup(2)
    context = GaloisContext(object(), G, G, G.one())
    H1 = context.frobenius_subgroup(1, G.gen())
    H3 = context.frobenius_subgroup(3, G.gen())
    assert H1.descent_parameters()[2] == H3.descent_parameters()[2]
    assert H1.index() == 2 and H3.index() == 6


def test_inertia_fields_and_pure_unramified_fields():
    G = SymmetricGroup(3)
    I = G.subgroup([G('(1,2,3)')])
    c = GaloisContext(object(), G, I, G('(1,2)'))
    for J in [I, I.subgroup([])]:
        H = c.inertia_fixed_subgroup(J)
        assert H.inertia_subgroup() == J
        assert H.residue_degree() == 2
        assert H.index() == G.order() // J.order()
    Q = c.finite_quotient(6)
    B = Q.group().subgroup([Q.element(h, 0) for h in I.gens()]
                           + [Q.element(c.frobenius()**3, 3)])
    H = OpenGaloisSubgroup(Q, B)
    assert H.inertia_subgroup() == I
    assert H.index() == H.residue_degree() == 3


def test_arbitrary_subgroups_and_descent_parameters():
    # Enumerate all conjugacy classes in a quotient, including nonnormal H.
    G = SymmetricGroup(3)
    c = GaloisContext(object(), G, G, G.one())
    Q = c.finite_quotient(4)
    for B in Q.group().conjugacy_classes_subgroups():
        H = OpenGaloisSubgroup(Q, B)
        J, r, g, s = H.descent_parameters()
        assert H.index() == r * G.order() // J.order()
        assert Q.element(g, r) in B
        assert all(g*h*g**-1 in J for h in J)
        assert g**s in J
        assert all(g**a not in J for a in range(1, s))
        generated = Q.group().subgroup([Q.element(h, 0) for h in J.gens()]
                                       + [Q.element(g, r)])
        assert generated == B


def test_same_index_nonconjugate_subgroups_keep_their_labels():
    G = CyclicPermutationGroup(2).direct_product(CyclicPermutationGroup(2))[0]
    c = GaloisContext(object(), G, G, G.one())
    nontrivial = [g for g in G if g != G.one()]
    fields = [c.inertia_fixed_subgroup(G.subgroup([g])) for g in nontrivial]
    assert all(H.index() == 2 for H in fields)
    assert len({frozenset(H.inertia_subgroup()) for H in fields}) == 3


def test_presentation_in_a_larger_modulus():
    G = CyclicPermutationGroup(4)
    I = G.subgroup([G.gen()**2])
    c = GaloisContext(object(), G, I, G.gen())
    H = c.frobenius_subgroup(3, I.gen())
    Q = H.quotient()
    R = c.finite_quotient(2*Q.modulus())
    B = R.group().subgroup([x for x in R.group()
                           if Q.element(R.image(x), R.degree(x)) in H.subgroup()])
    other = OpenGaloisSubgroup(R, B)
    assert other.index() == H.index()
    assert other.residue_degree() == H.residue_degree()
    assert other.inertia_subgroup() == H.inertia_subgroup()


@pytest.mark.parametrize('d', [0, -1, 3, QQ(1)/2, 2.0])
def test_invalid_moduli(d):
    G = CyclicPermutationGroup(2)
    c = GaloisContext(object(), G, G.subgroup([]), G.gen())
    with pytest.raises(ValueError):
        c.finite_quotient(d)


@pytest.mark.parametrize('r', [0, -1, QQ(1)/2, 1.0])
def test_invalid_frobenius_degree(r):
    G = CyclicPermutationGroup(1)
    c = GaloisContext(object(), G, G, G.one())
    with pytest.raises(ValueError):
        c.frobenius_subgroup(r, G.one())


def test_invalid_inertia_subgroup():
    G = CyclicPermutationGroup(2)
    c = GaloisContext(object(), G, G.subgroup([]), G.gen())
    with pytest.raises(ValueError, match='inertia'):
        c.inertia_fixed_subgroup(G)
