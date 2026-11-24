"""Exact character identities checked against elementary group actions.

The regular character has irreducible multiplicities equal to degrees.
The natural S3 action splits as trivial plus standard, while nonreal C3
characters distinguish a character from its conjugate. These identities
also test integral virtual arithmetic and the genuineness criterion.

The pytest functions use independent action counts and exact Sage values.
Shared fake Galois contexts come from conftest.py; no arithmetic backend
or local Galois realization is assumed.

EXAMPLES:

Run all character checks from code/::

    sage -python -m pytest -q tests/test_artin_rep.py
"""

import pytest
from sage.all import (
    CyclicPermutationGroup, CyclotomicField, GF, KleinFourGroup, QQ, QQbar,
    SymmetricGroup, ZZ, latex,
)

from wd_representations_of_curves.artin_rep import ArtinRepresentation


# -----------------------------------------------------------------------------
# Test functions
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("group", [
    CyclicPermutationGroup(1), CyclicPermutationGroup(2),
    CyclicPermutationGroup(3), KleinFourGroup(), SymmetricGroup(3),
])
def test_regular_character(group, make_context):
    # The regular action fixes |G| points at 1 and no points elsewhere.
    values = [group.order() if g == group.one() else 0
              for g in group.conjugacy_classes_representatives()]
    rho = ArtinRepresentation(make_context(group), character_values=values)
    assert rho.dimension() == group.order()
    assert rho.is_genuine()
    assert all(m == chi.degree() for chi, m in rho.decomposition())
    assert sum(m**2 for m in rho.multiplicities()) == group.order()
    rebuilt = ArtinRepresentation(rho.context(), rho.multiplicities())
    assert rebuilt.character().values() == values
    assert rebuilt.base_field() is rho.base_field()
    assert rebuilt.group() is group


def test_s3_natural_action_and_virtual_difference(make_context):
    group = SymmetricGroup(3)
    context = make_context(group)
    reps = group.conjugacy_classes_representatives()
    natural_values = [sum(g(i) == i for i in (1, 2, 3)) for g in reps]
    natural = ArtinRepresentation(context, character_values=natural_values)
    trivial = ArtinRepresentation(context, character_values=[1] * 3)
    sign = ArtinRepresentation(
        context, character_values=[g.sign() for g in reps]
    )
    standard = natural - trivial
    assert standard.is_genuine()
    assert [
        (chi.degree(), m) for chi, m in standard.decomposition()
    ] == [(2, 1)]
    assert sorted(
        (chi.degree(), m) for chi, m in natural.decomposition()
    ) == [(1, 1), (2, 1)]
    assert (trivial + standard).character().values() == natural_values
    virtual = standard - sign
    assert virtual.dimension() == 1
    assert not virtual.is_genuine()  # Positive dimension is not sufficient.
    assert sorted(
        (chi.degree(), m) for chi, m in virtual.decomposition()
    ) == [(1, -1), (2, 1)]
    assert (sign - standard).dimension() == -1
    regular = trivial + sign + standard + standard
    assert regular.character().values() == [6, 0, 0]
    zero = natural - natural
    assert zero.dimension() == 0
    assert zero.is_genuine()
    assert zero.decomposition() == ()
    assert (zero + natural).character().values() == natural_values


def test_cyclic_cubic_nonreal_character(make_context):
    group = CyclicPermutationGroup(3)
    context = make_context(group)
    zeta = CyclotomicField(3).gen()
    generator = group.gen()
    exponents = {generator**i: i for i in range(3)}
    values = [
        zeta**exponents[g] for g in group.conjugacy_classes_representatives()
    ]
    rho = ArtinRepresentation(context, character_values=values)
    dual = ArtinRepresentation(
        context, character_values=[v.conjugate() for v in values]
    )
    assert rho.dimension() == 1
    assert rho.is_genuine()
    assert len(rho.decomposition()) == 1
    assert rho.character()(generator) == zeta
    assert dual.character()(generator) == zeta**2
    assert rho.multiplicities() != dual.multiplicities()
    assert (rho + dual).character().values() == [2, -1, -1]
    # This catches loss of conjugation in the Hermitian inner product.
    assert (rho - dual).character()(generator) == zeta - zeta**2


def test_c2_sign_and_integral_negative_multiplicities(make_context):
    group = CyclicPermutationGroup(2)
    context = make_context(group)
    sign = ArtinRepresentation(context, character_values=[1, -1])
    assert sign.dimension() == 1
    negative = ArtinRepresentation(
        context, [-2 * m for m in sign.multiplicities()]
    )
    assert negative.character().values() == [-2, 2]
    assert negative.dimension() == -2
    assert not negative.is_genuine()


@pytest.mark.parametrize("values", [[1, 0], [QQ(1)/2, QQ(1)/2], [2, 1]])
def test_nonintegral_character_decomposition_rejected(values, make_context):
    with pytest.raises(ValueError, match="integral irreducible multiplicities"):
        ArtinRepresentation(
            make_context(CyclicPermutationGroup(2)), character_values=values
        )


@pytest.mark.parametrize("kwargs", [
    {}, {"multiplicities": [1, 0], "character_values": [1, 1]},
    {"multiplicities": [1]}, {"character_values": [1]},
    {"multiplicities": [QQ(1)/2, 0]}, {"multiplicities": [1.0, 0]},
    {"multiplicities": [GF(5)(2), 0]},
    {"character_values": [1.0, 1]},
    {"character_values": [GF(5)(1), GF(5)(1)]},
    {"character_values": [1, QQbar(2).sqrt()]},
])
def test_invalid_character_input(kwargs, make_context):
    with pytest.raises(ValueError):
        ArtinRepresentation(make_context(CyclicPermutationGroup(2)), **kwargs)


def test_invalid_context(make_context):
    with pytest.raises(TypeError, match="context"):
        ArtinRepresentation(object(), [1])
    with pytest.raises(ValueError, match="finite group"):
        ArtinRepresentation(make_context(ZZ), [1])
    with pytest.raises(ValueError, match="base field"):
        ArtinRepresentation(make_context(CyclicPermutationGroup(1), None), [1])


def test_context_identity_is_required(make_context):
    group = CyclicPermutationGroup(2)
    a = ArtinRepresentation(make_context(group), character_values=[1, 1])
    b = ArtinRepresentation(make_context(group), character_values=[1, 1])
    # Equal abstract characters do not identify the local Galois extensions.
    with pytest.raises(ValueError, match="same Galois context"):
        a + b
    with pytest.raises(ValueError, match="same Galois context"):
        a - b
    with pytest.raises(TypeError):
        a + 1


def test_character_table_retains_virtual_character_and_class_order(make_context):
    G = SymmetricGroup(3)
    rho = ArtinRepresentation(make_context(G), character_values=[-3, -1, 0])
    data = rho.character_table()
    assert data['context'] is rho.context()
    assert data['representatives'] == tuple(G.conjugacy_classes_representatives())
    assert data['class_sizes'] == (1, 3, 2)
    for j, g in enumerate(data['representatives']):
        assert data['values'][j] == -sum(g(i) == i for i in (1, 2, 3))
        assert data['values'][j] == sum(
            r['multiplicity'] * r['values'][j] for r in data['characters'])
    assert all(r['multiplicity'] < 0 for r in data['characters'])
    for r in data['characters']:
        index = int(r['label'][3:]) - 1
        assert r['character'] == G.irreducible_characters()[index]
        assert r['values'] == tuple(r['character'](g)
                                    for g in data['representatives'])
    assert 'Class size' in rho.describe(character_tables=True)
    assert 'Class size' not in rho.describe()
    assert r'\chi_' in latex(rho)
    # Returned metadata can be edited without altering the representation.
    data['characters'][0]['multiplicity'] = 17
    assert rho.dimension() == -3
    zero = rho - rho
    assert zero.character_table()['characters'] == ()
    assert zero.character_table()['values'] == (0, 0, 0)
    assert 'Zero representation.' in zero.describe(character_tables=True)
