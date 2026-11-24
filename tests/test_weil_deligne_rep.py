"""Formal special factors, including lengths beyond the curve case.

A summand rho tensor sp_n has dimension n times the dimension of rho.
Direct sums add these contributions and retain each special-factor length.
These are formal inputs, not claimed reductions of particular curves.

The pytest functions check positive lengths, zero objects, direct sums and
rejection of invalid lengths or incompatible bases. The shared Weil-factor
fixture is placed after the tests.

EXAMPLES:

Run the formal Weil--Deligne checks from code/::

    sage -python -m pytest -q tests/test_weil_deligne_rep.py
"""

import pytest
from sage.all import CyclicPermutationGroup, QQ, latex, matrix

from wd_representations_of_curves.artin_rep import ArtinRepresentation
from wd_representations_of_curves.weil_rep import (
    UnramifiedCharacter, WeilRepresentation,
)
from wd_representations_of_curves.weil_deligne_rep import (
    WeilDeligneRepresentation,
)


# -----------------------------------------------------------------------------
# Test functions
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 7])
def test_special_dimension(weil_factor, n):
    wd = WeilDeligneRepresentation(weil_factor.base_field(), [(weil_factor, n)])
    assert wd.dimension() == 2 * n
    assert wd.summands() == ((weil_factor, n),)


def test_curve_decomposition_and_zero(weil_factor, make_context):
    base = weil_factor.base_field()
    context = make_context(CyclicPermutationGroup(3), base)
    regular = ArtinRepresentation(context, character_values=[3, 0, 0])
    w1 = WeilRepresentation(base, [(regular, UnramifiedCharacter(QQ(1)/5))])
    normalization = WeilDeligneRepresentation(base, [(w1, 1)])
    graph = WeilDeligneRepresentation(base, [(weil_factor, 2)])
    wd = normalization + graph
    assert wd.dimension() == 3 + 2 * 2
    assert wd.summands() == ((w1, 1), (weil_factor, 2))
    zero = WeilDeligneRepresentation(base)
    assert zero.dimension() == 0
    assert (zero + wd).summands() == wd.summands()
    assert (wd + zero).dimension() == 7
    assert WeilDeligneRepresentation(
        base, [(WeilRepresentation(base), 4)]
    ).dimension() == 0


@pytest.mark.parametrize("n", [0, -1, QQ(3)/2, 2.0, "2"])
def test_invalid_special_length(weil_factor, n):
    with pytest.raises(ValueError):
        WeilDeligneRepresentation(weil_factor.base_field(), [(weil_factor, n)])


def test_invalid_wd_summands_and_bases(weil_factor):
    base = weil_factor.base_field()
    with pytest.raises(TypeError, match="WeilRepresentation"):
        WeilDeligneRepresentation(base, [(1, 2)])
    with pytest.raises(ValueError, match="pair"):
        WeilDeligneRepresentation(base, [(weil_factor,)])
    with pytest.raises(ValueError, match="base-field"):
        WeilDeligneRepresentation(object(), [(weil_factor, 1)])
    with pytest.raises(ValueError, match="base-field"):
        WeilDeligneRepresentation(base) + WeilDeligneRepresentation(object())
    with pytest.raises(ValueError, match="base-field"):
        WeilDeligneRepresentation(None)
    with pytest.raises(TypeError):
        WeilDeligneRepresentation(base) + 1


def test_character_terms_and_monodromy_rank(weil_factor):
    base = weil_factor.base_field()
    WD = WeilDeligneRepresentation(base, [(weil_factor, 1), (weil_factor, 3)])
    assert repr(WD) == 'Weil-Deligne representation of dimension 8'
    terms = WD.character_terms()
    assert [t['special_length'] for t in terms] == [1, 1, 3, 3]
    assert sum(t['multiplicity'] * t['character'].degree() * t['special_length']
               for t in terms) == WD.dimension() == 8
    # Compare against the actual shift matrix on each special factor.
    rank = 0
    for rho, n in WD.summands():
        N = matrix(QQ, n, n, lambda i, j: 1 if j == i+1 else 0)
        rank += rho.dimension() * N.rank()
    assert WD.monodromy_rank() == rank == 4
    assert all(t['context'] is weil_factor.summands()[0][0].context()
               for t in terms)
    assert 'Monodromy rank: 4' in WD.describe()
    assert 'sp_3' in WD.describe(character_tables=True)
    assert r'\mathrm{sp}_{3}' in latex(WD)
    zero = WeilDeligneRepresentation(base)
    assert repr(zero) == 'Weil-Deligne representation of dimension 0'
    assert zero.character_terms() == ()
    assert zero.monodromy_rank() == 0
    assert 'Zero representation.' in zero.describe(character_tables=True)


# -----------------------------------------------------------------------------
# Helper functions and fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def weil_factor(make_context):
    context = make_context(CyclicPermutationGroup(2))
    rho = ArtinRepresentation(context, character_values=[2, 0])
    return WeilRepresentation(
        context.base_field(), [(rho, UnramifiedCharacter(1))]
    )
