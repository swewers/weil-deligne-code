"""Algebraic Frobenius values and independent Artin blocks.

An unramified character has value alpha^d at arithmetic Frobenius degree d.
The checks below distinguish this from geometric Frobenius, retain exact
algebraic embeddings, and verify dimensions and multiplicities for Weil
sums over independent finite-group contexts with a common base.

The pytest functions cover exact evaluations, invalid inputs and direct
sums. Fake contexts supplied by conftest.py require no local-field oracle.

EXAMPLES:

Run the Frobenius and Weil-sum checks from code/::

    sage -python -m pytest -q tests/test_weil_rep.py
"""

import pytest
from sage.all import (
    AA, CC, CyclicPermutationGroup, CyclotomicField, GF, NumberField,
    PolynomialRing, QQ, QQbar, RR, latex,
)

from wd_representations_of_curves.artin_rep import (
    ArtinRepresentation, _algebraic_definition,
)
from wd_representations_of_curves.weil_rep import (
    UnramifiedCharacter, WeilRepresentation,
)


# -----------------------------------------------------------------------------
# Test functions
# -----------------------------------------------------------------------------


def test_arithmetic_frobenius_and_norm():
    psi = UnramifiedCharacter(QQbar(5).sqrt())
    assert psi.frobenius_value().parent() is QQbar
    assert psi.value(2) == 5
    assert psi.value(-2) == QQ(1)/5
    assert psi.value(0) == 1
    norm = UnramifiedCharacter(5)
    assert norm.value(1) == 5
    assert norm.value(-1) == QQ(1)/5  # Geometric Frobenius.
    assert UnramifiedCharacter(AA(2).sqrt()).value(2) == 2


def test_embedded_algebraic_values():
    x = PolynomialRing(QQ, "x").gen()
    field = NumberField(x**2 - 2, "a", embedding=AA(2).sqrt())
    psi = UnramifiedCharacter(field.gen())
    assert psi.frobenius_value() == QQbar(2).sqrt()
    assert psi.value(2) == 2
    assert psi.frobenius_value().minpoly() == x**2 - 2
    zeta = UnramifiedCharacter(CyclotomicField(3).gen())
    assert zeta.value(3) == 1
    assert zeta.value(1) != 1
    # Non-real arithmetic Frobenius eigenvalue of absolute value 5^(-1/2).
    alpha = (QQbar(1) + 2 * QQbar.gen()) / 5
    weight_one = UnramifiedCharacter(alpha)
    assert weight_one.frobenius_value().norm() == QQ(1)/5
    assert weight_one.value(-1) == 1 - 2 * QQbar.gen()


@pytest.mark.parametrize("value", [
    0, QQbar(0), 1.0, 1+2j, RR(2), CC(1), GF(5)(2), "2",
])
def test_invalid_frobenius_values(value):
    with pytest.raises(ValueError):
        UnramifiedCharacter(value)


def test_unembedded_number_field_rejected():
    x = PolynomialRing(QQ, "x").gen()
    field = NumberField(x**2 - 2, "unembedded")
    with pytest.raises(ValueError, match="embedding"):
        UnramifiedCharacter(field.gen())


@pytest.mark.parametrize("degree", [QQ(1)/2, 2.0, "2"])
def test_noninteger_or_inexact_degrees(degree):
    with pytest.raises(ValueError):
        UnramifiedCharacter(2).value(degree)


def test_independent_extensions_and_repeated_eigenvalues(make_context):
    c2 = make_context(CyclicPermutationGroup(2))
    c3 = make_context(CyclicPermutationGroup(3))
    base = c2.base_field()
    a = ArtinRepresentation(c2, character_values=[2, 0])
    b = ArtinRepresentation(c3, character_values=[3, 0, 0])
    psi = UnramifiedCharacter(QQbar(2).sqrt())
    left = WeilRepresentation(base, [(a, psi), (a, psi)])
    right = WeilRepresentation(base, [(b, UnramifiedCharacter(QQ(1)/3))])
    result = left + right
    assert result.dimension() == 7
    assert result.summands()[0][0].context() is c2
    assert result.summands()[2][0].context() is c3
    assert result.summands()[0][1].value(2) == 2
    assert result.summands()[1][1].value(2) == 2
    assert result.summands()[2][1].value(2) == QQ(1)/9
    zero = WeilRepresentation(base)
    assert zero.dimension() == 0
    assert (zero + result).summands() == result.summands()
    assert (result + zero).dimension() == 7
    # Direct sums do not need compatible field embeddings or an oracle.
    assert not hasattr(c2, "fixed_field")
    assert not hasattr(c3, "fixed_field")


def test_weil_invalid_summands_and_bases(make_context):
    context = make_context(CyclicPermutationGroup(1))
    rho = ArtinRepresentation(context, [1])
    virtual = ArtinRepresentation(context, [-1])
    base = context.base_field()
    psi = UnramifiedCharacter(1)
    with pytest.raises(ValueError, match="genuine"):
        WeilRepresentation(base, [(virtual, psi)])
    with pytest.raises(TypeError, match="UnramifiedCharacter"):
        WeilRepresentation(base, [(rho, 2)])
    with pytest.raises(ValueError, match="pair"):
        WeilRepresentation(base, [(rho,)])
    with pytest.raises(ValueError, match="base-field"):
        WeilRepresentation(object(), [(rho, psi)])
    with pytest.raises(ValueError, match="base-field"):
        WeilRepresentation(base) + WeilRepresentation(object())
    with pytest.raises(ValueError, match="base-field"):
        WeilRepresentation(None)
    with pytest.raises(TypeError):
        WeilRepresentation(base) + 1


def test_character_terms_preserve_contexts_twists_and_repetitions(make_context):
    G = CyclicPermutationGroup(3)
    c1 = make_context(G)
    c2 = make_context(G, c1.base_field())
    rho1 = ArtinRepresentation(c1, character_values=[3, 0, 0])
    rho2 = ArtinRepresentation(c2, character_values=[3, 0, 0])
    psi = UnramifiedCharacter(QQbar(2).sqrt())
    W = WeilRepresentation(c1.base_field(), [(rho1, psi), (rho1, psi),
                                           (rho2, psi)])
    terms = W.character_terms()
    assert len(terms) == 9
    assert all(t['context'] is c1 for t in terms[:6])
    assert all(t['context'] is c2 for t in terms[6:])
    assert all(t['unramified_character'] is psi for t in terms)
    for g in G:
        trace = sum(t['multiplicity'] * t['character'](g) * psi.value(2)
                    for t in terms)
        assert trace == (18 if g == G.one() else 0)
    description = W.describe(character_tables=True)
    assert 'G1:' in description and 'G2:' in description
    assert 't^2 - 2' in description
    assert 'Arithmetic Frobenius: unavailable' in description
    assert r'\psi_\alpha' in latex(W)
    terms[0]['multiplicity'] = 17
    assert W.dimension() == 9
    zero = WeilRepresentation(c1.base_field())
    assert zero.character_terms() == ()
    assert 'Zero representation.' in zero.describe()
    assert r'\text{Zero representation.}' in latex(zero)


@pytest.mark.parametrize('alpha', [
    QQbar(2).sqrt(), -QQbar(2).sqrt(), QQbar(-QQ(1)/5).sqrt(),
    -QQbar(-QQ(1)/5).sqrt(), 1 + QQbar(2).sqrt()/2**60,
    1 - QQbar(2).sqrt()/2**60,
])
def test_display_definitions_identify_the_exact_complex_root(alpha):
    polynomial, bounds = _algebraic_definition(alpha)
    assert polynomial(alpha) == 0
    a, b, c, d = bounds
    assert all(x.parent() is QQ for x in bounds)
    roots_in_rectangle = [z for z in polynomial.roots(QQbar, multiplicities=False)
                          if a <= z.real() <= b and c <= z.imag() <= d]
    assert roots_in_rectangle == [alpha]


def test_conjugate_twists_get_distinct_labels(make_context):
    c = make_context(CyclicPermutationGroup(1))
    rho = ArtinRepresentation(c, [1])
    a = QQbar(-QQ(1)/5).sqrt()
    W = WeilRepresentation(c.base_field(), [
        (rho, UnramifiedCharacter(a)), (rho, UnramifiedCharacter(-a)),
        (rho, UnramifiedCharacter(QQ(1)/5))])
    description = W.describe()
    assert 'alpha1: unique root' in description
    assert 'alpha2: unique root' in description
    assert 'alpha3' not in description  # Rational values are written directly.
    assert '1/5' in description
