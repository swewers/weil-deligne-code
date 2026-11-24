r"""Exact models of local fields
============================

Let `K` be a local field of characteristic zero. We represent it by an
exact number field with a unique place above the residue characteristic
`p`; its completion at this place is `K`. We normalize valuations by
`v(p)=1`. Thus a uniformizer need not have value one.

A model of a field does not by itself specify a relative extension
`M/K`. An embedding of the local fields need not be supplied by an
embedding between their chosen exact models. The constant-extension
operations in this package currently require such an exact embedding,
compatible with Sage coercion; see :mod:`~.valuation_extensions`.

An exact model must be distinguished from its identification with a
prescribed fixed field in Section 3 of the manuscript. A candidate is
an exact number field with an exact valuation, but the assertion that
it represents the requested subgroup may be uncertified. Subsequent
computations using it are conditional on that assertion.

IMPLEMENTATION:

``LocalFieldModel`` constructs the exact pair and rejects ambiguous
places. The supported presentation requires one place above `p` and
local degree equal to the polynomial degree. It presents any such local
field as an absolute extension of `\mathbb Q_p`, using a polynomial over
`\mathbb Q`. Its degree, ramification index and residue degree are absolute
invariants, and its ``base_embedding`` is the inclusion of `\mathbb Q`.
It can represent the ground field as well as an auxiliary field; it
does not choose a relative embedding between them. ``FixedFieldResult`` adds
the original open subgroup, verification status and construction data.
Neither class invokes Magma. The arithmetic service constructs results;
consistency checks alone never set their certification flag.

EXAMPLES::

    sage: from wd_representations_of_curves.local_fields import LocalFieldModel
    sage: R.<x> = QQ[]
    sage: M = LocalFieldModel(5, x^2-10)
    sage: M.valuation()(M.number_field().gen()), M.degree()
    (1/2, 2)
    sage: M.ramification_index(), M.residue_degree()
    (2, 1)
    sage: M.base_embedding()(5) == M.number_field()(5)
    True
"""

from copy import deepcopy

from sage.all import NumberField, PolynomialRing, QQ, SageObject, ZZ
from sage.categories.number_fields import NumberFields
from sage.rings.polynomial.polynomial_element import Polynomial

from .artin_rep import _integer


# -----------------------------------------------------------------------------
# Classes
# -----------------------------------------------------------------------------


class LocalFieldModel(SageObject):
    r"""An exact number field with a unique specified `p`-adic place.

    INPUT:

    - ``p`` -- exact prime integer.
    - ``polynomial`` -- nonconstant squarefree polynomial over `\mathbb{Q}`
      or `\mathbb{Z}`, irreducible over `\mathbb Q_p`.

    OUTPUT:

    The completion of the exact number field at its unique place above
    `p`, with valuation normalized by `v(p)=1`. A reducible polynomial
    or several places raises ``ValueError``; no place is chosen arbitrarily.

    ALGORITHM:

    Make the polynomial monic and scale its root by a power of `p` to
    make it integral. Check global irreducibility, and extend
    Sage's exact `p`-adic valuation to the number field. Require a unique
    extension and the expected local degree. Degree one uses `\mathbb{Q}` itself.

    EXAMPLES::

        sage: from wd_representations_of_curves.local_fields import LocalFieldModel
        sage: R.<x> = QQ[]
        sage: M = LocalFieldModel(5, x^2-2)
        sage: M.degree(), M.residue_degree(), M.valuation()(5)
        (2, 2, 1)
        sage: M
        Local field model over Q_5 defined by x^2 - 2
        sage: LocalFieldModel(5, x)
        Local field model of Q_5

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    Exact local factorization identifies the places above `p`; a unique
    place with the required degree gives a global model of its completion.
    The integral generator change retains the same local field. These
    checks certify the displayed field and its place, not its identification
    with a subgroup's fixed field; that is recorded by ``FixedFieldResult``.
    """

    def __init__(self, p, polynomial):
        self._p = _integer(p, 'prime')
        if not self._p.is_prime():
            raise ValueError('p must be prime')
        source = _rational_polynomial(polynomial)
        n = source.degree()
        shift = max([ZZ(0)] + [(-c.valuation(self._p)/QQ(n-i)).ceil()
                    for i, c in enumerate(source.list()[:-1]) if c])
        self._generator_scale = self._p**shift
        self._polynomial = source.parent()([
            c*self._generator_scale**(n-i)
            for i, c in enumerate(source.list())])
        if not self._polynomial.is_irreducible():
            raise ValueError('the global polynomial is reducible')
        self._field = (QQ if self._polynomial.degree() == 1 else
                       NumberField(self._polynomial, 'a'))
        places = QQ.valuation(self._p).extensions(self._field)
        if len(places) != 1:
            raise ValueError('unresolved local model: several places above p')
        self._valuation = places[0]
        if self.ramification_index()*self.residue_degree() != self.degree():
            raise ValueError('the chosen place has the wrong local degree')

    def prime(self):
        """Return the residue characteristic."""
        return self._p

    def defining_polynomial(self):
        """Return the monic exact rational defining polynomial."""
        return self._polynomial

    def generator_scale(self):
        """Return the power of p multiplying the original polynomial's root."""
        return self._generator_scale

    def number_field(self):
        r"""Return the exact global field (`\mathbb{Q}` in degree one)."""
        return self._field

    def valuation(self):
        """Return the chosen exact valuation, normalized by v(p)=1."""
        return self._valuation

    def base_field(self):
        r"""Return `\mathbb{Q}`, the base of the absolute presentation."""
        return QQ

    def base_valuation(self):
        r"""Return the `p`-adic valuation of `\mathbb{Q}`."""
        return QQ.valuation(self._p)

    def base_embedding(self):
        r"""Return the inclusion of the exact base `\mathbb{Q}` into the model."""
        return self._field.coerce_map_from(QQ)

    def degree(self):
        r"""Return the degree over `\mathbb Q_p`, equal to the global degree."""
        return self._polynomial.degree()

    def ramification_index(self):
        r"""Return the ramification index over `\mathbb Q_p`."""
        return 1 / self._valuation.value_group().gen()

    def residue_degree(self):
        r"""Return the residue-field degree over `\mathbb{F}_p`."""
        return ZZ(self._valuation.residue_field().cardinality()).valuation(self._p)

    def _repr_(self):
        """Describe the local field by its exact defining polynomial."""
        if self.degree() == 1:
            return f"Local field model of Q_{self.prime()}"
        return (f"Local field model over Q_{self.prime()} defined by "
                f"{self.defining_polynomial()}")


class FixedFieldResult(LocalFieldModel):
    r"""The exact model returned by a fixed-field query.

    INPUT:

    - ``model`` -- a :class:`LocalFieldModel` constructed by the oracle.
    - ``subgroup`` -- the original ``OpenGaloisSubgroup``.
    - ``certified`` -- whether the oracle has proved the identification.
    - ``diagnostics`` -- Sage/Python construction and verification data.

    OUTPUT:

    The same exact model, retaining its subgroup and verification status.
    This container records the oracle's assertion; its constructor does
    not prove a certificate. Users obtain it from ``data.fixed_field(H)``.

    ALGORITHM:

    Retain the exact field and valuation; copy diagnostics so later
    queries cannot change this result's record. No field is reconstructed.

    EXAMPLES::

        sage: from wd_representations_of_curves.galois_data import LocalGaloisData
        sage: R.<x> = QQ[]
        sage: d = LocalGaloisData(5, x^2-5)  # optional - magma
        sage: c = d.galois_context()  # optional - magma
        sage: H = c.frobenius_subgroup(1, c.group().one())  # optional - magma
        sage: M = d.fixed_field(H, verification='candidate')  # optional - magma
        sage: M.degree(), M.is_certified()  # optional - magma
        (2, False)
        sage: M  # optional - magma
        Local field model over Q_5 defined by ... (fixed-field identification: candidate)
    """

    def __init__(self, model, subgroup, certified, diagnostics):
        self.__dict__.update(model.__dict__)
        self._subgroup = subgroup
        self._certified = bool(certified)
        self._diagnostics = deepcopy(diagnostics)

    def subgroup(self):
        """Return the identical open subgroup supplied to the query."""
        return self._subgroup

    def is_certified(self):
        """Whether the identification with the specified fixed field is proved."""
        return self._certified

    def verification(self):
        """Return 'full' or 'candidate', according to the proved assertion."""
        return 'full' if self._certified else 'candidate'

    def diagnostics(self):
        """Return a copy of construction data; numerical checks are labelled."""
        return deepcopy(self._diagnostics)

    def _repr_(self):
        """Include the verification status of the fixed-field identification."""
        return (f"{super()._repr_()} "
                f"(fixed-field identification: {self.verification()})")


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _check_constant_valuation(vK):
    """Check the exact base, normalization and unique place above p."""
    if (vK.domain() not in NumberFields() or vK.is_trivial()
            or not vK.is_discrete_valuation()):
        raise NotImplementedError('a normalized p-adic base valuation is required')
    p = vK.residue_field().characteristic()
    if not p.is_prime() or vK.restriction(QQ) != QQ.valuation(p):
        raise NotImplementedError('a normalized p-adic base valuation is required')
    if len(QQ.valuation(p).extensions(vK.domain())) != 1:
        raise ValueError('the constant field must have a unique place above p')


def _rational_polynomial(polynomial):
    """Validate exact coefficients before coercing and making monic."""
    if not isinstance(polynomial, Polynomial):
        raise TypeError('supply a univariate polynomial over QQ or ZZ')
    ring = polynomial.base_ring()
    if not ring.is_exact() or not QQ.has_coerce_map_from(ring):
        raise TypeError('polynomial coefficients must coerce exactly to QQ')
    f = PolynomialRing(QQ, polynomial.parent().variable_name())(polynomial)
    if f.degree() < 1 or not f.is_squarefree():
        raise ValueError('polynomial must be nonconstant and squarefree')
    return f.monic()
