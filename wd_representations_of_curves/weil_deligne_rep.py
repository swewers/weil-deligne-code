r"""Weil--Deligne representations
=============================

Let `K` be a nonarchimedean local field with residue field of cardinality
`q`. A *Weil--Deligne representation* over `K` is a pair `(r,N)`, where
`r:W_K\to\mathrm{GL}_{\mathbb C}(V)` is a Weil representation and
`N\in\mathrm{End}_{\mathbb C}(V)` is a nilpotent operator satisfying

.. MATH::

    r(\sigma)Nr(\sigma)^{-1}=|\sigma|N,\qquad \sigma\in W_K.

Here a Weil representation is a finite-dimensional complex representation
whose restriction to some open subgroup of inertia is trivial. The norm
character is normalized by `|\phi|=q` for arithmetic Frobenius `\phi`.
The pair `(r,N)` is *Frobenius semisimple* if `r` is semisimple; see
Section 1.3 of the manuscript.

The *special representation* `\mathrm{sp}_n` has basis
`b_0,\ldots,b_{n-1}` on which

.. MATH::

    r(\sigma)b_j=|\sigma|^{-j}b_j,\qquad
    Nb_0=0,\qquad Nb_j=b_{j-1}\quad (1\leq j<n).

Its arithmetic Frobenius eigenvalues are `1,q^{-1},\ldots,q^{1-n}`.
Every Frobenius-semisimple Weil--Deligne representation is a direct sum
of terms `\rho\otimes\mathrm{sp}_n`, where `\rho` is an irreducible
Weil representation and `n\geq1`; see Section 1.3 of the manuscript.
For a semisimple Weil representation `\rho` of dimension `d`, such a
term has dimension `nd` and monodromy `1\otimes N`. Its underlying Weil
representation is the sum of the norm twists
`\rho,\rho(-1),\ldots,\rho(1-n)`.

The local Euler polynomial and conductor are

.. MATH::

    P(T)=\det(1-\phi^{-1}T\mid(\ker N)^I),\qquad
    a(r,N)=a(r)+\dim V^I-\dim(\ker N)^I.

The local `L`-factor is `1/P(T)`, and `\operatorname{Swan}(r,N)` is
the Swan conductor of `r`. On `\rho\otimes\mathrm{sp}_n`, the kernel
of monodromy is `\rho\otimes b_0`, with no inverse-norm twist.
Thus its Euler polynomial is `P_\rho(T)`, its conductor is
`n a(\rho)+(n-1)\dim\rho^I`, and its Swan conductor is
`n\operatorname{Swan}(\rho)`.

IMPLEMENTATION:

This module records sums `\rho\otimes\mathrm{sp}_n` without constructing
matrices or certifying a geometric origin. The curve coordinator returns
`W_1\otimes\mathrm{sp}_1\oplus W_0\otimes\mathrm{sp}_2` as in Section 2.
All positive `n` are allowed formally. Invariants are computed termwise
using the existing Weil and Artin data, with no common Galois extension.
Nontrivial wild contributions remain unsupported without an identified
higher ramification filtration. Isomorphism tests are not implemented.

``WeilDeligneRepresentation`` stores pairs ``(rho, n)``, requiring a common
base-field object and positive integral lengths. Its methods return the
summands, dimension and available invariants, and form direct sums by
concatenation. These invariants are exact for the formal representation.
For curve output ``(WD, metadata)``, the existing ``metadata`` must be
retained: candidate fixed fields give conditional curve invariants, and
even full field verification does not prove the geometric hypotheses.
No certification status is upgraded by these methods. Exact
integer validation is shared with the Artin module. No separate class or
matrix model is introduced for the special factor.
The methods :meth:`WeilDeligneRepresentation.character_terms` and
:meth:`WeilDeligneRepresentation.describe` expose the Artin characters,
their chosen unramified twists and the special-factor lengths. Sage's
``latex`` and ``show`` display the same data mathematically, including
constituent character tables. The monodromy rank is also available directly.

EXAMPLES::

    sage: from types import SimpleNamespace
    sage: from wd_representations_of_curves.artin_rep import (
    ....:     ArtinRepresentation)
    sage: from wd_representations_of_curves.weil_rep import (
    ....:     UnramifiedCharacter, WeilRepresentation)
    sage: from wd_representations_of_curves.weil_deligne_rep import (
    ....:     WeilDeligneRepresentation)
    sage: K = object()  # fake local base, for this formal example
    sage: G = CyclicPermutationGroup(1)
    sage: context = SimpleNamespace(group=lambda: G, base_field=lambda: K)
    sage: trivial = ArtinRepresentation(context, [1])
    sage: W = WeilRepresentation(K, [(trivial, UnramifiedCharacter(1))])
    sage: sp1 = WeilDeligneRepresentation(K, [(W, 1)])
    sage: sp2 = WeilDeligneRepresentation(K, [(W, 2)])
    sage: sp3 = WeilDeligneRepresentation(K, [(W, 3)])
    sage: sp1.dimension(), sp2.dimension(), sp3.dimension()
    (1, 2, 3)
    sage: combined = sp1 + sp2 + sp3
    sage: combined.dimension(), [n for rho, n in combined.summands()]
    (6, [1, 2, 3])
    sage: WeilDeligneRepresentation(K).dimension()
    0

For invariant computations supply actual inertia and Frobenius data::

    sage: from wd_representations_of_curves.galois_data import GaloisContext
    sage: c = GaloisContext(K, G, G, G.one())
    sage: rho = ArtinRepresentation(c, [1])
    sage: W = WeilRepresentation(K, [(rho, UnramifiedCharacter(1))])
    sage: S = WeilDeligneRepresentation(K, [(W, 3)])
    sage: S.local_euler_polynomial(), S.conductor_exponent(), S.swan_conductor()
    (-T + 1, 2, 0)
"""

from sage.all import PolynomialRing, QQbar, SageObject, ZZ

from .artin_rep import _integer, _representation_display
from .weil_rep import WeilRepresentation


# -----------------------------------------------------------------------------
# Classes
# -----------------------------------------------------------------------------


class WeilDeligneRepresentation(SageObject):
    r"""A formal sum of Weil representations tensored with special factors.

    INPUT:

    - ``base_field`` -- the common exact local-field object representing `K`.
    - ``summands`` -- iterable (default ``()``) of pairs ``(rho, n)``, with
      ``rho`` a
      :class:`~.weil_rep.WeilRepresentation` over the identical base-field
      object and ``n`` an exact positive integer. The empty sum is zero.

    OUTPUT:

    The Frobenius-semisimple Weil--Deligne representation
    `\bigoplus\rho\otimes\mathrm{sp}_n` with the normalization above.
    This is a formal presentation, with no matrices or inter-field equality.

    ALGORITHM:

    Check the base fields and positive integral lengths, and retain the
    summands. Each Weil factor has zero monodromy; the tensor product has
    monodromy `1\otimes N_{\mathrm{sp}_n}`. Dimension is additive, with
    each term contributing `n\dim\rho`.

    EXAMPLES::

        sage: from types import SimpleNamespace
        sage: from wd_representations_of_curves.artin_rep import (
        ....:     ArtinRepresentation)
        sage: from wd_representations_of_curves.weil_rep import (
        ....:     WeilRepresentation, UnramifiedCharacter)
        sage: from wd_representations_of_curves.weil_deligne_rep import (
        ....:     WeilDeligneRepresentation)
        sage: K = object(); G = CyclicPermutationGroup(1)
        sage: context = SimpleNamespace(group=lambda: G, base_field=lambda: K)
        sage: trivial = ArtinRepresentation(context, [1])
        sage: W = WeilRepresentation(K, [(trivial, UnramifiedCharacter(1))])
        sage: WD = WeilDeligneRepresentation(K, [(W, 1), (W, 2), (W, 3)])
        sage: WD.dimension(), (WD + WD).dimension()
        (6, 12)

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    The special factors and norm convention are those of [BDWZ2026]_,
    Section 1. On `\rho\otimes\mathrm{sp}_n`, the monodromy kernel is `\rho\otimes b_0`;
    the other basis vectors give the successive inverse-norm twists.
    This explains the rank, Euler factor, and conductor formulas below.
    The curve decomposition is Corollary 2.8 (``cor:weight-monodromy``);
    the class also permits formal special factors of other positive lengths.
    """

    def __init__(self, base_field, summands=()):
        if base_field is None:
            raise ValueError(
                "specify a base-field object, including for the zero representation"
            )
        self._base_field = base_field
        terms = []
        for term in summands:
            term = tuple(term)
            if len(term) != 2:
                raise ValueError(
                    "a Weil-Deligne summand must be a pair "
                    "(Weil representation, n)"
                )
            rho, n = term
            if not isinstance(rho, WeilRepresentation):
                raise TypeError(
                    "a Weil-Deligne summand requires a WeilRepresentation"
                )
            if rho.base_field() is not base_field:
                raise ValueError(
                    "all summands must have the same base-field object"
                )
            n = _integer(n, "special-factor dimension")
            if n < 1:
                raise ValueError("special-factor dimension must be positive")
            terms.append((rho, n))
        self._summands = tuple(terms)

    def base_field(self):
        """Return the common base-field object."""
        return self._base_field

    def summands(self):
        """Return the (Weil representation, special-factor dimension) pairs."""
        return self._summands

    def character_terms(self):
        r"""Return the Artin characters, unramified twists and special lengths.

        OUTPUT: a tuple of fresh dictionaries as in
        :meth:`~.weil_rep.WeilRepresentation.character_terms`, each with
        one additional key ``special_length`` containing the positive
        integer `n`. A row describes `m(\chi\otimes\psi\otimes\mathrm{sp}_n)`;
        it does not describe the entire underlying Weil character.

        ALGORITHM: expand the Weil factors termwise and attach their
        special lengths. Contexts, twists, order and repetitions are
        retained. No canonical decomposition is asserted.

        EXAMPLES::

            sage: from wd_representations_of_curves.weil_deligne_rep import WeilDeligneRepresentation
            sage: WeilDeligneRepresentation(QQ).character_terms()
            ()
        """
        return tuple(dict(term, special_length=n)
                     for rho, n in self.summands()
                     for term in rho.character_terms())

    def describe(self, character_tables=False):
        r"""Describe the chosen Artin twists and special factors.

        INPUT: ``character_tables`` -- boolean (default ``False``); append
        the occurring character values on explicit class representatives.

        OUTPUT: a multiline string including the base, dimension,
        monodromy rank and :meth:`character_terms`. Unramified twists use
        arithmetic Frobenius; `\mathrm{sp}_n` has eigenvalues
        `1,q^{-1},\ldots,q^{1-n}`. Algebraic values have exact definitions.

        ALGORITHM: use the shared Artin/Weil formatter, retaining the
        contexts and chosen twists. The curve coordinator's certification
        metadata remains separate; conductors are not computed here.

        EXAMPLES::

            sage: from wd_representations_of_curves.weil_deligne_rep import WeilDeligneRepresentation
            sage: 'Monodromy rank: 0' in WeilDeligneRepresentation(QQ).describe()
            True
        """
        return _representation_display(
            self, self.character_terms(), 'Weil-Deligne representation',
            character_tables=character_tables)

    def dimension(self):
        r"""Return the dimension of the Weil--Deligne representation.

        OUTPUT: a nonnegative integer; the empty sum has dimension zero.

        ALGORITHM: sum `n\dim\rho` over the formal summands.
        """
        return sum(
            (n * rho.dimension() for rho, n in self.summands()), ZZ.zero()
        )

    def monodromy_rank(self):
        r"""Return the rank of the nilpotent monodromy operator.

        OUTPUT: a nonnegative integer, zero for the empty representation.

        ALGORITHM: on `\rho\otimes\mathrm{sp}_n` the rank is
        `(n-1)\dim\rho`. Sum these ranks without constructing matrices.

        EXAMPLES: see the curve example in :mod:`wd_representations_of_curves`.
        """
        return sum(((n-1)*rho.dimension() for rho, n in self.summands()),
                   ZZ.zero())

    def local_euler_polynomial(self, variable='T'):
        r"""Return `\det(1-\phi^{-1}T\mid(\ker N)^I)`.

        INPUT: ``variable`` -- variable name, default ``'T'``; the Weil
        factors must supply their inertia-invariant Euler polynomials.

        OUTPUT: an exact ``QQbar`` polynomial with constant term one.
        Its reciprocal is the local `L`-factor. The zero object gives one.

        ALGORITHM: multiply the Weil factors' Euler polynomials once per
        summand, independently of the special length. On `ker N`, only
        `b_0` survives and has arithmetic eigenvalue one. See the module
        examples; no extra inverse-norm twist is inserted.
        """
        result = PolynomialRing(QQbar, variable).one()
        for rho, _ in self.summands():
            result *= rho.local_euler_polynomial(variable)
        return result

    def swan_conductor(self):
        r"""Return the Swan conductor of the underlying Weil representation.

        INPUT: none; the Weil factors need sufficient ramification data.

        OUTPUT: an exact integer, or ``NotImplementedError`` if a wild
        contribution is unknown. Exactness does not certify curve input.

        ALGORITHM: sum `n\operatorname{Swan}(\rho)`. All `n` inverse-norm
        twists have the same inertia action. See the module examples.
        """
        return sum((n*rho.swan_conductor() for rho, n in self.summands()),
                   ZZ.zero())

    def conductor_exponent(self):
        r"""Return the WD conductor, including the monodromy contribution.

        INPUT: none; Swan must be known for every Weil factor.

        OUTPUT: an exact nonnegative integer, or ``NotImplementedError``
        for a missing wild contribution. Conditional curve results remain
        conditional on their original field and geometric hypotheses.

        ALGORITHM: sum `n a(\rho)+(n-1)\dim\rho^I` over the special
        summands. This is `a(r)+\dim V^I-\dim(\ker N)^I`, with
        `\operatorname{Swan}(r)` included. See the module examples.

        MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

        Inertia is unchanged by the unramified special twists, so the underlying
        Weil conductor is `n a(\rho)`. The correction from invariants to monodromy
        kernel invariants is `(n-1)\dim\rho^I`. These are the defining WD conductor
        terms in [BDWZ2026]_, Section 1; wild data are required as documented.
        """
        return sum((n*rho.conductor_exponent()
                    + (n-1)*rho.inertia_invariant_dimension()
                    for rho, n in self.summands()), ZZ.zero())

    def __add__(self, other):
        r"""Return the direct sum over the fixed local base field.

        INPUT: ``other`` -- a Weil--Deligne representation with the
        identical base-field object.

        OUTPUT: the direct sum with its formal special factors retained.

        ALGORITHM: concatenate the presentations; do not compare or merge
        Weil factors defined using different local extensions.
        """
        if not isinstance(other, WeilDeligneRepresentation):
            return NotImplemented
        if self.base_field() is not other.base_field():
            raise ValueError("direct sums require the same base-field object")
        return WeilDeligneRepresentation(
            self.base_field(), self.summands() + other.summands()
        )

    def _repr_(self):
        return f"Weil-Deligne representation of dimension {self.dimension()}"

    def _latex_(self):
        r"""Return the special-factor presentation and character tables in LaTeX.

        The exact algebraic definitions and character labels agree with
        :meth:`describe`. Special lengths retain the monodromy information.
        """
        return _representation_display(
            self, self.character_terms(), 'Weil-Deligne representation',
            character_tables=True, latex_output=True)
