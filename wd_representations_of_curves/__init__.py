r"""Weil--Deligne representations of curves
=======================================

Let `K` be a nonarchimedean local field and `Y/K` a smooth, projective,
absolutely irreducible curve. The first etale cohomology of `Y` carries
an action of the absolute Galois group of `K`. Its associated Weil--Deligne
representation records a Weil representation together with its nilpotent
monodromy operator; see Section 1 of the manuscript.

After a finite extension over which a model of `Y` is semistable, the
cohomology of the dual graph `\Delta` and the normalization `\bar{Y}` of 
the geometric special fibre  determine this Weil--Deligne 
representation. More precisely, the Weil-Deligne representation of `Y` 
has the form

.. MATH::

    \mathrm{WD}(H^1(Y))\simeq W_1\oplus
    \bigl(W_0\otimes\mathrm{sp}_2\bigr).

Here `W_0` and `W_1` are Weil representations which are pure of weight 
`0` resp. `1`. The underlying vector space of `W_0` represents the 
cohomology of the graph `\Delta`, whereas `W_1` represents the `\ell`-adic 
cohomology of `\bar{Y}`, tensored with `\mathbb{C}`. The action of the 
Weil group `W_K` on these spaces is induced by the *residual action* of 
the absolute Galois group of `K` on the special fibre of the semistable
model. See Section 2 of the manuscript. 

Section 3 of the article describes an algorithm which computes the
associated Weil-Deligne representation from a potentially semistable model.
The present module implements this algorithm, together with the optional
cover method of Section 4.

The input for the main algorithm consists of the following data:

- A nonarchimedean local field `K`.
- The function field `F_Y` of the smooth, projective and absolutely
  irreducible curve `Y/K`.
- A finite set `V(\mathcal{Y})` of valuations *of type II* on `F_Y`,
  representing a normal model `\mathcal{Y}` of `Y` which is *potentially
  semistable*.
- A finite set `B_K^+` of outgoing branches of the special fiber of
  `\mathcal{Y}`, represented by closed points on its normalized reduced
  special fiber.
- A finite Galois extension `L/K` which resolves `\mathcal{Y}`.

The outgoing branches must correspond to an orientation of the geometric
dual graph of `\mathcal{Y}_L` invariant under the full action of
`G=\operatorname{Gal}(L^{\mathrm{nr}}/K)`. If this input satisfies the
required conditions, detailed in Section 3, the algorithm computes the Weil-Deligne
representation of `Y`. The output is an object of the class
:class:`~.weil_deligne_rep.WeilDeligneRepresentation`. 

The optional cover method of Section 4 starts instead with an extension
of function fields `F_Y/F_X` representing a cover
`\varphi:Y\to X:=\mathbb{P}_K^1`, and a
:class:`~.models_of_projective_line.ModelOfProjectiveLine` specifying
`\mathcal{X}`. Its centered potential semistability is checked over `K`,
and its root determines the computed outgoing branches. The model must
also separate the branch locus and be potentially `\varphi`-semistable;
these remain explicit hypotheses, with a supplied
resolving extension `L/K`. Under the hypotheses of Section 4, normalization
in `F_Y` gives the model `\mathcal{Y}` and the component and branch data
needed by the main algorithm.

For admissible covers, :func:`~.automatic_covers.weil_deligne_from_superelliptic`
and :func:`~.automatic_covers.weil_deligne_from_admissible_cover` construct
this input from an equation and base valuation. They separate a marking
containing the branch locus, check the actual component residue inclusions,
and construct a resolving local Galois extension. Their runtime geometric
criterion, field certification and dimension check have separate provenance;
see :mod:`~.admissible_reduction` for the remaining author proof TODOs.

Given the Weil-Deligne representation, various arithmetic invariants
of the curve `Y` can be computed. Currently, these are the *conductor
exponent* and the *L-factor* of `Y`. 

The software was implemented by OpenAI's Codex and Astra-6, following 
the mathematical framework of the accompanying article and detailed 
instructions provided by the authors.

Almost all of the code is written in SageMath, with the exception of the 
Galois data backend, which uses Magma. 


IMPLEMENTATION:

Throughout the implementation, local fields have characteristic zero.
We represent them by exact number fields (including `\mathbb Q`) with
a unique place above the chosen prime `p`, and normalize valuations by
`v(p)=1`. When a function takes a number field `K` and a valuation `v_K`,
the local field it represents is the completion of `K` at `v_K`.
Function fields and their coefficients are defined over the exact field.
:class:`~.local_fields.LocalFieldModel` retains such an exact presentation
and its valuation; operations over a fixed base can also use `(K,v_K)`
directly.

- Weil representations and their underlying Artin and Weil representations
  are implemented in :mod:`~wd_representations_of_curves.weil_deligne_rep`,
  :mod:`~wd_representations_of_curves.artin_rep` and 
  :mod:`~wd_representations_of_curves.weil_rep`. 
- the module :mod:`~wd_representations_of_curves.local_fields` provides a 
  class for representing a local field
- :mod:`~wd_representations_of_curves.galois_data` implements a class which 
  represents a finite Galois extension of local fields. An instance of this class 
  computes the Galois group, the filtration of higher ramification groups and 
  unramified twist of subextensions. The internal realization is delegated to 
  a specialized backend in :mod:`~wd_representations_of_curves.backends`;
  currently, the Magma backend
  :mod:`backends.magma <wd_representations_of_curves.backends.magma>` is the
  only option. This backend currently requires `K=\mathbb{Q}_p`, so the
  complete curve computations using this oracle are restricted to this
  base field. The other modules allow the number-field bases described above.
- curves, their integral models, components and branches of the special fiber are
  represented as function fields and valuations; computations with these objects 
  are in :mod:`~wd_representations_of_curves.valuation_extensions`,
  :mod:`~wd_representations_of_curves.residue_fields` and
  :mod:`~wd_representations_of_curves.reduction`
- :mod:`~wd_representations_of_curves.residual_factorization` supports these
  valuation computations by normalizing residue-field presentations and
  factoring residual polynomials, with an optional Magma fallback.
- :mod:`~wd_representations_of_curves.covers` represents a finite cover of curves
  via the corresponding extension of function fields and converts the model
  data on `X` into input for the main algorithm.
- :mod:`~wd_representations_of_curves.models_of_projective_line` checks centered
  potential semistability by permanent completion and computes outgoing branches
  of a rooted model, using valuations on `K(x)` for an exact number field `K`.
- :mod:`~wd_representations_of_curves.weight_zero` and
  :mod:`~wd_representations_of_curves.weight_one` compute `W_0` and `W_1`
  from component and branch degrees, genera and point counts over auxiliary
  fields. They use the common reconstruction of Weil representations in
  :mod:`~wd_representations_of_curves.weil_rep`.
- :mod:`~wd_representations_of_curves.compute` contains the main use function,
  :func:`weil_deligne_representation<wd_representations_of_curves.compute.weil_deligne_representation>`


EXAMPLES:

We compute the Weil--Deligne representation of the genus-four curve in
the first example of Section 5,

.. MATH::

    Y:\quad y^3=x^6+15x^4+75x^2+62625,
    \qquad K=\mathbb{Q}_5.

We use :func:`~.automatic_covers.weil_deligne_from_superelliptic` with the
base valuation, the polynomial `f`, and the exponent `n=3`. It constructs
the branch-separating model and resolving extension automatically. The
coefficients and valuation are defined over the exact field `\mathbb{Q}`::

    sage: from wd_representations_of_curves import (
    ....:     weil_deligne_from_superelliptic)
    sage: R.<x> = QQ[]
    sage: v_K = QQ.valuation(5)
    sage: f = x^6+15*x^4+75*x^2+62625

The computation requires Magma for the Galois and fixed-field arithmetic.
We choose ``verification='full'``; Hensel certificates verify the ramified
fixed-field identifications. The automatic geometric checks and their
admissibility criterion are recorded separately in ``data``; the author
proof TODOs in :mod:`~.admissible_reduction` remain in force::

    sage: # optional - magma, long time
    sage: WD, data = weil_deligne_from_superelliptic(
    ....:     v_K, f, 3, verification='full')
    sage: WD
    Weil-Deligne representation of dimension 8
    sage: data['verification']
    'full'
    sage: data['cover']['geometry']
    'automatic_admissible'

The constructed resolving field has degree four, with ramification index
two and residue degree two. Its certified model and the intermediate
geometry are accessible in ``data['automatic']``::

    sage: # optional - magma, long time
    sage: L = data['automatic']['resolving']['field']
    sage: L.degree(), L.ramification_index(), L.residue_degree()
    (4, 2, 2)
    sage: L.is_certified()
    True

The two summands are `W_1` and `W_0\otimes\mathrm{sp}_2`. Their dimensions
give `\dim W_1=4`, `\dim W_0=2` and monodromy rank two::

    sage: # optional - magma, long time
    sage: [(W.dimension(), n) for W, n in WD.summands()]
    [(4, 1), (2, 2)]
    sage: WD.monodromy_rank()
    2

The detailed display gives the Artin characters, their chosen unramified
twists and the special factors. Here ``chi1`` is the trivial character
and ``chi2`` is a quadratic character nontrivial on inertia and on the
chosen arithmetic Frobenius. These labels follow Sage's character order
in the given Galois context. The twist values are at arithmetic Frobenius;
the rational rectangles identify the chosen complex roots exactly::

    sage: # optional - magma, long time
    sage: print(WD.describe(character_tables=True))
    Weil-Deligne representation over Local field model of Q_5
    <BLANKLINE>
    Dimension: 8
    <BLANKLINE>
    Monodromy rank: 2
    <BLANKLINE>
    Twist alpha means psi_alpha(Frob_K) = alpha (arithmetic Frobenius).
    <BLANKLINE>
    sp_n has arithmetic Frobenius eigenvalues 1, q^-1, ..., q^(1-n).
    <BLANKLINE>
      Context   Character   Multiplicity   Twist    Special factor
    ├─────────┼───────────┼──────────────┼────────┼────────────────┤
      G1        chi1        1              alpha1   sp_1
      G1        chi1        1              alpha2   sp_1
      G1        chi2        1              alpha1   sp_1
      G1        chi2        1              alpha2   sp_1
      G1        chi2        1              -1       sp_2
      G1        chi2        1              1        sp_2
    <BLANKLINE>
    alpha1: unique root of t^2 + 1/5 in [0, 0] + I*[-229/512, -57/128]
    <BLANKLINE>
    alpha2: unique root of t^2 + 1/5 in [0, 0] + I*[57/128, 229/512]
    <BLANKLINE>
    G1: Permutation Group with generators [(1,5)(2,4)(3,6), (2,3)(4,6)]
    <BLANKLINE>
    Inertia: Subgroup generated by [(), (1,5)(2,4)(3,6)] of (Permutation Group with generators [(1,5)(2,4)(3,6), (2,3)(4,6)])
    <BLANKLINE>
    Arithmetic Frobenius: (2,3)(4,6)
    <BLANKLINE>
      Class representative   ()   (2,3)(4,6)   (1,5)(2,4)(3,6)   (1,5)(2,6)(3,4)
    ├──────────────────────┼────┼────────────┼─────────────────┼─────────────────┤
      Class size             1    1            1                 1
      Element order          1    2            2                 2
      chi1                   1    1            1                 1
      chi2                   1    -1           -1                1

In a Sage notebook, ``show(WD)`` gives a mathematical display of the same
data; ``latex(WD)`` returns its LaTeX source. The method ``describe`` is
also available on the Weil and Artin factors. All these displays retain
the chosen presentation, whose unramified twists are noncanonical.
The verification status remains in ``data``.

The displayed terms are accessible as exact objects, with their Galois
contexts. The first term has a one-dimensional Artin character, multiplicity
one, and special length one. Its unramified Frobenius value squares to
`-1/5`::

    sage: # optional - magma, long time
    sage: terms = WD.character_terms()
    sage: t = terms[0]
    sage: (t['character'].degree(), t['multiplicity'],
    ....:  t['special_length'])
    (1, 1, 1)
    sage: t['unramified_character'].value(2) == -1/5
    True
    sage: W1 = WD.summands()[0][0]
    sage: len(W1.character_terms())
    4

For an Artin factor, ``character_table`` supplies the class representatives,
class sizes, total character values and irreducible constituents. We take
the quadratic constituent and evaluate it on the nontrivial inertia element::

    sage: # optional - magma, long time
    sage: rho = W1.summands()[2][0]
    sage: table = rho.character_table()
    sage: table['representatives'], table['class_sizes']
    (((), (2,3)(4,6), (1,5)(2,4)(3,6), (1,5)(2,6)(3,4)), (1, 1, 1, 1))
    sage: table['values']
    (1, -1, -1, 1)
    sage: s = next(g for g in rho.context().inertia_subgroup() if g.order() == 2)
    sage: t['context'] is rho.context(), rho.character()(s)
    (True, -1)

The local Euler polynomial is `1+5T^2`, so the local `L`-factor is
`(1+5T^2)^{-1}`. The conductor exponent is six and the Swan conductor is
zero. We display the Euler polynomial over `\mathbb{Q}`::

    sage: # optional - magma, long time
    sage: P.<T> = QQ[]
    sage: P(WD.local_euler_polynomial())
    5*T^2 + 1
    sage: WD.conductor_exponent(), WD.swan_conductor()
    (6, 0)

The conventions and curve decomposition are those of [BDWZ2026]_,
Sections 1--3, in particular Corollary 2.8 (``cor:weight-monodromy``).
"""

from .automatic_covers import (
    weil_deligne_from_superelliptic, weil_deligne_from_admissible_cover,
)
