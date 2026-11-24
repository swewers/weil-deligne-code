r"""The weight-one representation of the normalized special fibre
=============================================================

Let `K` be a nonarchimedean local field with residue field `\mathbb F_q`
and `Y/K` a smooth, projective, absolutely irreducible curve. Choose a
finite Galois extension `L/K` resolving a potentially semistable model.
The normalization `\bar Y` of its geometric special fibre is a disjoint
union of smooth projective curves. Its cohomology gives the semisimple
Weil representation `W_1=H^1_W(\bar Y)`, pure of weight one; see Section 2
of the manuscript. With the arithmetic Frobenius convention, its
Frobenius eigenvalues have complex absolute value `q^{-1/2}`.

For an arithmetic reduction `C/\mathbb F_Q`, record each irreducible
component by `(d_v,g_v)`: its constant-field degree over `\mathbb F_Q`
and its genus over that constant field. This is the genus convention of
MCLF's smooth projective curves. The geometric genus sum and the number
of geometric components fixed by the `a`-th power of Frobenius are

.. MATH::

    g(C)=\sum_v d_vg_v,\qquad c_a(C)=\sum_{d_v\mid a}d_v.

Neither quantity is generally the number or genus sum of the arithmetic
components. For a cyclic inertia subgroup `J`, the reduction over
`M=L^J` gives `\dim W_1^J=2g(\bar Y_M)`. The rational-valued inertia
character follows by cyclic Möbius inversion (Lemmas ``lem:weight-one1``
and ``lem:rational_character`` in Section 3.4).

For `g=\phi^r h`, `r>0`, take `H=\overline{\langle g\rangle}` and
`M=(L^{\mathrm{nr}})^H`. Here `H\cap I=1`,
`Q=q^r`, and `g` induces arithmetic Frobenius over `\mathbb F_Q`.
Lemma ``lem:weight-one2`` gives

.. MATH::

    \operatorname{Tr}(g^a|W_1)
    =\frac{(Q^a+1)c_a(\bar Y_M)-|\bar Y_M(\mathbb F_{Q^a})|}{Q^a}.

The numerator is the trace of *geometric* Frobenius. The denominator is
essential for arithmetic Frobenius. The same formula applies to `W_1^J`
for an open subgroup `H=\overline{\langle J,g\rangle}`; the
reconstruction uses only `J=1` in its positive-degree queries.

IMPLEMENTATION:

``weight_one_inertia_character`` uses component degrees and genera over
the same cyclic inertia fixed fields as weight zero. The function
``weight_one_frobenius_trace`` converts exact point counts into traces.
``weight_one_representation`` supplies these traces to the shared reconstruction
engine, which handles inertia types, Newton identities and noncanonical
roots. Both reduction oracles are callables supplying arithmetic data.
They may share reduction data with the weight-zero oracles; the weight
module itself does not construct local fields.

Finite consistency and purity checks do not certify geometric realization,
semisimplicity, or oracle values outside the queried pairs. No invariant
orientation is needed for the weight-one calculation itself. The modules
:mod:`~wd_representations_of_curves.reduction` and
:mod:`~wd_representations_of_curves.residue_fields` provide actual valuation
extensions, genera and projective point counts. The Section 3 coordinator in
:mod:`~wd_representations_of_curves.compute` supplies these data for the
requested fixed fields.
There is no MCLF runtime dependency.

EXAMPLES:

An elliptic curve over `\mathbb F_5` with five rational points has
geometric Frobenius trace one and arithmetic Frobenius trace `1/5`::

    sage: from wd_representations_of_curves.weight_one import (
    ....:     weight_one_frobenius_trace)
    sage: weight_one_frobenius_trace(5, [(1, 1)], 5)
    1/5
    sage: weight_one_frobenius_trace(5, [(1, 1)], 35, a=2)
    -9/25
"""

from sage.all import QQ, QQbar, divisors, euler_phi, gcd, moebius

from .artin_rep import _integer
from .weil_rep import inertia_types, reconstruct_weil_representation


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def weight_one_representation(context, q, inertia_reduction_data,
                              frobenius_reduction_data, *, root_choice=None):
    r"""Recover `W_1` from genera and exact point counts of arithmetic reductions.

    INPUT:

    - ``context`` -- the fixed :class:`~.galois_data.GaloisContext`.
    - ``q`` -- exact prime power, the cardinality of the residue field of
      the base field `K`. Synthetic contexts do not supply this number.
    - ``inertia_reduction_data`` -- callable on cyclic inertia subgroups
      as in :func:`weight_one_inertia_character`.
    - ``frobenius_reduction_data`` -- callable ``(r,h)`` returning
      ``(components, point_count)`` for
      `M=(L^{\mathrm{nr}})^{\overline{\langle\phi^r h\rangle}}`.
      ``components`` is a nonempty iterable of exact pairs `(d_v,g_v)`
      over `\mathbb F_M`, as in :func:`weight_one_inertia_character`.
      ``point_count`` is the exact integer `|\bar Y_M(\mathbb F_M)|`,
      including all points on the smooth projective normalization.
      Here `f(M/K)=r` and `|\mathbb F_M|=q^r`; keep the full integer `r`,
      not its residue modulo the finite Frobenius order. Missing data
      may raise ``KeyError``.
    - ``root_choice`` -- callable (default ``None``) passed to
      :func:`~.weil_rep.reconstruct_weil_representation`.

    OUTPUT:

    A :class:`~.weil_rep.WeilRepresentation` over the context's base field,
    describing `W_1` under the stated geometric and oracle hypotheses.
    The chosen Artin factors belong to the original context. Unramified
    values are exact algebraic numbers; their root choices are not
    canonical. No field arithmetic or geometric reduction is performed.

    ASSUMPTIONS:

    The oracle data come from the normalization of the reductions in
    Section 3, for a model resolved by the context's Galois extension.
    The invariant-dimension formula uses the resulting rational inertia
    character. The code checks character and numerical consistency, but
    does not certify the model, its geometry or the auxiliary fields.

    ALGORITHM:

    Recover the inertia character from genera and pass it to the same
    reconstruction engine as weight zero. For each requested `(r,h)`, count the
    degree-one components and apply Lemma ``lem:weight-one2`` with `a=1`.
    There are at most `|I|\sum_i N_i` distinct positive-degree requests;
    the zero representation needs none. The oracles may share previously
    computed reductions with weight zero; this function adds no cache.

    Check exactness, nonnegative genera and point counts, geometric
    component and genus totals against the reduction over `L`, the Weil
    trace bound, and sampled-trace consistency. Finally check that
    every conjugate of each unramified Frobenius value has squared
    absolute value `1/q`. These are necessary conditions, not geometric
    certification; no functional equation or geometric realization is
    inferred from finitely many samples.

    EXAMPLES::

        sage: from wd_representations_of_curves.galois_data import GaloisContext
        sage: from wd_representations_of_curves.weight_one import (
        ....:     weight_one_representation)
        sage: G = CyclicPermutationGroup(1)
        sage: context = GaloisContext(object(), G, G, G.one())
        sage: counts = {1: 5, 2: 35}
        sage: W = weight_one_representation(context, 5,
        ....:     lambda J: [(1, 1)], lambda r, h: ([(1, 1)], counts[r]))
        sage: W.dimension()
        2
        sage: sum(psi.value(1) for rho, psi in W.summands()) == QQ(1)/5
        True
        sage: all(psi.value(1)*psi.value(1).conjugate() == QQ(1)/5
        ....:     for rho, psi in W.summands())
        True

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    [BDWZ2026]_, Proposition 3.16 and Lemmas 3.20--3.22, establish the formulas under
    the stated geometric hypotheses. The genus is taken over each full
    constant field and weighted by its constant degree. Arithmetic
    Frobenius traces use the reciprocal-norm factor from duality.
    Inertia inversion applies to rational characters, whose values may
    be negative; it is not the permutation-character test. Correctness
    of the supplied reductions is not established by finite checks.
    """
    q = _residue_cardinality(q)
    geometric_totals = None

    def inertia_data(J):
        nonlocal geometric_totals
        components = _components(inertia_reduction_data(J))
        if J.order() == 1:
            geometric_totals = (sum(d for d, genus in components),
                                sum(d * genus for d, genus in components))
        return components

    character = weight_one_inertia_character(context, inertia_data)

    def trace(r, h):
        try:
            components, points = frobenius_reduction_data(r, h)
        except KeyError as err:
            raise ValueError(
                f"missing Frobenius reduction data at degree {r}, inertia {h}"
            ) from err
        components = _components(components)
        totals = (sum(d for d, genus in components),
                  sum(d * genus for d, genus in components))
        if totals != geometric_totals:
            raise ValueError(
                f"inconsistent geometric totals at degree {r}, inertia {h}"
            )
        return weight_one_frobenius_trace(q**r, components, points)

    result = reconstruct_weil_representation(
        context, character, trace, root_choice=root_choice)
    for rho, psi in result.summands():
        alpha = psi.frobenius_value()
        if any(z * z.conjugate() != QQ.one() / q
               for z in alpha.minpoly().roots(QQbar, multiplicities=False)):
            raise ValueError("weight-one Frobenius values must have weight one")
    return result


def weight_one_inertia_character(context, reduction_data):
    r"""Recover the rational inertia character of `W_1` from quotient genera.

    INPUT:

    - ``context`` -- the fixed :class:`~.galois_data.GaloisContext`.
    - ``reduction_data`` -- callable on actual cyclic Sage subgroups `J`
      of inertia. It returns a nonempty iterable of pairs `(d_v,g_v)`
      for the irreducible components of `\bar Y_{L^J}`. The constant-field
      degree `d_v` over `\mathbb F_{L^J}` is a positive exact integer;
      `g_v` is the nonnegative exact genus over that constant field.
      Components need not be geometrically irreducible. Missing data
      may raise ``KeyError``.

    OUTPUT:

    The exact Sage character of `W_1|_I`, validated as a genuine
    Frobenius-invariant character by the common reconstruction. Rationality of
    the geometric
    inertia character is the hypothesis of Lemma ``lem:rational_character``.
    The data are not a certificate that such a geometric action exists.

    ASSUMPTIONS:

    The oracle data come from the normalization of the reductions in
    Section 3, for a model resolved by the context's Galois extension.
    The invariant-dimension formula uses the resulting rational inertia
    character. The code checks character and numerical consistency, but
    does not certify the model, its geometry or the auxiliary fields.

    ALGORITHM:

    Query one representative of each inertia-conjugacy class of cyclic
    subgroups, including `J=1`, as for weight zero. The subgroup `J`
    denotes `M=L^J`, not a constructed field. Form
    `D(J)=2\sum_v d_vg_v=\dim W_1^J` and, for `h` of order `n`, compute

    .. MATH::

        \chi(h)=\frac{1}{\varphi(n)}\sum_{d\mid n}
                   \mu(n/d)d\,D(\langle h^{n/d}\rangle).

    Traces may be negative. Require integral values and use the shared
    :func:`~.weil_rep.inertia_types` for character consistency and types;
    no inertia-type theory is duplicated here.

    EXAMPLES:

    An involution acts as minus one on elliptic cohomology; its quotient
    has genus zero::

        sage: from wd_representations_of_curves.galois_data import GaloisContext
        sage: from wd_representations_of_curves.weight_one import (
        ....:     weight_one_inertia_character)
        sage: G = CyclicPermutationGroup(2)
        sage: context = GaloisContext(object(), G, G, G.one())
        sage: chi = weight_one_inertia_character(context,
        ....:     lambda J: [(1, 1 if J.order() == 1 else 0)])
        sage: [chi(G.one()), chi(G.gen())]
        [2, -2]

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    [BDWZ2026]_, Lemmas 3.20 and 3.22 (``lem:weight-one1``,
    ``lem:rational_character``), establish the formulas under
    the stated geometric hypotheses. The genus is taken over each full
    constant field and weighted by its constant degree. Arithmetic
    Frobenius traces use the reciprocal-norm factor from duality.
    Inertia inversion applies to rational characters, whose values may
    be negative; it is not the permutation-character test. Correctness
    of the supplied reductions is not established by finite checks.
    """
    I = context.inertia_subgroup()
    representatives = tuple(I.conjugacy_classes_representatives())
    class_index = {h: i for i, c in enumerate(I.conjugacy_classes())
                   for h in c.set()}
    keys = []
    for h in representatives:
        n = h.order()
        keys.append(min(class_index[h**a] for a in range(1, n + 1)
                        if gcd(a, n) == 1))
    dimensions = {}
    for key in dict.fromkeys(keys):
        J = I.subgroup([representatives[key]])
        try:
            components = _components(reduction_data(J))
        except KeyError as err:
            raise ValueError(f"missing reduction data for {J}") from err
        dimensions[key] = 2 * sum(d * genus for d, genus in components)
    values = []
    for h in representatives:
        n = h.order()
        numerator = sum(moebius(n // d) * d
                        * dimensions[keys[class_index[h**(n // d)]]]
                        for d in divisors(n))
        values.append(_integer(numerator / euler_phi(n), "inertia trace"))
    character = I.character(values)
    inertia_types(context, character)
    return character


def weight_one_frobenius_trace(q, components, point_count, a=1):
    r"""Compute an arithmetic Frobenius trace from a finite-field point count.

    INPUT:

    - ``q`` -- exact prime power, the cardinality of the constant base
      field of a smooth projective curve `C`, possibly disconnected.
      For a reduction over `M`, this is `|\mathbb F_M|`, not `|\mathbb F_K|`.
    - ``components`` -- nonempty iterable of pairs `(d_v,g_v)`, with
      degrees over `\mathbb F_q` and genera over the component constant
      fields, as in :func:`weight_one_inertia_character`.
    - ``point_count`` -- exact nonnegative integer `|C(\mathbb F_{q^a})|`.
      This counts rational points over the extension, not closed points
      of degree `a`, and includes points at infinity on every component.
    - ``a`` -- positive exact integer (default one).

    OUTPUT:

    The rational trace of the `a`-th power of arithmetic Frobenius on
    `H^1(C_{\overline{\mathbb F}_q},\mathbb Q_\ell)`, assuming valid
    curve data. For a reduction with inertia intersection `J`, this is
    the trace on `W_1^J`. No base-changed local field is needed.

    ALGORITHM:

    A component of degree `d_v` contributes `d_v` to `c_a` exactly when
    `d_v` divides `a`. Put `Q=q^a`, and return `((Q+1)c_a-N_a)/Q`
    by Lemma ``lem:weight-one2`` in Section 3.4. Check the Weil bound
    on the geometric trace using the genus sum of those fixed components.
    This necessary bound does not certify the point count.

    EXAMPLES:

    An elliptic component with constant field `\mathbb F_{25}` has no
    `\mathbb F_5`-points. If it has 25 points over its constant field,
    the base change has two components and 50 rational points::

        sage: from wd_representations_of_curves.weight_one import (
        ....:     weight_one_frobenius_trace)
        sage: weight_one_frobenius_trace(5, [(2, 1)], 0)
        0
        sage: weight_one_frobenius_trace(5, [(2, 1)], 50, a=2)
        2/25

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    [BDWZ2026]_, Lemma 3.21 (``lem:weight-one2``), establish the formulas under
    the stated geometric hypotheses. The genus is taken over each full
    constant field and weighted by its constant degree. Arithmetic
    Frobenius traces use the reciprocal-norm factor from duality.
    Inertia inversion applies to rational characters, whose values may
    be negative; it is not the permutation-character test. Correctness
    of the supplied reductions is not established by finite checks.
    """
    q = _residue_cardinality(q)
    a = _integer(a, "Frobenius power")
    if a <= 0:
        raise ValueError("Frobenius power must be positive")
    components = _components(components)
    points = _integer(point_count, "point count")
    if points < 0:
        raise ValueError("point count must be nonnegative")
    c = sum(d for d, genus in components if a % d == 0)
    genus = sum(d * genus for d, genus in components if a % d == 0)
    Q = q**a
    geometric_trace = (Q + 1) * c - points
    if geometric_trace**2 > 4 * genus**2 * Q:
        raise ValueError("point count violates the Weil trace bound")
    return QQ(geometric_trace) / Q


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------


def _residue_cardinality(q):
    """Validate the exact cardinality of a finite residue field."""
    q = _integer(q, "residue-field cardinality")
    if q <= 1 or not q.is_prime_power():
        raise ValueError("residue-field cardinality must be a prime power")
    return q


def _components(data):
    """Validate arithmetic component constant degrees and geometric genera."""
    result = []
    for degree, genus in data:
        degree = _integer(degree, "constant-field degree")
        genus = _integer(genus, "component genus")
        if degree <= 0 or genus < 0:
            raise ValueError("component degrees must be positive and genera "
                             "nonnegative")
        result.append((degree, genus))
    if not result:
        raise ValueError("the component data must be nonempty")
    return tuple(result)
