r"""The weight-zero representation of a dual graph
==============================================

Let `K` be a nonarchimedean local field and `Y/K` a smooth, projective,
absolutely irreducible curve. Choose a finite Galois extension `L/K`
resolving a potentially semistable model of `Y`, and let `\Delta` be the
dual graph of its geometric special fibre. The residual action of
`G=\mathrm{Gal}(L^{\mathrm{nr}}/K)` on the connected graph `\Delta`
induces the Artin representation `W_0=H^1_W(\Delta)`; see Section 2
of the manuscript.

Assume that the full `G`-action has no edge inversions, and choose a
`G`-invariant orientation. Write `V` for the geometric vertices and
`E=B^+` for the outgoing geometric branches, one for each oriented edge.
The graph cochain sequence gives

.. MATH::

    [W_0]=[E]-[V]+[1],\qquad
    \operatorname{Tr}(g|W_0)=|E^g|-|V^g|+1.

Let `I` be the finite inertia subgroup. For a cyclic subgroup `J` of `I`,
put `M=L^J`. The geometric components of the normalized reduced fibre
`\bar Y_M` identify with `V/J`, and the geometric points above `B_M^+`
identify with `E/J`. Consequently, `|V/J|` is the sum of the component
constant-field degrees over `\mathbb F_M`, and `|E/J|` is the sum of the
residue-field degrees of the outgoing branch points over `\mathbb F_M`.
These are sums of degrees, not counts of arithmetic components or points;
see the proof of Proposition ``prop:compute_Weil_representations`` in
Section 3.4. No splitting of components or branches over `\mathbb F_L`
is assumed.

For `h\in I` of order `n`, put `J_d=\langle h^{n/d}\rangle`. Burnside's
formula and Möbius inversion give, for either `A=V` or `A=E`,

.. MATH::

    |A^h|=\frac{1}{\varphi(n)}
           \sum_{d\mid n}\mu(n/d)d\,|A/J_d|.

Thus the reduction data over these fields determine `W_0|_I` (Lemmas
``lem:orbit_count`` and ``lem:graph_character``). Its Frobenius-orbit
multiplicities are then obtained by the shared reconstruction of
Section 3.3. This first step does not determine the unramified factors.

For an element `g=\phi^r h` with positive arithmetic Frobenius degree `r`,
put `H=\overline{\langle g\rangle}` and `M=(L^{\mathrm{nr}})^H`.
Then `H\cap I=1`, `f(M/K)=r`, and `g` acts as arithmetic Frobenius over
`\mathbb F_M`. The geometric components and outgoing branches fixed by
`g` are precisely those having degree one over `\mathbb F_M`. Thus their
counts give `\operatorname{Tr}(g|W_0)` directly. These fields may lie
outside `L`; their construction is explained in Section 3.4.

The degrees over `\mathbb F_L` also bound the finite quotient needed
for this action. Let `s` be the least common multiple of the component
constant-field degrees and outgoing branch residue degrees over
`\mathbb F_L`, and put `d=f(L/K)s`. Then
`\mathrm{Frob}_L^s` fixes every vertex and outgoing branch, so `W_0`
factors through `G_d=\bar G\times_{\mathbb Z/f(L/K)}\mathbb Z/d`.
The trace at `\phi^r h` can therefore be obtained from the trace at
`\phi^{r_0}h_0`, where `1\leq r_0\leq d`, `r_0\equiv r\pmod d`
and `h_0=\bar\phi^{r-r_0}h`. The inertia correction is essential.
This bounds the number of positive-degree arithmetic queries by `|I|d`
without constructing the unramified extension or its Galois group.
This is the optimization proposed in [Schwegele2026]_, Section 6; the
argument below derives it from the manuscript's graph-action conventions.

IMPLEMENTATION:

``weight_zero_inertia_character`` uses a callable which
supplies the two lists of degrees for a cyclic inertia subgroup. This is
a small synthetic/precomputed data contract, not a fixed-field backend or
a ReductionMachine interface. The function needs no graph incidence data
or auxiliary splitting extension. It returns an exact Sage character on
`I`, validated by ``inertia_types`` with the same Galois context.

``weight_zero_representation`` uses a second callable,
supplying degree lists for `(r,h)`. The common reconstruction selects the
required traces and performs the shared inversion and Newton
reconstruction. Equal representatives `(r_0,h_0)` share one arithmetic
query. The original trace degrees are retained in Newton reconstruction;
only the geometric trace oracle uses the finite graph action. The output is
a Weil sum of Artin characters with finite-order unramified twists; no
larger finite quotient is constructed. The degrees are checked against
the geometric vertex and edge counts already obtained over `L`.

The connectedness and full invariant orientation are input hypotheses.
The latter requires an explicit assertion; neither follows from orbit
counts. Finite character consistency checks do not certify that the data
come from a curve or from a graph with these properties. Both callables
return degree lists. The arithmetic modules supply local field and component
arithmetic, lift specified outgoing branches, and compute these lists
through :func:`reduction.reduction_degrees
<wd_representations_of_curves.reduction.reduction_degrees>`. The Section 3
coordinator in
:mod:`~wd_representations_of_curves.compute` connects these services for a
supplied curve model.

EXAMPLES:

Consider two vertices joined by three edges, cyclically permuted by
inertia. All the arithmetic degree lists in this example consist of ones::

    sage: from wd_representations_of_curves.galois_data import GaloisContext
    sage: from wd_representations_of_curves.weight_zero import (
    ....:     weight_zero_inertia_character)
    sage: from wd_representations_of_curves.weil_rep import inertia_types
    sage: G = SymmetricGroup(3); I = G.subgroup([G('(1,2,3)')])
    sage: context = GaloisContext(object(), G, I, G('(1,2)'))
    sage: def reduction_data(J):
    ....:     return ([1, 1], [1] * (3 // J.order()))
    sage: chi = weight_zero_inertia_character(
    ....:     context, reduction_data, invariant_orientation=True)
    sage: [chi(h) for h in I.conjugacy_classes_representatives()]
    [2, -1, -1]
    sage: [(rho.dimension(), m, N) for rho, m, N in inertia_types(context, chi)]
    [(2, 2, 1)]

The positive-degree data are the cycle lengths on the three edges::

    sage: from wd_representations_of_curves.weight_zero import (
    ....:     weight_zero_representation)
    sage: def frobenius_data(r, h):
    ....:     g = context.frobenius()^r * G(h)
    ....:     return ([1, 1], [len(c) for c in g.cycle_tuples(singletons=True)])
    sage: W = weight_zero_representation(context, reduction_data,
    ....:     frobenius_data, invariant_orientation=True)
    sage: W.dimension()
    2
"""

import logging

from sage.all import ZZ, divisors, euler_phi, gcd, infinity, lcm, moebius

from .artin_rep import _integer
from .weil_rep import inertia_types, reconstruct_weil_representation

_logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def weight_zero_representation(context, inertia_reduction_data,
                               frobenius_reduction_data, *,
                               invariant_orientation, root_choice=None):
    r"""Recover the weight-zero Weil representation from reduction degrees.

    INPUT:

    - ``context`` -- the fixed :class:`~.galois_data.GaloisContext`.
    - ``inertia_reduction_data`` -- the callable on cyclic inertia subgroups
      used by :func:`weight_zero_inertia_character`, for fields `L^J`.
    - ``frobenius_reduction_data`` -- callable ``(r,h)`` for positive
      integers `r` and elements `h` of the context's inertia subgroup.
      The pair denotes `g=\phi^r h` and requests data for
      `M=(L^{\mathrm{nr}})^{\overline{\langle g\rangle}}`. The result is
      ``(component_degrees, branch_degrees)``, with the same meaning and
      exactness requirements as for inertia queries, now measured over `\mathbb
      F_M`.
      Here `f(M/K)=r`: the callable must interpret its supplied degree
      literally. This function selects equivalent graph-action
      representatives before calling it, as explained below; the callable
      must not reduce degrees itself. Missing data may raise ``KeyError``.
    - ``invariant_orientation`` -- required boolean assertion, equal to
      ``True``.
    - ``root_choice`` -- root-selection callable (default ``None``) passed to
      :func:`~.weil_rep.reconstruct_weil_representation`. Different valid
      choices give isomorphic Weil representations.

    OUTPUT:

    A :class:`~.weil_rep.WeilRepresentation` describing `W_0`, under the
    stated geometric hypotheses and the correctness of both oracles.
    The Artin factors use the original context, and the unramified
    Frobenius values are exact roots of unity. This presentation need not
    factor through `\bar G`; no common larger Artin extension is built.

    ASSUMPTIONS:

    The geometric graph is connected and admits an orientation invariant
    under the full `G=\operatorname{Gal}(L^{\mathrm{nr}}/K)` action, not
    only under inertia. The supplied degree lists are those of the indicated
    arithmetic reductions and their actual outgoing branches. Finite
    character consistency checks do not certify these geometric hypotheses.

    ALGORITHM:

    Use cyclic subgroup averaging to recover `W_0|_I`, retaining the geometric
    cardinalities `|V|,|E|` and both degree lists from its query for `J=1`,
    that is, the reduction over `L`. Let `s` be the least common multiple
    of these degrees and `d=f(L/K)s`. Pass the inertia character to the
    common reconstruction. For each requested trace at `\phi^r h`, use
    :meth:`~.galois_data.GaloisContext.frobenius_representative` to find
    `(r_0,h_0)` in `G_d`, and query the arithmetic data at this pair once.
    Count degree-one branches minus degree-one components, plus one.
    Thus at most `|I|\min(d,\sum_i N_i)` arithmetic queries are made;
    the zero representation requires none. The shared inversion and Newton
    identities still use the original exponents `r=am_i`, `1\leq a\leq N_i`.

    Reject invalid degrees, changing geometric vertex or edge counts,
    and cycle lengths not dividing the order of the query element in `G_d`.
    Its order is the least common multiple of the orders of its two
    coordinates. Reject inconsistent traces by the common reconstruction.
    Finally check exactly that all unramified values are roots of unity,
    ensuring finite image.
    These checks do not certify a geometric realization or the values of
    an arbitrary oracle at unqueried pairs. No actual fields or reductions
    are computed here. Reuse concerns traces of the finite graph action,
    not an identification of the distinct auxiliary fields. The logger
    ``wd_representations_of_curves.weight_zero`` reports `s`, `d` and
    the number of arithmetic queries at level ``INFO``.

    EXAMPLES:

    Arithmetic Frobenius interchanges two pairs of loops at one vertex.
    The inertia character is trivial of dimension four, while Frobenius
    has eigenvalues `1,1,-1,-1`. Four Newton power sums are recovered
    from just two calls to the geometric trace oracle::

        sage: from wd_representations_of_curves.galois_data import GaloisContext
        sage: from wd_representations_of_curves.weight_zero import (
        ....:     weight_zero_representation)
        sage: G = CyclicPermutationGroup(1)
        sage: context = GaloisContext(object(), G, G, G.one())
        sage: requests = []
        sage: def frobenius_data(r, h):
        ....:     requests.append(r)
        ....:     return ([1], [2, 2] if r % 2 else [1, 1, 1, 1])
        sage: W = weight_zero_representation(
        ....:     context, lambda J: ([1], [2, 2]), frobenius_data,
        ....:     invariant_orientation=True)
        sage: W.dimension()
        4
        sage: [sum(psi.value(r) for rho, psi in W.summands()) for r in [1,2,3]]
        [0, 4, 0]
        sage: requests
        [1, 2]

    MATHEMATICAL JUSTIFICATION:

    [BDWZ2026]_, Lemmas 3.17--3.19 (``lem:graph_character``,
    ``lem:orbit_count``, ``lem:branch_orbits``), identify orbit counts
    and give the graph character. Proposition 3.16 uses them in the
    common reconstruction. Connectedness, the full invariant orientation,
    and the correctness of the reduction data remain supplied hypotheses.

    For `J=1`, the two lists give the cycle lengths of arithmetic
    `\mathrm{Frob}_L` on `V` and `E=B^+`. Hence its `s`-th power
    fixes both sets pointwise. The full invariant orientation makes
    `0\to\mathbb C\to\mathbb C^V\to\mathbb C^E\to W_0\to0`
    equivariant, so `\mathrm{Frob}_L^s` acts trivially on `W_0`.
    The unramified extension `L'/L` of degree `s` is Galois over `K`,
    and its Galois group is `G_d` with `d=f(L/K)s`. The representative
    formula preserves both coordinates in that fibre product, and thus
    the trace. This is the finite-field splitting observation of
    [BDWZ2026]_, Remark 3.23 (``rem:auxiliary_fields``), applied to the
    graph character. It is not an additional semistability hypothesis.
    The same argument does not apply to `W_1`: making components defined
    over a finite field does not trivialize Frobenius on their cohomology.
    """
    geometric_counts = None
    quotient_degree = None

    def inertia_data(J):
        nonlocal geometric_counts, quotient_degree
        components, branches = (tuple(degrees)
                                for degrees in inertia_reduction_data(J))
        if J.order() == 1:
            geometric_counts = (_sum_degrees(components), _sum_degrees(branches))
            s = lcm(components + branches)
            f = context.group().order() // context.inertia_subgroup().order()
            quotient_degree = f*s
            _logger.info('graph splitting degree over L=%s; quotient degree=%s',
                         s, quotient_degree)
        return components, branches

    character = weight_zero_inertia_character(
        context, inertia_data, invariant_orientation=invariant_orientation)

    traces = {}

    def trace(r, h):
        r, h = context.frobenius_representative(r, h, quotient_degree)
        if (r, h) in traces:
            return traces[r, h]
        try:
            components, branches = (tuple(degrees)
                                    for degrees in frobenius_reduction_data(r, h))
        except KeyError as err:
            raise ValueError(
                f"missing Frobenius reduction data at degree {r}, inertia {h}"
            ) from err
        counts = (_sum_degrees(components), _sum_degrees(branches))
        if counts != geometric_counts:
            raise ValueError(
                f"inconsistent geometric counts at degree {r}, inertia {h}"
            )
        g = context.frobenius()**r * context.group()(h)
        order = lcm(g.order(), quotient_degree // gcd(quotient_degree, r))
        if any(order % degree for degree in components + branches):
            raise ValueError(
                'Frobenius degrees are incompatible with the graph splitting '
                f'bound at degree {r}, inertia {h}')
        traces[r, h] = ZZ(branches.count(1) - components.count(1) + 1)
        return traces[r, h]

    result = reconstruct_weil_representation(
        context, character, trace, root_choice=root_choice)
    if any(psi.frobenius_value().multiplicative_order() == infinity
           for rho, psi in result.summands()):
        raise ValueError("graph traces must give finite-order unramified twists")
    _logger.info('weight zero reconstructed from %s Frobenius queries',
                 len(traces))
    return result


def weight_zero_inertia_character(context, reduction_data, *,
                                  invariant_orientation):
    r"""Recover the graph inertia character from arithmetic reduction degrees.

    INPUT:

    - ``context`` -- the fixed :class:`~.galois_data.GaloisContext` for
      `\bar G=\mathrm{Gal}(L/K)`, its inertia subgroup `I`, and arithmetic
      Frobenius.
    - ``reduction_data`` -- callable ``reduction_data(J)`` for actual cyclic
      Sage subgroups `J` of `I`. It returns a pair of finite iterables
      ``(component_degrees, branch_degrees)`` for `M=L^J`. Entries are
      positive exact integers, respectively the constant-field degrees of
      the components of `\bar Y_M` and the residue-field degrees of the
      points in `B_M^+`, all measured over `\mathbb F_M`. In particular,
      branch degrees are not relative to a component's constant field.
      There is at least one component; the branch list may be empty.
      Missing data may raise ``KeyError``.
    - ``invariant_orientation`` -- required boolean assertion, equal to
      ``True``.

    OUTPUT:

    The exact Sage character of `W_0|_I`, on the context's subgroup `I`.
    It can be passed directly to ``inertia_types`` or, once positive-degree
    traces are available, ``reconstruct_weil_representation``. No Weil
    representation or positive-degree trace is computed here.

    ASSUMPTIONS:

    The geometric graph is connected and admits an orientation invariant
    under the full `G=\operatorname{Gal}(L^{\mathrm{nr}}/K)` action, not
    only under inertia. The supplied degree lists are those of the indicated
    arithmetic reductions and their actual outgoing branches. Finite
    character consistency checks do not certify these geometric hypotheses.

    ALGORITHM:

    Query one representative of each `I`-conjugacy class of cyclic
    subgroups, including the trivial subgroup. A request for `J` means
    `M=L^J=(L^{\mathrm{nr}})^{\overline{\langle J,\mathrm{Frob}_L\rangle}}`;
    it does not construct that field. Generators and conjugate subgroups
    share the same request within this call.

    Sum the degree lists to get `|V/J|` and `|E/J|`. Apply the Möbius
    formula of Lemma ``lem:orbit_count`` in Section 3.4, separately to
    vertices and outgoing branches, and form `\chi_{W_0}=\chi_E-\chi_V+1`.
    Check that the fixed-point counts are integral and in range, that
    `\chi_V,\chi_E` are genuine Frobenius-invariant characters, and use
    ``inertia_types`` to validate `\chi_{W_0}` and obtain its types.
    These checks cannot certify a geometric realization or connectedness.

    EXAMPLES:

    One geometric vertex with two loops, interchanged by Frobenius over
    `L`, gives one arithmetic branch point of degree two::

        sage: from wd_representations_of_curves.galois_data import GaloisContext
        sage: from wd_representations_of_curves.weight_zero import (
        ....:     weight_zero_inertia_character)
        sage: G = CyclicPermutationGroup(1)
        sage: context = GaloisContext(object(), G, G, G.one())
        sage: chi = weight_zero_inertia_character(
        ....:     context, lambda J: ([1], [2]), invariant_orientation=True)
        sage: chi(G.one())
        2

    The no-inversions hypothesis must be supplied explicitly::

        sage: weight_zero_inertia_character(
        ....:     context, lambda J: ([1], [2]), invariant_orientation=False)
        Traceback (most recent call last):
        ...
        ValueError: a full G-invariant orientation must be asserted

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    [BDWZ2026]_, Lemmas 3.17--3.19 (``lem:graph_character``,
    ``lem:orbit_count``, ``lem:branch_orbits``), identify orbit counts
    and give the graph character. Proposition 3.16 uses them in the
    common reconstruction. Connectedness, the full invariant orientation,
    and the correctness of the reduction data remain supplied hypotheses.
    """
    if invariant_orientation is not True:
        raise ValueError("a full G-invariant orientation must be asserted")
    I = context.inertia_subgroup()
    representatives = tuple(I.conjugacy_classes_representatives())
    class_index = {h: i for i, c in enumerate(I.conjugacy_classes())
                   for h in c.set()}

    # Two cyclic subgroups are conjugate iff some generators are conjugate.
    keys = []
    for h in representatives:
        n = h.order()
        keys.append(min(class_index[h**a] for a in range(1, n + 1)
                        if gcd(a, n) == 1))
    orbit_counts = {}
    for key in dict.fromkeys(keys):
        J = I.subgroup([representatives[key]])
        try:
            component_degrees, branch_degrees = reduction_data(J)
        except KeyError as err:
            raise ValueError(f"missing reduction data for {J}") from err
        vertices = _sum_degrees(component_degrees)
        edges = _sum_degrees(branch_degrees)
        if not vertices:
            raise ValueError("the component degree list must be nonempty")
        orbit_counts[key] = (vertices, edges)

    vertices = permutation_character_from_orbit_counts(
        context, lambda J: orbit_counts[_cyclic_subgroup_key(J, class_index)][0])
    edges = permutation_character_from_orbit_counts(
        context, lambda J: orbit_counts[_cyclic_subgroup_key(J, class_index)][1])
    character = I.character([edges(h) - vertices(h) + 1
                             for h in representatives])
    inertia_types(context, character)
    return character


def permutation_character_from_orbit_counts(context, orbit_counts):
    r"""Recover an inertia permutation character from cyclic-subgroup orbits.

    INPUT:

    - ``context`` -- a :class:`~.galois_data.GaloisContext`, with inertia `I`
      and an arithmetic Frobenius image normalizing `I`;
    - ``orbit_counts`` -- callable on cyclic Sage subgroups `J` of `I`,
      giving the exact nonnegative integer `|A/J|` for one finite `I`-set.
      Conjugate subgroups and different generators share one query.

    OUTPUT: the Sage character on `I` with value `|A^h|` at `h`.

    ASSUMPTIONS:

    The counts arise from a finite set whose inertia character is invariant
    under Frobenius. The function checks integrality, the range of fixed
    counts, nonnegative character multiplicities and Frobenius invariance.
    These checks do not establish realization by a finite set.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    For `h` of order `n`, Burnside averaging and Mobius inversion give

    .. MATH::

        |A^h|=\frac{1}{\varphi(n)}\sum_{d\mid n}
            \mu(n/d)d\,|A/\langle h^{n/d}\rangle|.

    Compute this for each conjugacy class and check the resulting character.
    Missing counts raise ``ValueError``; inconsistent data are rejected.

    PROOF STATUS: [BDWZ2026]_, Lemma 3.18 (``lem:orbit_count``), proves
    this formula. It applies to permutation characters; rational characters
    reconstructed from invariant dimensions may have negative values and
    use a separate contract in :mod:`~.weight_one`.

    EXAMPLES::

        sage: from wd_representations_of_curves.galois_data import GaloisContext
        sage: from wd_representations_of_curves.weight_zero import (
        ....:     permutation_character_from_orbit_counts)
        sage: G = CyclicPermutationGroup(3)
        sage: c = GaloisContext(object(), G, G, G.one())
        sage: chi = permutation_character_from_orbit_counts(
        ....:     c, lambda J: 3 // J.order())
        sage: chi(G.one()), chi(G.gen())
        (3, 0)
    """
    I = context.inertia_subgroup()
    representatives = tuple(I.conjugacy_classes_representatives())
    class_index = {h: i for i, c in enumerate(I.conjugacy_classes())
                   for h in c.set()}
    cached = {}
    counts = []
    for h in representatives:
        J = I.subgroup([h])
        key = _cyclic_subgroup_key(J, class_index)
        if key not in cached:
            try:
                count = _integer(orbit_counts(J), "orbit count")
            except KeyError as error:
                raise ValueError(f"missing orbit count for {J}") from error
            if count < 0:
                raise ValueError("orbit counts must be nonnegative")
            cached[key] = count
        counts.append(cached[key])
    cardinality = counts[class_index[I.one()]]
    values = []
    for h in representatives:
        n = h.order()
        numerator = sum(moebius(n // d) * d
                        * counts[class_index[h**(n // d)]]
                        for d in divisors(n))
        fixed = _integer(numerator / euler_phi(n), "fixed-point count")
        if not 0 <= fixed <= cardinality:
            raise ValueError("fixed-point count is outside the possible range")
        values.append(fixed)
    character = I.character(values)
    for theta in I.irreducible_characters():
        N = _integer(character.scalar_product(theta), "permutation multiplicity")
        if N < 0:
            raise ValueError("orbit data do not give a genuine permutation trace")
    G = context.group()
    phi = context.frobenius()
    if any(character(I(phi * G(h) * phi**-1)) != character(h)
           for h in representatives):
        raise ValueError("orbit data must give Frobenius-invariant characters")
    return character


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------


def _sum_degrees(degrees):
    """Sum positive exact degrees over the residue field of the queried field."""
    total = ZZ.zero()
    for value in degrees:
        degree = _integer(value, "residue-field degree")
        if degree <= 0:
            raise ValueError("residue-field degrees must be positive")
        total += degree
    return total


def _cyclic_subgroup_key(J, class_index):
    """Index a cyclic subgroup up to conjugacy by its generator classes."""
    return min(class_index[h] for h in J if h.order() == J.order())
