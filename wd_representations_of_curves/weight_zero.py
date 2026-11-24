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

IMPLEMENTATION:

``weight_zero_inertia_character`` uses a callable which
supplies the two lists of degrees for a cyclic inertia subgroup. This is
a small synthetic/precomputed data contract, not a fixed-field backend or
a ReductionMachine interface. The function needs no graph incidence data
or auxiliary splitting extension. It returns an exact Sage character on
`I`, validated by ``inertia_types`` with the same Galois context.

``weight_zero_representation`` uses a second callable,
supplying degree lists for `(r,h)`. The common reconstruction selects the
required queries and
performs the shared inversion and Newton reconstruction. The output is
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

from sage.all import ZZ, divisors, euler_phi, gcd, infinity, moebius

from .artin_rep import _integer
from .weil_rep import inertia_types, reconstruct_weil_representation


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
      Here `f(M/K)=r`; `r` must not be reduced modulo the order of the
      finite Frobenius image. Missing data may raise ``KeyError``.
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
    cardinalities
    `|V|,|E|` from its query for `J=1`. Pass this character to the common
    reconstruction and
    supply its trace oracle by counting degree-one branches minus
    degree-one components, plus one (Lemma ``lem:graph_character`` and
    Proposition ``prop:compute_Weil_representations`` in Section 3.4).
    Each requested `(r,h)` occurs once, with `r=dm_i`, `1\leq d\leq N_i`;
    hence there are at most `|I|\sum_i N_i` positive-degree queries.
    The zero representation requires none.

    Reject invalid degrees, changing geometric vertex or edge counts,
    and inconsistent traces by the common reconstruction. Finally check exactly
    that
    all unramified values are roots of unity, ensuring finite image.
    These checks do not certify a geometric realization or the values of
    an arbitrary oracle at unqueried pairs. No actual fields or reductions
    are computed, and no cross-field cache or isomorphism test is used.

    EXAMPLES:

    Arithmetic Frobenius interchanges two loops at one vertex. The
    inertia character is trivial of dimension two, while Frobenius has
    eigenvalues `1,-1`::

        sage: from wd_representations_of_curves.galois_data import GaloisContext
        sage: from wd_representations_of_curves.weight_zero import (
        ....:     weight_zero_representation)
        sage: G = CyclicPermutationGroup(1)
        sage: context = GaloisContext(object(), G, G, G.one())
        sage: def frobenius_data(r, h):
        ....:     return ([1], [2] if r % 2 else [1, 1])
        sage: W = weight_zero_representation(
        ....:     context, lambda J: ([1], [2]), frobenius_data,
        ....:     invariant_orientation=True)
        sage: W.dimension()
        2
        sage: [sum(psi.value(r) for rho, psi in W.summands()) for r in [1,2,3]]
        [0, 2, 0]

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    [BDWZ2026]_, Lemmas 3.17--3.19 (``lem:graph_character``,
    ``lem:orbit_count``, ``lem:branch_orbits``), identify orbit counts
    and give the graph character. Proposition 3.16 uses them in the
    common reconstruction. Connectedness, the full invariant orientation,
    and the correctness of the reduction data remain supplied hypotheses.
    """
    geometric_counts = None

    def inertia_data(J):
        nonlocal geometric_counts
        components, branches = (tuple(degrees)
                                for degrees in inertia_reduction_data(J))
        if J.order() == 1:
            geometric_counts = (_sum_degrees(components), _sum_degrees(branches))
        return components, branches

    character = weight_zero_inertia_character(
        context, inertia_data, invariant_orientation=invariant_orientation)

    def trace(r, h):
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
        return ZZ(branches.count(1) - components.count(1) + 1)

    result = reconstruct_weil_representation(
        context, character, trace, root_choice=root_choice)
    if any(psi.frobenius_value().multiplicative_order() == infinity
           for rho, psi in result.summands()):
        raise ValueError("graph traces must give finite-order unramified twists")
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
