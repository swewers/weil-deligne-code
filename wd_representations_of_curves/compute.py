r"""Weil--Deligne representations of curves
=======================================

Let `K` be a nonarchimedean local field and `Y/K` a smooth, projective,
absolutely irreducible curve. A semistable model over a finite Galois
extension of `K` has a geometric special fibre with dual graph `\Delta`
and normalization `\bar Y`. Their first cohomology groups give Weil
representations `W_0=H^1_W(\Delta)` and `W_1=H^1_W(\bar Y)`.

The associated Frobenius-semisimple Weil--Deligne representation is

.. MATH::

    \mathrm{WD}(H^1(Y))\simeq W_1\oplus
    \bigl(W_0\otimes\mathrm{sp}_2\bigr).

This is the decomposition of Section 2 of the manuscript. Both Weil
representations can be recovered from arithmetic reductions over finitely
many auxiliary extensions: their inertia characters are determined first,
then their unramified factors are recovered from Frobenius traces; see
Sections 3.3--3.4 of the manuscript. The representation-theoretic
reconstruction is the same for both weights, while the geometric trace
formulas differ.

IMPLEMENTATION:

``weil_deligne_representation`` takes the Section 3 input: an exact local
base, the curve function field, component valuations, outgoing branches
and one arithmetic oracle describing a resolving extension. The exact
base is a number field with a unique `p`-adic place, representing its
completion, as throughout this package. The supplied ``LocalGaloisData``
oracle currently supports only `K=\mathbb Q_p`. Computations over other
ground fields require an oracle with the same context and fixed-field
operations.
The model, its resolution and geometric connectedness are hypotheses;
an orientation invariant under the full Galois action must be asserted.
The optional Section 4 input adapter is separate, in
:mod:`~wd_representations_of_curves.covers`.

Every auxiliary field returned by the oracle must admit a compatible
embedding of the exact base field, supported by Sage coercion. This is
a requirement of the constant-extension implementation, not an assertion
that every local extension is induced by an embedding of the chosen
number fields. For the supplied oracle the exact base is `\mathbb Q`,
so this requirement is automatic.

The two weight functions use the identical Galois context and the
component, branch and point-count services. A local dictionary reuses
the field model and reduction for repeated exact subgroup presentations.
No comparison of unrelated field models or new reconstruction is used.
The result is the existing ``WeilDeligneRepresentation`` together with
metadata retaining the context, queried fields and verification states.
Full fixed-field verification is the default. Explicit candidate mode
keeps the subgroup attribution conditional; it does not affect the
exactness of arithmetic over the returned field models.

The logger ``wd_representations_of_curves.compute`` emits ``INFO``
messages for each arithmetic query: subgroup index, residue degree,
reuse of a prepared or previously queried reduction, and elapsed wall
seconds for fixed-field construction, component normalization, branch
lifting, constant degrees, genera and point counts. Logging is silent
unless enabled by the application. For example, before a computation::

    sage: import logging
    sage: logger = logging.getLogger('wd_representations_of_curves')

Configure a handler and set this logger's level to ``logging.INFO`` to
observe both the coordinator and the weight-zero quotient bound. Times
measure the current call, so retained Sage data may make a repeated
operation cheaper. Logging performs no additional arithmetic queries.

EXAMPLES::

    sage: from wd_representations_of_curves.compute import (
    ....:     weil_deligne_representation)
    sage: from wd_representations_of_curves.galois_data import LocalGaloisData
    sage: X.<x> = FunctionField(QQ)
    sage: R.<y> = X[]
    sage: F = X.extension(y^2-x^3-3*x-2, 'y')
    sage: vK = QQ.valuation(5)
    sage: v = X.valuation(GaussValuation(X._ring, vK)).extension(F)
    sage: P.<t> = QQ[]
    sage: oracle = LocalGaloisData(5, t)  # optional - magma
    sage: WD, data = weil_deligne_representation(  # optional - magma
    ....:     (QQ, vK), F, [v], [], oracle, invariant_orientation=True)
    sage: WD.dimension(), data['verification']  # optional - magma
    (2, 'full')
    sage: [(W.dimension(), n) for W, n in WD.summands()]  # optional - magma
    [(2, 1), (0, 2)]
    sage: [M.residue_degree() for M in data['fields']]  # optional - magma
    [1, 2]
    sage: M = data['fields'][0]  # optional - magma
    sage: from wd_representations_of_curves.reduction import base_change_components
    sage: seed = dict(oracle=oracle, context=data['context'], F=F,  # optional - magma
    ....:             valuations=(v,), branches=(), subgroup=M.subgroup(),
    ....:             field=M, components=base_change_components([v], M),
    ....:             lifted_branches=())
    sage: WD2, data2 = weil_deligne_representation(  # optional - magma
    ....:     (QQ, vK), F, [v], [], oracle, invariant_orientation=True,
    ....:     prepared_reduction=seed)
    sage: WD2.dimension(), data2['prepared_reduction_reused']  # optional - magma
    (2, True)

The integral cubic has unit discriminant at 5, so its smooth projective
model has good reduction, one component and no outgoing branches.
Its reduction has five points. The geometric Frobenius characteristic
polynomial is `T^2-T+5`; arithmetic Frobenius has characteristic polynomial
`T^2-T/5+1/5`. Thus `W_0=0`, `\dim W_1=2` and monodromy is zero.
"""

from collections.abc import Mapping
import logging
from time import perf_counter

from sage.categories.function_fields import FunctionFields
from sage.categories.number_fields import NumberFields
from sage.structure.parent import Parent

from .local_fields import FixedFieldResult, _check_constant_valuation
from .reduction import (
    base_change_components, lift_outgoing_branches, normalized_fibre_counts,
    reduction_degrees, LiftedBranch,
)
from .residual_factorization import _generators
from .residue_fields import ComponentResidueField
from .weil_deligne_rep import WeilDeligneRepresentation
from .weight_one import weight_one_representation
from .weight_zero import weight_zero_representation

_logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def weil_deligne_representation(base, F, valuations, branches, galois_data, *,
                               invariant_orientation, verification='full',
                               fallback=None, root_choice=None,
                               prepared_reduction=None):
    r"""Compute the curve's WD representation from its supplied model.

    INPUT:

    - ``base`` -- pair `(K,v_K)` consisting of an exact number field with
      a unique place above `p` and its valuation normalized by `v_K(p)=1`;
    - ``F`` -- rational or simple algebraic Sage function field over
      `K`;
    - ``valuations`` -- nonempty iterable of native type-II valuations on `F`;
    - ``branches`` -- iterable of outgoing points `(v,\bar v)` or
      ``LiftedBranch`` objects, as accepted by ``lift_outgoing_branches``;
    - ``galois_data`` -- arithmetic oracle for the supplied resolving field,
      with methods ``galois_context()`` and ``fixed_field(H, verification=...)``.
      The context's base is a ``LocalFieldModel`` for `(K,v_K)` and fixed-field
      queries return ``FixedFieldResult`` objects with compatible exact
      inclusions of `K`. ``LocalGaloisData`` supplies this interface over
      `\mathbb Q_p`;
    - ``invariant_orientation`` -- required boolean assertion, equal to
      ``True``;
    - ``verification`` -- ``'full'`` (default) or ``'candidate'`` for
      auxiliary-field identification;
    - ``fallback`` -- exact residual-factorization callable (default ``None``);
    - ``root_choice`` -- callable ``(beta,m)`` choosing an exact `m`-th root
      in ``QQbar`` (default ``None``, using Sage's root choice);
    - ``prepared_reduction`` -- optional dictionary (default ``None``)
      retaining ``oracle``, ``context``, ``F``, original ``valuations`` and
      ``branches``, ``subgroup``, certified ``field``, normalized
      ``components`` and ``lifted_branches``. The last two entries must be
      the complete outputs of ``base_change_components`` and
      ``lift_outgoing_branches`` for these identical inputs and field.
      Only full verification accepts this handoff.

    OUTPUT:

    A pair ``(WD, metadata)``. ``WD`` is the existing
    :class:`~.weil_deligne_rep.WeilDeligneRepresentation`, with formal
    summands ``(W1, 1), (W0, 2)``, including zero factors. The metadata
    contains the identical ``context``, distinct queried ``fields``
    (``FixedFieldResult`` objects), and ``queries`` as pairs ``(H, M)``
    in request order, including repeats. Each field retains its subgroup
    and verification state. Aggregate ``verification`` is ``'full'``
    only if every field identification is certified, else ``'candidate'``.
    ``prepared_reduction_reused`` records whether a query used the handoff.

    This status concerns field identification under the declared geometric
    hypotheses; it is not a certificate of semistability, connectedness,
    resolution, or the outgoing-branch set. Keep the metadata with the WD
    answer, especially when its subgroup attribution is conditional.

    ASSUMPTIONS:

    The smooth projective curve with function field `F` is absolutely
    irreducible. The valuations and actual outgoing branches describe a
    potentially semistable model, resolved by the supplied extension `L/K`.
    The geometric graph is connected and its orientation is invariant under
    the full `\operatorname{Gal}(L^{\mathrm{nr}}/K)` action. These geometric
    claims are not verified. In particular, a genus or dimension equality
    is not implemented as a criterion for weak semistability.

    The implementation checks field parents, the base valuation and the
    explicit orientation assertion. Full fixed-field identification is a
    separate requirement: unavailable certification raises, without retrying
    in candidate mode. Exact arithmetic over a candidate field leaves its
    subgroup attribution conditional.

    ALGORITHM:

    Supply both existing weight functions with reductions over
    ``context.inertia_fixed_subgroup(J)`` and
    ``context.frobenius_subgroup(r,h)``. Retain the full positive degree
    `r`, checking `|k_M|=q^r`, where `q=|k_K|`, and count points at degree
    one over `k_M`.
    Weight zero first replaces trace arguments by equivalent elements of
    the finite graph-action quotient, as documented in
    :func:`~.weight_zero.weight_zero_representation`. This changes which
    fields are queried, not the residue-degree convention for a query.
    Weight one continues to use the full reconstruction degrees.
    Repeated presentations of the same subgroup in the same quotient
    reuse the identical field, components and branches. Keys record the
    quotient modulus and its exact `(finite image, degree)` pairs in
    the fixed context. No cross-presentation field isomorphism test is
    inferred from generator probes. The reduction services and weight functions
    perform the geometric queries, character inversion and reconstruction.
    An optional prepared reduction seeds only its matching exact subgroup
    key. Check its retained inputs, field/place, restriction evidence and
    actual embeddings without repeating normalization or branch lifting.
    Retained residue coordinate maps may be plain callables, as returned by
    :func:`~.residue_fields.residue_function_field`. Check their parents
    when declared, and check round trips and lift--embed--reduce on the
    generators in every case. These checks assume the retained maps come
    from the construction; they do not certify arbitrary callables as
    field homomorphisms.
    These consistency checks retain the original construction's completeness
    contract; they do not certify an arbitrary caller-selected subcollection
    or establish the geometric hypotheses anew. Incompatible data raises
    ``ValueError`` before any reconstruction query.
    Assemble `W_1\otimes\mathrm{sp}_1\oplus W_0\otimes\mathrm{sp}_2`.

    EXAMPLES::

        sage: from wd_representations_of_curves.compute import weil_deligne_representation
        sage: from wd_representations_of_curves.galois_data import LocalGaloisData
        sage: X.<x> = FunctionField(QQ)
        sage: vK = QQ.valuation(5)
        sage: v = X.valuation(GaussValuation(X._ring, vK))
        sage: P.<t> = QQ[]
        sage: oracle = LocalGaloisData(5, t)  # optional - magma
        sage: WD, data = weil_deligne_representation(  # optional - magma
        ....:     (QQ, vK), X, [v], [], oracle, invariant_orientation=True)
        sage: WD.dimension(), data['prepared_reduction_reused']  # optional - magma
        (0, False)

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    [BDWZ2026]_, Proposition 3.16 (``prop:compute_Weil_representations``),
    supplies the two trace reconstructions. Corollary 2.8
    (``cor:weight-monodromy``) gives `W_1\oplus(W_0\otimes\mathrm{sp}_2)` and Frobenius
    semisimplicity for the curve. The supplied model, resolving extension
    and full invariant orientation are hypotheses of these results. Shared
    reduction queries retain their fixed-field verification status; neither
    successful reconstruction nor matching invariants certify the geometry.
    """
    if invariant_orientation is not True:
        raise ValueError('a full G-invariant orientation must be asserted')
    if verification not in ('full', 'candidate'):
        raise ValueError("verification must be 'full' or 'candidate'")
    K0, vK = base
    if K0 not in NumberFields():
        raise NotImplementedError('the exact base must be a number field')
    if vK.domain() is not K0:
        raise ValueError('the base valuation must have domain K')
    if not all(callable(getattr(galois_data, method, None))
               for method in ('galois_context', 'fixed_field')):
        raise TypeError('galois_data must supply a context and fixed-field oracle')
    context = galois_data.galois_context()
    K = context.base_field()
    if vK != K.valuation():
        raise ValueError('the base valuation differs from the Galois oracle')
    _check_constant_valuation(vK)
    if F not in FunctionFields():
        raise TypeError('F must be a Sage function field')
    if F.constant_base_field() is not K0:
        raise ValueError('F must have the supplied exact constant base K')
    valuations, branches = tuple(valuations), tuple(branches)
    if not valuations or any(v.domain() is not F for v in valuations):
        raise ValueError('supply nonempty component valuations on F')
    q = vK.residue_field().cardinality()
    reductions, queries = {}, []
    prepared_key, prepared = None, None
    prepared_reused = False
    if prepared_reduction is not None:
        if not isinstance(prepared_reduction, Mapping):
            raise TypeError('prepared_reduction must be a dictionary')
        d = prepared_reduction
        required = {'oracle', 'context', 'F', 'valuations', 'branches',
                    'subgroup', 'field', 'components', 'lifted_branches'}
        if not required.issubset(d):
            raise ValueError('prepared_reduction is missing retained inputs')
        if verification != 'full':
            raise ValueError('prepared_reduction requires full verification')
        if d['oracle'] is not galois_data or d['context'] is not context:
            raise ValueError('prepared_reduction has a different oracle/context')
        if d['F'] is not F:
            raise ValueError('prepared_reduction has a different curve')
        if (len(d['valuations']) != len(valuations)
                or any(a is not b for a, b in zip(d['valuations'], valuations))
                or len(d['branches']) != len(branches)
                or any(not _same_branch(a, b)
                       for a, b in zip(d['branches'], branches))):
            raise ValueError('prepared_reduction has different component/branch inputs')
        M, H = d['field'], d['subgroup']
        if not isinstance(M, FixedFieldResult) or not M.is_certified():
            raise ValueError('prepared_reduction requires a certified field')
        if M.subgroup() is not H or H.context() is not context:
            raise ValueError('prepared_reduction has different subgroup provenance')
        N, vM = M.number_field(), M.valuation()
        if (vM.domain() is not N or vM.restriction(K0) != vK
                or M.degree()/K.degree() != H.index()):
            raise ValueError('prepared_reduction has an incompatible field/place')
        cs, bs = tuple(d['components']), tuple(d['lifted_branches'])
        if not cs or any(not isinstance(C, ComponentResidueField) for C in cs):
            raise ValueError('prepared_reduction requires normalized components')
        E = cs[0].valuation_extension().domain()
        if len({C.valuation_extension().valuation() for C in cs}) != len(cs):
            raise ValueError('prepared_reduction has duplicate components')
        degrees = {v: 0 for v in valuations}
        for C in cs:
            w = C.valuation_extension()
            v = w.source_valuation()
            if (not any(v is original for original in valuations)
                    or w.domain() is not E or E.constant_base_field() is not N
                    or w.field_model() is not M or w.restriction(N) is not vM):
                raise ValueError('prepared_reduction has incompatible components/place')
            evidence = w.restriction_certificate()
            fibre = evidence.get('source_fibre', ())
            signatures = evidence.get('signatures', ())
            index = evidence.get('index', -1)
            family = evidence.get('family', ())
            if (not 0 <= index < len(fibre) or fibre[index] != v
                    or len(signatures) != len(fibre)
                    or len(set(signatures)) != len(signatures)
                    or signatures[index] != tuple(v(h) for h in family)):
                raise ValueError('prepared_reduction has invalid restriction evidence')
            for S in (F, N):
                inclusion = w.embedding(S)
                canonical = E.coerce_map_from(S)
                generators = list(S.gens())
                if S is F:
                    generators += [F(g) for T in (F.base_field(), K0)
                                   for g in T.gens()]
                if (inclusion.domain() is not S or inclusion.codomain() is not E
                        or canonical is None
                        or any(inclusion(g) != canonical(g) for g in generators)):
                    raise ValueError('prepared_reduction has incompatible embeddings')
                # Inspect retained residue maps; never construct a missing one.
                if S not in C._restrictions:
                    raise ValueError('prepared_reduction lacks retained residue maps')
                i, to_D, from_D = C._restrictions[S]
                source = w.restriction(S)
                raw = source.residue_field()
                if (i.codomain() is not C.function_field()
                        or not _has_map_parents(to_D, raw, i.domain())
                        or not _has_map_parents(from_D, i.domain(), raw)
                        or any(to_D(from_D(g)) != g
                               or i(g) != C.reduce(inclusion(C._repair.run(
                                   lambda: source.lift(from_D(g)))))
                               for g in _generators(i.domain()))):
                    raise ValueError('prepared_reduction has incompatible residue maps')
            if signatures[index] != tuple(w(w.embedding(F)(h)) for h in family):
                raise ValueError('prepared_reduction has invalid restriction evidence')
            degrees[v] += w.ramification_index()*w.residue_degree()
        if any(degree != H.index() for degree in degrees.values()):
            raise ValueError('prepared_reduction has incomplete component data')
        if (any(not isinstance(b, LiftedBranch)
                or not any(b.component() is C for C in cs)
                or not any(_same_branch(b.source_branch(), source)
                           for source in branches)
                or b.valuation().domain() is not b.component().function_field()
                for b in bs)
                or any(not any(_same_branch(b.source_branch(), source)
                               for b in bs) for source in branches)):
            raise ValueError('prepared_reduction has incompatible lifted branches')
        if len({(b.component().valuation_extension().valuation(), b.place())
                for b in bs}) != len(bs):
            raise ValueError('prepared_reduction has duplicate lifted branches')
        prepared_key = _reduction_key(H)
        prepared = M, cs, bs

    def reduction(H):
        nonlocal prepared_reused
        key = _reduction_key(H)
        query = len(queries) + 1
        reuse = ('cached' if key in reductions else
                 'prepared' if key == prepared_key else 'new')
        _logger.info('query %s: index=%s residue_degree=%s reuse=%s',
                     query, H.index(), H.residue_degree(), reuse)
        if key not in reductions:
            if key == prepared_key:
                reductions[key] = prepared
                prepared_reused = True
            else:
                start = perf_counter()
                M = galois_data.fixed_field(H, verification=verification)
                if verification == 'full' and not M.is_certified():
                    raise ArithmeticError('the oracle returned an uncertified field')
                _logger.info('query %s: fixed field %.3fs',
                             query, perf_counter()-start)
                start = perf_counter()
                cs = base_change_components(valuations, M, fallback=fallback)
                _logger.info('query %s: components %.3fs (%s components)',
                             query, perf_counter()-start, len(cs))
                start = perf_counter()
                bs = lift_outgoing_branches(branches, cs)
                _logger.info('query %s: branches %.3fs (%s branches)',
                             query, perf_counter()-start, len(bs))
                reductions[key] = M, cs, bs
        M, cs, bs = reductions[key]
        queries.append((H, M))
        return cs, bs

    def graph_degrees(cs, bs):
        start = perf_counter()
        degrees = reduction_degrees(cs, bs)
        _logger.info('query %s: reduction degrees %.3fs',
                     len(queries), perf_counter()-start)
        return degrees

    def genera(cs):
        start = perf_counter()
        result = [(C.field_of_constants_degree(), C.genus()) for C in cs]
        _logger.info('query %s: constants and genera %.3fs',
                     len(queries), perf_counter()-start)
        return result

    def frobenius_reduction(r, h):
        cs, bs = reduction(context.frobenius_subgroup(r, h))
        if cs[0].constant_base_field().cardinality() != q**r:
            raise ArithmeticError('incorrect residue degree for Frobenius query')
        return cs, bs

    def frobenius_one(r, h):
        cs, _ = frobenius_reduction(r, h)
        components = genera(cs)
        start = perf_counter()
        points = normalized_fibre_counts(cs, 1)[1]
        _logger.info('query %s: point count %.3fs',
                     len(queries), perf_counter()-start)
        return components, points

    W0 = weight_zero_representation(
        context,
        lambda J: graph_degrees(*reduction(context.inertia_fixed_subgroup(J))),
        lambda r, h: graph_degrees(*frobenius_reduction(r, h)),
        invariant_orientation=True, root_choice=root_choice)
    W1 = weight_one_representation(
        context, q,
        lambda J: genera(reduction(context.inertia_fixed_subgroup(J))[0]),
        frobenius_one, root_choice=root_choice)
    fields = tuple(M for M, _, _ in reductions.values())
    status = 'full' if all(M.is_certified() for M in fields) else 'candidate'
    return (WeilDeligneRepresentation(K, [(W1, 1), (W0, 2)]),
            dict(context=context, fields=fields, queries=tuple(queries),
                 verification=status,
                 prepared_reduction_reused=prepared_reused))


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _reduction_key(H):
    """Read the exact subgroup key within the coordinator's fixed context."""
    Q = H.quotient()
    return Q.modulus(), frozenset((Q.image(h), Q.degree(h))
                                  for h in H.subgroup())


def _same_branch(a, b):
    """Compare retained branch inputs, preserving their valuation objects."""
    if isinstance(a, LiftedBranch) or isinstance(b, LiftedBranch):
        return a is b
    return len(a) == len(b) == 2 and all(x is y for x, y in zip(a, b))


def _has_map_parents(mapping, domain, codomain):
    """Check declared map parents, including a field used as identity."""
    if isinstance(mapping, Parent):
        return mapping is domain is codomain
    if not hasattr(mapping, 'domain') and not hasattr(mapping, 'codomain'):
        return callable(mapping)
    return (callable(mapping)
            and callable(getattr(mapping, 'domain', None))
            and callable(getattr(mapping, 'codomain', None))
            and mapping.domain() is domain and mapping.codomain() is codomain)
