r"""Local Galois actions and exact residue factorizations
=====================================================

Let `K=\mathbb{Q}_p` and `L/K` be a finite Galois extension. An open subgroup
`H` of `G=\operatorname{Gal}(L^{\mathrm{nr}}/K)` determines the field
`M=(L^{\mathrm{nr}})^H`. Put `J=H\cap I`, and choose a degree-`r`
generator `g` modulo `J`. Setting `F=L^J`, `s=\operatorname{ord}(g|_F)`
and `E=FK_{rs}`, the field `M` is the fixed field of the automorphism
of `E` combining `g|_F` with arithmetic Frobenius to the power `r`.
The two actions must agree on the common unramified field.

The lower ramification groups of `L/K` are determined by the original
action on a uniformizer `\pi`. For nonidentity `h\in I`, the depth
`i_G(h)=v_L(h(\pi)-\pi)`, normalized by `v_L(\pi)=1`, determines
`G_j={1}\cup\{h:i_G(h)>=j+1\}`. Actual subgroups, not just their
orders, are needed for conductors of individual characters.

Exact fixed-field certification
-------------------------------

An exact number-field model and chosen place do not by themselves
identify a prescribed fixed field. A useful sufficient criterion is the
following form of Hensel's lemma. Let `E/K` be an exact finite extension,
`\sigma` a specified `K`-automorphism of order `s`, and `P` a monic
integral polynomial, irreducible over `K`, of degree `[E:K]/s`. For
integral `z\in E`, put `d=v(P'(z))<\infty`. If

.. MATH::

    v(P(z))>2d,\qquad v(\sigma(z)-z)>d,

then the unique root `\theta` in `v(\theta-z)>d` is fixed by `\sigma`.
Indeed, `\sigma` preserves the ball and sends roots to roots. The degree
condition gives `K(\theta)=E^{\langle\sigma\rangle}`. Local
irreducibility also gives a unique place of the exported global model
with the required local degree.

For a subgroup `T`, impose the same invariance inequality for each
generator and require `\deg(P)=[E:K]/|T|`. This certifies `E^T` without
assuming that `T` is cyclic or that the extension is tame.

To apply this to approximations `A,D,B` of `P(z),P'(z),\sigma(z)-z`,
proved error bounds `N_A,N_D,N_B` must satisfy

.. MATH::

    d=v(D)<N_D,\qquad \min(v(A),N_A)>2d,\qquad
    \min(v(B),N_B)>d.

The bounds concern the same exact field, action and valuation
normalization. Reported numerical precision or approximate invariance
alone does not supply them. For a totally ramified power basis
`x=\sum_{i=0}^{e-1}x_i\pi^i`, the distinct valuation classes give
`v_L(x)=\min_i(e v_W(x_i)+i)`. Thus an error of valuation at least `N`
gives coefficient bounds `\lceil(N-i)/e\rceil`; basis rescaling and
basis errors must also enter a restriction calculation.

IMPLEMENTATION:

``LocalGaloisData`` retains one Magma splitting field and its labelled
root action in the private ``_LocalGaloisBackend``. Subgroup traces give
fields inside `L`; otherwise compatible cyclic descent gives candidate
models. The norm of a uniformizer generates `L^J` over its unramified
part, retaining the embedding needed to restrict the original action.
Exact Sage valuation checks establish degree and ramification data.
Full verification certifies unramified queries by uniqueness. For ramified
queries, it exports rational coordinate centers in `LK_d`, where `d=f(L/K)`
for fields inside `L`, and `d=rs` for descent. Exact Sage valuations check
an unramified/Eisenstein presentation, isolate the original labelled roots,
and prove the proposed generator actions by Hensel's lemma. It also
embeds the unchanged exact lift of `L` and checks transport of its labelled
roots, keeping the identifications consistent across queries. These actions
generate the prescribed group, whose order equals the ambient local
degree. The root labels and arithmetic residue action therefore identify
the whole group. The subgroup criterion then certifies the exported field.
This check uses exact evaluations at exported centers, independently of
the numerical invariant search and its intermediate coordinate solves.

The certificate requires an unramified power basis and an Eisenstein
power basis over it, with enough accuracy to establish all strict
inequalities. An unsupported presentation or an inconclusive bound raises
an exception; a new higher-precision context may be needed. Explicit
candidate mode skips this certificate and retains conditional attribution.

The lower filtration uses the same ``FldPad`` field and action, without
constructing fixed fields or another Galois group. The field must be
totally ramified over its maximal unramified coefficient field. Every
nonidentity uniformizer difference must be nonzero at the available
absolute precision. The different identity and group conditions are
checked. A failure requires a fresh higher-precision context; published
labels are never silently replaced. These checks rely on Magma's native
local arithmetic, independently of certification of descended fields.

The public descent and precision routines provide explicit, restricted
certificates and diagnostics. The quadratic routines use exact
Eisenstein identities for odd `p`. The intermediate and common-unramified
routines retain embeddings in the specified towers. The restriction,
quartic Hensel and cubic Hensel routines establish exact input balls and
propagate errors through coordinate conversion and repeated action.
Their certificates apply only to their stated fields and automorphisms;
they are not a general ramified certification service.

For a fixed exact substitution, ``TowerEvaluation`` retains checked
generator values and shared powers. ``HenselRootIsolation`` retains the
integrality checks and derivative of a fixed polynomial. These local
preparations remove repeated arithmetic while preserving every centre,
root-separation, action and subgroup-invariance obligation. Neither
object retains a certificate or substitutes numerical precision labels
for exact bounds.

``factor_residual_polynomial`` is a separate exact characteristic-`p`
operation. It transports a finite-field function-field tower, with its
explicit generator images, to a model over its full constants. Sage
checks inverse coordinate maps and the returned product; irreducibility
relies on Magma's exact factorization. Full constants are necessary for
reliable factorization in the supported Magma implementation. This
operation uses no finite-precision local data.

Magma is initialized only when one of these operations is requested.
Magma objects remain private; outputs are Sage fields, subgroups or
reports. There is no MCLF runtime dependency.

EXAMPLES:

For `L=\mathbb{Q}_5(\sqrt{5})`, twisting by the unramified quadratic extension
gives the fixed field `\mathbb{Q}_5(\sqrt{10})`. Exact identities certify this
particular descent::

    sage: from wd_representations_of_curves.backends.magma import quadratic_descent_experiment
    sage: result = quadratic_descent_experiment(5, 5, 2)  # optional - magma
    sage: result['polynomial'], result['certified']  # optional - magma
    (x^2 - 10, True)

"""

from copy import copy
from time import perf_counter

from sage.all import (
    CyclicPermutationGroup, GF, NumberField, PolynomialRing, QQ, infinity,
)

from ..galois_data import GaloisContext, OpenGaloisSubgroup

from ..artin_rep import _integer, _require_exact


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def factor_residual_polynomial(polynomial, *, statistics=None):
    r"""Factor over an exact finite-characteristic tower using optional Magma.

    INPUT:

    - ``polynomial`` -- nonzero univariate polynomial over an exact finite
      field or one-variable function-field tower in positive characteristic;
    - ``statistics`` -- list receiving a report of the computation
      (default ``None``).

    OUTPUT: a complete Sage factorization in the original polynomial ring.
    Unsupported presentations or unavailable Magma raise an exception.

    ALGORITHM: transport to Sage's simple separable model and construct
    its characteristic-p tower in a private Magma session. Express it
    over its full exact constant field, retaining the inverse map.
    Export coefficients recursively,
    verify their round trips, call exact ``Factorization``, and import its
    factors and unit by coordinates. Verify the full product and degree
    in Sage. Irreducibility relies on Magma's documented Factorization
    contract for rational and algebraic function fields, including
    inseparable cases; product checks alone do not establish it.

    No finite-precision data or implicit Magma invocation is used. The
    caller must explicitly pass this function to the Sage service.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     factor_residual_polynomial)
        sage: K.<t> = FunctionField(GF(3))
        sage: P.<b> = K[]
        sage: L.<a> = K.extension(b^2-(t^3-t))
        sage: R.<z> = L[]
        sage: f = L.gen()*(z-L.gen())^2*(z-L(t))
        sage: factor_residual_polynomial(f).prod() == f  # optional - magma
        True

    ASSUMPTIONS AND PROOF STATUS:

    Coefficient fields and their maps are exact. The defining equations
    describe fields; simple/separable and full-constant changes preserve
    their isomorphism classes. Magma's exact factorization algorithm
    supplies irreducibility; the exported product and degree checks verify
    coordinate transport only. This operation asserts no local-field or
    fixed-field certificate.
    """
    from sage.interfaces.magma import Magma
    from sage.structure.factorization import Factorization
    from ..residual_factorization import (
        _check_factorization, _check_maps, _generators,
    )
    from sage.categories.function_fields import FunctionFields
    from sage.rings.function_field.function_field_rational import RationalFunctionField

    C = polynomial.base_ring()
    if not polynomial or not C.is_exact() or C.characteristic() <= 0:
        raise ValueError('require a nonzero polynomial over an exact residue field')
    report = {}
    if statistics is not None:
        statistics.append(report)
    magma = Magma()
    start = perf_counter()
    try:
        try:
            report['magma_version'] = magma.eval('GetVersion();')
        except (RuntimeError, OSError) as error:
            raise RuntimeError('Magma is unavailable for exact residual factorization') from error
        report['startup_seconds'] = perf_counter()-start
        start = perf_counter()
        if C in FunctionFields() and not isinstance(C, RationalFunctionField):
            N, inverse, forward = C.separable_model()
            _check_maps(C, N, forward, inverse)
        else:
            N, forward, inverse = C, C, C
        report['model_seconds'] = perf_counter()-start
        report['model'] = str(N)
        start = perf_counter()
        tower = _ResidueTowerMap(magma, N)
        R = polynomial.parent()
        for c in _generators(C) + polynomial.list():
            if inverse(tower.decode(tower.encode(forward(c)))) != c:
                raise ArithmeticError('Magma coefficient round trip failed')
        Q = magma(tower.polynomial([forward(c) for c in polynomial.list()]))
        report['export_seconds'] = perf_counter()-start
        start = perf_counter()
        constant_map = None
        if tower.kind == 'algebraic':
            # Factoring over an undeclared constant extension can give a
            # wrong multiplicity in Magma 2.29-3. Use the exact constants.
            constants = tower.field.ExactConstantField()
            full, constant_map = tower.field.ConstantFieldExtension(
                constants, nvals=2)
            report['exact_constant_field'] = str(constants)
            for c in _generators(N):
                encoded = tower.encode(c)
                returned = magma(f'({constant_map.name()}({encoded})) @@ '
                                 f'{constant_map.name()}')
                if tower.decode(returned.name()) != c:
                    raise ArithmeticError('exact-constant-field map is not inverse')
            Q = magma(f'PolynomialRing({full.name()})!'
                      f'[{constant_map.name()}(c):c in Coefficients({Q.name()})]')
        report['constant_model_seconds'] = perf_counter()-start
        start = perf_counter()
        factors, unit = Q.Factorization(nvals=2)
        report['factor_seconds'] = perf_counter()-start
        start = perf_counter()
        result = []
        for i in range(1, int(magma(f'#{factors.name()}'))+1):
            f = magma(f'{factors.name()}[{i}][1]')
            exponent = int(magma(f'{factors.name()}[{i}][2]'))
            degree = int(f.Degree())
            coeffs = [inverse(tower.decode(
                f'(Coefficient({f.name()},{j})) @@ {constant_map.name()}'
                if constant_map is not None else f'Coefficient({f.name()},{j})'))
                      for j in range(degree+1)]
            result.append((R(coeffs), exponent))
        unit_expression = (f'{unit.name()} @@ {constant_map.name()}'
                           if constant_map is not None else unit.name())
        result = Factorization(result, unit=inverse(tower.decode(unit_expression)),
                               sort=False)
        result = _check_factorization(polynomial, result)
        report['import_seconds'] = perf_counter()-start
        return result
    finally:
        magma.quit()


def quadratic_descent_experiment(p, a, u, *, initial_precision=60,
                                 maximum_precision=480):
    r"""Test cyclic unramified descent for a ramified quadratic extension.

    INPUT:

    - ``p`` -- odd prime.
    - ``a`` -- exact rational number with `v_p(a)=1`.
    - ``u`` -- exact rational unit with nonsquare residue modulo `p`.
    - ``initial_precision`` -- exact integer, default 60; initial base-field
      working precision (positive, and at least 2 for nonquadratic descent).
    - ``maximum_precision`` -- exact integer, default 480; maximum working
      precision, at least ``initial_precision``. Failed attempts double
      precision up to this bound.

    OUTPUT:

    A dictionary containing the exact ``polynomial``, ``number_field``
    and ``valuation`` of `\mathbb Q(\sqrt{au})` at `p`, ``certified=True``,
    the precise ``certificate`` statement, Magma version, successful
    precision, all attempts and per-stage timings. A failed computation
    returns no field and raises ``ArithmeticError`` after precision
    exhaustion. An unavailable Magma raises ``RuntimeError``.

    ALGORITHM:

    Compute the quadratic Galois action once. Construct `K_2` using
    `b^2=u` and `E=K_2[\alpha]`, retaining the embedding of the original
    root `\sqrt a` into `E`. Restrict the nontrivial original automorphism
    and combine it with arithmetic Frobenius on `K_2`. Compare a trace
    search on an absolute basis with the explicit uniformizer trace
    `Tr(b\alpha/2)`. The exact output polynomial is obtained from the
    identity `\theta^2=au`, not by treating approximate coefficients as
    exact. Certify its local isomorphism with both computed minimal
    polynomials using Magma's ``IsIsomorphic`` predicate. Independently
    test the enlarged-Galois-group route.

    The invariant identities and Eisenstein argument above identify this
    specific fixed field. Weak-zero tests check numerical compatibility
    only; they are not the certificate. The general precision-equivariance
    argument for other descent data remains a review question.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     quadratic_descent_experiment)
        sage: result = quadratic_descent_experiment(7, 7, 3)  # optional - magma, long time
        sage: result['polynomial']  # optional - magma, long time
        x^2 - 21

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    The simultaneous sign change fixes `b\alpha`; its square is `au`.
    Since `v_p(au)=1`, the displayed quadratic equation is Eisenstein
    and its degree equals the subgroup index. This identifies this fixed
    field by exact identities, independently of numerical invariant tests.
    """
    p = _integer(p, 'residue characteristic')
    if p == 2 or not p.is_prime():
        raise ValueError('the experiment requires an odd prime')
    _require_exact(a, 'a')
    _require_exact(u, 'u')
    a, u = QQ(a), QQ(u)
    if a.valuation(p) != 1:
        raise ValueError('a must have p-adic valuation one')
    if u.valuation(p) != 0 or GF(p)(u).is_square():
        raise ValueError('u must be a unit with nonsquare residue')
    precision = _integer(initial_precision, 'initial precision')
    maximum = _integer(maximum_precision, 'maximum precision')
    if precision <= 0 or maximum < precision:
        raise ValueError('require 0 < initial_precision <= maximum_precision')
    x = PolynomialRing(QQ, 'x').gen()
    polynomial = x**2 - a*u
    start = perf_counter()
    field = NumberField(polynomial, 'theta')
    places = QQ.valuation(p).extensions(field)
    if len(places) != 1:
        raise ArithmeticError(
            'the exact output must have a unique p-adic place')
    exact_seconds = perf_counter() - start

    # A private session avoids overwriting another calculation's local objects.
    from sage.interfaces.magma import Magma
    magma = Magma()
    attempts = []
    try:
        try:
            version = magma.eval('GetVersion();')
        except (RuntimeError, OSError) as err:
            raise RuntimeError(
                'Magma is unavailable for the descent experiment') from err
        while True:
            timings = {'exact_model': exact_seconds}
            try:
                report = _quadratic_attempt(magma, p, a, u, precision, timings)
            except (RuntimeError, ArithmeticError) as err:
                attempts.append({'precision': precision, 'timings': timings,
                                 'error': str(err)})
                if precision >= maximum:
                    raise ArithmeticError(
                        f'quadratic descent exhausted precision {maximum}: {err}'
                    ) from err
                precision = min(2*precision, maximum)
                continue
            attempts.append({'precision': precision, 'timings': timings})
            report.update(polynomial=polynomial, number_field=field,
                          valuation=places[0], certified=True,
                          certificate='Exact quadratic invariant identity and '
                          'Eisenstein degree; Magma IsIsomorphic comparison '
                          'of both source minimal polynomials with the exact '
                          'exported polynomial', magma_version=version,
                          precision=precision, attempts=tuple(attempts),
                          timings=timings)
            return report
    finally:
        magma.quit()


def intermediate_descent_experiment(p=7, twist=1, *, initial_precision=60,
                                    maximum_precision=480):
    r"""Descend a proper intermediate field in two tame cyclic examples.

    Let `K=\mathbb Q_p`, `n=p-1`, `m=n/2`, and
    `L=K(\ell)` with `\ell^n=p`. Only `p=7,5` is supported. Label the
    generator `\tau` of `I=\mathrm{Gal}(L/K)` by the residue of
    `\tau(\ell)/\ell`: this is `c=3` for `p=7`, and `c=2` for `p=5`.
    Put `J=\langle\tau^m\rangle` and
    `H=\overline{\langle J,(\tau^k,1)\rangle}` in
    `I\times\widehat{\mathbb Z}`, where `k` is ``twist``.

    INPUT:

    - ``p`` -- integer 7 (default) or 5, the residue characteristic.
    - ``twist`` -- integer 1 (default) or 2 for `p=7`, and 1 for `p=5`.
    - ``initial_precision`` -- exact integer, default 60; initial base-field
      working precision (positive, and at least 2 for nonquadratic descent).
    - ``maximum_precision`` -- exact integer, default 480; maximum working
      precision, at least ``initial_precision``. Failed attempts double
      precision up to this bound.

    OUTPUT:

    An experimental dictionary with the specified ``open_subgroup``, its
    ``context``, the chosen ``degree_one_image``, exact ``polynomial``,
    ``number_field`` and chosen ``valuation``, and a ``certificate``.
    The ``action_data`` records the residue labels and original root
    permutations. ``intermediate_polynomial`` describes the internally
    embedded field; the internal coordinate maps live for the duration
    of the computation and are not exported as abstract field maps.
    Timings, precision attempts and Magma version are also returned.
    Failure raises ``ArithmeticError`` with an ``attempts`` attribute and
    without returning a field;
    unavailable Magma raises ``RuntimeError``.

    ALGORITHM:

    Compute the original Galois action and identify `\tau` by its residue
    label. Construct `a=\operatorname{Tr}_J(\ell^2)/2` inside `L`,
    obtain its minimal polynomial and retain the embedding `F\to L`
    sending the generator to `a`. Restrict the original action using
    coordinates in `1,a,\ldots,a^{m-1}`. Combine it with arithmetic
    Frobenius on `U=K(b)`, `b^m=2`, in `E=FU`.

    Search the monomial basis by cyclic averaging, using exact residue
    weights to distinguish zero traces. The first primitive invariant is
    `\theta=ab^k`, with `\theta^m=p2^k`. Its polynomial is Eisenstein.
    The prime-to-`p` roots of unity are uniquely identified by their
    residues: the multiplier on `a` has residue `c^{2k}`, while
    arithmetic Frobenius on `b` has residue `2^{(p-1)/m}`. Their product
    on `ab^k` is 1. Thus this exact identity identifies the prescribed
    subgroup's fixed field, not merely its local isomorphism class.
    Here `f(L/K)=1`, so compatibility on the common unramified field
    means that both maps fix `K`. The order is exactly `m` on `U`.

    Approximate compatibility checks and Magma's ``IsIsomorphic`` are
    additional checks, not proofs of those identities. Each failed
    attempt is rebuilt from exact input; residue labels identify the
    same automorphisms even if Magma changes its root enumeration.
    This certificate applies only to these examples, not general descent.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     intermediate_descent_experiment)
        sage: d = intermediate_descent_experiment()  # optional - magma, long time
        sage: d['polynomial']  # optional - magma, long time
        x^3 - 14
        sage: d['open_subgroup'].index()  # optional - magma, long time
        3
        sage: d['open_subgroup'].inertia_subgroup().order()  # optional - magma, long time
        2
        sage: intermediate_descent_experiment(7, 2)['polynomial']  # optional - magma, long time
        x^3 - 28
        sage: intermediate_descent_experiment(5)['polynomial']  # optional - magma, long time
        x^2 - 10

    PROOF STATUS:

    The exact argument, supported coordinates and remaining proof
    obligations are documented at :func:`certify_intermediate_identity`.
    Reported numerical precision alone supplies no certificate.
    """
    p, twist = _integer(p, 'p'), _integer(twist, 'twist')
    if p not in (5, 7) or twist not in range(1, (p-1)//2):
        raise ValueError('require (p, twist) = (7, 1), (7, 2), or (5, 1)')
    precision = _integer(initial_precision, 'initial precision')
    maximum = _integer(maximum_precision, 'maximum precision')
    if precision < 2 or maximum < precision:
        raise ValueError('require 2 <= initial_precision <= maximum_precision')
    n, m = p-1, (p-1)//2
    c = 3 if p == 7 else 2
    group = CyclicPermutationGroup(n)
    tau = group.gen()
    context = GaloisContext(QQ.valuation(p), group, group, group.one())
    quotient = context.finite_quotient(m)
    subgroup = quotient.group().subgroup([
        quotient.element(tau**m, 0), quotient.element(tau**twist, 1)])
    H = OpenGaloisSubgroup(quotient, subgroup)
    J, r, _, s = H.descent_parameters()
    if (J.order(), r, s, H.index()) != (2, 1, m, m):
        raise ArithmeticError('unexpected descent subgroup')
    x = PolynomialRing(QQ, 'x').gen()
    polynomial = x**m - p*2**twist
    from sage.interfaces.magma import Magma
    magma = Magma()
    attempts = []
    try:
        try:
            version = magma.eval('GetVersion();')
        except (RuntimeError, OSError) as err:
            raise RuntimeError('Magma is unavailable for the descent experiment') \
                from err
        while True:
            timings = {}
            try:
                data = _intermediate_attempt(
                    magma, p, twist, c, precision, timings)
                start = perf_counter()
                certify_intermediate_identity(p, twist, c, polynomial, data)
                field = NumberField(polynomial, 'theta')
                places = QQ.valuation(p).extensions(field)
                if len(places) != 1:
                    raise ArithmeticError('expected a unique p-adic place')
                timings['exact_identity_and_model'] = perf_counter() - start
            except (RuntimeError, ArithmeticError) as err:
                attempts.append(dict(precision=precision, timings=timings,
                                     error=str(err)))
                if precision >= maximum:
                    failure = ArithmeticError(
                        f'intermediate descent exhausted precision {maximum}: '
                        f'{err}')
                    failure.attempts = tuple(attempts)
                    raise failure from err
                precision = min(2*precision, maximum)
                continue
            attempts.append(dict(precision=precision, timings=timings))
            return dict(
                context=context, open_subgroup=H, degree_one_image=tau**twist,
                polynomial=polynomial, number_field=field, valuation=places[0],
                intermediate_polynomial=x**m-p, action_data=data,
                certified=True, certificate=(
                    'Exact tame root labels, embedded J-trace, and the '
                    'identity theta^m=p*2^k; Eisenstein degree identifies '
                    'the prescribed H-fixed field. IsIsomorphic is an '
                    'additional comparison only.'),
                magma_version=version, precision=precision,
                attempts=tuple(attempts), timings=timings)
    finally:
        magma.quit()


def common_unramified_descent_experiment(r=1, *, initial_precision=60,
                                        maximum_precision=480):
    r"""Descend over the common unramified quadratic field of a tame example.

    Let `K=\mathbb Q_5`, `L=K(\alpha,b)` with `\alpha^4=5`, `b^2=2`.
    Identify `\mathrm{Gal}(L/K)=\langle\tau\rangle\times\langle\delta\rangle`
    by `\tau(\alpha)/\alpha` having residue 2, `\tau(b)=b`,
    `\delta(\alpha)=\alpha` and `\delta(b)=-b`. The inertia subgroup is
    `\langle\tau\rangle` and `\delta` is arithmetic Frobenius modulo
    inertia. Put `J=\langle\tau^2\rangle` and
    `H=\overline{\langle J,\phi^r\tau\rangle}`, where `\phi|_L=\delta`.

    INPUT:

    - ``r`` -- integer 1 (default) or 2, the full positive Frobenius degree.
    - ``initial_precision`` -- exact integer, default 60; initial base-field
      working precision (positive, and at least 2 for nonquadratic descent).
    - ``maximum_precision`` -- exact integer, default 480; maximum working
      precision, at least ``initial_precision``. Failed attempts double
      precision up to this bound.

    OUTPUT:

    A dictionary with ``context``, ``open_subgroup``, the specified
    ``degree_r_image``, exact ``polynomial``, ``number_field`` and
    ``valuation``, ``action_data``, certificate, timings and attempts.
    The polynomial is discovered by cyclic averaging and candidate
    coefficient lifting, then checked by exact algebra. A failed
    certificate returns no field. Precision exhaustion raises
    ``ArithmeticError`` with an ``attempts`` attribute; unavailable
    Magma raises ``RuntimeError``.

    ALGORITHM:

    Compute the original Galois group from `(T^4-5)(T^2-2)`. Construct
    `a=Tr_J(\alpha^2)/2` inside `L` and retain the coordinate embedding
    of `F=K(b,a)=L^J`. Restrict the original action by linear algebra,
    including its action on the coefficient field `K_2=K(b)`.
    For `r=1`, use `E=F`. For `r=2`, adjoin `c^2=b` to `K_2` and
    form `E=FK_4`. Verify compatibility on `K_2` before combining the
    restricted action with arithmetic Frobenius to the power `r`.

    Average a monomial basis under the resulting involution. Lift the
    computed minimal-polynomial coefficients to centered integers;
    these are only candidates. Repeat the selected monomial average in
    an exact number-field tower and compare its absolute minimal
    polynomial with the lift. Exact tame root labels identify the
    original subgroup action. The identities for the selected invariant,
    and the unramified/Eisenstein tower degrees, certify this fixed
    field. Local-isomorphism tests and direct fixed-field computations
    are independent comparisons, not the subgroup certificate.

    Only these two examples are supported. The Hensel criterion in the
    module introduction is not used as a general finite-precision certificate
    here.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     common_unramified_descent_experiment)
        sage: d = common_unramified_descent_experiment()  # optional - magma, long time
        sage: d['polynomial']  # optional - magma, long time
        x^2 - 10
        sage: d['context'].inertia_subgroup().order()  # optional - magma, long time
        4
        sage: d = common_unramified_descent_experiment(2)  # optional - magma, long time
        sage: d['polynomial']  # optional - magma, long time
        x^4 - 50
        sage: d['open_subgroup'].residue_degree()  # optional - magma, long time
        2

    PROOF STATUS:

    The exact argument, supported coordinates and remaining proof
    obligations are documented at :func:`certify_common_unramified_identity`.
    Reported numerical precision alone supplies no certificate.
    """
    r = _integer(r, 'Frobenius degree')
    if r not in (1, 2):
        raise ValueError('only Frobenius degrees 1 and 2 are supported')
    precision = _integer(initial_precision, 'initial precision')
    maximum = _integer(maximum_precision, 'maximum precision')
    if precision < 2 or maximum < precision:
        raise ValueError('require 2 <= initial_precision <= maximum_precision')
    C4, C2 = CyclicPermutationGroup(4), CyclicPermutationGroup(2)
    group, in4, in2, _, _ = C4.direct_product(C2)
    tau, delta = in4(C4.gen()), in2(C2.gen())
    inertia = group.subgroup([tau])
    context = GaloisContext(QQ.valuation(5), group, inertia, delta)
    Q = context.finite_quotient(2*r)
    g = delta**r * tau
    H = OpenGaloisSubgroup(Q, Q.group().subgroup([
        Q.element(tau**2, 0), Q.element(g, r)]))
    J, degree, _, s = H.descent_parameters()
    if (J.order(), degree, s, H.index()) != (2, r, 2, 2*r):
        raise ArithmeticError('unexpected common-unramified descent subgroup')
    from sage.interfaces.magma import Magma
    magma = Magma()
    attempts = []
    try:
        try:
            version = magma.eval('GetVersion();')
        except (RuntimeError, OSError) as err:
            raise RuntimeError('Magma is unavailable for the descent experiment') \
                from err
        while True:
            timings = {}
            try:
                data = _common_unramified_attempt(magma, r, precision, timings)
                polynomial = PolynomialRing(QQ, 'x')(data['lifted_coefficients'])
                start = perf_counter()
                certify_common_unramified_identity(r, polynomial, data)
                field = NumberField(polynomial, 'theta')
                places = QQ.valuation(5).extensions(field)
                if len(places) != 1:
                    raise ArithmeticError('expected one place above 5')
                timings['exact_certification'] = perf_counter() - start
            except (RuntimeError, ArithmeticError) as err:
                attempts.append(dict(precision=precision, timings=timings,
                                     error=str(err)))
                if precision >= maximum:
                    failure = ArithmeticError(
                        f'common-unramified descent exhausted precision '
                        f'{maximum}: {err}')
                    failure.attempts = tuple(attempts)
                    raise failure from err
                precision = min(2*precision, maximum)
                continue
            attempts.append(dict(precision=precision, timings=timings))
            return dict(
                context=context, open_subgroup=H, degree_r_image=g,
                polynomial=polynomial, number_field=field, valuation=places[0],
                action_data=data, certified=True,
                certificate='Exact original root labels and compatible '
                'actions on K_2; exact cyclic average in a number-field '
                'tower and unramified/Eisenstein degree identify the '
                'prescribed H-fixed field. Numerical Hensel certification '
                'is not claimed.',
                precision=precision, attempts=tuple(attempts), timings=timings,
                magma_version=version)
    finally:
        magma.quit()


def hensel_precision_diagnostics(precision=20):
    r"""Inspect Hensel residuals for the common-unramified quartic example.

    Let `E=\mathbb Q_5(c,a)`, where `c^4=2` and `a^2=5`. The prescribed
    involution sends `c,a` to `-c,-a`; its fixed field is generated by
    `ac`, with polynomial `P=T^4-50`. This function investigates the
    approximate invariant obtained by restricting the original Galois
    action and averaging in ``common_unramified_descent_experiment``.

    INPUT:

    - ``precision`` -- exact integer at least 2; base-field working
      precision, default 20. Each call starts a fresh computation.

    OUTPUT:

    A diagnostic dictionary, always with ``certified=False``. Each case
    records ``residual``, ``derivative`` and ``invariance`` metadata and
    three ``numerical_conditions``: resolved derivative, first Hensel
    inequality, second Hensel inequality. Valuations and absolute and
    relative precisions are divided by the absolute ramification index,
    so all use `v(5)=1`. ``weakly_zero`` never asserts exact vanishing.
    The records describe Magma's output balls, not proved error bounds
    for the intended exact quantities. ``probes`` records division,
    restriction, coercion, trace and minimal-polynomial precision.

    ``reference_polynomial`` and ``reference_certified`` concern only
    the existing independent exact algebraic certificate. No field is
    returned by this diagnostic. A failed construction or reference
    check raises an exception; there is no automatic precision retry.

    ALGORITHM:

    Reuse the `r=2` descent in a private Magma session and check its exact
    reference certificate. Omit the independent local-isomorphism
    comparisons, whose precision needs are unrelated to these residuals.
    Evaluate `P(z),P'(z),\sigma(z)-z` in the live
    tower. Repeat with `P+1`, the involution fixing `c` and negating `a`,
    and the identity map. The identity illustrates that inequalities
    alone do not identify the prescribed action or its order. Add
    explicit error terms to test insufficient precision and strictness.
    Finally inspect the original restriction solve and repeat it after
    multiplying the second basis vector by `5^3`.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     hensel_precision_diagnostics)
        sage: d = hensel_precision_diagnostics(12)  # optional - magma, long time
        sage: d['reference_polynomial']  # optional - magma, long time
        x^4 - 50
        sage: d['cases']['original']['numerical_conditions']  # optional - magma, long time
        (True, True, True)
        sage: d['reference_certified'], d['certified']  # optional - magma, long time
        (True, False)

    PROOF STATUS:

    This is a diagnostic of numerical precision, not an exact error
    certificate. The independent identity check is documented at
    :func:`certify_common_unramified_identity`; the stricter exact-input
    construction is :func:`certify_hensel_representatives`.
    """
    precision = _integer(precision, 'precision')
    if precision < 2:
        raise ValueError('require precision >= 2')
    from sage.interfaces.magma import Magma
    magma = Magma()
    timings = {}
    try:
        try:
            version = magma.eval('GetVersion();')
        except (RuntimeError, OSError) as err:
            raise RuntimeError('Magma is unavailable for precision diagnostics') \
                from err
        data = _common_unramified_attempt(
            magma, 2, precision, timings, comparisons=False)
        polynomial = PolynomialRing(QQ, 'x')(data['lifted_coefficients'])
        certify_common_unramified_identity(2, polynomial, data)
        start = perf_counter()
        cases, probes = _hensel_precision_observations(magma)
        timings['precision_diagnostics'] = perf_counter() - start
        return dict(
            certified=False, reference_certified=True,
            reference_polynomial=polynomial, precision=precision,
            cases=cases, probes=probes, action_data=data,
            missing_guarantee='Certified input and transport errors relative '
            'to the prescribed exact field and automorphism.',
            timings=timings, magma_version=version)
    finally:
        magma.quit()


def restriction_precision_experiment(precision=12, *, basis_scale=0):
    r"""Certify coordinate errors for the original tame restriction.

    Let `W/\mathbb Q_5` be unramified quadratic and let
    `L=W(\alpha)`, `\alpha^4=5`. The inertia element `g` is specified
    by the residue 2 of `g(\alpha)/\alpha`. Put `a=\alpha^2` and
    `F=W(a)`. We bound the coordinates of `g(a)` in
    `(1,5^k a)`, using the original numerical restriction calculation.

    INPUT:

    - ``precision`` -- exact integer at least 2, default 12.
    - ``basis_scale`` -- nonnegative exact integer `k`, default 0.

    OUTPUT:

    A report with certified input bounds, ``coordinate_bounds`` in
    `v_W(5)=1` units, exact reference errors, and a bound for the
    transported generator image in `v(5)=1` units. ``certified=True``
    means only that this restriction and generator transport are
    certified. ``hensel_certified=False`` explicitly excludes a new
    fixed-field certificate. Reported Magma precisions are separate.
    Failed root isolation, action identification, presentation checks,
    or insufficient certified input precision raise ``ArithmeticError``.
    Magma construction errors propagate; unavailable Magma raises
    ``RuntimeError``. No automatic retry is performed.

    ALGORITHM:

    Export rational coordinate representatives from the original `r=2`
    experiment. Construct their exact number-field tower, requiring an
    inertial quadratic polynomial and the quartic polynomial `T^4-5`.
    Exact valuations of root residuals isolate the original roots and
    their images. Residues identify `g` without using `g(a)=-a` to
    derive a bound. Comparing the computed trace and image with squares
    of these root representatives gives certified input errors.

    Evaluate the full restriction residual exactly, including the two
    unused coordinates. Combine its valuation with the input and basis
    errors. Distinct valuation classes give the coordinate bounds;
    scaling the second basis vector subtracts `k` from its bound.
    Independently compare with `(0,-5^{-k})` only after deriving the
    bounds. Finally check the transported representative in an exact
    unramified quadratic extension of `F`. The numerical Frobenius
    on its coefficient field is outside this certificate.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     restriction_precision_experiment)
        sage: d = restriction_precision_experiment(12)  # optional - magma, long time
        sage: all(x >= y for x, y in zip(  # optional - magma, long time
        ....:     d['coordinate_bounds'], (12, 11)))
        True
        sage: d['certified'], d['hensel_certified']  # optional - magma, long time
        (True, False)
        sage: d['transported_bound'] >= 11  # optional - magma, long time
        True

    PROOF STATUS:

    The exact argument, supported coordinates and remaining proof
    obligations are documented at :func:`certify_restriction_representatives`.
    Reported numerical precision alone supplies no certificate.
    """
    precision = _integer(precision, 'precision')
    scale = _integer(basis_scale, 'basis scale')
    if precision < 2 or scale < 0:
        raise ValueError('require precision >= 2 and basis_scale >= 0')
    from sage.interfaces.magma import Magma
    magma = Magma()
    timings = {}
    try:
        try:
            version = magma.eval('GetVersion();')
        except (RuntimeError, OSError) as err:
            raise RuntimeError('Magma is unavailable for restriction precision') \
                from err
        _common_unramified_attempt(
            magma, 2, precision, timings, comparisons=False)
        data = _restriction_representatives(magma, scale)
        start = perf_counter()
        report = certify_restriction_representatives(data, scale)
        timings['restriction_certificate'] = perf_counter()-start
        report.update(precision=precision, basis_scale=scale,
                      reported=data['reported'], timings=timings,
                      magma_version=version)
        return report
    finally:
        magma.quit()


def hensel_fixed_field_experiment(precision=12):
    r"""Certify the quartic fixed field by a nearby invariant root.

    Let `E=\mathbb Q_5(a,c)`, with `a^2=5`, `c^4=2`, and let
    `\sigma(a)=-a`, `\sigma(c)=-c`. Its restriction to `K_4` is
    arithmetic Frobenius squared. We certify the numerical cyclic
    average for this action using the Hensel criterion in the module
    introduction.

    INPUT:

    - ``precision`` -- exact integer at least 2, default 12; the working
      precision of a fresh Magma computation, not a certified error bound.

    OUTPUT:

    A report with separate restriction, Frobenius, action and Hensel
    certification flags. All new bounds use `v(5)=1`. On success it
    includes an exact number field, its chosen valuation, the ambient
    exact tower and valuation, and the inequalities identifying its
    completion with the prescribed fixed field. On a certificate failure
    it retains completed stages and explains the missing condition in
    ``remaining``; it returns no fixed field. Construction errors propagate,
    and unavailable Magma raises ``RuntimeError``. There is no retry.

    ALGORITHM:

    Reuse the certified restriction and transport. Isolate roots of
    `T^4-2` around exported representatives of `c` and its numerical
    Frobenius image. Their residues identify the 25-power action, including
    agreement on `b=c^2`. Propagate both generator bounds through the
    polynomial coordinates of the actual computed average. Exact
    discrepancies account for every exported multiplication, averaging,
    substitution and polynomial evaluation. The two strict Hensel
    inequalities, exact action of order two, and independent local degree
    four identify the fixed field. No reported precision is a premise.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     hensel_fixed_field_experiment)
        sage: d = hensel_fixed_field_experiment(12)  # optional - magma, long time
        sage: d['hensel_certified'], d['polynomial']  # optional - magma, long time
        (True, t^4 - 50)
        sage: d['hensel_conditions']  # optional - magma, long time
        (True, True, True)
        sage: d['derivative_valuation']  # optional - magma, long time
        3/2

    PROOF STATUS:

    The exact argument, supported coordinates and remaining proof
    obligations are documented at :func:`certify_hensel_representatives`.
    Reported numerical precision alone supplies no certificate.
    """
    precision = _integer(precision, 'precision')
    if precision < 2:
        raise ValueError('require precision >= 2')
    from sage.interfaces.magma import Magma
    magma = Magma()
    timings = {}
    start_total = perf_counter()
    try:
        try:
            version = magma.eval('GetVersion();')
        except (RuntimeError, OSError) as err:
            raise RuntimeError('Magma is unavailable for Hensel certification') \
                from err
        original = _common_unramified_attempt(
            magma, 2, precision, timings, comparisons=False)
        start = perf_counter()
        data = _restriction_representatives(magma, 0)
        restriction = certify_restriction_representatives(data, 0)
        timings['restriction_and_transport_certificate'] = perf_counter()-start
        start = perf_counter()
        data.update(_hensel_representatives(magma))
        data['polynomial'] = original['lifted_coefficients']
        timings['hensel_representatives'] = perf_counter()-start
        report = certify_hensel_representatives(data, restriction, timings)
        if report['hensel_certified']:
            start = perf_counter()
            certify_common_unramified_identity(
                2, report['polynomial'], original)
            report['reference_certified'] = True
            timings['independent_exact_certificate'] = perf_counter()-start
        timings['complete_experiment'] = perf_counter()-start_total
        report.update(precision=precision, timings=timings,
                      magma_version=version, original_action_data=original)
        return report
    finally:
        magma.quit()


def cubic_hensel_experiment(precision=12, *, twist=1):
    r"""Certify a cubic fixed field by numerical cyclic descent of order three.

    Let `L=\mathbb Q_7(\ell)`, `\ell^6=7`, and label `\tau` by
    `\overline{\tau(\ell)/\ell}=3`. Put `a=\ell^2`, `b^3=2` and
    `E=\mathbb Q_7(a,b)`. The descent combines `\tau^k|_{K(a)}` with
    arithmetic Frobenius on `K(b)`. It has order three.

    INPUT:

    - ``precision`` -- exact integer at least 2; default 12. A fresh
      numerical construction is made at this working precision.
    - ``twist`` -- 1 or 2, default 1; the exponent `k` of `\tau`.

    OUTPUT:

    An experimental report with separate restriction, Frobenius, action
    and complete Hensel flags. On success, the exact output polynomial
    is `T^3-7\cdot2^k`, with its number field and unique 7-adic place.
    The ambient model includes `\zeta_6` globally, with its place reducing
    to 3; its global degree is 18 and its local degree is 9. All error
    bounds except explicitly marked raw bounds use `v(7)=1`.

    A failed certificate retains completed stages and a reason, returning
    no fixed field. Numerical construction errors propagate; unavailable
    Magma raises ``RuntimeError``. There is no automatic retry.

    ALGORITHM:

    Reuse the embedded intermediate-field construction and cyclic search.
    Lift the computed minimal polynomial by centered residues. Over
    `B=\mathbb Q(\zeta_6)`, choose the place where `\zeta_6` reduces
    to 3, whose completion is `\mathbb Q_7`. Isolate all six original
    root images there and bound the full restriction residual in a
    degree-six ramified power basis. Independently isolate the seventh-
    power Frobenius image of `b`. The exact generator images identify
    an order-three automorphism preserving the chosen place.

    Propagate both generator errors through two successive applications
    and the actual computed average. Exact conversion discrepancies and
    polynomial evaluations give the strict Hensel inequalities. The
    Eisenstein property and local degree identify the specified subgroup's
    fixed field. The known monomial identity is checked independently.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     cubic_hensel_experiment)
        sage: d = cubic_hensel_experiment(12)  # optional - magma, long time
        sage: d['hensel_certified'], d['polynomial']  # optional - magma, long time
        (True, t^3 - 14)
        sage: d['derivative_valuation']  # optional - magma, long time
        2/3
        sage: d['global_degree_E'], d['local_degree_E']  # optional - magma, long time
        (18, 9)

    PROOF STATUS:

    The exact argument, supported coordinates and remaining proof
    obligations are documented at :func:`certify_cubic_representatives`.
    Reported numerical precision alone supplies no certificate.
    """
    precision = _integer(precision, 'precision')
    twist = _integer(twist, 'twist')
    if precision < 2 or twist not in (1, 2):
        raise ValueError('require precision >= 2 and twist in (1, 2)')
    from sage.interfaces.magma import Magma
    magma = Magma()
    timings = {}
    start_total = perf_counter()
    try:
        try:
            version = magma.eval('GetVersion();')
        except (RuntimeError, OSError) as err:
            raise RuntimeError('Magma is unavailable for cubic certification') \
                from err
        original = _intermediate_attempt(
            magma, 7, twist, 3, precision, timings, hensel=True)
        start = perf_counter()
        data = _cubic_representatives(magma)
        data['polynomial'] = original['lifted_coefficients']
        data['action_data'] = original
        timings['representative_export'] = perf_counter()-start
        report = certify_cubic_representatives(data, twist, timings)
        timings['complete_experiment'] = perf_counter()-start_total
        report.update(precision=precision, twist=twist, timings=timings,
                      magma_version=version, original_action_data=original)
        return report
    finally:
        magma.quit()


def hensel_root_bound(P, z, v):
    r"""Isolate a root of a monic integral polynomial at an integral centre.

    INPUT:

    - ``P`` -- monic polynomial with exact coefficients in a valued field;
    - ``z`` -- exact integral element of that field;
    - ``v`` -- exact discrete valuation, with any fixed positive normalization.

    OUTPUT: ``(N, d)``, where `d=v(P'(z))` and the unique root in
    `v(T-z)>d` satisfies `v(T-z)>=N=v(P(z))-d`. The root lies in the
    completion; it need not lie in the exact number field of the centre.

    ASSUMPTIONS: ``v`` is an actual valuation on a field of characteristic
    zero. Monicity, integrality and `v(P(z))>2d`, with finite `d`, are checked.
    Failure raises ``ArithmeticError``. No numerical precision is used.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Evaluate `P` and its derivative exactly and apply Hensel's lemma.
    For repeated centres use :class:`HenselRootIsolation` to retain the
    polynomial checks and derivative for this identical valuation.
    The simple-root form is [SerreLocalFields]_, Chapter II, Section 4,
    Proposition 7; the strict derivative form follows by translating and
    rescaling at ``z``. ``N=infinity`` permits an already exact simple root.

    PROOF STATUS -- AUTHOR TODO:

    Record the rescaling from the cited simple-root statement to the stated
    derivative-radius and uniqueness bounds in arbitrary normalization.
    MCLF BOOK: A full proof is intended for a future revision.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import hensel_root_bound
        sage: R.<t> = QQ[]
        sage: hensel_root_bound(t^2-6, QQ(1), QQ.valuation(5))
        (1, 0)
        sage: hensel_root_bound(t^2-1, QQ(1), QQ.valuation(2))
        (+Infinity, 1)
    """
    return HenselRootIsolation(P, v).root_bound(z)


def isolate_roots(P, centers, v):
    r"""Isolate every root of a polynomial in disjoint closed valuation balls.

    INPUT:

    - ``P`` -- monic integral polynomial, as in :func:`hensel_root_bound`;
    - ``centers`` -- list or tuple of exact integral centres in one field;
    - ``v`` -- its exact discrete valuation, with fixed normalization.

    OUTPUT: a list of pairs ``(N_i, d_i)`` in centre order, with the meaning
    of :func:`hensel_root_bound`. Each closed ball of radius bound `N_i`
    contains one root. Failed isolation or separation raises ``ArithmeticError``.

    ASSUMPTIONS: the valuation has the contract of :func:`hensel_root_bound`.
    The number of centres must equal the degree; this is checked.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Apply root isolation at each centre. Require
    `v(z_i-z_j)<min(N_i,N_j)`, which makes the closed balls disjoint by
    the ultrametric inequality. The degree count then exhausts all roots.
    Polynomial integrality and the derivative are prepared once; every
    centre condition and every unordered pairwise separation are checked.

    PROOF STATUS: conditional on the Hensel bounds documented at
    :func:`hensel_root_bound`; the disjointness and degree argument is exact.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import isolate_roots
        sage: R.<t> = QQ[]
        sage: isolate_roots(t^2-6, [QQ(1), QQ(-1)], QQ.valuation(5))
        [(1, 0), (1, 0)]
    """
    if len(centers) != P.degree():
        raise ArithmeticError('incorrect root count')
    isolation = HenselRootIsolation(P, v)
    bounds = [isolation.root_bound(z) for z in centers]
    for i, z in enumerate(centers):
        for j in range(i):
            if v(z-centers[j]) >= min(bounds[i][0], bounds[j][0]):
                raise ArithmeticError('original root balls are not disjoint')
    return bounds


def unramified_eisenstein_tower(p, data, e, f):
    r"""Lift an unramified/Eisenstein presentation to an exact valued tower.

    INPUT:

    - ``p`` -- residue prime;
    - ``data`` -- dictionary with ``unramified_polynomial`` (ascending
      rational coefficients) and ``ramified_polynomial`` (ascending rows
      of rational coefficients in powers of the unramified generator);
    - ``e``, ``f`` -- positive integer ramification and residue degrees.

    OUTPUT: ``(P_U, u, a, v)``, where ``P_U`` is the unramified polynomial,
    ``a.parent()`` is the exact tower `E=Q(u)(a)`, ``u`` lies in `E`, and
    ``v`` is the unique place normalized by `v(p)=1`. For `f=1`, require
    ``P_U=T`` and put ``u=0``. No Magma session is needed.

    ASSUMPTIONS: ``p`` is prime and the degrees are positive integers.
    The function checks the degrees, monicity, integral coefficients,
    irreducible unramified reduction and Eisenstein coefficient values.
    Unsupported presentations raise ``NotImplementedError``.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Construct the unramified number field and then its Eisenstein extension,
    extending the exact valuation at each step. Irreducible reduction and
    the Eisenstein criterion give local degrees `f` and `e`, respectively.
    See [SerreLocalFields]_, Chapter I, Section 6, Propositions 15 and 17,
    for these extension criteria.

    PROOF STATUS: the stated criteria and native exact valuation extension
    apply to the checked presentations. No fixed-field label is certified.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     unramified_eisenstein_tower)
        sage: P, u, a, v = unramified_eisenstein_tower(5, dict(
        ....:     unramified_polynomial=[0, 1],
        ....:     ramified_polynomial=[[-5], [0], [1]]), 2, 1)
        sage: u, a^2, v(a), v(5)
        (0, 5, 1/2, 1)
    """
    R = PolynomialRing(QQ, 't')
    P_U = R(data['unramified_polynomial'])
    if (not P_U.is_monic() or P_U.degree() != f
            or any(c.valuation(p) < 0 for c in P_U)
            or not P_U.change_ring(GF(p)).is_irreducible()):
        raise NotImplementedError('certificate needs an unramified power basis')
    if f == 1:
        if P_U != R.gen():
            raise ArithmeticError('unexpected rational coefficient presentation')
        U, u, vU = QQ, QQ.zero(), QQ.valuation(p)
    else:
        U = NumberField(P_U, 'u')
        u = U.gen()
        vU = QQ.valuation(p).extension(U)
    P_E = PolynomialRing(U, 't')([
        sum((U(q)*u**j for j, q in enumerate(row)), U.zero())
        for row in data['ramified_polynomial']])
    if (P_E.degree() != e or not P_E.is_monic() or vU(P_E[0]) != 1
            or any(vU(P_E[i]) < 1 for i in range(1, e))):
        raise NotImplementedError('certificate needs an Eisenstein power basis')
    E = U.extension(P_E, 'a')
    return P_U, E(u), E.gen(), vU.extension(E)


def certify_tower_embedding(P_U, ramified_rows, image_u, image_a, v, *,
                            unramified_isolation=None):
    r"""Certify images of tower generators by two successive root isolations.

    INPUT:

    - ``P_U`` -- exact unramified polynomial, or ``T`` for rational constants;
    - ``ramified_rows`` -- Eisenstein equation in the row convention of
      :func:`unramified_eisenstein_tower`;
    - ``image_u``, ``image_a`` -- proposed exact generator images in a target
      valued number field;
    - ``v`` -- its exact valuation, normalized by `v(p)=1`.
    - ``unramified_isolation`` -- optional :class:`HenselRootIsolation`
      for this exact polynomial and identical valuation; default ``None``.

    OUTPUT: ``(Nu, Na)``, proved error bounds for actual images in the
    target completion. Failed strict inequalities raise ``ArithmeticError``.

    ASSUMPTIONS: the source is the unramified/Eisenstein tower with these
    equations, already checked by :func:`unramified_eisenstein_tower`.
    These equations and the target field define the intended base inclusion;
    the function does not check a Galois label or automorphism order.

    ALGORITHM:

    Isolate the unramified root, propagate its error into the ramified
    polynomial and derivative, then isolate the ramified root. Require its
    error to exceed the value of the proposed uniformizer image.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS -- AUTHOR TODO:

    Document fully how the two Hensel isolations and coefficient-error
    bounds give an embedding of the stated completion. The derivative
    must be resolved and the residual lower bound strictly exceed twice
    its value. This uses :func:`hensel_root_bound` and
    :func:`tower_evaluation_with_error_bound`, not numerical precision labels.
    MCLF BOOK: A full proof is intended for a future revision.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     unramified_eisenstein_tower, certify_tower_embedding)
        sage: rows = [[-5], [0], [1]]
        sage: P, u, a, v = unramified_eisenstein_tower(5, dict(
        ....:     unramified_polynomial=[0, 1], ramified_polynomial=rows), 2, 1)
        sage: certify_tower_embedding(P, rows, u, -a, v)
        (+Infinity, +Infinity)
    """
    if unramified_isolation is not None:
        if (not isinstance(unramified_isolation, HenselRootIsolation)
                or unramified_isolation.polynomial() != P_U
                or unramified_isolation.valuation() is not v):
            raise ValueError('unramified isolation must use this polynomial '
                             'and identical valuation')
    if P_U.degree() == 1:
        if image_u != 0:
            raise ArithmeticError('incorrect rational coefficient action')
        Nu = infinity
    else:
        if unramified_isolation is None:
            unramified_isolation = HenselRootIsolation(P_U, v)
        Nu, _ = unramified_isolation.root_bound(image_u)
    evaluation = TowerEvaluation(image_u, image_a, Nu, infinity, v)
    A, NA = evaluation.evaluate(ramified_rows)
    derivative_rows = [[i*QQ(q) for q in row]
                       for i, row in enumerate(ramified_rows) if i]
    B, NB = evaluation.evaluate(derivative_rows)
    d, lower = v(B), min(v(A), NA)
    if d == infinity or NB <= d or lower <= 2*d:
        raise ArithmeticError('cannot isolate the proposed tower embedding')
    Na = lower-d
    if Na <= evaluation.ramified_value():
        raise ArithmeticError('insufficient uniformizer image accuracy')
    return Nu, Na


def tower_evaluation_with_error_bound(rows, u, a, Nu, Na, v):
    r"""Evaluate rational tower coordinates and bound substitution errors.

    INPUT:

    - ``rows`` -- rational rows encoding `sum q_ij a^i u^j`, with the
      ramified exponent indexing rows and the unramified exponent columns;
    - ``u``, ``a`` -- exact centres in ``a.parent()``;
    - ``Nu``, ``Na`` -- proved lower bounds for their errors, allowing
      ``infinity`` for exact inputs;
    - ``v`` -- exact valuation in the same normalization as both bounds.

    OUTPUT: ``(value, bound)``, the exact substituted expression and a
    lower bound for its error. Constant expressions have infinite bound.

    ASSUMPTIONS: the true generators lie in the specified balls. The function
    checks `h=v(a)>0`, `Na>h`, `Nu>0`, and that ``u`` is a unit or zero
    (the rational coefficient-field convention). Bounds are not inferred
    from reported numerical precision. Powers need not be reduced.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Telescoping powers bounds the ramified error by `Na+(i-1)h` for `i>0`
    and the unramified error by `Nu+ih` for `j>0`. Add `v(q_ij)` and take
    the minimum over nonzero coefficients, using the ultrametric inequality.
    This one-shot wrapper constructs a :class:`TowerEvaluation`; retain
    that preparation when evaluating several expressions at the same
    exact centres and bounds.

    PROOF STATUS: elementary telescoping under the supplied input balls.
    Invalid generator accuracy raises ``ArithmeticError``.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     tower_evaluation_with_error_bound)
        sage: tower_evaluation_with_error_bound(
        ....:     [[1], [2]], QQ(1), QQ(5), 3, 4, QQ.valuation(5))
        (11, 4)
    """
    return TowerEvaluation(u, a, Nu, Na, v).evaluate(rows)


def substitution_with_error_bound(z, image_a, image_c, Na, Nc, v):
    r"""Bound substitution in ramified and unramified power bases.

    INPUT:

    - ``z`` -- exact element of a tower `E=W(c)(a)`;
    - ``image_a``, ``image_c`` -- exact representatives of images under a
      specified automorphism fixing `W`;
    - ``Na``, ``Nc`` -- proved error bounds, allowing ``infinity``;
    - ``v`` -- exact valuation, in the same normalization as the bounds.

    OUTPUT: the substituted exact expression and a lower error bound.

    ASSUMPTIONS: the true action fixes `W`, ``c`` and its image are units,
    and the input balls are established. Check `Na>v(a)>0`, `Nc>0` and the
    values of the two image centres. The supported callers use quadratic
    or cubic binomial towers; no arbitrary tower action is inferred.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Expand `z=sum q_ij a^i c^j` over `W`. Telescoping gives
    `Na+(i-1)v(a)` when `i>0` and `Nc+i v(a)` when `j>0`. Add the
    coefficient valuation and take the minimum over all contributing
    terms. Nonintegral coefficients decrease the bound; constants are exact.

    PROOF STATUS: elementary error propagation under the specified action
    and input balls. Invalid accuracy raises ``ArithmeticError``.
    """
    h = v(z.parent().gen())
    if h <= 0 or Na <= h or Nc <= 0 or v(image_a) != h or v(image_c) != 0:
        raise ArithmeticError('insufficient generator accuracy for substitution')
    E = z.parent()
    result, bound = E.zero(), infinity
    for i, row in enumerate(z.list()):
        for j, coefficient in enumerate(row.list()):
            if not coefficient:
                continue
            result += E(coefficient)*image_a**i*image_c**j
            errors = []
            if i:
                errors.append(Na+(i-1)*h)
            if j:
                errors.append(Nc+i*h)
            if errors:
                bound = min(bound, v(E(coefficient))+min(errors))
    return result, bound


def quartic_coordinate_error_bounds(N):
    r"""Propagate an error bound in a totally ramified quartic power basis.

    INPUT: ``N`` -- exact integer or ``infinity``, a lower bound in the
    normalization `v_L(pi)=1`, `v_L|_W=4v_W`.

    OUTPUT: four bounds `ceil((N-i)/4)`, `i=0,1,2,3`, for the errors of
    the coefficients in the basis `1,pi,pi^2,pi^3`, measured by `v_W`.

    ASSUMPTIONS: the field, this basis and the input error bound have been
    established by the caller. Only the integer input is checked here.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    The terms have distinct valuation classes modulo four, so the value
    of their sum is the minimum of their values. Solve each resulting
    inequality for its integral coefficient valuation.

    PROOF STATUS: this is a conditional arithmetic formula, not an input
    certificate or a statement about numerical precision.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     quartic_coordinate_error_bounds)
        sage: quartic_coordinate_error_bounds(9)
        (3, 2, 2, 2)
    """
    if N == infinity:
        return (infinity,)*4
    N = _integer(N, 'raw error bound')
    return tuple((N-i+3)//4 for i in range(4))


def hensel_invariance_conditions(P, z, centers, image_bound, v):
    r"""Evaluate the three strict Hensel conditions from certified input balls.

    INPUT:

    - ``P`` -- exact candidate polynomial;
    - ``z`` -- exact centre in the ambient valued field;
    - ``centers`` -- dictionary of exact elements with keys
      ``polynomial_residual``, ``derivative``, ``invariance``, and
      ``invariant_image``; the last approximates the specified image of ``z``;
    - ``image_bound`` -- proved error bound for ``invariant_image``;
    - ``v`` -- exact valuation with the same normalization as this bound.

    OUTPUT: dictionary with ``polynomial``; ``derivative_valuation`` (or
    ``None`` when unresolved); ``hensel_conditions`` (resolved derivative,
    strict root inequality, strict invariance); ``quantity_error_bounds``
    and ``representative_valuations`` for residual, derivative, invariance;
    ``hensel_lower_bounds`` for residual and invariance; and the three
    ``quantity_representatives``. Failure of an inequality returns ``False``.

    ASSUMPTIONS: ``image_bound`` is a proved bound for the intended action,
    not a precision label. Integrality, local degree and action identification
    must be checked separately before this report certifies a fixed field.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Compute residual and derivative discrepancies exactly, and combine the
    image bound with the subtraction discrepancy. A derivative error strictly
    above the representative's value resolves its exact value `d`. Test
    whether the residual lower bound exceeds `2d` and the invariance bound
    exceeds `d`, as required by :func:`hensel_root_bound` and uniqueness.

    PROOF STATUS: ultrametric error bounds are exact under the supplied
    image bound. The full fixed-field argument is documented separately at
    :func:`certify_fixed_field`.
    """
    A, D, B = (centers[key] for key in
               ('polynomial_residual', 'derivative', 'invariance'))
    NA, ND = v(A-P(z)), v(D-P.derivative()(z))
    NB = min(image_bound, v(B-(centers['invariant_image']-z)))
    value_A, d, value_B = v(A), v(D), v(B)
    lower_A, lower_B = min(value_A, NA), min(value_B, NB)
    resolved = d < infinity and ND > d
    conditions = (bool(resolved), bool(resolved and lower_A > 2*d),
                  bool(resolved and lower_B > d))
    return dict(polynomial=P, derivative_valuation=d if resolved else None,
                hensel_conditions=conditions, quantity_error_bounds=(NA, ND, NB),
                representative_valuations=(value_A, d, value_B),
                hensel_lower_bounds=(lower_A, lower_B),
                quantity_representatives=(A, D, B))


def certify_fixed_field(p, input_polynomial, model, data, quotient, target):
    r"""Certify a general fixed field from exact exported coordinate centers.

    INPUT: the residue prime, exact original splitting polynomial, proposed
    ``LocalFieldModel``, exported tower/root/action/invariant coordinates,
    the original context's quotient `G_d`, and its target subgroup.

    OUTPUT: Sage diagnostics with the root bounds, generator-action bounds
    and Hensel inequalities. An unresolved hypothesis raises
    ``ArithmeticError``; unsupported ambient presentations raise
    ``NotImplementedError``. No partial success certifies a field.

    ALGORITHM:

    Lift the unramified polynomial and the Eisenstein polynomial to an
    exact number-field tower of local degree `ed=|G_d|`. Isolate all roots
    of the original input, after integral scaling. For each generator of
    `G_d` and of the target, isolate its images of the tower generators.
    Check its root permutation and arithmetic residue action. These are
    actual local automorphisms: their images satisfy the defining tower
    equations by Hensel's lemma. Their action on roots and residues maps
    onto `G_d`, of order `ed`. Since there are at most `ed` automorphisms,
    this identifies the entire group, including the prescribed subgroup.
    For a compositum, also embed the unchanged exact lift of the original
    splitting field and check transport of every labelled root. This
    makes the identifications consistent across different queries.

    Finally isolate a root of the proposed polynomial near the transported
    invariant. Each target generator preserves its Hensel ball, hence fixes
    the root. Its independently checked local degree equals the subgroup
    index, proving equality with the fixed field. The numerical invariant
    search and intermediate restrictions need no separate error premise:
    the exported center is checked directly in this ambient field.

    COORDINATE INPUT:

    - ``p`` -- residue prime; all bounds use `v(p)=1`;
    - ``input_polynomial`` -- exact monic splitting polynomial over ``QQ``,
      with the original ordering of its labelled roots;
    - ``model`` -- proposed :class:`~wd_representations_of_curves.local_fields.LocalFieldModel`,
      whose unique place and local degree have already been checked;
    - ``data`` -- exact rational coordinate dictionary described below;
    - ``quotient`` -- the original context's
      :class:`~wd_representations_of_curves.galois_data.GaloisQuotient`;
    - ``target`` -- the prescribed Sage subgroup of ``quotient.group()``.

    A row is an ascending list in `u`; a matrix is an ascending list of
    rows in `a`, encoding `sum q_ij a^i u^j`. The dictionary contains
    ``unramified_polynomial`` (a rational coefficient list),
    ``ramified_polynomial`` (a matrix), ``roots`` (one matrix per labelled
    root), ``invariant`` (a matrix), and ``actions`` (a list of records).
    Each action record has ``element`` in the quotient, ``unramified_image``
    as a row, and ``ramified_image`` as a matrix. The elements must generate
    the quotient and include every target generator. Coordinates for roots
    and invariant are before the integral scaling retained by the models.

    When the unramified degree increases, ``original`` is required: it
    contains ``unramified_polynomial``, ``ramified_polynomial`` and ``roots``
    in the unchanged original tower. ``original_unramified_image`` is a row
    for its unramified generator in the new tower; the ramified generator
    has the same image ``a``. This also permits checking original transport
    when the unramified degrees happen to agree.

    ASSUMPTIONS:

    The quotient's group labels refer to the original local action.
    Original coordinates, if supplied, must be the retained original data;
    a caller cannot replace both the labels and these data independently.
    Root isolation, disjointness, generator images, residue actions, degree,
    transport and invariance are checked exactly. A missing dictionary key
    is malformed input, not a failed mathematical certificate.

    REPORT:

    ``certified`` is true only on success. ``local_degree``, ``residue_degree``,
    ``group_order``, ``subgroup_order`` and ``fixed_field_degree`` record the
    degrees checked. ``normalization`` is ``'v(p)=1'``; ``root_bounds`` has
    the pairs from :func:`isolate_roots`. ``derivative_valuation`` and
    ``polynomial_residual_valuation`` concern the candidate at the exact
    centre; ``original_root_transport_certified`` records transport.
    ``generator_checks`` contains the root permutation, Frobenius degree,
    two image bounds and ``root_action_certified`` for every supplied action;
    target actions also have ``invariance_lower_bound`` and
    ``hensel_conditions``. No Magma object or approximate field is returned.

    PROOF STATUS -- AUTHOR TODO:

    Supply a full proof that the isolated tower images identify the entire
    labelled local group and that original-root transport preserves this
    identification across queries. Combine this with Hensel uniqueness and
    the fixed-field degree argument stated above. The existing exact checks
    and certification flags are retained; tests do not discharge this proof
    obligation. MCLF BOOK: A full proof is intended for a future revision.
    """
    R = PolynomialRing(QQ, 't')
    D, e = quotient.modulus(), quotient.context().inertia_subgroup().order()
    f = quotient.context().group().order() // e
    P_U, u, a, v = unramified_eisenstein_tower(p, data, e, D)
    decoding = TowerEvaluation(u, a, infinity, infinity, v)
    unramified_isolation = HenselRootIsolation(P_U, v)
    upart = lambda row: decoding.evaluate([row])[0]
    decode = lambda rows: decoding.evaluate(rows)[0]
    n = input_polynomial.degree()
    scale = p**max([0] + [(-c.valuation(p)/QQ(n-i)).ceil()
                         for i, c in enumerate(input_polynomial.list()[:-1])
                         if c])
    P = R([c*scale**(n-i) for i, c in enumerate(input_polynomial)])
    roots = [scale*decode(row) for row in data['roots']]
    if quotient.group().order() != e*D:
        raise ArithmeticError('incorrect splitting-field degree')
    root_bounds = isolate_roots(P, roots, v)
    if D != f or 'original' in data:
        if 'original' not in data:
            raise ArithmeticError('missing original splitting-field coordinates')
        original = data['original']
        P_W, w, b, vL = unramified_eisenstein_tower(p, original, e, f)
        original_decoding = TowerEvaluation(w, b, infinity, infinity, vL)
        original_centers = [scale*original_decoding.evaluate(row)[0]
                            for row in original['roots']]
        original_bounds = isolate_roots(P, original_centers, vL)
        image_w = upart(data['original_unramified_image'])
        Nw, Nb = certify_tower_embedding(
            P_W, original['ramified_polynomial'], image_w, a, v)
        original_transport = TowerEvaluation(image_w, a, Nw, Nb, v)
        for i, row in enumerate(original['roots']):
            image, error = original_transport.evaluate(row)
            lower = min(original_bounds[i][0], error+QQ(scale).valuation(p),
                        v(scale*image-roots[i]))
            if lower <= root_bounds[i][1]:
                raise ArithmeticError('inconsistent original root transport')

    elements = [record['element'] for record in data['actions']]
    if (any(h not in quotient.group() for h in elements)
            or (quotient.group().subgroup(elements).order()
                != quotient.group().order())
            or any(h not in elements for h in target.gens())):
        raise ArithmeticError('certificate omits required group generators')
    action_reports = []
    z = model.generator_scale()*decode(data['invariant'])
    P_M = model.defining_polynomial()
    _, derivative = hensel_root_bound(P_M, z, v)
    if model.degree()*target.order() != e*D:
        raise ArithmeticError('candidate has the wrong fixed-field degree')
    for record in data['actions']:
        h = record['element']
        degree, permutation = quotient.degree(h), quotient.image(h)
        image_u = upart(record['unramified_image'])
        image_a = decode(record['ramified_image'])
        if v(image_a) != decoding.ramified_value():
            raise ArithmeticError('incorrect uniformizer image')
        Nu, Na = certify_tower_embedding(
            P_U, data['ramified_polynomial'], image_u, image_a, v,
            unramified_isolation=unramified_isolation)
        action_evaluation = TowerEvaluation(image_u, image_a, Nu, Na, v)
        if D > 1 and v.reduce(image_u) != v.reduce(u)**(p**degree):
            raise ArithmeticError('incorrect arithmetic Frobenius action')
        for i, row in enumerate(data['roots']):
            image, error = action_evaluation.evaluate(row)
            j = int(permutation(i+1))-1
            lower = min(root_bounds[i][0], error+QQ(scale).valuation(p),
                        v(scale*image-roots[j]))
            if lower <= root_bounds[j][1]:
                raise ArithmeticError('automorphism has the wrong root action')
        report = dict(root_permutation=tuple(permutation(i)
                                            for i in range(1, n+1)),
                      frobenius_degree=degree,
                      unramified_image_bound=Nu, ramified_image_bound=Na,
                      root_action_certified=True)
        if h in target:
            image, error = action_evaluation.evaluate(data['invariant'])
            image *= model.generator_scale()
            error += QQ(model.generator_scale()).valuation(p)
            centers = dict(polynomial_residual=P_M(z),
                           derivative=P_M.derivative()(z),
                           invariance=image-z, invariant_image=image)
            quantities = hensel_invariance_conditions(P_M, z, centers, error, v)
            if not all(quantities['hensel_conditions']):
                raise ArithmeticError('strict subgroup invariance bound failed')
            report.update(invariance_lower_bound=
                          quantities['hensel_lower_bounds'][1],
                          hensel_conditions=quantities['hensel_conditions'])
        action_reports.append(report)
    return dict(certified=True, local_degree=e*D, residue_degree=D,
                original_root_transport_certified=True,
                normalization='v(p)=1', root_bounds=tuple(root_bounds),
                group_order=quotient.group().order(), subgroup_order=target.order(),
                fixed_field_degree=model.degree(), derivative_valuation=derivative,
                polynomial_residual_valuation=v(P_M(z)),
                generator_checks=tuple(action_reports))


def certify_intermediate_identity(p, twist, c, polynomial, data):
    r"""Check the exact Kummer certificate for the two embedded examples.

    INPUT: validated example parameters, an exact candidate polynomial,
    and the residue labels obtained from the original Galois action.

    OUTPUT: ``None`` on success; ``ArithmeticError`` on disagreement.

    ALGORITHM: prime-to-p roots of unity inject into the residue field.
    Thus the labels specify exact automorphisms, not approximate scalars.
    Check the J-trace, cyclic-invariant exponents and Eisenstein polynomial.
    The monomial identity then proves that the H-invariant has degree [G:H].
    This uses the special tame binomial presentations, not a general
    precision-equivariance assertion for approximate invariants.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     intermediate_descent_experiment, certify_intermediate_identity)
        sage: d = intermediate_descent_experiment(5)  # optional - magma
        sage: certify_intermediate_identity(  # optional - magma
        ....:     5, 1, 2, d['polynomial'], d['action_data'])

    DATA AND ASSUMPTIONS:

    ``p`` is 5 or 7; ``twist`` is 1 for `p=5`, and 1 or 2 for `p=7`.
    ``c`` is the primitive residue label (2 or 3 respectively), and
    ``polynomial`` is an exact rational polynomial. These example parameters
    are supplied by :func:`intermediate_descent_experiment`; this function
    does not advertise a general Kummer descent criterion.
    The dictionary ``data`` has integer keys ``original_order``,
    ``inertia_order``, ``inertia_intersection_order``, ``intermediate_degree``,
    ``restricted_label``, ``frobenius_label``; ``root_labels`` is a tuple of
    integer residues and ``invariant_exponents`` a pair of integers.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    Prime-to-`p` roots of unity are determined by reduction, so the checked
    labels specify the tame action. The monomial of exponents `(1,twist)`
    is invariant and satisfies the checked Eisenstein equation of the
    subgroup index. Its degree identifies the fixed field in these examples.
    The argument does not apply to approximate invariants in general.
    """
    n, m = p-1, (p-1)//2
    k = GF(p)
    x = polynomial.parent().gen()
    valid = (
        data['original_order'] == n
        and data['inertia_order'] == n
        and data['inertia_intersection_order'] == 2
        and data['intermediate_degree'] == m
        and PolynomialRing(k, 't')([k(-2)] + [k(0)]*(m-1)
                                        + [k(1)]).is_irreducible()
        and k(c).multiplicative_order() == n
        and k(c)**m == -1
        and data['root_labels'] == tuple(int(k(c)**i) for i in range(n))
        and data['restricted_label'] == int(k(c)**(2*twist))
        and data['frobenius_label'] == int(k(2)**((p-1)//m))
        and k(data['frobenius_label']).multiplicative_order() == m
        and k(data['restricted_label']) * k(data['frobenius_label'])**twist == 1
        and data['invariant_exponents'] == (1, twist)
        and polynomial == x**m-p*2**twist
        and QQ(polynomial[0]).valuation(p) == 1)
    if not valid:
        raise ArithmeticError('exact intermediate-field certificate failed')


def certify_common_unramified_identity(r, polynomial, data):
    r"""Check exact compatible actions and the invariant's exact polynomial.

    INPUT: r=1 or 2, a candidate in `\mathbb{Q}[T]`, and the numerical attempt's
    action labels and monomial exponents.

    OUTPUT: ``None`` if the special exact certificate succeeds;
    ``ArithmeticError`` otherwise.

    ALGORITHM: the tame root labels specify the original action uniquely.
    In the exact tower c^(2r)=2, a^2=5, average the selected monomial under
    a -> -a, c -> -c. Check its absolute minimal polynomial and degree.
    Its square recovers c^2 when r=2, giving the unramified quadratic
    field; adjoining the invariant is Eisenstein quadratic over that
    field. This proves the local degree as well as global irreducibility.
    The numerical lift is accepted only if it equals this exact polynomial.

    DATA AND ASSUMPTIONS:

    ``r`` is the integer 1 or 2; ``polynomial`` lies in ``QQ[T]``.
    The dictionary ``data`` contains integer ``original_order``,
    ``inertia_order``, ``residue_degree``, ``intermediate_degree``,
    ``compositum_degree``, ``unramified_degree``, ``restricted_a_label``,
    ``restricted_b_label``, ``common_label``, ``unramified_generator_label``;
    ``original_labels`` is a tuple of residue-label pairs, and
    ``invariant_exponents`` a pair. All are checked against the specified
    tame tower; no general compositum presentation is supported.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    Reduction identifies the prime-to-5 actions, and their agreement on
    the common field makes the combined action well-defined. The exact
    invariant's polynomial and the unramified/Eisenstein degree checks
    establish the fixed field for this tower. These exact identities do
    not justify replacing precision bounds in other towers.
    """
    expected_labels = tuple((int(GF(5)(2)**i), int(GF(5)(-1)**j))
                            for i in range(4) for j in range(2))
    if not (
        data['original_order'] == 8 and data['inertia_order'] == 4
        and data['residue_degree'] == 2 and data['intermediate_degree'] == 4
        and data['compositum_degree'] == 4*r
        and data['unramified_degree'] == 2*r
        and data['original_labels'] == expected_labels
        and data['restricted_a_label'] == 4
        and data['restricted_b_label'] == int(GF(5)(-1)**r)
        and data['common_label'] == data['restricted_b_label']
        and data['unramified_generator_label'] == 4
        and data['invariant_exponents'] == (1, 1)):
        raise ArithmeticError('exact compatible-action certificate failed')
    x = PolynomialRing(QQ, 'x').gen()
    if not (x**(2*r)-2).change_ring(GF(5)).is_irreducible():
        raise ArithmeticError('the coefficient field is not unramified')
    U = NumberField(x**(2*r)-2, 'c')
    c = U.gen()
    t = PolynomialRing(U, 't').gen()
    E = U.extension(t**2-5, 'a')
    a, cE = E.gen(), E(c)
    i, j = data['invariant_exponents']
    z = a**i*cE**j
    theta = (z+(-a)**i*(-cE)**j)/2
    exact_polynomial = polynomial.parent()(theta.absolute_minpoly())
    if (theta != a*cE or exact_polynomial != polynomial
            or polynomial.degree() != 2*r or not polynomial.is_irreducible()):
        raise ArithmeticError('exact invariant polynomial certificate failed')
    # These exact identities supply the local degree, not just a global one.
    if r == 1:
        if theta**2 != 10:
            raise ArithmeticError('quadratic invariant identity failed')
    elif theta**2/5 != cE**2 or (theta**2/5)**2 != 2:
        raise ArithmeticError('unramified quadratic subfield identity failed')


def certify_restriction_representatives(data, scale):
    r"""Certify the original restriction from exact lifted representatives.

    This is confined to the tame quadratic/quartic tower. Root balls
    and residue labels establish input precision before the coordinate
    lemma is applied. The exact answer (0,-5^-scale) is used only for
    the subsequent independent check, never in deriving the bounds.

    INPUT:

    - ``data`` -- exact rational coefficient dictionary for the specified
      5-adic tower, in the coordinates described below;
    - ``scale`` -- integer rescaling exponent for the ramified basis vector.

    Write `W=Q(w)`, `L=W(u)` with `u^4=5`, `V=W(c)` with `c^2=b_0`,
    `b_0^2=2`, and `E=V(a)` with `a^2=5`. A row encodes powers of `w`;
    a matrix encodes powers of `u` (or `c` in ``V_polynomial``); a cube
    encodes powers of `a`, then `c`, then `w`.
    ``W_polynomial`` is a rational list, ``L_polynomial`` and
    ``V_polynomial`` are matrices, and ``b0`` is a row. Matrices ``alpha``,
    ``alpha_image``, ``b``, ``b_image``, ``basis``, ``image`` are the root,
    action and restriction centres in `L`. ``q_scaled`` has two rows for
    the restriction coefficients multiplied by `5^scale`; ``transport``
    is a cube in `E`. Numerical ``reported`` precision is ignored.

    OUTPUT:

    A dictionary recording ``certified``, ``input_certified``,
    ``coordinates_certified``, ``transport_certified`` (true), and
    ``hensel_certified`` (false). Bounds with suffix ``raw`` use `v_L(5)=4`:
    ``root_bounds_raw``, ``input_bounds_raw``, ``residual_raw``,
    ``combined_bound_raw``. ``power_basis_bounds`` and ``coordinate_bounds``
    use `v_W(5)=1`; ``transported_bound`` and ``transport_conversion_error``
    use `v(5)=1` on `E`. The report retains ``unused_residual_coordinates``,
    ``reference_coordinate_errors``, ``reference_transport_error``,
    ``normalizations`` and ``remaining``. Failure raises ``ArithmeticError``.

    ASSUMPTIONS: only this quartic/quadratic tower and action are supported.
    Presentation equations and action labels are checked; numerical precision
    metadata supplies no premise. Global degrees are not local degrees.

    ALGORITHM: isolate the input roots, identify their action by residue
    labels, propagate squaring and basis errors through the full coordinate
    residual, then include the exact discrepancy during transport to `E`.

    PROOF STATUS -- AUTHOR TODO:

    Give the full composition argument for root identification, basis
    rescaling and transported restriction bounds. The power-basis estimate
    is :func:`quartic_coordinate_error_bounds`; independent reference errors
    are checked only after deriving the bounds. This report does not
    certify Frobenius on arbitrary elements or the eventual fixed field.
    MCLF BOOK: A full proof is intended for a future revision.
    """
    R = PolynomialRing(QQ, 't')
    wp = R(data['W_polynomial'])
    if (wp.degree() != 2 or not wp.is_monic()
            or not wp.change_ring(GF(5)).is_irreducible()):
        raise ArithmeticError('require an inertial quadratic presentation')
    W0 = NumberField(wp, 'w')
    w = W0.gen()
    wcenter = lambda row: sum(QQ(k)*w**i for i, k in enumerate(row))
    T = PolynomialRing(W0, 't').gen()
    lp = T.parent()([wcenter(row) for row in data['L_polynomial']])
    if lp != T**4-5:
        raise ArithmeticError('require the exact lifted polynomial T^4-5')
    L0 = W0.extension(lp, 'u')
    u = L0.gen()
    vW = QQ.valuation(5).extensions(W0)[0]
    v0 = vW.extensions(L0)[0]
    v = lambda x: 4*v0(L0(x))
    center = lambda rows: sum(L0(wcenter(row))*u**i
                              for i, row in enumerate(rows))
    alpha, beta, b, gb, a0, y0 = [center(data[key]) for key in
        ('alpha', 'alpha_image', 'b', 'b_image', 'basis', 'image')]
    if (v(alpha), v(beta), v(b), v(gb)) != (1, 1, 0, 0):
        raise ArithmeticError('unexpected root valuations')
    radii = tuple(binomial_root_bound(z, d, t, v) for z, d, t in
                  ((alpha, 4, 5), (beta, 4, 5), (b, 2, 2), (gb, 2, 2)))
    if v0.reduce(beta/alpha) != 2 or v0.reduce(gb/b) != 1:
        raise ArithmeticError('root balls do not identify the prescribed action')
    # Squaring root balls increases their raw accuracy by v_L(alpha)=1.
    Na = min(v(a0-alpha**2), radii[0]+1)
    Ny = min(v(y0-beta**2), radii[1]+1)
    if min(Na, Ny) <= 2:
        raise ArithmeticError('insufficient certified input precision')
    q = tuple(wcenter(row)/5**scale for row in data['q_scaled'])
    if len(q) != 2:
        raise ArithmeticError('require two restricted coordinates')
    residual = y0-q[0]-5**scale*q[1]*a0
    Rv = v(residual)
    # All four power-basis coordinates participate, not just a square minor.
    N = min(Ny, Na+v(5**scale*q[1]), Rv)
    four_bounds = quartic_coordinate_error_bounds(N)
    bounds = (four_bounds[0], four_bounds[2]-scale)
    # Only now use the independent known answer to check conservativeness.
    errors = (vW(q[0]), vW(q[1]+QQ(5)**(-scale)))
    if any(error < bound for error, bound in zip(errors, bounds)):
        raise ArithmeticError('derived bound exceeds the exact reference error')

    # Verify the common unramified field and exact transport presentation.
    b0 = wcenter(data['b0'])
    vp = T.parent()([wcenter(row) for row in data['V_polynomial']])
    if b0**2 != 2 or vp != T**2-b0 or vW.reduce(b0).is_square():
        raise ArithmeticError('unverified common unramified presentation')
    if v(b-L0(b0)) < radii[2]:
        raise ArithmeticError('the common field does not contain the chosen b')
    V0 = W0.extension(vp, 'c')
    c = V0.gen()
    X = PolynomialRing(V0, 't').gen()
    E0 = V0.extension(X**2-5, 'a')
    ae = E0.gen()
    vE = vW.extensions(V0)[0].extensions(E0)[0]
    transported = sum(E0(sum(V0(wcenter(row))*c**j
                            for j, row in enumerate(rows)))*ae**i
                      for i, rows in enumerate(data['transport']))
    expression = E0(q[0])+E0(5**scale*q[1])*ae
    conversion_error = vE(transported-expression)
    expression_bound = min(bounds[0], bounds[1]+scale+QQ(1)/2)
    transported_bound = min(expression_bound, conversion_error)
    transport_error = vE(transported+ae)  # independent reference only
    if transport_error < transported_bound:
        raise ArithmeticError('transport bound exceeds the exact reference error')
    return dict(
        certified=True, input_certified=True, coordinates_certified=True,
        transport_certified=True, hensel_certified=False,
        root_bounds_raw=radii, input_bounds_raw=(Na, Ny),
        residual_raw=Rv, combined_bound_raw=N,
        power_basis_bounds=four_bounds, coordinate_bounds=bounds,
        reference_coordinate_errors=errors,
        unused_residual_coordinates=tuple(residual.list()[i] for i in (1, 3)),
        transport_conversion_error=conversion_error,
        transported_bound=transported_bound,
        reference_transport_error=transport_error,
        normalizations=dict(vL_of_5=4, vW_of_5=1, vF_of_5=2,
                            vE_of_5=2, e_E_over_F=1),
        remaining='No error certificate for the numerical K_4 Frobenius '
        'or its application to arbitrary elements; no new Hensel fixed-field '
        'certificate is claimed.')


def certify_frobenius_representatives(data):
    r"""Identify the unramified Frobenius by isolated roots and residues.

    INPUT: rational coordinate centers in the already certified restriction
    tower. Recheck its common unramified presentation here.

    OUTPUT: the exact ambient number field, its valuation v(5)=1, decoded
    centers and a report of root bounds. Failed identifications raise
    ArithmeticError. No bound is derived from comparison with -c.

    ALGORITHM: T^4-2 has four distinct roots in the ambient residue field.
    Hensel balls with positive radius therefore select roots uniquely.
    Check the 25-power residue action and the square relation on the common
    quadratic field.

    DATA AND ASSUMPTIONS:

    ``data`` uses the 5-adic tower and coordinate conventions of
    :func:`certify_restriction_representatives`. Required equation keys are
    ``W_polynomial``, ``V_polynomial`` and ``b0``. Cubes encode ``c``,
    ``frobenius_c``, ``frobenius_b``, ``transport``, ``seed``, ``seed_image``,
    ``invariant``, ``invariant_image``, ``polynomial_residual``, ``derivative``
    and ``invariance`` in `E`. The presentation and residue labels are
    rechecked; restriction accuracy is not established by this function.

    REPORT:

    Return ``(E, v, centers, report)``, with decoded field elements in
    ``centers``. The report gives ``frobenius_certified``, ``action_identified``,
    ``frobenius_bound``, ``c_input_bound``, ``common_field_bound``,
    ``automorphism_order`` (two), ``generator_images``, ``subgroup`` labels,
    ``ambient_field``, ``ambient_valuation`` and the ambient local,
    ramification and residue degrees. All bounds use `v(5)=1`.

    PROOF STATUS -- AUTHOR TODO:

    Document the composition of the isolated simple roots, their
    25-power residue action and agreement on the common quadratic field.
    The exact generator relations prove order two once these roots are
    identified. MCLF BOOK: A full proof is intended for a future revision.
    """
    R = PolynomialRing(QQ, 't')
    wp = R(data['W_polynomial'])
    if (wp.degree() != 2 or not wp.is_monic()
            or not wp.change_ring(GF(5)).is_irreducible()):
        raise ArithmeticError('require an inertial quadratic presentation')
    W = NumberField(wp, 'w')
    wcenter = lambda row: sum(QQ(k)*W.gen()**i
                              for i, k in enumerate(row))
    b = wcenter(data['b0'])
    t = PolynomialRing(W, 't').gen()
    vp = t.parent()([wcenter(row) for row in data['V_polynomial']])
    vW = QQ.valuation(5).extensions(W)[0]
    if b**2 != 2 or vp != t**2-b or vW.reduce(b).is_square():
        raise ArithmeticError('unverified common unramified presentation')
    V = W.extension(vp, 'c')
    c = V.gen()
    t = PolynomialRing(V, 't').gen()
    E = V.extension(t**2-5, 'a')
    a = E.gen()
    v = vW.extensions(V)[0].extensions(E)[0]
    decode = lambda rows: sum(E(sum(V(wcenter(row))*c**j
                                   for j, row in enumerate(coeffs)))*a**i
                              for i, coeffs in enumerate(rows))
    keys = ('c', 'frobenius_c', 'frobenius_b', 'transport', 'seed',
            'seed_image', 'invariant', 'invariant_image',
            'polynomial_residual', 'derivative', 'invariance')
    centers = {key: decode(data[key]) for key in keys}
    c0, c1, b1 = (centers[key] for key in
                  ('c', 'frobenius_c', 'frobenius_b'))
    if any(v(x) != 0 or x.list()[1] != 0 for x in (c0, c1, b1)):
        raise ArithmeticError('Frobenius centers must be unramified units')
    n0 = binomial_root_bound(c0, 4, 2, v)
    n1 = binomial_root_bound(c1, 4, 2, v)
    nb = binomial_root_bound(b1, 2, 2, v)
    if (min(n0, n1, nb) <= 0 or v.reduce(c0) != v.reduce(E(c))
            or v.reduce(c1) != v.reduce(c0)**25):
        raise ArithmeticError('root balls do not identify Frobenius squared')
    # Both squared roots must be the retained b, fixed by the original g.
    if (v.reduce(c0)**2 != v.reduce(E(b))
            or v.reduce(c1)**2 != v.reduce(E(b))
            or v.reduce(b1) != v.reduce(E(b))):
        raise ArithmeticError('Frobenius does not agree on the common field')
    # Residues identify these exact images; their relations prove order two.
    if (E(c)**4 != 2 or a**2 != 5 or (-E(c))**2 != E(b)
            or -a == a or -E(c) == E(c)):
        raise ArithmeticError('exact action relations failed')
    return E, v, centers, dict(
        frobenius_certified=True, frobenius_bound=n1,
        c_input_bound=n0, common_field_bound=nb,
        action_identified=True, automorphism_order=2,
        generator_images=(-a, -E(c)),
        subgroup=dict(J='tau^2', g='tau', frobenius_degree=2),
        ambient_field=E, ambient_valuation=v,
        local_degree_E=8, absolute_ramification=2, residue_degree_E=4)


def certify_hensel_representatives(data, restriction, timings=None):
    r"""Apply the exact-field Hensel criterion to an exported cyclic average.

    INPUT: exported centers, the certified restriction report from the
    same computation, and an optional timings dictionary.

    OUTPUT: completed certification stages, or a partial report explaining
    failure without returning a fixed field. Exact evaluations compare
    numerical representatives with the chosen exact center z; no unknown
    trailing digits or Magma precision labels enter the hypotheses.

    ALGORITHM: identify Frobenius, certify substitution on the seed and
    actual average, and include exact discrepancies at every conversion.
    Evaluate the three Hensel quantities, resolve the derivative, and test
    strict inequalities. Finally check local irreducibility and degree.
    The known invariant ac is not substituted for the computed average.

    DATA AND ASSUMPTIONS:

    ``data`` has the equation and cube keys of
    :func:`certify_frobenius_representatives`, together with ``polynomial``
    as ascending rational coefficients. ``restriction`` is the successful
    report of :func:`certify_restriction_representatives` for these same
    centres. ``timings`` is a dictionary or ``None`` (default); it receives
    wall times for completed stages. Only the stated order-two action on
    the quartic example is supported. A caller-supplied restriction report
    must actually certify these data, not just set its Boolean flags.

    REPORT:

    The dictionary retains ``restriction`` and stage flags ``certified``,
    ``restriction_certified``, ``frobenius_certified``, ``action_certified``,
    ``hensel_certified``, ``reference_certified`` (the latter remains false
    here). Completed stages add the Frobenius report, ``action_bounds``,
    ``action_conversion_errors``, ``ramified_bound``, ``seed_conversion_error``,
    ``averaging_error``, ``cyclic_average_bound``, ``invariant``, and the
    :func:`hensel_invariance_conditions` report. Full success adds
    ``number_field``, ``valuation``, ``fixed_field_degree`` and the two
    ``reference_*_valuation`` checks. ``remaining`` is ``None`` on success
    or the reason for an arithmetic failure. A partial report is no field
    certificate; malformed data can still raise an exception.

    PROOF STATUS -- AUTHOR TODO:

    Give the composition argument from the certified restriction and
    Frobenius through substitution and averaging errors to the strict
    Hensel inequalities. Hensel uniqueness and the checked local degree
    then give the fixed-field identification. Numerical agreement with the
    known invariant supplies no error bound.
    MCLF BOOK: A full proof is intended for a future revision.
    """
    if timings is None:
        timings = {}
    report = dict(certified=False, restriction_certified=False,
                  frobenius_certified=False, action_certified=False,
                  hensel_certified=False, reference_certified=False,
                  restriction=restriction)
    try:
        if not restriction['transport_certified']:
            raise ArithmeticError('restriction and transport are not certified')
        report['restriction_certified'] = True
        start = perf_counter()
        E, v, centers, frobenius = certify_frobenius_representatives(data)
        report.update(frobenius)
        timings['frobenius_certificate'] = perf_counter()-start
        start = perf_counter()
        a, c = E.gen(), E(E.base_field().gen())
        Na, Nc = restriction['transported_bound'], report['frobenius_bound']
        image_a, image_c = centers['transport'], centers['frobenius_c']
        action_bounds, conversion_errors = {}, {}
        for name in ('seed', 'invariant'):
            expression, bound = substitution_with_error_bound(
                centers[name], image_a, image_c, Na, Nc, v)
            conversion_errors[name] = v(centers[name+'_image']-expression)
            action_bounds[name] = min(bound, conversion_errors[name])
        seed_error = v(centers['seed']-a*c)
        averaging_error = v(centers['invariant']-
                            (centers['seed']+centers['seed_image'])/2)
        average_bound = min(seed_error, action_bounds['seed'], averaging_error)
        # This is a bound to the exact cyclic average of the selected seed.
        # It documents the numerical construction; the Hensel center is z.
        z = centers['invariant']
        if v(z) < 0 or average_bound <= QQ(1)/2:
            raise ArithmeticError('insufficient accuracy of the cyclic average')
        report.update(action_certified=True, ramified_bound=Na,
                      action_bounds=action_bounds,
                      action_conversion_errors=conversion_errors,
                      seed_conversion_error=seed_error,
                      averaging_error=averaging_error,
                      cyclic_average_bound=average_bound, invariant=z)
        timings['invariant_error_propagation'] = perf_counter()-start
        start = perf_counter()
        P = PolynomialRing(QQ, 't')(data['polynomial'])
        report.update(hensel_invariance_conditions(
            P, z, centers, action_bounds['invariant'], v))
        timings['hensel_evaluation'] = perf_counter()-start
        if not all(report['hensel_conditions']):
            raise ArithmeticError('strict certified Hensel inequalities failed')
        start = perf_counter()
        t = P.parent().gen()
        # Each root t has (t^2/5)^2=2; this generates the unramified
        # quadratic field, over which t is an Eisenstein quadratic root.
        W = E.base_field().base_field()
        b = W(sum(QQ(k)*W.gen()**i for i, k in enumerate(data['b0'])))
        if (P != t**4-50 or not (t**2-2).change_ring(GF(5)).is_irreducible()
                or v(E(5*b)) != 1 or E.absolute_degree() != 8):
            raise ArithmeticError('required quartic polynomial/local degree failed')
        M = NumberField(P, 'theta')
        places = QQ.valuation(5).extensions(M)
        if len(places) != 1:
            raise ArithmeticError('the output field has no unique chosen place')
        timings['polynomial_and_local_degree'] = perf_counter()-start
        # Independent exact reference only, after deriving every bound.
        sigma_z = sum(E(q)*(-a)**i*(-c)**j
                      for i, row in enumerate(z.list())
                      for j, q in enumerate(row.list()))
        lower_A, lower_B = report['hensel_lower_bounds']
        if v(sigma_z-z) < lower_B or v(P(z)) < lower_A:
            raise ArithmeticError('derived bound exceeds an exact reference')
        report.update(certified=True, hensel_certified=True, remaining=None,
                      number_field=M, valuation=places[0], fixed_field_degree=4,
                      reference_invariance_valuation=v(sigma_z-z),
                      reference_polynomial_valuation=v(P(z)))
    except ArithmeticError as err:
        report['remaining'] = str(err)
    return report


def certify_cubic_restriction(data, twist, tower):
    r"""Certify the embedded cubic restriction in a sextic power basis.

    INPUT: rational centers, twist 1 or 2, and the specified exact tower.

    OUTPUT: raw input and residual bounds with v_L(7)=6, coefficient
    bounds in v(7)=1 units, and the transported a-image and its bound.

    ALGORITHM: isolate the six original root images and identify tau by
    residue 3. The selected root is zeta^j*u for a uniquely determined j;
    the embedding of F sends a to its square. Bound each numerical basis
    row against the corresponding even power of the isolated root.
    Combine these errors with the full linear residual and image ball.
    Distinct valuation classes give ceil((N-2*i)/6) for i=0,1,2.
    Only after deriving these bounds compare with the exact multiplier.

    DATA AND ASSUMPTIONS:

    ``data`` is a dictionary of exact rational coefficient lists;
    ``twist`` is 1 or 2 and ``tower`` is the tuple from
    :func:`cubic_descent_tower`. ``L_polynomial`` is an ascending rational
    list. ``root_images`` contains six rows in powers of the sextic generator,
    ``basis_rows`` three such rows, ``image`` one row and ``q`` three rational
    restriction coefficients. ``transport`` is a matrix in powers of the
    ramified cubic generator (rows) and unramified cubic generator (columns).
    The root labels and exact presentation are checked, not assumed from
    numerical equality. The tuple must be the specified tower and place.

    REPORT:

    Return ``(transported, report)`` with the exact transported image in `E`.
    The dictionary has ``restriction_certified``, ``ramified_bound`` in
    `v(7)=1`, and ``root_bounds_raw``, ``basis_bounds_raw``, ``image_bound_raw``,
    ``restriction_residual_raw``, ``combined_bound_raw`` in `v_L(7)=6`.
    ``coordinate_bounds`` and ``coordinate_reference_errors`` use `v(7)=1`.
    It also records ``transport_conversion_error``, unused residual
    coordinates, the original field and valuation, original root and
    intermediate generator in `L`. Failure raises ``ArithmeticError``.

    PROOF STATUS -- AUTHOR TODO:

    Document the composition of the root balls, full basis residual and
    transport estimate, including the chosen root-of-unity place and the
    distinction between global and local degrees. Distinct valuation
    classes give the coefficient bounds as in the quartic case.
    MCLF BOOK: A full proof is intended for a future revision.
    """
    E, vE, L, vL, zeta, vB = tower
    R = PolynomialRing(QQ, 't')
    t = R.gen()
    if R(data['L_polynomial']) != t**6-7:
        raise ArithmeticError('require the exact sextic presentation T^6-7')
    center = lambda row: sum(L(QQ(q))*L.gen()**i for i, q in enumerate(row))
    roots = [center(row) for row in data['root_images']]
    if len(roots) != 6 or any(vL(x) != QQ(1)/6 for x in roots):
        raise ArithmeticError('incorrect sextic root valuations')
    v = lambda x: 6*vL(L(x))
    radii = tuple(binomial_root_bound(x, 6, 7, v) for x in roots)
    labels = tuple(vL.reduce(x/roots[0]) for x in roots)
    if labels != tuple(GF(7)(3)**i for i in range(6)):
        raise ArithmeticError('root balls do not identify the prescribed tau')
    candidates = [L(zeta)**i*L.gen() for i in range(6)
                  if vL.reduce(roots[0]/L.gen()) == vL.reduce(L(zeta)**i)]
    if len(candidates) != 1:
        raise ArithmeticError('the original root embedding is ambiguous')
    ell = candidates[0]
    rows = [center(row) for row in data['basis_rows']]
    q = tuple(QQ(x) for x in data['q'])
    if len(rows) != 3 or len(q) != 3:
        raise ArithmeticError('require three cubic restriction coordinates')
    basis_bounds = (v(rows[0]-1),) + tuple(
        min(v(rows[i]-roots[0]**(2*i)), radii[0]+2*i-1)
        for i in (1, 2))
    y = center(data['image'])
    Ny = min(v(y-roots[twist]**2), radii[twist]+1)
    if min(basis_bounds[1], Ny) <= 2 or basis_bounds[2] <= 4:
        raise ArithmeticError('insufficient certified cubic input precision')
    residual = y-sum(qi*row for qi, row in zip(q, rows))
    N = min([v(residual), Ny]+
            [v(qi)+bound for qi, bound in zip(q, basis_bounds)])
    bounds = tuple(infinity if N == infinity else (QQ(N-2*i)/6).ceil()
                   for i in range(3))
    # Reference checks do not supply any of the bounds above.
    reference = (0, zeta**(2*twist), 0)
    errors = tuple(vB(qi-ri) for qi, ri in zip(q, reference))
    if any(e < b for e, b in zip(errors, bounds)):
        raise ArithmeticError('cubic coordinate bound exceeds the reference')
    a, b = E.gen(), E(E.base_field().gen())
    transported = sum(E(QQ(qij))*a**i*b**j
                      for i, row in enumerate(data['transport'])
                      for j, qij in enumerate(row))
    expression = sum(E(qi)*a**i for i, qi in enumerate(q))
    conversion = vE(transported-expression)
    Na = min([conversion]+[bound+QQ(i)/3 for i, bound in enumerate(bounds)])
    if vE(transported-E(zeta)**(2*twist)*a) < Na:
        raise ArithmeticError('cubic transport bound exceeds the reference')
    return transported, dict(
        restriction_certified=True, ramified_bound=Na,
        root_bounds_raw=radii, basis_bounds_raw=basis_bounds,
        image_bound_raw=Ny, restriction_residual_raw=v(residual),
        combined_bound_raw=N, coordinate_bounds=bounds,
        coordinate_reference_errors=errors, transport_conversion_error=conversion,
        unused_residual_coordinates=tuple(residual.list()[i] for i in (1, 3, 5)),
        original_field=L, original_valuation=vL,
        original_root=ell, intermediate_generator_in_L=ell**2)


def certify_cubic_representatives(data, twist, timings=None):
    r"""Certify the specified order-three descent from numerical centers.

    INPUT: exact exported data and twist 1 or 2. An optional dictionary
    receives stage timings. The original cyclic search supplies the seed,
    its two iterates, the average and the candidate polynomial.

    OUTPUT: completed stages and, only on full success, the fixed field
    and its unique place. Failure retains a reason and partial certificates.

    ALGORITHM: identify the exact tower and original action, certify the
    restriction and seventh-power Frobenius, then propagate errors through
    both numerical iterates using the isometry of the exact action. Apply
    Hensel to the actual average's center. Eisenstein degree and exact
    order three prove equality with the prescribed subgroup's fixed field.

    DATA AND ASSUMPTIONS:

    ``data`` includes the keys of :func:`certify_cubic_restriction`, together
    with rational lists ``U_polynomial`` and ``polynomial``, matrix
    ``E_polynomial``, and the ``action_data`` for
    :func:`certify_intermediate_identity` at `p=7`, `c=3`. Matrices in
    powers of `a` then `b` encode ``b``, ``frobenius_b``, ``seed``,
    ``seed_image``, ``seed_image2``, ``invariant``, ``invariant_image``,
    ``polynomial_residual``, ``derivative`` and ``invariance``.
    ``twist`` is 1 or 2. ``timings`` is a dictionary or ``None`` (default)
    receiving stage wall times. Only this specified cubic example is
    supported; no general descent domain is asserted.

    REPORT:

    Stage flags and ``remaining`` have the same success/failure meaning as
    in :func:`certify_hensel_representatives`. Completed stages retain the
    exact fields and places, local and global degrees, restriction report,
    Frobenius bounds and generator images, ``action_bounds`` and conversion
    errors, ``second_iterate_bound``, seed and averaging errors, and
    ``cyclic_average_bound``. The Hensel quantities are those of
    :func:`hensel_invariance_conditions`. Only full success returns
    ``number_field``, ``valuation`` and ``fixed_field_degree``; it also sets
    ``reference_certified`` after the independent exact identity checks.
    Arithmetic failure leaves a partial report, never a fixed field.

    PROOF STATUS -- AUTHOR TODO:

    Give the complete composition argument for restriction, Frobenius,
    both iterates and cyclic averaging, using isometry of the identified
    action. Combine the strict Hensel conditions with its order three and
    the Eisenstein degree. Independent exact references are checks after
    error propagation. MCLF BOOK: A full proof is intended for a future
    revision.
    """
    if timings is None:
        timings = {}
    report = dict(certified=False, restriction_certified=False,
                  frobenius_certified=False, action_certified=False,
                  hensel_certified=False, reference_certified=False)
    try:
        if twist not in (1, 2):
            raise ArithmeticError('unsupported cubic twist')
        start = perf_counter()
        tower = cubic_descent_tower()
        E, v, L, vL, zeta, vB = tower
        a, b = E.gen(), E(E.base_field().gen())
        R = PolynomialRing(QQ, 't')
        t = R.gen()
        ep = [sum(E(QQ(q))*b**j for j, q in enumerate(row))
              for row in data['E_polynomial']]
        if R(data['U_polynomial']) != t**3-2 or ep != [-7, 0, 0, 1]:
            raise ArithmeticError('incorrect cubic compositum presentation')
        report.update(ambient_field=E, ambient_valuation=v,
                      root_of_unity=zeta, base_valuation=vB,
                      global_degree_E=E.absolute_degree(), local_degree_E=9,
                      global_degree_L=L.absolute_degree(), local_degree_L=6,
                      global_degree_base=2, local_degree_base=1)
        timings['exact_tower_and_place'] = perf_counter()-start
        start = perf_counter()
        image_a, restriction = certify_cubic_restriction(data, twist, tower)
        report.update(restriction)
        timings['restriction_certificate'] = perf_counter()-start
        start = perf_counter()
        keys = ('b', 'frobenius_b', 'seed', 'seed_image', 'seed_image2',
                'invariant', 'invariant_image', 'polynomial_residual',
                'derivative', 'invariance')
        centers = {key: sum(E(QQ(q))*a**i*b**j
                            for i, row in enumerate(data[key])
                            for j, q in enumerate(row)) for key in keys}
        b0, image_b = centers['b'], centers['frobenius_b']
        if v(b0) != 0 or v(image_b) != 0:
            raise ArithmeticError('Frobenius centers are not units')
        n0 = binomial_root_bound(b0, 3, 2, v)
        Nb = binomial_root_bound(image_b, 3, 2, v)
        if (min(n0, Nb) <= 0 or v.reduce(b0) != v.reduce(b)
                or v.reduce(image_b) != v.reduce(b0)**7):
            raise ArithmeticError('root balls do not identify arithmetic Frobenius')
        A, B = E(zeta)**(2*twist)*a, E(zeta)**(-2)*b
        if (A**3 != 7 or B**3 != 2 or (A/a)**3 != 1
                or (B/b)**3 != 1 or B == b or v.reduce(B) != v.reduce(b)**7):
            raise ArithmeticError('the exact cubic action has not been identified')
        report.update(frobenius_certified=True, frobenius_bound=Nb,
                      b_input_bound=n0, generator_images=(A, B),
                      action_identified=True, automorphism_order=3,
                      subgroup=dict(J='tau^3', g=f'tau^{twist}',
                                    frobenius_degree=1))
        timings['frobenius_certificate'] = perf_counter()-start
        start = perf_counter()
        Na = report['ramified_bound']
        step_bounds, conversions = {}, {}
        for source, target in (('seed', 'seed_image'),
                               ('seed_image', 'seed_image2'),
                               ('invariant', 'invariant_image')):
            expression, bound = substitution_with_error_bound(
                centers[source], image_a, image_b, Na, Nb, v)
            conversions[target] = v(centers[target]-expression)
            step_bounds[target] = min(bound, conversions[target])
        second_bound = min(step_bounds['seed_image'], step_bounds['seed_image2'])
        seed_error = v(centers['seed']-a*b**twist)
        averaging_error = v(centers['invariant']-
            (centers['seed']+centers['seed_image']+centers['seed_image2'])/3)
        average_bound = min(seed_error, second_bound, averaging_error)
        z = centers['invariant']
        if v(z) < 0 or average_bound <= QQ(1)/3:
            raise ArithmeticError('insufficient accuracy of the cubic average')
        report.update(action_certified=True, action_bounds=step_bounds,
                      action_conversion_errors=conversions,
                      second_iterate_bound=second_bound,
                      seed_conversion_error=seed_error,
                      averaging_error=averaging_error,
                      cyclic_average_bound=average_bound, invariant=z)
        timings['cyclic_average_certificate'] = perf_counter()-start
        start = perf_counter()
        P = R(data['polynomial'])
        report.update(hensel_invariance_conditions(
            P, z, centers, step_bounds['invariant_image'], v))
        timings['hensel_evaluation'] = perf_counter()-start
        if not all(report['hensel_conditions']):
            raise ArithmeticError('strict certified Hensel inequalities failed')
        start = perf_counter()
        if (P != t**3-7*2**twist or P.degree()*3 != report['local_degree_E']
                or not P.is_monic() or QQ(P[0]).valuation(7) != 1
                or any(QQ(P[i]).valuation(7) < 1 for i in (1, 2))):
            raise ArithmeticError('incorrect cubic polynomial or Eisenstein degree')
        M = NumberField(P, 'theta')
        places = QQ.valuation(7).extensions(M)
        if len(places) != 1:
            raise ArithmeticError('the cubic output has no unique chosen place')
        timings['polynomial_and_local_degree'] = perf_counter()-start
        start = perf_counter()
        certify_intermediate_identity(7, twist, 3, P, data['action_data'])
        sigma_z = sum(E(q)*A**i*B**j for i, row in enumerate(z.list())
                      for j, q in enumerate(row.list()))
        lower_A, lower_B = report['hensel_lower_bounds']
        if v(sigma_z-z) < lower_B or v(P(z)) < lower_A:
            raise ArithmeticError('cubic Hensel bound exceeds an exact reference')
        timings['independent_exact_certificate'] = perf_counter()-start
        report.update(certified=True, hensel_certified=True,
                      reference_certified=True, remaining=None,
                      number_field=M, valuation=places[0], fixed_field_degree=3,
                      reference_invariance_valuation=v(sigma_z-z),
                      reference_polynomial_valuation=v(P(z)))
    except ArithmeticError as err:
        report['remaining'] = str(err)
    return report


def binomial_root_bound(z, degree, target, v):
    r"""Isolate a root of a binomial in an exact completion.

    INPUT:

    - ``z`` -- exact integral centre;
    - ``degree`` -- positive integer binomial degree;
    - ``target`` -- exact integral constant in the same valued field;
    - ``v`` -- exact discrete valuation with a fixed positive normalization.

    OUTPUT: the lower bound `v(z^degree-target)-v(degree*z^(degree-1))`
    for the distance to the isolated root.

    ASSUMPTIONS: the centre and target are integral and the degree positive;
    these are supplied by the supported binomial-tower callers. The finite
    derivative value and strict Hensel inequality are checked, with failure
    raising ``ArithmeticError``.

    ALGORITHM AND PROOF STATUS:

    Evaluate the binomial and derivative exactly and apply the criterion
    of :func:`hensel_root_bound`, with its stated proof-status obligation.
    No reported Magma precision or independent known root supplies the bound.
    """
    d = v(degree*z**(degree-1))
    residual = v(z**degree-target)
    if d == infinity or residual <= 2*d:
        raise ArithmeticError('insufficient precision for exact root isolation')
    return residual-d


def cubic_descent_tower():
    r"""Return the fixed cubic tower with its specified 7-adic place.

    OUTPUT: E,v_E,L,v_L,zeta,v_B. Here B=Q(zeta), zeta^2-zeta+1=0;
    the chosen place reduces zeta to 3. Its completion is Q_7, since
    this is a simple root modulo 7. L=B[u]/(u^6-7), U=B[b]/(b^3-2),
    and E=U[a]/(a^3-7), with unique extensions of that place.

    Global degrees are 2,12,6,18 for B,L,U,E. The corresponding local
    degrees over Q_7 are 1,6,3,9. All returned valuations have v(7)=1.

    INPUT: none; this is the fixed example over `Q_7`.

    ASSUMPTIONS AND ALGORITHM:

    Construct the displayed exact number fields, select the base place by
    the residue of ``zeta``, and extend it through the unramified and
    Eisenstein equations. The base residue, degrees and unique extensions
    are checked. Failure raises ``ArithmeticError``.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    The simple root modulo seven specifies the base completion; the
    irreducible reduction and Eisenstein equations specify the local
    degrees. See [SerreLocalFields]_, Chapter I, Section 6,
    Propositions 15 and 17. No numerical field is treated as exact.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import cubic_descent_tower
        sage: E, vE, L, vL, zeta, vB = cubic_descent_tower()
        sage: E.absolute_degree(), vE(7), vB(zeta-3) > 0
        (18, 1, True)
    """
    t = PolynomialRing(QQ, 't').gen()
    B = NumberField(t**2-t+1, 'zeta')
    zeta = B.gen()
    places = [v for v in QQ.valuation(7).extensions(B) if v(zeta-3) > 0]
    if len(places) != 1:
        raise ArithmeticError('could not identify the root-of-unity place')
    vB = places[0]
    if (vB(7) != 1 or vB.residue_field().cardinality() != 7
            or vB.reduce(zeta) != 3 or zeta**3 != -1):
        raise ArithmeticError('incorrect local embedding of the sixth root')
    if not (t**3-2).change_ring(GF(7)).is_irreducible():
        raise ArithmeticError('the cubic coefficient field is not unramified')
    t = PolynomialRing(B, 't').gen()
    L = B.extension(t**6-7, 'u')
    U = B.extension(t**3-2, 'b')
    t = PolynomialRing(U, 't').gen()
    E = U.extension(t**3-7, 'a')
    vL = vB.extensions(L)
    vU = vB.extensions(U)
    if len(vL) != 1 or len(vU) != 1:
        raise ArithmeticError('ambiguous extension of the chosen base place')
    vE = vU[0].extensions(E)
    if len(vE) != 1:
        raise ArithmeticError('ambiguous ambient place')
    return E, vE[0], L, vL[0], zeta, vB


# -----------------------------------------------------------------------------
# Classes
# -----------------------------------------------------------------------------


class TowerEvaluation:
    r"""A validated exact substitution in a ramified/unramified tower.

    INPUT:

    - ``u``, ``a`` -- exact centres in the field ``a.parent()``;
    - ``Nu``, ``Na`` -- proved error bounds, allowing ``infinity``;
    - ``v`` -- exact valuation, in the same normalization as the bounds.

    OUTPUT: a preparation whose :meth:`evaluate` method returns the same
    exact expression and error bound as
    :func:`tower_evaluation_with_error_bound` for these fixed inputs.

    ASSUMPTIONS: the true generators lie in the supplied balls. Check
    `v(a)>0`, `Na>v(a)`, `Nu>0`, and that `u` is a unit or zero. Zero is
    the rational coefficient-field convention. No numerical precision
    label is used as a bound. A different substitution requires a new
    preparation, including fresh checks of its generator images.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Retain the checked generator values and powers actually used. For
    each nonzero coefficient `q_{ij}`, add its exact rational valuation
    to `Na+(i-1)v(a)` when `i>0`, and to `Nu+i v(a)` when `j>0`.
    Telescoping powers and the ultrametric inequality give the minimum
    of these contributions. Infinite contributions need no coefficient
    valuation. The restriction of ``v`` to ``QQ`` preserves its actual
    normalization; no assumption `v(p)=1` is made.

    Only generator powers are retained across expressions. Coordinate
    rows, results and certificates are not cached.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import TowerEvaluation
        sage: evaluation = TowerEvaluation(QQ(1), QQ(5), 3, 4, QQ.valuation(5))
        sage: evaluation.evaluate([[1], [2]])
        (11, 4)
        sage: evaluation.evaluate([])
        (0, +Infinity)
        sage: TowerEvaluation(QQ(1), QQ(5), 3, 1, QQ.valuation(5))
        Traceback (most recent call last):
        ...
        ArithmeticError: insufficient generator accuracy for substitution
    """

    def __init__(self, u, a, Nu, Na, v):
        E = a.parent()
        h = v(a)
        if h <= 0 or Na <= h or Nu <= 0 or (u != 0 and v(u) != 0):
            raise ArithmeticError('insufficient generator accuracy for substitution')
        self._field, self._u, self._a, self._v = E, u, a, v
        self._Nu, self._Na, self._h = Nu, Na, h
        self._rational_valuation = (v.restriction(QQ)
                                   if Nu != infinity or Na != infinity else None)
        self._u_powers = {0: u**0, 1: u}
        self._a_powers = {0: E.one(), 1: a}

    def evaluate(self, rows):
        r"""Return the exact value and error bound of rational coordinate rows.

        ``rows[i][j]`` is the coefficient of `a^i u^j`. Empty rows and
        zero coefficients are allowed. This uses only the fixed centres,
        valuation and checked bounds supplied at construction; each call
        reads the current rows and computes a fresh result.

        EXAMPLES::

            sage: from wd_representations_of_curves.backends.magma import TowerEvaluation
            sage: e = TowerEvaluation(QQ(0), QQ(5), infinity, 4, QQ.valuation(5))
            sage: e.evaluate([[QQ(1)/5], [QQ(1)/5]])
            (6/5, 3)
        """
        E, h, Nu, Na = self._field, self._h, self._Nu, self._Na
        value, bound = E.zero(), infinity
        for i, row in enumerate(rows):
            for j, coefficient in enumerate(row):
                q = QQ(coefficient)
                if not q:
                    continue
                if i not in self._a_powers:
                    self._a_powers[i] = self._a**i
                if j not in self._u_powers:
                    self._u_powers[j] = self._u**j
                value += E(q)*self._a_powers[i]*self._u_powers[j]
                ramified_error = i > 0 and Na != infinity
                unramified_error = j > 0 and Nu != infinity
                if ramified_error or unramified_error:
                    coefficient_value = self._rational_valuation(q)
                    if ramified_error:
                        bound = min(bound, coefficient_value+Na+(i-1)*h)
                    if unramified_error:
                        bound = min(bound, coefficient_value+Nu+i*h)
        return value, bound

    def ramified_value(self):
        """Return the checked value of the fixed ramified centre."""
        return self._h


class HenselRootIsolation:
    r"""A monic integral polynomial prepared for exact Hensel bounds.

    INPUT:

    - ``P`` -- polynomial with exact coefficients in a valued field;
    - ``v`` -- an exact discrete valuation with any positive normalization.

    OUTPUT: a preparation for :meth:`root_bound`, retaining a copy of
    ``P`` and its derivative after checking monicity and coefficient
    integrality once. Each centre is still checked independently.

    ASSUMPTIONS: ``v`` is an actual valuation on a characteristic-zero
    field. A different polynomial or valuation requires a new preparation.

    ALGORITHM AND MATHEMATICAL JUSTIFICATION:

    Apply the same exact derivative form of Hensel's lemma as
    :func:`hensel_root_bound`: for integral `z`, require finite
    `d=v(P'(z))` and `v(P(z))>2d`, and return `(v(P(z))-d,d)`.
    Preparation reuses only the fixed polynomial checks and derivative,
    not centre integrality or either strict Hensel inequality.
    The mathematical author TODO in :func:`hensel_root_bound` remains.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import HenselRootIsolation
        sage: t = polygen(QQ)
        sage: isolation = HenselRootIsolation(t^2-6, QQ.valuation(5))
        sage: isolation.root_bound(QQ(1)), isolation.root_bound(QQ(-1))
        ((1, 0), (1, 0))
        sage: isolation.root_bound(QQ(1)/5)
        Traceback (most recent call last):
        ...
        ArithmeticError: Hensel certificate requires integral input
    """

    def __init__(self, P, v):
        P = copy(P)
        coefficient_valuation = (v.restriction(QQ)
                                 if P.base_ring() is QQ else v)
        if not P.is_monic() or any(coefficient_valuation(c) < 0 for c in P):
            raise ArithmeticError('Hensel certificate requires integral input')
        self._polynomial, self._valuation = P, v
        self._derivative = P.derivative()

    def root_bound(self, z):
        r"""Return `(v(P(z))-d,d)` after all strict checks at this centre.

        Here `d=v(P'(z))`. Nonintegral centres, unresolved derivatives and
        insufficient strict accuracy raise ``ArithmeticError`` exactly as
        in :func:`hensel_root_bound`.
        """
        v = self._valuation
        if v(z) < 0:
            raise ArithmeticError('Hensel certificate requires integral input')
        d, residual = v(self._derivative(z)), v(self._polynomial(z))
        if d == infinity or residual <= 2*d:
            raise ArithmeticError('insufficient precision for Hensel root isolation')
        return residual-d, d

    def polynomial(self):
        """Return a copy of the validated polynomial."""
        return copy(self._polynomial)

    def valuation(self):
        """Return the identical valuation used for this preparation."""
        return self._valuation


class _ResidueTowerMap:
    """Exact coordinate transport in one private Magma session."""

    def __init__(self, magma, field):
        from sage.rings.finite_rings.finite_field_base import FiniteField
        from sage.rings.function_field.function_field_rational import RationalFunctionField
        from sage.categories.function_fields import FunctionFields

        self.magma, self.source = magma, field
        if isinstance(field, FiniteField):
            if field.degree() == 1:
                self.kind = 'prime'
                self.field = magma(f'GF({field.characteristic()})')
                return
            self.kind = 'finite'
            self.base = _ResidueTowerMap(magma, field.prime_subfield())
            modulus = field.modulus()
        elif isinstance(field, RationalFunctionField):
            self.kind = 'rational'
            self.base = _ResidueTowerMap(magma, field.constant_base_field())
            self.field = magma(f'FunctionField({self.base.field.name()})')
            return
        elif field in FunctionFields():
            self.kind = 'algebraic'
            self.base = _ResidueTowerMap(magma, field.base_field())
            modulus = field.polynomial()
        else:
            raise NotImplementedError(f'missing exact Magma tower map for {field}')
        self.field = magma(f'ext< {self.base.field.name()} | '
                           f'{self.base.polynomial(modulus.list())} >')

    def polynomial(self, coefficients):
        values = ','.join(self.encode(c) for c in coefficients)
        return (f'PolynomialRing({self.field.name()})!'
                f'[{self.field.name()} | {values}]')

    def encode(self, z):
        z = self.source(z)
        C = self.field.name()
        if self.kind == 'prime':
            return f'({C}!{int(z)})'
        if self.kind == 'rational':
            num = self.base.polynomial(z.numerator().list())
            den = self.base.polynomial(z.denominator().list())
            return f'(({C}!({num}))/({C}!({den})))'
        coefficients = z.polynomial().list() if self.kind == 'finite' else z.list()
        terms = [f'({self.base.encode(c)})*({C}.1)^{i}'
                 for i, c in enumerate(coefficients)]
        return f'({C}!(' + ('+'.join(terms) or '0') + '))'

    def decode(self, expression):
        m, C = self.magma, self.source
        z = m(f'{self.field.name()}!({expression})')
        if self.kind == 'prime':
            return C(int(m(f'Integers()!{z.name()}')))
        if self.kind == 'rational':
            values = []
            for operation in ('Numerator', 'Denominator'):
                p = m(f'{operation}({z.name()})')
                degree = int(p.Degree())
                values.append(sum((C(self.base.decode(
                    f'Coefficient({p.name()},{i})'))*C.gen()**i
                    for i in range(degree+1)), C.zero()))
            return values[0]/values[1]
        coordinates = m(f'Eltseq({z.name()})')
        return sum((C(self.base.decode(f'{coordinates.name()}[{i}]'))*C.gen()**(i-1)
                    for i in range(1, int(m(f'#{coordinates.name()}'))+1)), C.zero())


class _LocalGaloisBackend:
    r"""Retain one local splitting field and its labelled root action.

    This retains root permutations, subgroup trace search and exact lifts. The
    action is never rebuilt after a context is
    published. All field arithmetic and Magma objects stay in this class.
    """

    def __init__(self, p, polynomial, precision, maximum_precision,
                 search_limit):
        from copy import deepcopy
        from sage.all import PermutationGroup
        from ..local_fields import LocalFieldModel, _rational_polynomial
        self.p = _integer(p, 'prime')
        if not self.p.is_prime():
            raise ValueError('p must be prime')
        self.polynomial = _rational_polynomial(polynomial)
        precision = _integer(precision, 'precision')
        maximum_precision = (precision if maximum_precision is None else
                             _integer(maximum_precision, 'maximum precision'))
        self.search_limit = _integer(search_limit, 'search limit')
        if precision < 4 or maximum_precision < precision:
            raise ValueError('require 4 <= precision <= maximum_precision')
        if self.search_limit < 1:
            raise ValueError('search_limit must be positive')
        from sage.interfaces.magma import Magma
        self.magma = Magma()
        try:
            version = self.magma.eval('GetVersion();').strip()
        except Exception as err:
            raise RuntimeError('Magma is unavailable for local Galois data') from err
        self._data = dict(magma_version=version, attempts=[],
                          galois_computations=0)
        while True:
            self.precision = precision
            timing = {}
            attempt = dict(precision=precision, timings=timing)
            self._data['attempts'].append(attempt)
            try:
                self._data['galois_computations'] += 1
                self._run('galois_group', f'''
                    p := {self.p}; prec := {precision};
                    K := pAdicField(p,prec); P<x> := PolynomialRing(K);
                    input := P!{list(self.polynomial)};
                    G, roots, action := GaloisGroup(input);
                    L := Universe(roots);
                    assert #G eq AbsoluteDegree(L);
                    assert &and[IsWeaklyZero(action(h)(roots[i])-roots[i^h])
                        : h in OrderedGenerators(G), i in [1..#roots]];
                    f := AbsoluteInertiaDegree(L);
                    e := AbsoluteRamificationIndex(L);
                    kL, redL := ResidueClassField(Integers(L));
                    residue_lift := L!(kL.1 @@ redL);
                    degree := func<h | [j:j in [0..f-1] |
                        redL(Integers(L)!action(h)(residue_lift))
                            eq kL.1^(p^j)][1]>;
                    inertia := sub<G|[h:h in G|degree(h) eq 0]>;
                    phi := [h:h in G|degree(h) eq (1 mod f)][1];
                    assert #inertia eq e;
                    assert #sub<G|inertia,phi> eq #G;
                    close := func<z | Valuation(z) ge
                        AbsoluteRamificationIndex(Parent(z))*(prec div 3)>;
                ''', timing)
                break
            except (RuntimeError, ArithmeticError) as err:
                attempt['error'] = str(err)
                if precision == maximum_precision:
                    self.magma.quit()
                    raise ArithmeticError(
                        'local Galois construction exhausted precision') from err
                precision = min(2*precision, maximum_precision)
        n = int(self._value('Degree(G)'))
        images = self._value(
            '[ [i^h:i in [1..Degree(G)]] :h in OrderedGenerators(G)]')
        group = PermutationGroup([list(row) for row in images],
                                 domain=list(range(1, n+1)),
                                 canonicalize=False)
        if group.order() != self._value('#G'):
            raise ArithmeticError('inconsistent Sage and Magma group orders')
        def permutation(expression):
            return group(list(self._value(
                f'[i^({expression}):i in [1..Degree(G)]]')))
        I = group.subgroup([permutation(f'OrderedGenerators(inertia)[{i}]')
                            for i in range(1, int(self._value(
                                '#OrderedGenerators(inertia)'))+1)])
        base = LocalFieldModel(p, PolynomialRing(QQ, 'x').gen())
        self.context = GaloisContext(
            base, group, I, permutation('phi'),
            ramification_filtration=self.ramification_filtration)
        self._data.update(precision=precision, group_order=group.order(),
                          inertia_order=I.order(),
                          residue_degree=group.order()//I.order(),
                          root_generator_images=deepcopy(images))

    def diagnostics(self):
        """Return Sage data only; no Magma handles escape."""
        from copy import deepcopy
        return deepcopy(self._data)

    def ramification_filtration(self):
        r"""Compute lower breaks using the original labelled local action.

        OUTPUT: pairs ``(b, H)`` as in the context accessor, with the
        nontrivial groups in the identical Sage root permutation group.
        The context caches successful results. Diagnostics retain timings,
        normalized depths and absolute precisions, never Magma handles.

        ALGORITHM: for ramified ``FldPad`` presentations check that
        `W=BaseField(L)` is the full unramified subfield and a uniformizer
        generates `L/W`. Inertia fixes `W`: its residue action is trivial,
        and the unramified generator has a unique lift with that residue.
        Check compatibility of its computed images. For each nonidentity
        inertia element use `v_L(action(h)(pi)-pi)`, normalized by
        `v_L(pi)=1`, strictly below the difference's absolute precision.
        Compare the depth sum with the different computed from the
        uniformizer polynomial. Subgroup closure is checked before export;
        the context checks nesting, normality and wild inertia.

        This uses Magma's native local field and automorphism arithmetic,
        not numerical identification with a candidate exact fixed field.
        No fixed fields, new Galois groups or post-publication precision
        retries are used. Unsupported towers or unresolved differences
        raise explicitly and leave the context's filtration unknown.
        """
        G, I = self.context.group(), self.context.inertia_subgroup()
        report = dict(precision=self.precision, timings={})
        self._data['ramification'] = report
        if I.order() == 1:
            report.update(breaks=(), different_exponent=0)
            return ()
        try:
            self._run('ramification_depths', '''
                rf_W := BaseField(L);
                error if AbsoluteDegree(rf_W) ne f or
                    AbsoluteInertiaDegree(rf_W) ne f,
                    "unsupported ramification tower: W is not maximal unramified";
                rf_pi := UniformizingElement(L);
                error if Valuation(rf_pi) ne 1 or
                    AbsolutePrecision(rf_pi) le 1,
                    "insufficient precision for a uniformizer";
                rf_polynomial := MinimalPolynomial(rf_pi,rf_W);
                error if Degree(rf_polynomial) ne e or
                    not IsEisenstein(rf_polynomial),
                    "unsupported ramification tower: L must equal W(pi)";
                if f gt 1 then
                    rf_w := L!rf_W.1;
                    error if Valuation(Evaluate(
                        Derivative(DefiningPolynomial(rf_W)),rf_W.1)) ne 0,
                        "unsupported unramified generator";
                    for rf_h in inertia do
                        rf_dw := action(rf_h)(rf_w)-rf_w;
                        error if AbsolutePrecision(rf_dw) le 0 or
                            not IsWeaklyZero(rf_dw),
                            "inertia action does not fix the unramified generator";
                    end for;
                end if;
                rf_elements := [h:h in inertia | h ne Id(G)];
                rf_depths := [Integers()|];
                rf_precisions := [Integers()|];
                for rf_h in rf_elements do
                    rf_delta := action(rf_h)(rf_pi)-rf_pi;
                    error if IsWeaklyZero(rf_delta) or
                        Valuation(rf_delta) ge AbsolutePrecision(rf_delta),
                        "insufficient precision for a ramification depth";
                    error if Valuation(rf_delta) lt 1,
                        "inconsistent inertia depth";
                    Append(~rf_depths,Valuation(rf_delta));
                    Append(~rf_precisions,AbsolutePrecision(rf_delta));
                end for;
                rf_derivative := Evaluate(Derivative(rf_polynomial),rf_pi);
                error if IsWeaklyZero(rf_derivative) or
                    Valuation(rf_derivative) ge AbsolutePrecision(rf_derivative),
                    "insufficient precision for the different";
                rf_different := Valuation(rf_derivative);
                error if &+rf_depths ne rf_different,
                    "ramification depths disagree with the different";
            ''', report['timings'])
            depths = self._value('rf_depths')
            images = self._value(
                '[[i^h:i in [1..Degree(G)]]:h in rf_elements]')
            elements = [G(list(row)) for row in images]
            result = []
            for b in sorted(set(d-1 for d in depths)):
                selected = {G.one()} | {
                    h for h, d in zip(elements, depths) if d >= b+1}
                H = G.subgroup(list(selected))
                if set(H) != selected:
                    raise ArithmeticError('ramification depth set is not a subgroup')
                result.append((b, H))
            report.update(
                depths=tuple((tuple(row), d) for row, d in zip(images, depths)),
                absolute_precisions=tuple(self._value('rf_precisions')),
                different_exponent=self._value('rf_different'),
                breaks=tuple((b, H.order()) for b, H in result))
            return tuple(result)
        except (RuntimeError, ArithmeticError) as err:
            report['error'] = str(err)
            raise ArithmeticError(
                'ramification filtration failed at precision '
                f'{self.precision}; rebuild LocalGaloisData and its subgroups '
                f'at higher precision if insufficient. Detail: {err}') from err

    def fixed_field(self, H, verification):
        from ..local_fields import LocalFieldModel, FixedFieldResult
        J, r, g, s = H.descent_parameters()
        I = self.context.inertia_subgroup()
        unramified = J.order() == I.order()
        timings = dict.fromkeys((
            'intermediate_fixed_field', 'unramified_compositum',
            'restricted_automorphism', 'cyclic_invariant_search',
            'exact_polynomial_lifting', 'valuation_construction',
            'consistency_checks', 'full_certification'), 0.0)
        data = dict(precision=self.precision, timings=timings,
                    galois_computations=self._data['galois_computations'],
                    subgroup_index=H.index(), inertia_intersection_order=J.order(),
                    residue_degree=r, cyclic_order=s, fallback=False,
                    quotient_modulus=H.quotient().modulus(),
                    finite_degree_r_image=tuple(g(i) for i in
                        range(1, self.context.group().degree()+1)),
                    numerical_checks={}, subgroup_identification_certified=False)
        Q = H.quotient()
        finite_image = self.context.group().subgroup(
            [Q.image(h) for h in H.subgroup().gens()])
        # H is the entire inverse image iff the two indices agree.
        inside = (H.index() == self.context.group().order()/finite_image.order())
        try:
            if unramified:
                data['method'] = 'unramified'
                self._run('unramified_compositum', f'''
                    if {r} eq 1 then source := x;
                    else U := UnramifiedExtension(K,{r});
                        source := P!DefiningPolynomial(U);
                    end if;
                ''', timings)
            elif inside:
                data['method'] = 'subgroup_trace'
                self._subgroup(finite_image, 'S')
                self._run('intermediate_fixed_field', '''
                    trace_basis := [(&+[action(h)(b):h in S])/#S
                        :b in AbsoluteBasis(L)];
                    output_base := K;
                    invariant_check := func<z |
                        &and[close(action(h)(z)-z):h in S]>;
                ''', timings)
                self._search(H.index(), timings)
            else:
                data['method'] = 'cyclic_descent'
                self._descent(J, r, g, s, H.index(), timings)
                data['numerical_checks'].update(
                    restricted_action=True, common_unramified_action=True,
                    cyclic_order=True, defining_relation=True)
            polynomial = self._lift(timings)
            start = perf_counter()
            try:
                model = LocalFieldModel(self.p, polynomial)
            except ValueError as err:
                raise ArithmeticError(f'unresolved exact local model: {err}') from err
            finally:
                timings['valuation_construction'] = perf_counter()-start
            start = perf_counter()
            if (model.degree() != H.index()
                    or model.residue_degree() != r
                    or model.ramification_index() != I.order()/J.order()):
                raise ArithmeticError('candidate failed exact degree/e/f checks')
            data['exact_checks'] = dict(
                degree=model.degree(), ramification_index=model.ramification_index(),
                residue_degree=model.residue_degree(), unique_place=True,
                base_valuation_compatible=model.valuation()(self.p) == 1)
            if not unramified:
                data['numerical_checks']['invariance'] = bool(
                    self._value('invariant_check(theta)'))
                data['search_trial'] = self._value('successful_trial')
            timings['consistency_checks'] = perf_counter()-start
            certified = verification == 'full'
            if certified:
                start = perf_counter()
                if unramified:
                    # The unramified extension is unique by residue degree.
                    assert model.ramification_index() == 1
                    data['certificate'] = 'uniqueness of the unramified extension'
                else:
                    exported, quotient, target = self._certificate_data(
                        H, inside, finite_image, J, r, g, s)
                    data['hensel'] = certify_fixed_field(
                        self.p, self.polynomial, model, exported,
                        quotient, target)
                    data['certificate'] = (
                        'Hensel root isolation and identified subgroup action')
                data['subgroup_identification_certified'] = True
                timings['full_certification'] = perf_counter()-start
            return FixedFieldResult(model, H, certified, data)
        except RuntimeError as err:
            raise ArithmeticError(
                'Magma fixed-field construction failed at precision '
                f'{self.precision}; rebuild LocalGaloisData and its subgroups '
                f'at higher precision. Detail: {err}') from err

    def _value(self, expression):
        return self.magma(expression).sage()

    def _run(self, stage, command, timings):
        start = perf_counter()
        try:
            return self.magma.eval(command)
        finally:
            timings[stage] = timings.get(stage, 0)+perf_counter()-start

    def _permutation(self, element):
        G = self.context.group()
        images = [int(element(i)) for i in range(1, G.degree()+1)]
        return f'(G!(Sym(Degree(G))!{images}))'

    def _subgroup(self, subgroup, name):
        generators = ','.join(self._permutation(h) for h in subgroup.gens())
        self.magma.eval(f'{name} := sub<G|{generators}>;')
        if self._value(f'#{name}') != subgroup.order():
            raise ArithmeticError('subgroup transport changed its order')

    def _search(self, target, timings):
        # The traces span the invariant subspace. Individual basis traces
        # often suffice; the polynomial curve then avoids finitely many
        # proper subfields in exact arithmetic (by avoidance of proper subspaces).
        self._run('cyclic_invariant_search', f'''
            found := false;
            for trial in [1..{self.search_limit}] do
                if trial le #trace_basis then theta := trace_basis[trial];
                else t := trial-#trace_basis;
                    theta := &+[t^(i-1)*trace_basis[i]:i in [1..#trace_basis]];
                end if;
                source := MinimalPolynomial(theta,output_base);
                if Degree(source) eq {target} and invariant_check(theta) then
                    successful_trial := trial; found := true; break;
                end if;
            end for;
            assert found;
        ''', timings)

    def _descent(self, J, r, g, s, target, timings):
        self._subgroup(J, 'J')
        self.magma.eval(f'g := {self._permutation(g)}; r := {r}; s := {s};')
        self._run('intermediate_fixed_field', '''
            assert e gt 1;
            W := BaseField(L);
            assert AbsoluteDegree(W) eq f;
            assert AbsoluteInertiaDegree(W) eq f;
            assert Valuation(L.1) eq 1;
            // The norm of a uniformizer is a uniformizer of L^J/W.
            a := &*[action(h)(L.1):h in J];
            source_F := MinimalPolynomial(a,W);
            m := e div #J;
            assert Degree(source_F) eq m and IsEisenstein(source_F);
            assert &and[close(action(h)(a)-a):h in J];
            basis_matrix := Matrix(W,m,Degree(L),
                &cat[Eltseq(a^i):i in [0..m-1]]);
            assert Rank(basis_matrix) eq m;
        ''', timings)
        self._run('restricted_automorphism', '''
            coords := Solution(basis_matrix,Vector(W,Eltseq(action(g)(a))));
            assert close(&+[L!coords[i]*a^(i-1):i in [1..m]]-action(g)(a));
        ''', timings)
        self._run('unramified_compositum', '''
            output_base := ChangePrecision(K,prec div 2);
            U := UnramifiedExtension(output_base,r*s);
            frob := FrobeniusAutomorphism(U); frobr := frob^r;
            if f eq 1 then embed_WU := func<z|U!(K!z)>;
            else
                wU := Roots(PolynomialRing(U)!DefiningPolynomial(W))[1][1];
                embed_WU := func<z|&+[U!Eltseq(z)[i]*wU^(i-1)
                                      :i in [1..#Eltseq(z)]]>;
                gw := Eltseq(action(g)(L!W.1))[1];
                assert close(frobr(wU)-embed_WU(gw));
            end if;
            PU<T> := PolynomialRing(U);
            polynomial_E := PU![embed_WU(c):c in Eltseq(source_F)];
            E<A> := ext<U|polynomial_E>;
            assert AbsoluteDegree(E) eq m*r*s;
        ''', timings)
        self._run('restricted_automorphism', '''
            image_A := &+[E!embed_WU(coords[i])*A^(i-1):i in [1..m]];
            sigma := func<z|&+[E!frobr(Eltseq(z)[i])*image_A^(i-1)
                                :i in [1..#Eltseq(z)]]>;
            assert close(Evaluate(PU![frobr(c):c in Eltseq(polynomial_E)],image_A));
        ''', timings)
        self._run('cyclic_invariant_search', '''
            basis := AbsoluteBasis(E);
            trace_basis := [];
            for b in basis do
                z := b; t := E!0;
                for j in [1..s] do t +:= z/s; z := sigma(z); end for;
                assert close(z-b);
                Append(~trace_basis,t);
            end for;
            invariant_check := func<z|close(sigma(z)-z)>;
        ''', timings)
        self._search(target, timings)

    def _lift(self, timings):
        self._run('exact_polynomial_lifting', '''
            lifted := [Rationals()|];
            for c in Eltseq(source) do
                shift := Max(0,-Valuation(c));
                // Dividing the integral lift by p^shift loses shift digits.
                // Retain prec/2 absolute digits, bounded by the input accuracy.
                digits := Min(prec div 2+shift,AbsolutePrecision(c)+shift);
                assert digits ge 2;
                modulus := p^digits;
                t := (Integers()!(c*p^shift)) mod modulus;
                if 2*t gt modulus then t -:= modulus; end if;
                Append(~lifted,Rationals()!t/p^shift);
            end for;
            assert &and[close(Coefficient(source,i)-K!lifted[i+1])
                        :i in [0..Degree(source)]];
        ''', timings)
        return PolynomialRing(QQ, 'x')(self._value('lifted'))

    def _certificate_data(self, H, inside, finite_image, J, r, g, s):
        r"""Export centers in a full splitting-field/unramified compositum.

        Numerical values are suggestions only. The exact verifier checks
        the lifted tower, roots, automorphisms and invariant independently
        of all Magma precision labels and intermediate coordinate solves.
        No new Galois group is computed. For descent we use `LK_{rs}`
        rather than `L^J K_{rs}`, so the original root labels are retained.
        """
        f = self._data['residue_degree']
        d = f if inside else r*s
        Q = self.context.finite_quotient(d)
        if inside:
            target = Q.group().subgroup([
                h for h in Q.group() if Q.image(h) in finite_image])
        else:
            target = Q.group().subgroup(
                [Q.element(h, 0) for h in J.gens()] + [Q.element(g, r)])
        if Q.group().order() // target.order() != H.index():
            raise ArithmeticError('certificate subgroup has the wrong index')
        elements = list(Q.group().gens())
        for h in target.gens():
            if h not in elements:
                elements.append(h)
        if inside:
            self.magma.eval('''
                cert_U := BaseField(L); cert_E := L;
                cert_embed := func<z | cert_E!z>;
                cert_z := theta;
            ''')
        else:
            self.magma.eval('''
                cert_U := U;
                cert_polynomial := PolynomialRing(U)!
                    [embed_WU(c): c in Coefficients(DefiningPolynomial(L))];
                cert_E<cert_pi> := ext<U|cert_polynomial>;
                cert_embed := func<z | &+[cert_E!embed_WU(Eltseq(z)[i])
                    *cert_pi^(i-1):i in [1..#Eltseq(z)]]>;
                cert_a := cert_embed(a);
                cert_z := &+[cert_E!Eltseq(theta)[i]*cert_a^(i-1)
                              :i in [1..#Eltseq(theta)]];
            ''')
        self.magma.eval(f'''
            assert AbsoluteDegree(cert_U) eq {d};
            assert AbsoluteInertiaDegree(cert_U) eq {d};
            assert Degree(cert_E) eq e;
            cert_lift := function(c)
                if IsWeaklyZero(c) then return Rationals()!0; end if;
                k := Max(0,-Valuation(c));
                return (Rationals()!(Integers()!(c*p^k)))/p^k;
            end function;
            cert_ucoords := function(c)
                if {d} eq 1 then return [cert_lift(K!c)]; end if;
                return [cert_lift(q):q in Eltseq(cert_U!c)];
            end function;
            cert_coords := func<z | [cert_ucoords(c)
                                     :c in Eltseq(cert_E!z)]>;
        ''')
        upoly = ([0, 1] if d == 1 else self._value(
            '[cert_lift(c):c in Coefficients(DefiningPolynomial(cert_U))]'))
        data = dict(
            unramified_polynomial=upoly,
            ramified_polynomial=self._value('''[cert_ucoords(c):
                c in Coefficients(DefiningPolynomial(cert_E))]'''),
            roots=self._value('[cert_coords(cert_embed(z)):z in roots]'),
            invariant=self._value('cert_coords(cert_z)'), actions=[])
        if not inside:
            # Use the same exact lift of L for every query. Root isolation
            # in a new compositum alone would not identify its root labels
            # with those used by the other queries.
            self.magma.eval(f'''
                cert_wcoords := function(c)
                    if {f} eq 1 then return [cert_lift(K!c)]; end if;
                    return [cert_lift(q):q in Eltseq(W!c)];
                end function;
            ''')
            data['original'] = dict(
                unramified_polynomial=([0, 1] if f == 1 else self._value(
                    '[cert_lift(c):c in Coefficients(DefiningPolynomial(W))]')),
                ramified_polynomial=self._value('''[cert_wcoords(c):
                    c in Coefficients(DefiningPolynomial(L))]'''),
                roots=self._value('''[[cert_wcoords(c):c in Eltseq(z)]
                                     :z in roots]'''))
            data['original_unramified_image'] = ([0] if f == 1 else
                self._value('cert_ucoords(embed_WU(W.1))'))
        if d > 1:
            self.magma.eval('cert_frob := FrobeniusAutomorphism(cert_U);')
        for h in elements:
            image, degree = Q.image(h), Q.degree(h)
            pi = self._value('cert_coords(cert_embed(action('
                             + self._permutation(image) + ')(L.1)))')
            u = ([0] if d == 1 else self._value(
                f'cert_ucoords((cert_frob^{degree})(cert_U.1))'))
            data['actions'].append(dict(
                element=h, unramified_image=u, ramified_image=pi))
        return data, Q, target


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------


def _quadratic_attempt(magma, p, a, u, precision, timings):
    """Run one fresh quadratic calculation; expose no approximate field."""
    def run(stage, command):
        start = perf_counter()
        try:
            return magma.eval(command)
        finally:
            timings[stage] = perf_counter() - start

    # Rational literals are formed from exact integers, never arbitrary text.
    a_text = f'({a.numerator()}/{a.denominator()})'
    u_text = f'({u.numerator()}/{u.denominator()})'
    product = a*u
    product_text = f'({product.numerator()}/{product.denominator()})'
    run('original_galois_group', f'''
        K := pAdicField({p}, {precision}); P<x> := PolynomialRing(K);
        aa := K!{a_text}; uu := K!{u_text};
        G, roots, action := GaloisGroup(x^2-aa);
        assert #G eq 2;
        L := Universe(roots); ell := roots[1]; ec := Eltseq(ell);
        h := [h: h in G | h ne Id(G)][1];
    ''')
    run('unramified_compositum', '''
        U<b> := UnramifiedExtension(K, x^2-uu);
        PU<X> := PolynomialRing(U); E<pi> := ext<U | X^2-U!aa>;
        coefficient_precision := Min(
            [AbsolutePrecision(c): c in Coefficients(DefiningPolynomial(U))]
            cat [AbsolutePrecision(c): c in Coefficients(DefiningPolynomial(E))]);
        embed := func<z | E!(Eltseq(z)[1]-Eltseq(z)[2]*ec[1]/ec[2])
                         + (E!(Eltseq(z)[2]/ec[2]))*pi>;
        assert IsWeaklyZero(embed(ell)-pi);
        assert AbsoluteDegree(E) eq 4;
    ''')
    run('restricted_automorphism', '''
        frob := FrobeniusAutomorphism(U);
        sigma := func<z | &+[(E!frob(Eltseq(z)[i]))*(-pi)^(i-1)
                              : i in [1..#Eltseq(z)]]>;
        assert IsWeaklyZero(frob(b)+b);
        assert IsWeaklyZero(embed(action(h)(ell))+pi);
        assert IsWeaklyZero(sigma(pi)+pi);
        assert IsWeaklyZero(sigma(E!b)+E!b);
    ''')
    run('general_cyclic_invariant', '''
        basis := [E!1,E!b,pi,(E!b)*pi];
        traces := [z+sigma(z): z in basis]; parameter := 0;
        repeat
            eta := &+[parameter^(i-1)*traces[i]: i in [1..4]];
            source_general := MinimalPolynomial(eta,K);
            if Degree(source_general) eq 2 then break; end if;
            parameter := parameter le 0 select 1-parameter else -parameter;
        until false;
    ''')
    run('uniformizer_trace', '''
        beta := (E!b)/2;
        theta := beta*pi+sigma(beta*pi);
        assert Valuation(theta) eq 1;
        // Defining-polynomial coercions may discard a final base-field digit.
        // This is only a compatibility check at their supported precision.
        assert Valuation(theta^2-E!(aa*uu)) ge 2*coefficient_precision;
        source_trace := MinimalPolynomial(theta,K);
        assert Degree(source_trace) eq 2;
    ''')
    run('exact_lift_comparison', f'''
        candidate := x^2-K!{product_text};
        assert IsIrreducible(candidate);
        assert &and[IsWeaklyZero(Coefficient(source_trace-candidate,i))
                    : i in [0..2]];
    ''')
    run('certification', '''
        target := RamifiedRepresentation(LocalField(K,candidate));
        for source in [source_general,source_trace] do
            source_field := RamifiedRepresentation(LocalField(K,source));
            assert IsIsomorphic(source_field,target);
        end for;
    ''')
    run('enlarged_galois_group', '''
        enlarged := x^4-2*(aa+uu)*x^2+(aa-uu)^2;
        GG, rr, act := GaloisGroup(enlarged); assert #GG eq 4;
        w := rr[1];
        hh := [z: z in GG | IsWeaklyZero(act(z)(w)+w)][1];
        theta_old := (w^2-aa-uu)/2;
        assert IsWeaklyZero(act(hh)(theta_old)-theta_old);
        source_old := MinimalPolynomial(theta_old,K);
        assert Degree(source_old) eq 2;
    ''')
    run('enlargement_certification', '''
        old_field := RamifiedRepresentation(LocalField(K,source_old));
        assert IsIsomorphic(old_field,target);
    ''')
    return {'general_search_parameter': int(magma.eval('parameter;'))}


def _intermediate_attempt(magma, p, twist, c, precision, timings, *,
                          hensel=False):
    r"""Construct the embedded J-fixed field and its cyclic descent.

    INPUT: the private Magma session, one of the public experiment's
    validated parameter triples, precision, and a timings dictionary.
    With ``hensel=True``, lift the numerical minimal polynomial by centered
    residues and omit the independent isomorphism comparisons. The original
    exact-identity experiment retains its default behavior.

    OUTPUT: residue action labels, root permutations and invariant
    exponents; no uncertified exact field is returned here.

    ALGORITHM: compute the J-trace in the original splitting field,
    retain its coordinate embedding, restrict the original action by
    linear algebra, and average monomials in the unramified compositum.
    Only approximate consistency and local-isomorphism checks occur here;
    the caller checks the exact Kummer certificate separately.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.magma import (
        ....:     intermediate_descent_experiment)
        sage: d = intermediate_descent_experiment(7)  # optional - magma
        sage: d['action_data']['invariant_exponents']  # optional - magma
        (1, 1)
    """
    n, m = p-1, (p-1)//2

    def run(stage, command):
        start = perf_counter()
        try:
            return magma.eval(command)
        finally:
            timings[stage] = perf_counter() - start

    run('original_galois_group', f'''
        p := {p}; n := {n}; m := {m}; twist := {twist};
        K := pAdicField(p,{precision}); P<x> := PolynomialRing(K);
        G, roots, action := GaloisGroup(x^n-p);
        L := Universe(roots); ell := roots[1];
        assert #G eq n and AbsoluteDegree(L) eq n;
        assert InertiaDegree(L) eq 1;
        kL, redL := ResidueClassField(Integers(L));
        labels := [h: h in G |
            redL(Integers(L)!(action(h)(ell)/ell)) eq kL!{c}];
        assert #labels eq 1; tau := labels[1];
        assert Order(tau) eq n;
        J := sub<G|tau^m>; g := tau^twist;
        assert #J eq 2;
        root_labels := [Integers()!redL(
            Integers(L)!(action(tau^i)(ell)/ell)): i in [0..n-1]];
        assert root_labels eq [Integers()!((kL!{c})^i): i in [0..n-1]];
        // Work below supported precision. This is NOT a certificate.
        close := func<z | Valuation(z) ge
            AbsoluteRamificationIndex(Parent(z))*{precision//2}>;
    ''')
    run('embedded_intermediate_field', '''
        a := (&+[action(h)(ell^2): h in J])/2;
        source_F := MinimalPolynomial(a,K);
        assert Degree(source_F) eq m and close(a-ell^2);
        assert &and[close(action(h)(a)-a): h in J];
        // The exact J-trace identity supplies the lift, not rounded digits.
        exact_F := x^m-p;
        assert &and[close(Coefficient(source_F-exact_F,i)):i in [0..m]];
        F<v> := ext<K|exact_F>;
        embed_FL := func<z | &+[L!Eltseq(z)[i]*a^(i-1):
                                  i in [1..#Eltseq(z)]]>;
        assert close(embed_FL(v)-a);
        basis_matrix := Matrix(K,m,n,&cat[Eltseq(a^i):i in [0..m-1]]);
        assert Rank(basis_matrix) eq m;
    ''')
    run('restricted_automorphism', '''
        coordinates := Solution(basis_matrix,Vector(K,Eltseq(action(g)(a))));
        image_v := &+[F!coordinates[i]*v^(i-1):i in [1..m]];
        restricted := func<z | &+[F!Eltseq(z)[i]*image_v^(i-1):
                                   i in [1..#Eltseq(z)]]>;
        assert &and[close(embed_FL(restricted(v^i))-
                         action(g)(embed_FL(v^i))):i in [0..m-1]];
        restricted_label := Integers()!redL(Integers(L)!(action(g)(a)/a));
    ''')
    run('unramified_compositum', '''
        U<b> := UnramifiedExtension(K,x^m-2);
        assert InertiaDegree(U) eq m;
        PU<X> := PolynomialRing(U); E<A> := ext<U|X^m-p>;
        embed_FE := func<z | &+[E!Eltseq(z)[i]*A^(i-1):
                                  i in [1..#Eltseq(z)]]>;
        assert AbsoluteDegree(E) eq m^2;
        frob := FrobeniusAutomorphism(U);
        kU, redU := ResidueClassField(Integers(U));
        assert redU(Integers(U)!frob(b)) eq redU(Integers(U)!b)^p;
        frobenius_label := Integers()!redU(Integers(U)!(frob(b)/b));
    ''')
    run('descent_automorphism', '''
        image_A := embed_FE(image_v);
        sigma := func<z | &+[(E!frob(Eltseq(z)[i]))*image_A^(i-1):
                               i in [1..#Eltseq(z)]]>;
        // K_f=K: both maps restrict to the identity.
        assert close(restricted(F!p)-F!p) and close(frob(U!p)-U!p);
        assert close(sigma(A)-embed_FE(restricted(v)));
        assert close(sigma(E!b)-E!frob(b));
        basis := [A^i*(E!b)^j:i,j in [0..m-1]];
        for z in basis do
            zz := z;
            for t in [1..m] do zz := sigma(zz); end for;
            assert close(zz-z);
        end for;
        assert redU(Integers(U)!frob(b)) ne redU(Integers(U)!b);
    ''')
    run('cyclic_invariant_search', '''
        found := false;
        for pair in [<i,j>:i,j in [0..m-1]] do
            i := pair[1]; j := pair[2];
            z := A^i*(E!b)^j; theta := E!0; zz := z;
            for t in [1..m] do theta +:= zz/m; zz := sigma(zz); end for;
            weight := (GF(p)!restricted_label)^i *
                      (GF(p)!frobenius_label)^j;
            if weight ne 1 then
                assert close(theta);
                continue;
            end if;
            assert close(theta-z) and close(sigma(theta)-theta);
            source := MinimalPolynomial(theta,K);
            if i eq 1 and Degree(source) eq m then
                invariant_i := i; invariant_j := j; found := true;
                break;
            end if;
        end for;
        assert found;
        assert invariant_j eq twist;
    ''')
    if hensel:
        run('numerical_polynomial_lift', f'''
            modulus := p^{precision//2}; lifted := [];
            for i in [0..Degree(source)] do
                t := (Integers()!Coefficient(source,i)) mod modulus;
                if 2*t gt modulus then t -:= modulus; end if;
                Append(~lifted,t);
            end for;
            candidate := P!lifted;
        ''')
    else:
        run('exact_lift_comparison', '''
        candidate := x^m-p*2^invariant_j;
        assert &and[close(Coefficient(source-candidate,i)):i in [0..m]];
        assert close(theta^m-E!(p*2^invariant_j));
        target := RamifiedRepresentation(LocalField(K,candidate));
        computed := RamifiedRepresentation(LocalField(K,source));
        assert IsIsomorphic(computed,target);
        original := RamifiedRepresentation(LocalField(K,x^m-p));
        assert not IsIsomorphic(original,target);
    ''')
    data = dict(
        original_order=int(magma.eval('#G;')),
        inertia_order=int(magma.eval('#G;')),
        inertia_intersection_order=int(magma.eval('#J;')),
        intermediate_degree=int(magma.eval('Degree(source_F);')),
        restricted_label=int(magma.eval('restricted_label;')),
        frobenius_label=int(magma.eval('frobenius_label;')),
        invariant_exponents=(int(magma.eval('invariant_i;')),
                             int(magma.eval('invariant_j;'))),
        root_labels=tuple(int(magma.eval(f'root_labels[{i}];'))
                          for i in range(1, n+1)),
        generator_permutation=tuple(int(magma.eval(f'{i}^tau;'))
                                    for i in range(1, n+1)))
    if hensel:
        data['lifted_coefficients'] = tuple(magma('lifted').sage())
    return data


def _common_unramified_attempt(magma, r, precision, timings, *, comparisons=True):
    r"""Run the two compatible-action examples at one fresh precision.

    INPUT: a private Magma session, validated degree r=1 or 2, precision,
    and a timings dictionary. ``comparisons=False`` omits the independent
    numerical field comparisons when investigating precision residuals.

    OUTPUT: original action labels, intermediate and compositum degrees,
    invariant exponents and candidate coefficients. These are not an
    exact fixed-field certificate.

    ALGORITHM: retain the original unramified coefficient field and
    embedded J-trace, restrict both coefficient and ramified actions,
    check their agreement on K_2, then average monomials. The final
    direct fixed-field comparison is separate from the descent itself.
    """
    def run(stage, command):
        start = perf_counter()
        try:
            return magma.eval(command)
        finally:
            timings[stage] = perf_counter() - start

    run('original_galois_group', f'''
        r := {r}; K := pAdicField(5,{precision}); P<x> := PolynomialRing(K);
        G, roots, action := GaloisGroup((x^4-5)*(x^2-2));
        L := Universe(roots); W := BaseField(L);
        assert #G eq 8 and IsAbelian(G);
        assert AbsoluteDegree(L) eq 8 and AbsoluteInertiaDegree(L) eq 2;
        assert AbsoluteDegree(W) eq 2 and AbsoluteInertiaDegree(W) eq 2;
        alpha := [z:z in roots|IsWeaklyZero(z^4-5)][1];
        b := [z:z in roots|IsWeaklyZero(z^2-2)][1]; b0 := Eltseq(b)[1];
        kL, redL := ResidueClassField(Integers(L));
        label := func<h,z | Integers()!redL(Integers(L)!(action(h)(z)/z))>;
        ts := [h:h in G|label(h,alpha) eq 2 and label(h,b) eq 1];
        ds := [h:h in G|label(h,alpha) eq 1 and label(h,b) eq 4];
        assert #ts eq 1 and #ds eq 1; tau := ts[1]; delta := ds[1];
        assert Order(tau) eq 4 and Order(delta) eq 2;
        assert #sub<G|tau,delta> eq 8;
        I := sub<G|tau>; J := sub<G|tau^2>; g := delta^r*tau;
        assert #I eq 4 and #J eq 2;
        close := func<z | Valuation(z) ge
            AbsoluteRamificationIndex(Parent(z))*{precision//2}>;
        assert close(b-L!b0);
    ''')
    run('embedded_intermediate_field', '''
        a := (&+[action(h)(alpha^2): h in J])/2;
        assert close(a-alpha^2) and close(action(tau^2)(b)-b);
        assert Degree(MinimalPolynomial(a+b,K)) eq 4;
        PW<T> := PolynomialRing(W); F<v> := ext<W|T^2-5>;
        embed_FL := func<z | &+[L!Eltseq(z)[i]*a^(i-1):
                                   i in [1..#Eltseq(z)]]>;
        assert close(embed_FL(v)-a) and close(embed_FL(F!b0)-b);
        bmat := Matrix(W,2,4,&cat[Eltseq(a^i):i in [0..1]]);
        assert Rank(bmat) eq 2;
    ''')
    run('restricted_automorphism', '''
        coordinates := Solution(bmat,Vector(W,Eltseq(action(g)(a))));
        image_v := &+[F!coordinates[i]*v^(i-1):i in [1..2]];
        image_w := Eltseq(action(g)(L!W.1))[1];
        restricted_W := func<z | &+[W!Eltseq(z)[i]*image_w^(i-1):
                                       i in [1..#Eltseq(z)]]>;
        assert close(L!image_w-action(g)(L!W.1));
        restricted := func<z | &+[F!restricted_W(Eltseq(z)[i])*image_v^(i-1):
                                     i in [1..#Eltseq(z)]]>;
        assert &and[close(embed_FL(restricted(v^i*(F!b0)^j))-
                         action(g)(embed_FL(v^i*(F!b0)^j))):i,j in [0..1]];
        label_a := label(g,a); label_b := label(g,b);
    ''')
    if r == 1:
        run('unramified_compositum', '''
            V := W; c := b0; E := F; A := v;
            frob := FrobeniusAutomorphism(V);
        ''')
    else:
        run('unramified_compositum', '''
            V<c> := UnramifiedExtension(W,T^2-b0);
            PV<X> := PolynomialRing(V); E<A> := ext<V|X^2-5>;
            // Relative Frobenius here raises residues to 25, not to 5.
            frob := FrobeniusAutomorphism(V);
            assert close(c^2-V!b0);
        ''')
    run('compatibility_and_order', '''
        assert AbsoluteDegree(V) eq 2*r;
        assert AbsoluteInertiaDegree(V) eq 2*r;
        kV, redV := ResidueClassField(Integers(V));
        assert redV(Integers(V)!frob(c)) eq redV(Integers(V)!c)^(5^r);
        assert close(frob(V!b0)-V!restricted_W(b0));
        common_label := Integers()!redV(Integers(V)!(frob(V!b0)/(V!b0)));
        label_c := Integers()!redV(Integers(V)!(frob(c)/c));
        embed_FE := func<z | &+[E!Eltseq(z)[i]*A^(i-1):
                                   i in [1..#Eltseq(z)]]>;
        image_A := embed_FE(image_v);
        sigma := func<z | &+[E!frob(Eltseq(z)[i])*image_A^(i-1):
                                i in [1..#Eltseq(z)]]>;
        assert close(sigma(A)-embed_FE(restricted(v)));
        assert close(sigma(E!b0)-embed_FE(restricted(F!b0)));
        basis := [A^i*(E!c)^j:i in [0..1],j in [0..2*r-1]];
        assert &and[close(sigma(sigma(z))-z):z in basis];
        assert not close(sigma(A)-A);
        assert AbsoluteDegree(E) eq 4*r;
    ''')
    run('cyclic_invariant_search', '''
        found := false;
        for pair in [<i,j>:i in [0..1],j in [0..2*r-1]] do
            i := pair[1]; j := pair[2]; z := A^i*(E!c)^j;
            theta := (z+sigma(z))/2;
            if (GF(5)!label_a)^i*(GF(5)!label_c)^j ne 1 then
                assert close(theta); continue;
            end if;
            assert close(theta-z) and close(sigma(theta)-theta);
            source := MinimalPolynomial(theta,K);
            if Degree(source) eq 2*r then
                invariant_i := i; invariant_j := j; found := true; break;
            end if;
        end for;
        assert found;
    ''')
    run('exact_lifting', f'''
        // A centered lift is a candidate only: no precision theorem is used.
        modulus := 5^{precision//2}; lifted := [];
        for i in [0..Degree(source)] do
            t := (Integers()!Coefficient(source,i)) mod modulus;
            if 2*t gt modulus then t -:= modulus; end if;
            Append(~lifted,t);
        end for;
        candidate := P!lifted;
    ''')
    if comparisons:
        run('local_isomorphism_comparison', '''
            target := RamifiedRepresentation(LocalField(K,candidate));
            computed := RamifiedRepresentation(LocalField(K,source));
            assert IsIsomorphic(computed,target);
        ''')
    if comparisons and r == 1:
        run('direct_fixed_field_comparison', '''
            S := sub<G|tau^2,g>; assert #S eq 4;
            direct := (&+[action(h)(alpha^2*b):h in S])/#S;
            direct_polynomial := MinimalPolynomial(direct,K);
            assert Degree(direct_polynomial) eq 2;
            direct_field := RamifiedRepresentation(LocalField(K,direct_polynomial));
            assert IsIsomorphic(direct_field,target);
            original := RamifiedRepresentation(LocalField(K,x^2-5));
            assert not IsIsomorphic(original,target);
            comparison_order := #G;
        ''')
    elif comparisons:
        run('direct_fixed_field_comparison', '''
            // Independent comparison only: descent above did not use this group.
            GG, rr, act := GaloisGroup((x^4-5)*(x^4-2));
            LL := Universe(rr); assert #GG eq 16;
            al := [z:z in rr|IsWeaklyZero(z^4-5)][1];
            cc := [z:z in rr|IsWeaklyZero(z^4-2)][1];
            kk, red := ResidueClassField(Integers(LL));
            hh := [h:h in GG |
                red(Integers(LL)!(act(h)(al)/al)) eq kk!2 and
                red(Integers(LL)!(act(h)(cc)/cc)) eq kk!4][1];
            SS := sub<GG|hh>; assert #SS eq 4;
            direct := (&+[act(h)(al^2*cc):h in SS])/#SS;
            direct_polynomial := MinimalPolynomial(direct,K);
            assert Degree(direct_polynomial) eq 4;
            direct_field := RamifiedRepresentation(LocalField(K,direct_polynomial));
            assert IsIsomorphic(direct_field,target);
            comparison_order := #GG;
        ''')
    return dict(
        original_order=int(magma.eval('#G;')),
        inertia_order=int(magma.eval('#I;')),
        residue_degree=int(magma.eval('AbsoluteInertiaDegree(L);')),
        intermediate_degree=int(magma.eval('AbsoluteDegree(F);')),
        compositum_degree=int(magma.eval('AbsoluteDegree(E);')),
        unramified_degree=int(magma.eval('AbsoluteDegree(V);')),
        restricted_a_label=int(magma.eval('label_a;')),
        restricted_b_label=int(magma.eval('label_b;')),
        common_label=int(magma.eval('common_label;')),
        unramified_generator_label=int(magma.eval('label_c;')),
        original_labels=tuple(
            (int(magma.eval(f'label(tau^{i}*delta^{j},alpha);')),
             int(magma.eval(f'label(tau^{i}*delta^{j},b);')))
            for i in range(4) for j in range(2)),
        invariant_exponents=(int(magma.eval('invariant_i;')),
                             int(magma.eval('invariant_j;'))),
        lifted_coefficients=tuple(int(magma.eval(f'lifted[{i}];'))
                                  for i in range(1, 2*r+2)),
        comparison_group_order=(int(magma.eval('comparison_order;'))
                                if comparisons else None))


def _hensel_precision_observations(magma):
    r"""Record numerical residuals in the live r=2 descent session.

    The variables are those of ``_common_unramified_attempt``. The
    returned inequalities use reported precision only; this helper
    neither supplies certified error bounds nor certifies a fixed field.
    The two low-precision cases add errors in the E-uniformizer A.
    """
    magma.eval('''
        residual := Evaluate(candidate,theta);
        derivative := Evaluate(Derivative(candidate),theta);
        invariance := sigma(theta)-theta;
        wrong_sigma := func<w | &+[E!Eltseq(w)[i]*(-A)^(i-1):
                                     i in [1..#Eltseq(w)]]>;
        scaled_matrix := DiagonalMatrix(W,[1,5^3])*bmat;
        scaled_coordinates := Solution(scaled_matrix,
                                       Vector(W,Eltseq(action(g)(a))));
        probe_unit := K!1+O(K!5^8);
        probe_matrix := Matrix(K,2,2,[1,0,0,5^3]);
        probe_solution := Solution(probe_matrix,
                                   Vector(K,[probe_unit,probe_unit]));
    ''')
    cases = {}
    for name, expressions in (
            ('original', ('residual', 'derivative', 'invariance')),
            ('wrong_polynomial', ('Evaluate(candidate+1,theta)',
                                  'derivative', 'invariance')),
            ('wrong_involution', ('residual', 'derivative',
                                 'wrong_sigma(theta)-theta')),
            ('identity', ('residual', 'derivative', 'theta-theta')),
            ('insufficient_residual', ('residual+O(A^6)',
                                       'derivative+O(A^6)',
                                       'invariance+O(A^6)')),
            ('unresolved_derivative', ('residual+O(A^3)',
                                      'derivative+O(A^3)',
                                      'invariance+O(A^3)'))):
        a, d, b = [_magma_precision_observation(magma, expr)
                   for expr in expressions]
        resolved = (not d['weakly_zero']
                    and d['valuation'] < d['absolute_precision'])
        conditions = (bool(resolved),
                      bool(resolved and a['valuation'] > 2*d['valuation']),
                      bool(resolved and b['valuation'] > d['valuation']))
        cases[name] = dict(residual=a, derivative=d, invariance=b,
                           numerical_conditions=conditions)
    probes = {name: _magma_precision_observation(magma, expr)
              for name, expr in (
                  ('literal_zero', 'E!0'), ('cancelled', 'A-A'),
                  ('weak_zero', 'O(A^7)'), ('unit', 'probe_unit'),
                  ('division', 'probe_unit/5^3'),
                  ('diagonal_solution', 'probe_solution[2]'),
                  ('restriction_coordinate', 'coordinates[2]'),
                  ('coordinate_error', 'coordinates[2]+1'),
                  ('original_element', 'a'),
                  ('original_action', 'action(g)(a)'),
                  ('original_action_residual', 'action(g)(a)+a'),
                  ('scaled_coordinate', 'scaled_coordinates[2]'),
                  ('restriction_error', 'image_v+v'),
                  ('transported_error', 'image_A+A'),
                  ('coerced_coordinate', 'E!coordinates[2]'),
                  ('invariant', 'theta'), ('trace', 'Trace(theta,K)'),
                  ('minimal_polynomial_constant', 'Coefficient(source,0)'))}
    return cases, probes


def _magma_precision_observation(magma, expression):
    r"""Read one local element's metadata, normalized by v(5)=1.

    INPUT: a live Magma session and an internal expression for a local
    field element. No arbitrary user expression is accepted by the API.

    OUTPUT: the reported valuation, precisions and weak-zero predicate.
    A weak zero's valuation is replaced by its absolute precision: it
    records a lower bound only. Infinite precision is preserved for
    Magma's literal zero, without promoting a finite zero to exact zero.

    These observations are not error bounds relative to any external
    exact presentation or action.
    """
    magma.eval(f'probe_value := {expression};')
    raw = magma('''[Integers() |
        (Valuation(probe_value) eq Infinity()) select 0
            else Valuation(probe_value),
        (AbsolutePrecision(probe_value) eq Infinity()) select 0
            else AbsolutePrecision(probe_value),
        RelativePrecision(probe_value), Precision(probe_value),
        IsWeaklyZero(probe_value) select 1 else 0,
        AbsoluteRamificationIndex(Parent(probe_value)),
        (Valuation(probe_value) eq Infinity()) select 1 else 0,
        (AbsolutePrecision(probe_value) eq Infinity()) select 1 else 0]''').sage()
    v, absolute, relative, precision, weak, e, vinf, ainf = map(int, raw)
    v = infinity if vinf else QQ(v)/e
    absolute = infinity if ainf else QQ(absolute)/e
    return dict(valuation=absolute if weak else v,
                absolute_precision=absolute, relative_precision=QQ(relative)/e,
                precision=QQ(precision)/e, weakly_zero=bool(weak),
                absolute_ramification_index=e)


def _restriction_representatives(magma, scale):
    r"""Export exact coordinate representatives, without trusting their balls.

    All local coefficients used here are integral except the rescaled
    solution. Multiplying that solution by 5^scale permits integer lifts.
    Raw Magma precision is recorded separately and supplies no premise
    to the exact certificate.
    """
    magma.eval(f'''
        restriction_scale := {scale};
        integral_coordinates := func<z |
            [Integers()!x:x in Eltseq(z)]>;
        tower_coordinates := func<z |
            [integral_coordinates(x):x in Eltseq(z)]>;
        if restriction_scale eq 0 then
            restriction_q := coordinates;
            restriction_transport := image_A;
        else
            restriction_q := Solution(
                DiagonalMatrix(W,[1,5^restriction_scale])*bmat,
                Vector(W,Eltseq(action(g)(a))));
            restriction_transport := E!restriction_q[1]
                +(E!restriction_q[2])*5^restriction_scale*A;
        end if;
    ''')
    data = {key: magma(f'tower_coordinates({expr})').sage()
            for key, expr in (
                ('alpha', 'alpha'), ('alpha_image', 'action(g)(alpha)'),
                ('b', 'b'), ('b_image', 'action(g)(b)'),
                ('basis', 'a'), ('image', 'action(g)(a)'))}
    data['W_polynomial'] = magma('''[Integers()!x:
        x in Coefficients(DefiningPolynomial(W))]''').sage()
    data['L_polynomial'] = magma('''[integral_coordinates(x):
        x in Coefficients(DefiningPolynomial(L))]''').sage()
    data['b0'] = magma('integral_coordinates(b0)').sage()
    data['V_polynomial'] = magma('''[integral_coordinates(x):
        x in Coefficients(DefiningPolynomial(V))]''').sage()
    data['q_scaled'] = magma('''[integral_coordinates(5^restriction_scale*x):
        x in Eltseq(restriction_q)]''').sage()
    data['transport'] = magma('''[tower_coordinates(x):
        x in Eltseq(restriction_transport)]''').sage()
    data['reported'] = dict(
        basis_raw=int(magma.eval('AbsolutePrecision(a);')),
        image_raw=int(magma.eval('AbsolutePrecision(action(g)(a));')),
        coordinate_precisions=tuple(magma('''[AbsolutePrecision(x):
            x in Eltseq(restriction_q)]''').sage()),
        relative_ramification=int(magma.eval(
            'AbsoluteRamificationIndex(E) div AbsoluteRamificationIndex(F);')))
    return data


def _hensel_representatives(magma):
    r"""Choose exact coordinate centers for the numerical average and tests.

    INPUT: the live r=2 session after exporting restriction coordinates.

    OUTPUT: nested rational coefficient lists in the retained W,c,A tower.
    These specify centers, not balls justified by Magma precision metadata.
    The later exact residual checks certify their mathematical accuracy.
    """
    return {key: magma(f'''[tower_coordinates(x):
        x in Eltseq(E!({expression}))]''').sage()
            for key, expression in (
                ('c', 'c'), ('frobenius_c', 'frob(c)'),
                ('frobenius_b', 'frob(V!b0)'),
                ('seed', 'z'), ('seed_image', 'sigma(z)'),
                ('invariant', 'theta'), ('invariant_image', 'sigma(theta)'),
                ('polynomial_residual', 'Evaluate(candidate,theta)'),
                ('derivative', 'Evaluate(Derivative(candidate),theta)'),
                ('invariance', 'sigma(theta)-theta'))}


def _cubic_representatives(magma):
    r"""Export rational centers from the original cubic descent session.

    The lists use the original ramified generator for L, and A over b
    for E. They choose exact centers without adopting reported precision.
    The actual matrix rows, both iterates and the computed average are
    retained, so no idealized power or invariant replaces a computed one.
    """
    magma.eval('''
        integral_coordinates := func<w | [Integers()!q:q in Eltseq(w)]>;
        cubic_u1 := sigma(z); cubic_u2 := sigma(cubic_u1);
    ''')
    data = {key: magma(f'integral_coordinates({expr})').sage()
            for key, expr in (('image', 'action(g)(a)'),
                              ('q', 'coordinates'))}
    data['root_images'] = magma('''[integral_coordinates(action(tau^i)(ell)):
        i in [0..5]]''').sage()
    data['basis_rows'] = magma('''[integral_coordinates(basis_matrix[i]):
        i in [1..3]]''').sage()
    for key, field in (('L_polynomial', 'L'), ('U_polynomial', 'U')):
        data[key] = magma(f'''[Integers()!q:
            q in Coefficients(DefiningPolynomial({field}))]''').sage()
    data['E_polynomial'] = magma('''[integral_coordinates(q):
        q in Coefficients(DefiningPolynomial(E))]''').sage()
    for key, expr in (
            ('transport', 'image_A'), ('b', 'b'), ('frobenius_b', 'frob(b)'),
            ('seed', 'z'), ('seed_image', 'cubic_u1'),
            ('seed_image2', 'cubic_u2'), ('invariant', 'theta'),
            ('invariant_image', 'sigma(theta)'),
            ('polynomial_residual', 'Evaluate(candidate,theta)'),
            ('derivative', 'Evaluate(Derivative(candidate),theta)'),
            ('invariance', 'sigma(theta)-theta')):
        data[key] = magma(f'''[integral_coordinates(q):
            q in Eltseq(E!({expr}))]''').sage()
    return data
