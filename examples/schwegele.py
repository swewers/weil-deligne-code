r"""A genus-fourteen curve with totally degenerate reduction
==========================================================

Let `t=126` and let `Y/\mathbb Q` have function field `\mathbb Q(z,u)`
with equation

.. MATH::

    u^6+\frac{(1-z^5)^2+2tz^5}{tz^5}u^3+1=0.

This is the degree-six presentation used in [Schwegele2026]_, Section 1,
at the prime 5. The smooth projective curve has genus 14. The automatic
admissible-cover algorithm constructs its reduction input and resolving
extension; neither the component valuations nor a graph action are
supplied to that algorithm.

The report also gives the cyclic presentation
`y^{15}=t^{-5}x^2R^{-8}`, where `R=(x-1)/(x-t)`. The coordinates are
`x=tz^5(1+u^3)/(z^5-1)`, `y=-u/z`; conversely,
`z=-t^3y^9R^5/x`, `u=t^3y^{10}R^5/x`. The degree-six cover of the
`z`-line is tame at 5, whereas the degree-fifteen cover of the `x`-line
is wild. This is why the computation uses the former presentation.

The report predicts totally degenerate reduction over
`L=\mathbb Q_5(\zeta_5)`, with inertia `C_4` and graph representation

.. MATH::

    W_0=\mathbb Q[C_4]\oplus\mathbb Q[C_2]
             \oplus\mathbb Q[C_4\times C_2].

Here `C_2` is the unramified quadratic action. Thus the predicted WD
representation is `W_0\otimes\mathrm{sp}_2`, with dimension 28,
monodromy rank 14, conductor 23, Swan conductor zero and local Euler
polynomial `(1-T)(1-T^2)^2`. Section 3 of the report explicitly describes
the action on the graph labels, including the absence of signs, as an
expectation. Agreement with these values is a regression check, not a
proof of that expectation or of the automatic preparation's proof TODOs.

Two useful smaller comparisons from the report are the quotients by
`\mu_5` and `\mu_3`. They have equations
`y^3=tx^2(x-1)(x-t)^2` (genus two) and
`\eta^2=z^{10}+(4t-2)z^5+1` (genus four), respectively. Their reported
weight-zero representations are `\mathbb Q[C_2]` and `\mathbb Q[C_4]`,
with weight one zero. Their conductors are two and seven, Swan conductors
zero, and Euler polynomials `1-T^2` and `1-T`. The report describes two
rational components meeting in three, respectively five, nodes: Frobenius
interchanges the two primitive `\mu_3` labels, while inertia acts regularly
on the four nontrivial `\mu_5` labels. The remaining dimension-sixteen
part of the WD representation is predicted to be
`\mathbb Q[C_4\times C_2]\otimes\mathrm{sp}_2`.

The two functions below supply the exact equation and perform one full
computation. The example needs Magma for the local Galois oracle and an
explicit residual-factorization fallback. To observe progress, configure
Python logging for ``wd_representations_of_curves`` at level ``INFO``;
the coordinator reports the actual queries and timings. The calculation
is expensive and is not executed on import.

A run on 28 November 2026 completed in 2723.6 seconds (45.4 minutes),
including automatic preparation, with precision 60, full fixed-field
verification and the Magma factorization fallback. It used SageMath 10.8
and Magma 2.29-3 on an Intel Core i7-10510U. The genus-fourteen invariants
and the complete graph character agreed. The splitting degree over
`L` was two: eight Frobenius queries sufficed, using fields of degree at
most eight. The coordinator retained ten field models and reused the
prepared reduction and all inertia reductions for the genus queries.
Component normalization took 2509.3 seconds, reduction degrees (including
constant-field computations) 64.2 seconds, and fixed fields 18.6 seconds.
Thus normalization accounts for about 92 percent of this run.
The report's 36809-second run used different hardware and Sage/Magma
versions; this is not a controlled same-machine speedup comparison.
Other regression tests ran at lower priority during the first part of
the measured run.

The original report used SageMath 10.9 and Magma 2.30-1 on an AMD Ryzen
5 7500X3D under WSL2. It attributed 26371 seconds to constant-field
degrees, 9406 seconds to normalization and 938 seconds to fixed fields.
It used twenty Frobenius queries with auxiliary field degrees up to
twenty. These measurements motivated the finite-quotient reuse in
:func:`~wd_representations_of_curves.weight_zero.weight_zero_representation`.
Its two reported bugs were fixed before this benchmark: prepared residue
maps may be plain callables, and valuation separation first tries all
initial approximation chains before using already refined chains.
The small reproductions `(y^2-2)^2=x(x-5)` and
`y(y-1)(y-2)=5x` at 5 are retained in
``tests/test_automatic_cover_inputs.py`` and
``tests/test_valuation_extensions.py``.

Further work suggested by [Schwegele2026]_ remains open:

- TODO: Investigate computing only the constant-field degree without
  constructing the Riemann--Roch space `L(0)`, using exact residue data or
  known splitting over the resolving field. Genus zero alone does not
  determine the degree: ``tests/test_component_constants.py`` retains
  genus-zero examples with constant degrees one and two. A shortcut needs
  an exact identification of the constants or a justified descent argument.
- TODO: Investigate computing the Galois action on components and outgoing
  branches of a single reduction. Such an action could supply orbit and
  fixed-point counts without normalizing over every auxiliary field. The
  current fixed-field oracle supplies models only up to `K`-isomorphism,
  so compatible action maps and their justification are additional work.
  Normalization, especially Sage's valuation-extension computation, is now
  the main measured cost. In the report, changing the quadratic field
  model barely changed normalization time (42.2 versus 41.3 seconds).
- TODO: Check the report's version-specific observations on SageMath 10.9
  and Magma 2.30-1. Its characteristic-three elliptic residual-factorization
  test returned degree/multiplicity pairs `[(1,2),(3,1)]` instead of
  `[(1,2),(1,3)]`, although the product check passed. It also reported
  ``chi2``/``chi3`` label differences in package-level doctests. These are
  reported observations, not established mathematical errors; compare the
  factorization and character values before changing expected output.

The complete regression is marked ``slow`` in ``tests/test_schwegele.py``
and excluded from ordinary pytest runs. Run it explicitly with::

    sage -python -m pytest -q -m slow tests/test_schwegele.py --log-cli-level=INFO

EXAMPLES::

    sage: from examples.schwegele import schwegele_equation
    sage: f = schwegele_equation()
    sage: f.degree(), f[0], f[6]
    (6, 1, 1)
    sage: z = f.base_ring().gen()
    sage: f[3] * (126*z^5) == (1-z^5)^2+252*z^5
    True
"""

from sage.all import FunctionField, PolynomialRing, QQ

from wd_representations_of_curves.automatic_covers import (
    weil_deligne_from_admissible_cover,
)


# -----------------------------------------------------------------------------
# Curve equation and complete computation
# -----------------------------------------------------------------------------


def schwegele_equation():
    r"""Return the exact degree-six equation for the genus-fourteen example.

    OUTPUT:

    The polynomial `u^6+c(z)u^3+1` in `\mathbb Q(z)[u]`, with
    `c(z)=((1-z^5)^2+252z^5)/(126z^5)`.

    ALGORITHM: form the equation of [Schwegele2026]_, Section 1, using
    exact rational coefficients. This constructs no reduction or oracle.

    EXAMPLES::

        sage: from examples.schwegele import schwegele_equation
        sage: f = schwegele_equation()
        sage: f.base_ring().constant_base_field() is QQ
        True
        sage: f.degree()
        6
    """
    F = FunctionField(QQ, 'z')
    z = F.gen()
    u = PolynomialRing(F, 'u').gen()
    t = QQ(126)
    return u**6 + ((1-z**5)**2+2*t*z**5)/(t*z**5)*u**3 + 1


def schwegele_example(*, precision=60, fallback=None):
    r"""Return the WD representation and metadata for Schwegele's curve at 5.

    INPUT:

    - ``precision`` -- initial Magma precision (default 60);
    - ``fallback`` -- exact residual-factorization callable (default
      ``None``); pass the Magma fallback to reproduce the report.

    OUTPUT:

    The pair ``(WD, metadata)`` from
    :func:`~wd_representations_of_curves.automatic_covers.weil_deligne_from_admissible_cover`,
    retaining the automatically constructed geometry and exact fields.

    ASSUMPTIONS:

    The automatic admissibility and resolution checks must succeed.
    All auxiliary field identifications use full verification. The
    geometric proof obligations documented in the automatic-cover
    module remain; the report's predicted graph action is not an input.

    ALGORITHM:

    Pass :func:`schwegele_equation` and the normalized valuation of
    `\mathbb Q` at 5 to the automatic admissible-cover entry point.
    The existing coordinator computes both weights and checks the
    dimension against twice the function-field genus.

    MATHEMATICAL JUSTIFICATION:

    The reduction and representation algorithms are those documented by
    the automatic entry point and its public component operations. The
    independently reported invariants are in [Schwegele2026]_, Sections
    2--3. This example neither assumes those invariants during computation
    nor removes the report's qualification about the graph action.

    EXAMPLES::

        sage: from examples.schwegele import schwegele_example
        sage: from wd_representations_of_curves.backends.magma import (
        ....:     factor_residual_polynomial)
        sage: WD, data = schwegele_example(  # optional - magma, long time
        ....:     fallback=factor_residual_polynomial)
        sage: WD.dimension(), WD.monodromy_rank()  # optional - magma, long time
        (28, 14)
        sage: WD.conductor_exponent(), WD.swan_conductor()  # optional - magma, long time
        (23, 0)
        sage: data['verification']  # optional - magma, long time
        'full'
    """
    return weil_deligne_from_admissible_cover(
        QQ.valuation(5), schwegele_equation(), verification='full',
        precision=precision, fallback=fallback)
