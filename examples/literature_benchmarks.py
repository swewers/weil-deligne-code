r"""Reference curves for the cover method
====================================

Let Y/Q_p be a smooth projective curve presented by a finite cover of
P^1. A benchmark consists of its equation, any supplied geometric input,
and independently sourced expectations for

    WD(H^1(Y)) = W_1 + W_0 tensor sp_2.

In particular, dim(W_1) + 2*dim(W_0) = 2*g(Y) and rank(N) = dim(W_0).
These identities alone do not certify the reduction geometry.

This module PREPARES benchmarks; it does not yet run an equation-to-WD
algorithm. No reference value is obtained by running the implementation
being tested. The admissible cases are equation-only inputs for the
future automatic path. In degree p, target models and splitting-field
polynomials are fixed inputs, not reconstructed by a general
rigidification algorithm. The arithmetic base is always Q_p, represented
by (QQ, QQ.valuation(p)).

The sources are [BDWZ2026]_, Sections 5.1--5.2; [BDW2024]_, Examples
3.1--3.3; [BBW2017]_, Examples 3.8--3.9; and [Ossen2024]_, Examples
5.13, 5.16--5.17. The reference snapshot of the manuscript is commit
56918882424bc9ec0d7cb4689530083695ec7c7d. For Section 5.2 the author's
subsequent instruction supersedes that snapshot: omit the Gauss component
and root at the boundary of D(x^2+14*x+11, 3). Do not refine that input
until it separates the branch locus. The local geometry and resulting
representation in this case are author-supplied expectations awaiting
justification in the article, not an application of the branch-separating
cover theorem.

Reference conventions
---------------------

Polynomials in T are recorded by coefficients in ASCENDING order.
``local_euler_polynomial`` means the usual local Euler polynomial on
inertia invariants with monodromy imposed. A ``residue_frobenius`` record
instead concerns the specified smooth projective residue curve and a
specified geometric Frobenius lift. It is NOT the local Euler factor of
the original curve and must not be compared with an arbitrary Frobenius
representative chosen by a Galois backend. Arithmetic Frobenius acts by
inverse eigenvalues. Similarly, an Artin quotient after unramified twist
need not be the Galois group of the extension selected by the algorithm.

``positive_component_genera`` ignores rational components; this is useful
when an automatic construction uses a nonminimal semistable model.
Exact component genera/counts are separately recorded only for specified
models. ``None`` means no independent expectation has been recorded, not
zero. References and remaining obligations accompany each case.

Preparation status
------------------

* ``paper_5_1`` and ``bdw_3_1``--``bdw_3_3`` are fixed equation inputs for
  the automatic admissible path. Resolving-field construction belongs to
  that path, not to these fixtures.
* ``paper_5_2`` supplies precisely THREE target valuations, no Gauss,
  and the splitting polynomial T^4+12*T^2+12. Geometric correctness is
  supplied by the author, as agreed; a dimension check is only a
  plausibility check.
* ``picard_3_8`` and ``picard_3_9`` supply target valuations and splitting
  polynomials T^8+3 and T^4+3. These finite Galois extensions of Q_3 are
  obtained from the papers' extensions over Q_3^nr. See the coordinate
  changes in Examples 3.8 and 3.9, respectively.
* ``ossen_5_16`` supplies the two target valuations from Example 5.16,
  in the ORIGINAL coordinate. Its resolving polynomial remains TODO.
* ``ossen_5_17`` includes an explicit polynomial obtained from Example
  5.13's construction. Its local splitting field contains fourth roots
  of 3, i, and all fibres above 0,i,-i. The preceding warning in the
  thesis distinguishes stable reduction of the curve from resolution of
  every component of a chosen model. Therefore resolution of this exact
  normalization must still be verified; the fixture does not silently
  certify it.

TODO: Connect the fixtures to the future high-level entry functions and
compare complete characters/traces where published, not only dimensions
and conductors. For BDW's named group elements, first identify the actions
or quotient maps; character-table row numbers alone are not a certificate.
For Ossen 5.16 recover and check a finite Galois resolving-field input.
For Ossen 5.17 check the supplied field against the chosen normalization.
For both quartics, recover additional independent conductor/Frobenius data
where possible. Unknown values must not be filled using the tested code.

EXAMPLES::

    sage: from examples.literature_benchmarks import (
    ....:     benchmark_names, benchmark_reference, benchmark_input)
    sage: len(benchmark_names())
    9
    sage: benchmark_reference('paper_5_2')['expected']['monodromy_rank']
    2
    sage: data = benchmark_input('picard_3_8')
    sage: data['equation']
    y^3 - x^4 - 1
    sage: data['model'].root_valuation()(data['F_X'].gen())
    3/8
    sage: data['resolving_polynomial']
    T^8 + 3

Only coefficient and metadata construction is needed for an admissible
input; no model, Galois oracle or external process is started::

    sage: data = benchmark_input('bdw_3_2')
    sage: data['model'] is None, data['resolving_polynomial'] is None
    (True, True)
"""

from copy import deepcopy


# -----------------------------------------------------------------------------
# Benchmark inputs and independent references
# -----------------------------------------------------------------------------


def benchmark_names():
    """Return the benchmark identifiers in their intended review order.

    EXAMPLES::

        sage: from examples.literature_benchmarks import benchmark_names
        sage: benchmark_names()[0], benchmark_names()[-1]
        ('paper_5_1', 'ossen_5_17')
    """
    return tuple(_REFERENCES)


def benchmark_reference(name):
    """Return a fresh dictionary of source-derived reference data.

    INPUT:

    - ``name`` -- one of the strings returned by :func:`benchmark_names`

    OUTPUT: a dictionary specifying the prime, equation, input mode,
    expected invariants, their provenance and outstanding obligations.
    This function needs neither Sage nor any arithmetic backend.

    EXAMPLES::

        sage: from examples.literature_benchmarks import benchmark_reference
        sage: r = benchmark_reference('bdw_3_1')
        sage: r['p'], r['genus'], r['expected']['weight_one_dimension']
        (2, 3, 6)
        sage: benchmark_reference('not-a-benchmark')
        Traceback (most recent call last):
        ...
        ValueError: unknown literature benchmark: not-a-benchmark
    """
    if not isinstance(name, str):
        raise TypeError('name must be a benchmark identifier')
    if name not in _REFERENCES:
        raise ValueError(f'unknown literature benchmark: {name}')
    return deepcopy(_REFERENCES[name])


def benchmark_input(name):
    r"""Return the exact input of one reference cover over Q_p.

    INPUT:

    - ``name`` -- a benchmark identifier

    OUTPUT: a dictionary containing ``base=(QQ,v_K)``, ``F_X``, the
    polynomial ``equation`` in ``F_X[y]``, ``model``,
    ``resolving_polynomial`` in ``QQ[T]``, and ``reference`` metadata.
    ``model`` and ``resolving_polynomial`` are None for the automatic
    admissible path. The resolving polynomial is also None for the
    explicitly unfinished Ossen 5.16 input; read its status in reference.
    A polynomial specifies its LOCAL SPLITTING FIELD, not the simple
    extension obtained by adjoining one root.

    ALGORITHM: instantiate the displayed equation and supplied valuations
    literally. In Ossen 5.16 use the common auxiliary coordinate t=3*x,
    then transport both component valuations back to the original field.
    No model construction from a marking, normalization or WD computation
    is used to manufacture the expected answers.

    EXAMPLES::

        sage: from examples.literature_benchmarks import benchmark_input
        sage: data = benchmark_input('paper_5_2')
        sage: data['equation'].degree(), len(data['model'].valuations())
        (2, 3)
        sage: data['resolving_polynomial']
        T^4 + 12*T^2 + 12
        sage: data['reference']['branch_separation_required']
        False
    """
    reference = benchmark_reference(name)
    from sage.all import FunctionField, PolynomialRing, QQ

    F = FunctionField(QQ, 'x')
    x = F.gen()
    R = PolynomialRing(F, 'y')
    y = R.gen()
    p = reference['p']
    v_K = QQ.valuation(p)
    if name == 'paper_5_1':
        equation = y**3 - (x**6 + 15*x**4 + 75*x**2 + 62625)
    elif name == 'bdw_3_1':
        equation = y**3 - (x**4 + 2*x**3 + 2)
    elif name == 'bdw_3_2':
        equation = y**3 - (x**4 + 2*x + 2)
    elif name == 'bdw_3_3' or name == 'picard_3_8':
        equation = y**3 - (x**4 + 1)
    elif name == 'paper_5_2':
        equation = y**2 - (x**5 - 8*x**4 - 22*x**3 - 116*x**2 + 41*x - 4)
    elif name == 'picard_3_9':
        equation = y**3 - (3*x**4 + x**3 - 54)
    elif name == 'ossen_5_16':
        equation = (y**3 - 3*y**2 + (-3*x**2 - 2*x)*y
                    + 3*x**4 - 3*x - 1)
    else:  # Ossen 5.17 = 5.13
        equation = y**3 + 3*x*y**2 - 3*y - 2*x**4 - x**2 - 1

    model = supplied_target_model(name, F, v_K)
    P = PolynomialRing(QQ, 'T')
    T = P.gen()
    q = None
    if name == 'paper_5_2':
        q = T**4 + 12*T**2 + 12
    elif name == 'picard_3_8':
        q = T**8 + 3
    elif name == 'picard_3_9':
        q = T**4 + 3
    elif name == 'ossen_5_17':
        # Example 5.13: pi^4=3, i^2=-1, and the fibres at 0,+i,-i.
        # Product of the two conjugate fibre cubics at +/-i:
        fibre_norm = (T**3 - 3*T - 2)**2 + 9*T**4
        q = (T**4 - 3)*(T**2 + 1)*(T**3 - 3*T - 1)*fibre_norm
    return dict(base=(QQ, v_K), F_X=F, equation=R(equation), model=model,
                resolving_polynomial=q, reference=reference)


def supplied_target_model(name, F, v_K):
    r"""Return the target model specified by a degree-p example.

    INPUT:

    - ``name`` -- a benchmark identifier
    - ``F`` -- the original rational function field QQ(x)
    - ``v_K`` -- the normalized valuation at the example's prime

    OUTPUT: the explicitly specified :class:`ModelOfProjectiveLine`,
    or None for an automatic admissible input. No branch-separating
    refinement is performed. Ossen 5.16 deliberately keeps the rational
    component upstairs instead of contracting to a self-node.

    The exact valuation data are derived from the cited discoids and
    coordinate changes. In Section 5.2 the choice of the smaller model is
    the author's specification; semistability and the outgoing-branch
    interpretation remain supplied geometric hypotheses.

    EXAMPLES::

        sage: from examples.literature_benchmarks import supplied_target_model
        sage: F.<x> = FunctionField(QQ)
        sage: model = supplied_target_model('picard_3_9', F, QQ.valuation(3))
        sage: [v(x) for v in model.valuations()]
        [1/2, 1]
        sage: model.valuations()[1](x-3)
        5/4
    """
    reference = benchmark_reference(name)
    from sage.all import GaussValuation, QQ
    if F.constant_field() is not QQ or v_K != QQ.valuation(reference['p']):
        raise ValueError('F and v_K must represent the specified Q_p base')
    if reference['mode'] == 'automatic_admissible':
        return None
    from wd_representations_of_curves.models_of_projective_line import (
        ModelOfProjectiveLine,
    )

    t = F._ring.gen()
    G = GaussValuation(F._ring, v_K)
    if name == 'paper_5_2':
        h = t**2 + 14*t + 11
        a = G.augmentation(t+1, QQ(1)/2)
        values = [a.augmentation(h, level)
                  for level in (QQ(3), QQ(7)/2, QQ(11)/2)]
    elif name == 'picard_3_8':
        values = [G.augmentation(t, QQ(3)/8)]
    elif name == 'picard_3_9':
        values = [G.augmentation(t, QQ(1)/2),
                  G.augmentation(t-3, QQ(5)/4)]
    elif name == 'ossen_5_16':
        x = F.gen()
        forward, backward = F.hom([x/3]), F.hom([3*x])
        values = [G.augmentation(t, QQ(3)/5), G.augmentation(t, 1)]
        # Both valuations have the same presentation exponent, as required
        # by the current model constructor. Their values on original x
        # are -2/5 and 0, NOT 3/5 and 1.
        return ModelOfProjectiveLine([
            F.valuation((F.valuation(v), forward, backward)) for v in values])
    else:  # Ossen 5.17
        values = [G, G.augmentation(t, 1),
                  G.augmentation(t**2+1, QQ(3)/4)]
    return ModelOfProjectiveLine([F.valuation(v) for v in values])


# -----------------------------------------------------------------------------
# Fixed reference data (not outputs of production computations)
# -----------------------------------------------------------------------------

_REFERENCES = {
    'paper_5_1': {
        'p': 5, 'genus': 4, 'cover_degree': 3,
        'mode': 'automatic_admissible',
        'equation': 'y^3 = x^6 + 15*x^4 + 75*x^2 + 62625',
        'source': 'BDWZ2026, Section 5.1; snapshot 5691888',
        'branch_separation_required': True,
        'resolving_status': 'construct_automatically',
        'expected': {
            'wd_dimension': 8, 'weight_zero_dimension': 2,
            'weight_one_dimension': 4, 'monodromy_rank': 2,
            'positive_component_genera': (1, 1),
            'conductor': 6, 'swan': 0, 'local_euler_polynomial': (1, 0, 5),
            'target_component_count': 2,
            'inertia_order_on_cohomology': 2,
            'graph_character_values': (2, -2, 0, 0),
        },
        'reference_notes': (
            'Target: v1(x)=1/2, v2(x^2+5)=2; root v1, no Gauss.',
            'W0=chi_ram*(1+eta_unr); graph values ordered 1,sigma,tau,sigma*tau.',
            'W1=(1+chi_ram)*Psi; arithmetic Frobenius on Psi has T^2+1/5.',
            'Specified resolved source has genera 0,0,0,1,1 and six edges.',
        ),
        'todo': (),
    },
    'bdw_3_1': {
        'p': 2, 'genus': 3, 'cover_degree': 3,
        'mode': 'automatic_admissible',
        'equation': 'y^3 = x^4 + 2*x^3 + 2',
        'source': 'BDW2024, Example 3.1, pp. 723-725, equations (3.1)-(3.5)',
        'branch_separation_required': True,
        'resolving_status': 'construct_automatically',
        'expected': {
            'wd_dimension': 6, 'weight_zero_dimension': 0,
            'weight_one_dimension': 6, 'monodromy_rank': 0,
            'positive_component_genera': (3,),
            'conductor': None, 'swan': None, 'local_euler_polynomial': None,
            'inertia_order_on_cohomology': 12,
            'inertia_structure': 'C2^2 x C3',
            'irreducible_weil_dimensions': (2, 2, 2),
            'normalized_artin_group_small_id': (72, 30),
            'residue_frobenius': {
                'p': 2, 'curve': 'z^3 = u^4 + u',
                'det_one_minus_geometric_frobenius_T': (1, 0, 0, 0, 0, 0, 8),
                'twist_curve': 'z^3 = u^4 + u + 1',
                'twist_polynomial': (1, 0, 4, 0, 8, 0, 8),
            },
        },
        'reference_notes': (
            'tau1(u,z)=(u+1,z), tau2(u,z)=(u+zeta3,z), sigma(u,z)=(u,zeta3*z).',
            'phi0 conjugates tau1 to tau1, tau2 to tau1*tau2, sigma to sigma^-1.',
            'After the source unramified twist, tau1 and tau2 have trace -2.',
            'The source identifies rho using the labelled element phi0*sigma*tau2;',
            'its normalized eigenvalues are 1,-omega,-omega^2, each twice.',
        ),
        'todo': ('Implement the labelled character comparison without assuming '
                 'a canonical backend Frobenius lift.',),
    },
    'bdw_3_2': {
        'p': 2, 'genus': 3, 'cover_degree': 3,
        'mode': 'automatic_admissible',
        'equation': 'y^3 = x^4 + 2*x + 2',
        'source': 'BDW2024, Example 3.2, p. 725, equation (3.6)',
        'branch_separation_required': True,
        'resolving_status': 'construct_automatically',
        'expected': {
            'wd_dimension': 6, 'weight_zero_dimension': 0,
            'weight_one_dimension': 6, 'monodromy_rank': 0,
            'positive_component_genera': (3,),
            'conductor': None, 'swan': None, 'local_euler_polynomial': None,
            'inertia_order_on_cohomology': 36,
            'inertia_structure': 'C2^2 semidirect C9',
            'irreducible_weil_dimensions': (6,),
            'psi_characteristic_polynomial': (1, 0, 0, 1, 0, 0, 1),
            'residue_frobenius': {
                'p': 2, 'curve': 'z^3 = u^4 + u',
                'det_one_minus_geometric_frobenius_T': (1, 0, 0, 0, 0, 0, 8),
            },
        },
        'reference_notes': (
            'psi(u,z)=(zeta9^3*u,zeta9*z); all primitive ninth roots occur once.',
            'No radical from the printed field description is hard-coded;',
            'the admissible path must construct and check its own extension.',
        ),
        'todo': ('Identify the source inertia generators and Frobenius action '
                 'in the computed representation before full comparison.',),
    },
    'bdw_3_3': {
        'p': 2, 'genus': 3, 'cover_degree': 3,
        'mode': 'automatic_admissible',
        'equation': 'y^3 = x^4 + 1',
        'source': 'BDW2024, Example 3.3, p. 726',
        'branch_separation_required': True,
        'resolving_status': 'construct_automatically',
        'expected': {
            'wd_dimension': 6, 'weight_zero_dimension': 0,
            'weight_one_dimension': 6, 'monodromy_rank': 0,
            'positive_component_genera': (1, 1, 1),
            'conductor': 16, 'swan': 10, 'local_euler_polynomial': None,
            'inertia_order_on_cohomology': 12,
            'inertia_structure': 'C2^2 x C3',
            'irreducible_weil_dimensions': (1, 1, 1, 1, 2),
            'tame_order_three_invariants_dimension': 4,
            'tame_order_three_nontrivial_trace': 3,
            'normalized_artin_group_small_id': (24, 14),
            'sylow_two_invariants_dimension': 0,
            'residue_frobenius': {
                'p': 2, 'curve': 'three smooth genus-one normalizations',
                'det_one_minus_geometric_frobenius_T': (1, 0, 6, 0, 12, 0, 8),
                'each_component_polynomial': (1, 0, 2),
            },
        },
        'reference_notes': (
            'Semistable field over Q2^nr: adjoining zeta8 and a cube root of 2.',
            'Reference source fibre: chain of three elliptic components.',
            'Correction to the published residual-action description: the',
            'order-three inertia element does not act by scaling y/2 on the',
            'two tails. There v(x^4+1)=3, so y/2 is an integral',
            'coordinate and its reduction is fixed by the C3 subgroup.',
            'The C3 action is nontrivial only on the central elliptic',
            'component. Hence dim H^1(Y)^C3=4, with trace 3 at each',
            'nonidentity element of C3.',
            'The published (2,2,2) Weil constituent dimensions rely on',
            'the incorrect common C3 action. The corrected expectation is',
            '(1,1,1,1,2). This correction comes from the component',
            'valuations and Galois action, not from matching code output.',
            'The author independently checked conductor exponent 16 with',
            'MCLF; Swan 10 follows using dim H^1(Y)^I=0.',
        ),
        'todo': ('Compare labelled representations rather than character-table '
                 'row numbers or only the Frobenius polynomial.',),
    },
    'paper_5_2': {
        'p': 2, 'genus': 2, 'cover_degree': 2,
        'mode': 'supplied_degree_p',
        'equation': 'y^2 = x^5 - 8*x^4 - 22*x^3 - 116*x^2 + 41*x - 4',
        'source': 'BDWZ2026, Section 5.2; author instruction omitting v0',
        'branch_separation_required': False,
        'resolving_status': 'author_supplied_geometry',
        'expected': {
            'wd_dimension': 4, 'weight_zero_dimension': 2,
            'weight_one_dimension': 0, 'monodromy_rank': 2,
            'positive_component_genera': (),
            'conductor': 14, 'swan': 10, 'local_euler_polynomial': (1,),
            'target_component_count': 3,
            'resolved_source_component_genera': (0, 0, 0, 0, 0),
            'resolved_source_edges': 6,
            'inertia_order_on_cohomology': 8,
        },
        'reference_notes': (
            'h=x^2+14*x+11; v1(h)=3, v2(h)=7/2, v3(h)=11/2; root v1.',
            'No Gauss component. Target does NOT separate the branch locus.',
            'L is the local splitting field of T^4+12*T^2+12 (D4 of order 8).',
            'Expected W0 is the 2-dimensional irreducible D4 character:',
            '2 on identity, -2 on central involution, 0 elsewhere; W1=0.',
            'Deleting the rational tail removes one vertex and one edge.',
        ),
        'todo': ('Author to justify local geometry, branch identification and '
                 'the partial-marking argument in the revised article.',),
    },
    'picard_3_8': {
        'p': 3, 'genus': 3, 'cover_degree': 3,
        'mode': 'supplied_degree_p',
        'equation': 'y^3 = x^4 + 1',
        'source': 'BBW2017, Example 3.8, equations (16)-(17), pp. 13-14',
        'branch_separation_required': False,
        'resolving_status': 'source_extension_up_to_unramified_base_change',
        'expected': {
            'wd_dimension': 6, 'weight_zero_dimension': 0,
            'weight_one_dimension': 6, 'monodromy_rank': 0,
            'positive_component_genera': (3,),
            'conductor': 6, 'swan': 0, 'local_euler_polynomial': (1,),
            'target_component_count': 1,
            'inertia_order_on_cohomology': 8,
        },
        'reference_notes': (
            'pi^8=-3, x=pi^3*u, y=1+pi^4*z; target v(x)=3/8.',
            'Smooth reduction z^3-z=u^4 in characteristic 3.',
            'Inertia generator: (u,z) -> (zeta8^5*u,-z).',
            'Use the local splitting field of T^8+3 over Q3.',
        ),
        'todo': ('Record additional labelled Frobenius/inertia character data '
                 'from the explicit residual action.',),
    },
    'picard_3_9': {
        'p': 3, 'genus': 3, 'cover_degree': 3,
        'mode': 'supplied_degree_p',
        'equation': 'y^3 = 3*x^4 + x^3 - 54',
        'source': 'BBW2017, Example 3.9, equations (18)-(28), pp. 14-16',
        'branch_separation_required': False,
        'resolving_status': 'source_extension_up_to_unramified_base_change',
        'expected': {
            'wd_dimension': 6, 'weight_zero_dimension': 0,
            'weight_one_dimension': 6, 'monodromy_rank': 0,
            'positive_component_genera': (1, 2),
            'conductor': 4, 'swan': 0, 'local_euler_polynomial': None,
            'target_component_count': 2,
            'inertia_order_on_cohomology': 4,
        },
        'reference_notes': (
            'pi^4=-3; target coordinates x=pi^2*u and x=3*(1+pi*v).',
            'Root has v1(x)=1/2; second component has v2(x-3)=5/4.',
            'Residue curves z^3-z=-1/u-u (genus 2) and w^3-w=v^2 (genus 1).',
            'The two components meet once. Use the splitting field of T^4+3.',
        ),
        'todo': ('Derive the local Euler polynomial and additional character '
                 'data independently from the source residual action.',),
    },
    'ossen_5_16': {
        'p': 3, 'genus': 3, 'cover_degree': 3,
        'mode': 'supplied_degree_p',
        'equation': 'y^3-3*y^2+(-3*x^2-2*x)*y+3*x^4-3*x-1 = 0',
        'source': 'Ossen2024, Example 5.16, pp. 127-130 (PDF pp. 129-132)',
        'branch_separation_required': False,
        'resolving_status': 'missing',
        'expected': {
            'wd_dimension': 6, 'weight_zero_dimension': 1,
            'weight_one_dimension': 4, 'monodromy_rank': 1,
            'positive_component_genera': (2,),
            'conductor': None, 'swan': None, 'local_euler_polynomial': None,
            'target_component_count': 2,
            'resolved_source_component_genera': (0, 2),
            'resolved_source_edges': 2,
        },
        'reference_notes': (
            'In original x: outer valuation v(x)=-2/5 and Gauss v(x)=0.',
            'In auxiliary t=3*x: v(t)=3/5 and 1.',
            'Keep the genus-zero component: it connects twice to genus 2.',
            'The stable contraction has one genus-two component and a self-node.',
            'Residue normalizations are birational to z^3+u*z+2=0',
            'and z^3+u*z+u^4=0, respectively (characteristic 3).',
        ),
        'todo': ('Recover and verify a finite Galois resolving polynomial over '
                 'Q3; do not infer resolution merely from model multiplicities.',
                 'Determine independent conductor and Frobenius data.'),
    },
    'ossen_5_17': {
        'p': 3, 'genus': 3, 'cover_degree': 3,
        'mode': 'supplied_degree_p',
        'equation': 'y^3+3*x*y^2-3*y-2*x^4-x^2-1 = 0',
        'source': 'Ossen2024, Examples 5.13 and 5.17, pp. 124 and 130',
        'branch_separation_required': False,
        'resolving_status': 'source_construction_pending_model_resolution_check',
        'expected': {
            'wd_dimension': 6, 'weight_zero_dimension': 0,
            'weight_one_dimension': 6, 'monodromy_rank': 0,
            'positive_component_genera': (1, 1, 1),
            'conductor': None, 'swan': None, 'local_euler_polynomial': None,
            'target_component_count': 3,
            'resolved_source_component_genera': (0, 1, 1, 1),
            'resolved_source_edges': 3,
        },
        'reference_notes': (
            'Target: Gauss, D(x,1), D(x^2+1,3/4); last discoid splits in two.',
            'Source fibre: rational centre with three elliptic tails.',
            'Example 5.13 adjoins pi^4=3, i^2=-1 and fibres at 0,i,-i.',
            'The +/-i fibre norm is (T^3-3*T-2)^2+9*T^4.',
            'Its product with (T^4-3)(T^2+1)(T^3-3*T-1) is squarefree.',
            'This degree-15 polynomial specifies a splitting field, not a',
            'degree-15 simple local extension. Full-model resolution still',
            'needs checking in view of the warning preceding Example 5.13.',
        ),
        'todo': ('Check that this field resolves the supplied normalization, '
                 'not just the stable contraction.',
                 'Determine independent conductor and Frobenius data.'),
    },
}
