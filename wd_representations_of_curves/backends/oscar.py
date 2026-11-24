r"""Factorization over finite-characteristic function fields
========================================================

Let `k` be a finite field and `C/k` a function field of one variable.
For a nonzero `f\in C[z]`, exact factorization consists of its unit and
monic irreducible factors with positive multiplicities. Residual
polynomials of the component valuations in Section 3 of [BDWZ2026]_
have precisely such coefficient fields. Their presentations may involve
generic quotients, nonprime constants, or inseparable extensions of
`k(t)`; the specified embeddings are part of the arithmetic data.

This module supplies an optional factorization callable using Hecke,
the number-theory component of OSCAR, in a Julia subprocess. Sage first
constructs a simple separable model over its *full* constant field.
The existing public functions in
:mod:`~wd_representations_of_curves.residue_fields` supply the coordinate
changes. This normalization is necessary: a presentation with hidden
constants can defeat Hecke's norm-based factorization even when the
same polynomial factors over an explicitly declared constant field.

Finite fields, rational function fields and simple algebraic function
fields are transported by their defining equations and power-basis
coordinates. Integers travel as decimal strings, so there is no
floating-point conversion. The chosen constant generators are preserved.
Julia returns coefficient coordinates, not expressions to evaluate.
Sage checks their round trips and the exact factor product and degree.
Irreducibility relies on Hecke's exact factorization algorithm
[HeckeFactor2026]_; the transport checks do not prove it independently.
No local Galois oracle, geometric certification or MCLF dependency is
introduced. Importing this module starts no external process.

For the norm used by Hecke's factorization, the Julia worker supplies a
more specific public ``Hecke.norm`` method. For `L=K(a)`, it forms the
matrix of multiplication by `f` in the power basis of `L/K` and takes
its determinant over `K[z]`. This is the definition of the polynomial
norm, valid in every characteristic. Hecke 0.41.1's power-sum norm can
divide by the characteristic on actual residual inputs. The determinant
method avoids that division; no installed Hecke files are modified.

INSTALLATION:

Install Julia 1.10 or later. In a terminal, create a dedicated environment::

    julia --project="$HOME/.local/share/wd-oscar" -e 'using Pkg; Pkg.add([PackageSpec(name="Hecke", version="0.41.1"), PackageSpec(name="JSON3", version="1.14.3")]); Pkg.pin(["Hecke", "JSON3"])'

The tested versions are Julia 1.10.13, Hecke 0.41.1 and JSON3 1.14.3.
Hecke and JSON3 suffice; a full Oscar.jl installation is not required.
Retain the environment's ``Project.toml`` and ``Manifest.toml`` together
with the Julia version to reproduce its resolved dependencies.
The subprocess implementation has been tested on Linux; Windows portability
has not been established. To select an existing installation,
set ``WD_OSCAR_JULIA`` to the Julia executable and ``WD_OSCAR_PROJECT``
to its project directory. Defaults are ``julia`` on ``PATH`` and
``~/.local/share/wd-oscar``. The environment must contain Hecke and JSON3;
no packages are downloaded automatically by a factorization call.

EXAMPLES::

    sage: from functools import partial
    sage: from wd_representations_of_curves.backends.oscar import (
    ....:     factor_residual_polynomial as oscar_factor)
    sage: from wd_representations_of_curves.residual_factorization import (
    ....:     factor_residual_polynomial)
    sage: B.<t> = FunctionField(GF(3))
    sage: P.<b> = B[]
    sage: C.<a> = B.extension(b^2-(t^3-t))
    sage: R.<z> = C[]
    sage: f = (a+1)*(z^2+1)*(z-a)^2
    sage: oscar_statistics = []
    sage: fallback = partial(oscar_factor, statistics=oscar_statistics)
    sage: out = factor_residual_polynomial(  # optional - oscar
    ....:     f, fallback=fallback)
    sage: out.prod() == f  # optional - oscar
    True
    sage: sorted((h.degree(), e) for h, e in out)  # optional - oscar
    [(1, 2), (2, 1)]
    sage: record, = oscar_statistics  # optional - oscar
    sage: all(record[k] for k in ('julia_version', 'hecke_version', 'json3_version'))  # optional - oscar
    True
    sage: record['coefficient_round_trips'] and record['product_checked']  # optional - oscar
    True
    sage: record['julia_seconds'] >= 0 and isinstance(record['translation_used'], bool)  # optional - oscar
    True

The callable can also be passed as ``fallback`` to the component valuation
and curve-computation functions. Native Sage factorization remains the
first choice in those interfaces, so selecting this fallback need not invoke
Oscar at all. The supplied list receives a diagnostic dictionary for each
actual Oscar call and otherwise remains empty; a failed call retains its
completed stages. The example's ``partial`` works unchanged with
``section5_1_example(verification='full', fallback=fallback)`` and the other
worked curve examples. Direct calls to ``oscar_factor`` always invoke Julia.
Hecke can still reject supported field types when its
factorization search fails; such failures propagate explicitly.
Over an algebraic model `k(t)(a)`, failure of Hecke's bounded shift search
triggers one exact translation `z\mapsto z+t a`, whose inverse transports
the factors back. This resolves the repeated finite-characteristic shifts
in the small-characteristic regression; it does not guarantee termination
on every supported field.
One Julia worker is retained between calls to reuse compiled code; factors
are computed afresh on every request. Worker requests are serialized. A timeout or
communication failure stops that worker, and a later call starts a new one.
"""

import atexit
import json
from functools import partial
import math
import os
from pathlib import Path
import selectors
import subprocess
import tempfile
from threading import Lock
from time import perf_counter

from sage.all import ZZ
from sage.categories.function_fields import FunctionFields
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.function_field.function_field_rational import (
    RationalFunctionField,
)
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic
from sage.structure.factorization import Factorization

from ..residual_factorization import (
    _check_factorization, _check_maps, _generators, normalize_residue_field,
)


# -----------------------------------------------------------------------------
# User functions
# -----------------------------------------------------------------------------


def factor_residual_polynomial(polynomial, *, statistics=None, timeout=300):
    r"""Factor exactly over a finite field or a residue function field.

    INPUT:

    - ``polynomial`` -- nonzero univariate polynomial over an exact finite
      field or one-variable function field in positive characteristic;
      generic finite quotient/fraction presentations are normalized;
    - ``statistics`` -- list receiving a dictionary of versions, field
      models, timings and successful checks (default ``None``); a failed
      call leaves its completed stages in this dictionary;
    - ``timeout`` -- positive finite number of seconds allowed for each
      Julia request, including worker startup when needed (default 300).
      Sage model construction is outside this deadline.

    OUTPUT:

    A Sage ``Factorization`` in the identical input polynomial ring,
    with its unit and positive multiplicities. Missing Julia/packages or
    invalid subprocess output raise ``RuntimeError``. Unsupported models
    raise ``NotImplementedError``; failed exact transport or factorization
    raises ``ArithmeticError``. A subprocess deadline raises
    ``TimeoutError``. There is no silent fallback or partial factorization.

    ASSUMPTIONS:

    The coefficient presentation defines a field. Generic quotient
    irreducibility is checked by the existing normalization service.
    Full constants are computed by Sage, rather than supplied as an
    unverified hypothesis. The returned irreducible factors rely on
    Hecke's exact ``factor`` contract for the transported field.

    ALGORITHM:

    Normalize finite coefficients or use ``residue_function_field`` for
    a simple separable model. Compute its full constants and apply
    ``model_over_full_constants``. Serialize the defining equations and
    coefficients, retaining both inverse coordinate maps. Run Hecke's
    ``factor`` in the retained Julia worker. If its bounded shift search
    reports exhaustion over `k(t)(a)`, try `f(z+t a)` once and undo
    the translation on the factors. Make factors monic, multiplying
    their leading coefficients to the appropriate powers into the unit.
    Check returned round trips on
    all original tower generators and input coefficients, then import
    factors and unit and check their full product and degree in Sage.

    MATHEMATICAL JUSTIFICATION AND PROOF STATUS:

    The public Sage model constructions provide field isomorphisms.
    Reconstructing the same defining equations, with their chosen
    generator images, gives another field isomorphism to Julia's model.
    These isomorphisms preserve irreducibility, units and multiplicities.
    The worker's characteristic-independent norm is `\det(M_f)`, where
    column `j` is the coordinate vector of `f a^j` in the power basis of
    `k(t)(a)/k(t)`. This is the norm by definition, so it supplies the same
    mathematical operation required by Hecke's factorization algorithm.
    Likewise substitution by `z+t a` is a polynomial-ring automorphism,
    with inverse substitution by `z-t a`, so its transported factors have
    the same irreducibility and multiplicity guarantees.
    The mathematical content of the coordinate changes is documented
    in :mod:`~wd_representations_of_curves.residue_fields`; the exact
    external factorization relies on [HeckeFactor2026]_. Round-trip and
    product checks detect transport errors, not an incorrect external
    irreducibility claim. No statement about curve semistability follows.

    EXAMPLES::

        sage: from wd_representations_of_curves.backends.oscar import (
        ....:     factor_residual_polynomial)
        sage: B.<t> = FunctionField(GF(3))
        sage: P.<b> = B[]
        sage: C.<a> = B.extension(b^2+1)
        sage: R.<z> = C[]
        sage: records = []
        sage: f = (t+1)*(z^2+1)^3
        sage: out = factor_residual_polynomial(  # optional - oscar
        ....:     f, statistics=records)
        sage: out.prod() == f  # optional - oscar
        True
        sage: sorted(e for h, e in out)  # optional - oscar
        [3, 3]
        sage: records[0]['constant_field_order']  # optional - oscar
        9
    """
    from ..residue_fields import (
        model_over_full_constants, residue_function_field,
    )

    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be positive and finite')
    if not isinstance(polynomial.parent(), PolynomialRing_generic):
        raise NotImplementedError('require a univariate polynomial')
    if not polynomial:
        raise ValueError('factorization of zero is undefined')
    C = polynomial.base_ring()
    if not C.is_exact() or C.characteristic() <= 0:
        raise NotImplementedError('require an exact positive-characteristic field')
    report = {}
    if statistics is not None:
        statistics.append(report)
    start = perf_counter()
    fallback = partial(factor_residual_polynomial, timeout=timeout)
    N, forward, inverse = normalize_residue_field(
        C, fallback=fallback)
    if N in FunctionFields():
        D, to_D, from_D = residue_function_field(N, fallback=fallback)
        if isinstance(D, RationalFunctionField):
            G, to_G, from_G = D, D, D
        else:
            raw, rho = D.exact_constant_field(name='oscar_c')
            k, _, from_k = normalize_residue_field(raw)
            embedding = k.hom([rho(from_k(k.gen()))], D)
            G, to_G, from_G = model_over_full_constants(D, k, embedding)
        to_N, from_N = forward, inverse
        forward = lambda z: to_G(to_D(to_N(z)))
        inverse = lambda z: from_N(from_D(from_G(z)))
    else:
        G = N
    _check_maps(C, G, forward, inverse)
    report.update(model=str(G), model_seconds=perf_counter()-start)
    k = G if isinstance(G, FiniteField) else G.constant_base_field()
    report['constant_field_order'] = k.cardinality()
    codec = _CoefficientCodec(G)
    samples = _generators(C) + polynomial.list()
    payload = dict(field=codec.description,
                   coefficients=[codec.encode(forward(c)) for c in polynomial],
                   samples=[codec.encode(forward(c)) for c in samples])
    start = perf_counter()
    reply = _run_julia(payload, timeout)
    report['julia_seconds'] = perf_counter()-start
    report.update(reply.get('versions', {}))
    if reply.get('status') != 'ok':
        error = reply.get('error', 'missing factorization result')
        if reply.get('status') == 'unsupported':
            raise NotImplementedError(f'OSCAR/Hecke: {error}')
        raise ArithmeticError(f'OSCAR/Hecke factorization failed: {error}')
    report['translation_used'] = reply.get('translation_used', False)
    returned = reply.get('samples', [])
    if len(returned) != len(samples) or any(
            inverse(codec.decode(value)) != c
            for value, c in zip(returned, samples)):
        raise ArithmeticError('Julia coefficient round trip failed')
    report['coefficient_round_trips'] = True
    R = polynomial.parent()
    start = perf_counter()
    factors = Factorization([
        (R([inverse(codec.decode(c)) for c in factor['coefficients']]),
         ZZ(factor['exponent'])) for factor in reply['factors']],
        unit=inverse(codec.decode(reply['unit'])), sort=False)
    result = _check_factorization(polynomial, factors)
    report.update(import_seconds=perf_counter()-start, product_checked=True)
    return result


# -----------------------------------------------------------------------------
# Classes: coefficient transport only
# -----------------------------------------------------------------------------


class _CoefficientCodec:
    """Encode exact field elements in their specified power bases."""

    def __init__(self, field):
        self.field = field
        if isinstance(field, FiniteField):
            if field.degree() == 1:
                self.kind = 'prime'
                self.description = dict(kind='prime', p=str(field.characteristic()))
                return
            self.kind = 'finite'
            self.base = _CoefficientCodec(field.prime_subfield())
            modulus = field.modulus()
        elif isinstance(field, RationalFunctionField):
            self.kind = 'rational'
            self.base = _CoefficientCodec(field.constant_base_field())
            self.description = dict(kind=self.kind, base=self.base.description)
            return
        elif field in FunctionFields() and isinstance(
                field.base_field(), RationalFunctionField):
            self.kind = 'algebraic'
            self.base = _CoefficientCodec(field.base_field())
            modulus = field.polynomial()
        else:
            raise NotImplementedError(f'unsupported Julia field model: {field}')
        self.description = dict(kind=self.kind, base=self.base.description,
                                modulus=[self.base.encode(c) for c in modulus])

    def encode(self, value):
        z = self.field(value)
        if self.kind == 'prime':
            return str(ZZ(z))
        if self.kind == 'rational':
            return [[self.base.encode(c) for c in p.list()]
                    for p in (z.numerator(), z.denominator())]
        cs = z.polynomial().list() if self.kind == 'finite' else z.list()
        return [self.base.encode(c) for c in cs]

    def decode(self, value):
        C = self.field
        if self.kind == 'prime':
            return C(ZZ(value))
        if self.kind == 'rational':
            numerator, denominator = value
            return self._evaluate(numerator)/self._evaluate(denominator)
        return self._evaluate(value)

    def _evaluate(self, coefficients):
        C = self.field
        return sum((C(self.base.decode(c))*C.gen()**i
                    for i, c in enumerate(coefficients)), C.zero())


class _JuliaWorker:
    """Own a serial arithmetic subprocess and its pipe deadlines."""

    def __init__(self):
        self._process = None
        self._signature = None
        self._stderr = None
        self._lock = Lock()

    def request(self, payload, timeout):
        executable = os.environ.get('WD_OSCAR_JULIA', 'julia')
        project = os.path.expanduser(os.environ.get(
            'WD_OSCAR_PROJECT', '~/.local/share/wd-oscar'))
        worker = Path(__file__).with_name('_oscar_factor.jl')
        signature = executable, project, worker.stat().st_mtime_ns
        with self._lock:
            start = perf_counter()
            if (signature != self._signature or self._process is None
                    or self._process.poll() is not None):
                self._stop()
                self._stderr = tempfile.TemporaryFile()
                try:
                    self._process = subprocess.Popen(
                        [executable, '--startup-file=no', f'--project={project}',
                         str(worker)], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=self._stderr, bufsize=0)
                except OSError as error:
                    self._stop()
                    raise RuntimeError(
                        'Julia is unavailable; install it or set '
                        'WD_OSCAR_JULIA') from error
                self._signature = signature
                os.set_blocking(self._process.stdin.fileno(), False)
                os.set_blocking(self._process.stdout.fileno(), False)
            process = self._process
            pending = memoryview((json.dumps(payload)+'\n').encode())
            answer = bytearray()
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdin, selectors.EVENT_WRITE)
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while b'\n' not in answer:
                        remaining = timeout-(perf_counter()-start)
                        events = selector.select(max(0, remaining))
                        if not events or remaining <= 0:
                            raise TimeoutError(
                                'Julia residual factorization timed out')
                        for key, _ in events:
                            try:
                                if key.fileobj is process.stdin:
                                    n = os.write(key.fd, pending[:65536])
                                    pending = pending[n:]
                                    if not pending:
                                        selector.unregister(process.stdin)
                                else:
                                    data = os.read(key.fd, 65536)
                                    if not data:
                                        raise OSError('Julia worker exited')
                                    answer.extend(data)
                            except BlockingIOError:
                                continue
                return bytes(answer)
            except TimeoutError:
                self._stop()
                raise
            except OSError as error:
                self._stderr.seek(0)
                detail = self._stderr.read().decode(errors='replace')[-3000:]
                self._stop()
                raise RuntimeError(
                    'Julia worker failed; check Hecke/JSON3 in '
                    f'{project}: {detail}') from error
            except BaseException:
                self._stop()
                raise

    def close(self):
        with self._lock:
            self._stop()

    def _stop(self):
        if self._process is not None:
            if self._process.poll() is None:
                self._process.kill()
            self._process.wait()
            self._process.stdin.close()
            self._process.stdout.close()
        if self._stderr is not None:
            self._stderr.close()
        self._process = self._signature = self._stderr = None


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _run_julia(payload, timeout):
    """Exchange one request without a shell, result cache or implicit installs."""
    try:
        reply = json.loads(_worker.request(payload, timeout))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        _worker.close()
        raise RuntimeError('Julia worker returned invalid JSON') from error
    if not isinstance(reply, dict):
        _worker.close()
        raise RuntimeError('Julia worker returned an invalid response')
    return reply


_worker = _JuliaWorker()
atexit.register(_worker.close)
