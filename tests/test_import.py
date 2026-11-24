"""Import isolation for the representation-theoretic layer.

Exact finite-group characters and formal Weil--Deligne sums can be handled
without a local-field computation. Importing these mathematical objects
must therefore neither require MCLF nor start the optional Magma backend.

The tests check the package import and then import every module in a fresh
interpreter. That interpreter forbids optional dependencies and replaces
Magma's startup method with a failure, detecting accidental backend use.

EXAMPLES:

Run the import checks from code/::

    sage -python -m pytest -q tests/test_import.py
"""

import os
import subprocess
import sys
from pathlib import Path


# -----------------------------------------------------------------------------
# Test functions
# -----------------------------------------------------------------------------


def test_package_import_does_not_require_magma_or_mclf():
    import wd_representations_of_curves
    assert (
        wd_representations_of_curves.__name__ == "wd_representations_of_curves"
    )


def test_all_modules_import_without_optional_dependencies():
    # Test in a fresh interpreter so the suite's prior imports cannot mask a
    # dependency. Sage may define a dormant Magma interface; forbid starting it.
    script = '''
import importlib
import importlib.abc
import pkgutil
import sys

class NoOptionalDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mclf', 'padic_Galois_data'}:
            raise AssertionError('unexpected optional dependency: ' + fullname)

sys.meta_path.insert(0, NoOptionalDependencies())
import sage.all
from sage.interfaces.magma import Magma

def forbidden_start(*args, **kwargs):
    raise AssertionError('package import tried to start Magma')

Magma._start = forbidden_start
import subprocess

def forbidden_process(*args, **kwargs):
    raise AssertionError('package import tried to start an external process')

subprocess.Popen = forbidden_process
import wd_representations_of_curves as package
for info in pkgutil.walk_packages(package.__path__, package.__name__ + '.'):
    importlib.import_module(info.name)
assert not any(
    name.split('.')[0] in {'mclf', 'padic_Galois_data'} for name in sys.modules
)
'''
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ, PYTHONPATH=str(root))
    result = subprocess.run([sys.executable, "-c", script], cwd=root,
                            env=environment, capture_output=True, text=True,
                            timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
