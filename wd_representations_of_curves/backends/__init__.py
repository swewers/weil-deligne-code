r"""Optional arithmetic backends
============================

Local Galois actions and exact factorization over residue function fields
supply arithmetic data to the Sage representation and reduction modules.
Their computations must preserve the specified field embeddings and
permutation-group labels.

The ``magma`` module implements these operations using a private Magma
session. Importing this namespace starts no session. Magma is selected
explicitly through ``LocalGaloisData`` or a factorization callable, and
no MCLF installation is required.

The ``oscar`` module supplies exact residual factorization using Hecke in
Julia, selected through the same explicit factorization callable interface.
It does not implement the local Galois oracle. Importing it requires no
Julia process or installed Julia packages.

EXAMPLES::

    sage: import wd_representations_of_curves.backends

"""
