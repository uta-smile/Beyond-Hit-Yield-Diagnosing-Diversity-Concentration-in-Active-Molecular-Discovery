"""TRUST-Mol.

Importing this package applies the project's resource limits before any
numerical library has a chance to load. See :mod:`trustmol.runtime` for what is
capped and how to override it. This runs at import because BLAS reads its thread
count once, at load time: a limit applied later is a limit that does nothing.
"""

from trustmol.runtime import configure as _configure

LIMITS = _configure()

__all__ = ["LIMITS"]
