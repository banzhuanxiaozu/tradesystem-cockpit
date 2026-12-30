"""Utilities to unpickle numpy objects saved with newer numpy versions.

Numpy 2.x pickles reference modules under ``numpy._core.*``. When running
with numpy 1.x those modules do not exist, so unpickling fails with
``ModuleNotFoundError: numpy._core.numeric``. Installing lightweight
aliases in ``sys.modules`` lets pandas.read_pickle work across versions.
"""

from __future__ import annotations

import importlib
import sys
import types


def install_numpy_pickle_compat() -> None:
    """Install aliases so numpy 2.x pickles load under numpy 1.x."""
    try:
        import numpy as np

        numeric = importlib.import_module("numpy.core.numeric")

        core_pkg = sys.modules.get("numpy._core")
        if core_pkg is None:
            core_pkg = types.ModuleType("numpy._core")
            core_pkg.__path__ = []  # mark as package
            sys.modules["numpy._core"] = core_pkg

        sys.modules.setdefault("numpy._core.numeric", numeric)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
        sys.modules.setdefault("numpy._core._multiarray_umath", np.core.multiarray)
    except Exception:
        # Numpy missing or import failure; fall back to default behavior.
        pass
