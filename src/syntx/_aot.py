"""Runtime loader and feature gate for the AOT pre-compiled native extension ``syntx._C``."""

from __future__ import annotations

import os
from types import ModuleType

try:
    from . import _C as _AOT_MOD
except ImportError:  # pragma: no cover
    _AOT_MOD = None  # type: ignore[assignment]

_AOT_RUNTIME_ENABLED: bool = True


def set_aot_enabled(enabled: bool) -> bool:
    """Enable or disable AOT ``syntx._C`` dispatch in-process; returns previous state."""
    global _AOT_RUNTIME_ENABLED
    prev = _AOT_RUNTIME_ENABLED
    _AOT_RUNTIME_ENABLED = bool(enabled)
    return prev


def get_aot_ext() -> ModuleType | None:
    """Return ``syntx._C`` when compiled and enabled, else ``None``."""
    if _AOT_MOD is None or not _AOT_RUNTIME_ENABLED:
        return None
    if os.environ.get("SYNTX_DISABLE_AOT", "0") == "1":
        return None
    if os.environ.get("SYNTX_DISABLE_CUSTOM_KERNELS", "0") == "1":
        return None
    return _AOT_MOD


def has_aot_ext() -> bool:
    """Return True when the pre-compiled ``syntx._C`` extension is loaded and active."""
    return get_aot_ext() is not None
