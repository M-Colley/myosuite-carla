"""Runtime version guard for ``myo-sim >= 0.3.0``."""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
from types import ModuleType
from typing import Any

MIN_MYO_SIM_VERSION: tuple[int, int] = (0, 3)


def parse_myo_sim_version(version_str: str) -> tuple[int, int] | None:
    """Extract ``(major, minor)`` integers from a ``myo_sim`` version string."""
    parts = re.findall(r"\d+", version_str)
    if len(parts) < 2:
        return None
    return int(parts[0]), int(parts[1])


def _has_v03_modules(module: Any) -> bool:
    if hasattr(module, "holzbaur_to_gh_quat"):
        return True
    try:
        return (
            importlib.util.find_spec("myo_sim.compliant") is not None
            and importlib.util.find_spec("myo_sim.physics.gh_kinematics") is not None
        )
    except (ModuleNotFoundError, ValueError):
        return False


def check_myo_sim_module(module: Any) -> Any:
    """Validate that ``module`` satisfies ``myo-sim >= 0.3.0``."""
    ver = str(getattr(module, "__version__", ""))
    parsed = parse_myo_sim_version(ver)
    if parsed == (0, 0) and "unknown" in ver:
        if _has_v03_modules(module):
            return module
        raise RuntimeError(
            f"myosuite-carla only supports myo-sim >= 0.3.0, got {ver!r}"
        )
    if parsed is None or parsed < MIN_MYO_SIM_VERSION:
        raise RuntimeError(
            f"myosuite-carla only supports myo-sim >= 0.3.0, got {ver!r}"
        )
    if not _has_v03_modules(module):
        raise RuntimeError(
            f"myo-sim {ver} lacks the glenohumeral ball joints that myosuite-carla "
            "needs (myo_sim.physics.gh_kinematics, myo_sim.compliant). The PyPI "
            "release 0.3.0 does not include them; install the myo_sim-v0.3 source "
            "checkout described in the README."
        )
    return module


def require_myo_sim() -> ModuleType:
    """Import ``myo_sim`` and enforce ``>= 0.3.0``."""
    module = importlib.import_module("myo_sim")
    check_myo_sim_module(module)
    return module


def ensure_supported_myo_sim_if_loaded() -> None:
    """Reject unsupported ``myo_sim`` versions whenever ``myo_sim`` is loaded."""
    loaded = sys.modules.get("myo_sim")
    if loaded is not None:
        check_myo_sim_module(loaded)
