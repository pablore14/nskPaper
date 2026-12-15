"""Validation helpers for experiment action intervals."""

import math

from src.config import ACTION_INTERVAL_S


def require_shared_action_interval(optim_dict, source):
    """Validate metadata and return the shared interval in seconds."""
    if not isinstance(optim_dict, dict):
        raise ValueError(f"{source} has no optimization cadence metadata.")
    try:
        duration_s = float(optim_dict["tf"])
        steps = int(optim_dict["N"])
        interval_s = duration_s / steps
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(
            f"{source} has incomplete optimization cadence metadata."
        ) from error

    declared_interval_s = optim_dict.get("action_interval_s", interval_s)
    if not math.isclose(
        float(declared_interval_s), interval_s, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            f"{source} declares an action interval of {declared_interval_s} s "
            f"but tf/N gives {interval_s:g} s."
        )
    if not math.isclose(
        interval_s, ACTION_INTERVAL_S, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            f"{source} uses an action interval of {interval_s:g} s; "
            f"the project is configured for {ACTION_INTERVAL_S:g} s."
        )
    return interval_s
