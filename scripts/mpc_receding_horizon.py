"""Closed-loop receding-horizon MPC with a full-episode planning horizon.

Run with ``python -m scripts.mpc_receding_horizon``.
"""

from scripts.mpc import main as run_mpc
from src.config import ACTION_STEPS_PER_EPISODE


HORIZON_STEPS = ACTION_STEPS_PER_EPISODE


def main(argv=None):
    return run_mpc(
        argv=argv,
        horizon_steps=HORIZON_STEPS,
        script_name="mpc_receding_horizon",
    )


if __name__ == "__main__":
    main()
