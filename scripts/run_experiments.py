"""Rebuild OCP, MPC, regressor, and residual-SAC results for each cadence.

Run the complete experiment chain with:

    python -m scripts.run_experiments

Cadences are listed in ``src/config.py``. Each cadence runs to completion
before the next starts. Reusable OCP training data is saved in ``data/``;
MPC, regressor, and RL results go under a run directory named
``results/rebuilds/action_<minutes>min_<start timestamp>``.
"""

import argparse
import datetime
import os
import subprocess
import sys

from src.config import ACTION_INTERVAL_ENV, DATA_DIR, EXPERIMENT_CADENCES_MINUTES


DEFAULT_OCP_INPUT = os.path.join(DATA_DIR, "test_data_local_same_velocity.pkl")
DEFAULT_SCENARIOS = os.path.join(DATA_DIR, "initial_conditions_500.pkl")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate OCP data, regressors, MPC results, SAC agents, "
            "and SAC evaluations using the configured shared action cadence."
        )
    )
    parser.add_argument("--ocp-input", default=DEFAULT_OCP_INPUT)
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS)
    parser.add_argument("--ocp-episodes", type=int, default=2000)
    parser.add_argument("--ocp-workers", type=int, default=4)
    parser.add_argument("--regressor-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--policy-regressor-seed", type=int, default=3)
    parser.add_argument("--rl-seeds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--rl-total-timesteps", type=int, default=250_000)
    parser.add_argument(
        "--output-root",
        help=(
            "parent directory for cadence runs "
            "(default: results/rebuilds)"
        ),
    )
    args = parser.parse_args(argv)
    if args.ocp_episodes is not None and args.ocp_episodes < 1:
        parser.error("--ocp-episodes must be positive")
    if args.ocp_workers < 1:
        parser.error("--ocp-workers must be positive")
    if not args.regressor_seeds or len(set(args.regressor_seeds)) != len(args.regressor_seeds):
        parser.error("--regressor-seeds must be a non-empty list of unique seeds")
    if args.policy_regressor_seed not in args.regressor_seeds:
        parser.error("--regressor-seeds must include --policy-regressor-seed")
    if not args.rl_seeds or len(set(args.rl_seeds)) != len(args.rl_seeds):
        parser.error("--rl-seeds must be a non-empty list of unique seeds")
    if args.rl_total_timesteps < 1:
        parser.error("--rl-total-timesteps must be positive")
    if (
        not EXPERIMENT_CADENCES_MINUTES
        or any(minutes < 1 for minutes in EXPERIMENT_CADENCES_MINUTES)
        or len(set(EXPERIMENT_CADENCES_MINUTES)) != len(EXPERIMENT_CADENCES_MINUTES)
    ):
        parser.error(
            "EXPERIMENT_CADENCES_MINUTES must contain unique positive integers"
        )
    return args


def run_step(command, env):
    print(f"\n[run] {' '.join(command)}", flush=True)
    subprocess.run(command, check=True, env=env)


def run_cadence(args, output_root, action_interval_minutes):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    cadence_root = os.path.join(
        output_root,
        f"action_{action_interval_minutes}min_{timestamp}",
    )
    os.makedirs(cadence_root, exist_ok=False)
    env = os.environ.copy()
    env[ACTION_INTERVAL_ENV] = str(action_interval_minutes)

    ocp_data_path = os.path.join(
        DATA_DIR,
        f"ocp_results_VNBTangential_{action_interval_minutes}min_{timestamp}.pkl",
    )
    ocp_command = [
        sys.executable,
        "-m",
        "src.ocp.loop_parallel_tangential",
        "--input",
        args.ocp_input,
        "--output",
        ocp_data_path,
        "--workers",
        str(args.ocp_workers),
        "--episodes",
        str(args.ocp_episodes),
    ]
    run_step(ocp_command, env)

    mpc_dir = os.path.join(cadence_root, "mpc")
    run_step([
        sys.executable,
        "-m",
        "scripts.mpc",
        "--scenarios",
        args.scenarios,
        "--guess",
        "nearest",
        "--guess-library",
        ocp_data_path,
        "--out-dir",
        mpc_dir,
    ], env)
    mpc_results = os.path.join(mpc_dir, "run_data.pkl")
    if not os.path.isfile(mpc_results):
        raise FileNotFoundError(f"MPC run did not create {mpc_results}")

    regressor_paths = {}
    for seed in args.regressor_seeds:
        checkpoint = os.path.join(
            cadence_root, "regressors", f"seed_{seed}", "best_model.pth"
        )
        run_step([
            sys.executable,
            "-m",
            "scripts.train_regressor",
            "--data",
            ocp_data_path,
            "--seed",
            str(seed),
            "--output-dir",
            os.path.dirname(checkpoint),
        ], env)
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(
                f"Regressor training did not create its checkpoint: {checkpoint}"
            )
        regressor_paths[seed] = checkpoint

    rl_dir = os.path.join(cadence_root, "rl")
    os.makedirs(rl_dir, exist_ok=True)
    agent_dirs = []
    for seed in args.rl_seeds:
        run_step([
            sys.executable,
            "-m",
            "scripts.train_sac",
            "--regressor",
            regressor_paths[args.policy_regressor_seed],
            "--seed",
            str(seed),
            "--total-timesteps",
            str(args.rl_total_timesteps),
            "--output-dir",
            rl_dir,
        ], env)
        agent_dirs.append(os.path.join(rl_dir, f"agent_{seed}"))

    test_command = [
        sys.executable,
        "-m",
        "scripts.test_sac",
        "--scenarios",
        args.scenarios,
        "--mpc-results",
        mpc_results,
        "--agents",
        *agent_dirs,
    ]
    run_step(test_command, env)
    print(
        f"\n[done] {action_interval_minutes}-minute experiment set: "
        f"{cadence_root}",
        flush=True,
    )


def main(argv=None):
    args = parse_args(argv)
    for path in (args.ocp_input, args.scenarios):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required experiment input not found: {path}")

    output_root = os.path.abspath(
        args.output_root or os.path.join("results", "rebuilds")
    )
    os.makedirs(output_root, exist_ok=True)

    for action_interval_minutes in EXPERIMENT_CADENCES_MINUTES:
        run_cadence(args, output_root, action_interval_minutes)

    print(f"\n[done] complete experiment sweep under: {output_root}", flush=True)


if __name__ == "__main__":
    main()
