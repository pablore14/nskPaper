"""Evaluate SAC with a one-step, shell-centering MPC safety filter.

The filter alarms when the next control interval leaves the configured shell.
Its recovery MPC minimizes the next-step distance to the shell center, with a
small fuel penalty, while keeping the ellipsoid and physical escape radius as
hard constraints.
"""

import argparse
import datetime
import os
import time

import numpy as np
from stable_baselines3 import SAC

from scripts import test_sac
from scripts.train_sac import load_base_policy
from src.config import (
    ACTION_INTERVAL_S,
    ACTION_STEPS_PER_EPISODE,
    SHELL_MAX,
    SHELL_MIN,
    TF_S,
)
from src.rl.scenario import build_scenario
from src.safetyfilter import ShellRecoveryFilterPolicy, ShellRecoveryMPC
from src.utils.outcomes import OUTCOMES
from src.utils.rollout import run_episode


FILTER_VERSION = 5
RECOVERY_HORIZON_STEPS = 1
COLLISION_MARGIN_M = 100.0
FUEL_WEIGHT = 1e-3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate SAC with a one-step shell-centering MPC filter."
    )
    parser.add_argument("--agents", nargs="+", default=None)
    parser.add_argument("--scenarios", default=test_sac.DEFAULT_SCENARIOS)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for episode data and summaries",
    )
    parser.add_argument(
        "--noise-seed",
        type=int,
        default=test_sac.NOMINAL_MPC_SEED,
    )
    parser.add_argument(
        "--mpc-horizon-steps",
        type=int,
        choices=(1,),
        default=RECOVERY_HORIZON_STEPS,
        help="recovery horizon is fixed to one control step",
    )
    parser.add_argument(
        "--collision-margin-m",
        type=float,
        default=COLLISION_MARGIN_M,
    )
    parser.add_argument(
        "--shell-margin-m",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--fuel-weight",
        type=float,
        default=FUEL_WEIGHT,
    )
    return parser.parse_args(argv)


def _episode_filter_data(episode, infos, times):
    episode["safety_filter_triggered"] = np.asarray(
        [info["safety_filter_triggered"] for info in infos], dtype=bool
    )
    episode["safety_filter_mpc_status"] = [
        info["safety_filter_mpc_status"] for info in infos
    ]
    episode["safety_filter_solver_status_raw"] = [
        info["safety_filter_solver_status_raw"] for info in infos
    ]
    episode["safety_filter_mpc_failed"] = np.asarray(
        [info["safety_filter_mpc_failed"] for info in infos], dtype=bool
    )
    episode["safety_filter_unsafe"] = np.asarray(
        [info["safety_filter_unsafe"] for info in infos], dtype=bool
    )
    episode["safety_filter_fallback_reason"] = [
        info["safety_filter_fallback"] for info in infos
    ]
    episode["safety_filter_mpc_solve_time_s"] = np.asarray(
        [info["safety_filter_mpc_solve_time_s"] for info in infos],
        dtype=np.float64,
    )
    episode["safety_filter_predict_time_s"] = np.asarray(
        [info["safety_filter_predict_time_s"] for info in infos],
        dtype=np.float64,
    )
    episode["dv_filter_series"] = np.asarray(
        [info["dv_filter_m_s"] for info in infos], dtype=np.float64
    )
    trigger = episode["safety_filter_triggered"]
    episode["safety_filter_activations"] = int(np.count_nonzero(
        trigger & ~np.concatenate(([False], trigger[:-1]))
    ))
    recovery_dt = np.diff(np.asarray(times, dtype=np.float64))
    episode["safety_filter_recovery_time_s"] = float(
        np.sum(recovery_dt * trigger)
    )
    return episode


def _summarize(episodes):
    outcomes = {
        outcome: sum(ep["outcome"] == outcome for ep in episodes)
        for outcome in OUTCOMES
    }
    all_statuses = [
        status
        for episode in episodes
        for status in episode["safety_filter_solver_status_raw"]
        if status is not None
    ]
    failed_statuses = [
        status
        for episode in episodes
        for status, failed in zip(
            episode["safety_filter_solver_status_raw"],
            episode["safety_filter_mpc_failed"],
        )
        if failed and status is not None
    ]
    solve_times = [
        float(value)
        for episode in episodes
        for value in episode["safety_filter_mpc_solve_time_s"]
        if value > 0.0
    ]
    return {
        **outcomes,
        "n_episodes": len(episodes),
        "total_steps": sum(ep["n_steps"] for ep in episodes),
        "filter_activations": sum(
            ep["safety_filter_activations"] for ep in episodes
        ),
        "filter_steps": sum(
            int(np.count_nonzero(ep["safety_filter_triggered"]))
            for ep in episodes
        ),
        "mpc_solves": len(all_statuses),
        "mpc_failures": len(failed_statuses),
        "mpc_failures_by_raw_status": {
            status: failed_statuses.count(status)
            for status in sorted(set(failed_statuses))
        },
        "unsafe_steps": sum(
            int(np.count_nonzero(ep["safety_filter_unsafe"]))
            for ep in episodes
        ),
        "fallbacks": sum(
            sum(reason is not None for reason in ep["safety_filter_fallback_reason"])
            for ep in episodes
        ),
        "mean_recovery_time_s": (
            float(np.mean([
                ep["safety_filter_recovery_time_s"] for ep in episodes
            ])) if episodes else 0.0
        ),
        "mean_dv_total_m_s": (
            float(np.mean([ep["dv_total_sum"] for ep in episodes]))
            if episodes else 0.0
        ),
        "mean_mpc_solve_time_s": (
            float(np.mean(solve_times)) if solve_times else 0.0
        ),
        "mean_filter_rollout_time_per_step_s": (
            float(np.mean([
                value
                for ep in episodes
                for value in ep["safety_filter_rollout_time_s"]
            ])) if episodes else 0.0
        ),
        "mean_control_compute_time_per_step_s": (
            float(np.mean([
                value
                for ep in episodes
                for value in ep["compute_times"]
            ])) if episodes else 0.0
        ),
    }


def evaluate_agent(agent, batch, args, output_root):
    run_dir_name = os.path.basename(agent["run_dir"])
    out_dir = os.path.join(output_root, run_dir_name)
    os.makedirs(out_dir, exist_ok=True)
    run_data_path = os.path.join(out_dir, "run_data.pkl")
    summary_path = os.path.join(out_dir, "summary.json")
    model = SAC.load(agent["model_path"], device="cpu")
    base_policy = load_base_policy(agent["regressor_path"])
    threshold = agent["classifier_threshold"]
    nominal, optim_dict = build_scenario()
    if (
        optim_dict["tf"] != TF_S
        or optim_dict["N"] != ACTION_STEPS_PER_EPISODE
        or not np.isclose(
            optim_dict["tf"] / optim_dict["N"],
            ACTION_INTERVAL_S,
            rtol=0.0,
            atol=1e-9,
        )
    ):
        raise ValueError("Safety-filter cadence does not match this run.")

    mpc = ShellRecoveryMPC(
        nominal,
        optim_dict,
        horizon_steps=args.mpc_horizon_steps,
        collision_margin_m=args.collision_margin_m,
        fuel_weight=args.fuel_weight,
    )
    config = {
        "safety_filter_version": FILTER_VERSION,
        "agent_run_dir": agent["run_dir"],
        "agent_model_path": agent["model_path"],
        "regressor_path": agent["regressor_path"],
        "classifier_threshold": threshold,
        "scenarios_path": os.path.abspath(args.scenarios),
        "noise_seed": args.noise_seed,
        "noise_seed_stride": test_sac.NOISE_SEED_STRIDE,
        "episode_duration_s": TF_S,
        "episode_steps": ACTION_STEPS_PER_EPISODE,
        "control_step_s": ACTION_INTERVAL_S,
        "shell_bounds_m": [SHELL_MIN, SHELL_MAX],
        "shell_margin_m": args.shell_margin_m,
        "recovery_mpc_horizon_steps": args.mpc_horizon_steps,
        "collision_margin_m": args.collision_margin_m,
        "fuel_weight": args.fuel_weight,
        "hard_constraints": ["ellipsoid_with_margin", "physical_escape_radius"],
        "shell_objective": "one_step_distance_to_shell_center",
    }

    episodes = []
    started = time.perf_counter()
    started_at = datetime.datetime.now().isoformat()
    for index in range(len(batch["x0"])):
        noise_seed_i = int(
            args.noise_seed * test_sac.NOISE_SEED_STRIDE + index
        )
        sac_policy = test_sac.SACRolloutPolicy(
            model, base_policy, threshold, optim_dict
        )
        policy = ShellRecoveryFilterPolicy(
            sac_policy,
            mpc,
            nominal,
            optim_dict,
            shell_margin_m=args.shell_margin_m,
            collision_margin_m=args.collision_margin_m,
        )
        scenario_asteroid = test_sac.episode_asteroid(
            nominal, batch, index
        )
        rollout = run_episode(
            policy,
            batch["x0"][index],
            scenario_asteroid,
            optim_dict,
            np.random.default_rng(noise_seed_i),
            on_transition=policy.record_transition,
        )
        episode = test_sac.make_episode_record(
            rollout, index, batch, noise_seed_i
        )
        episodes.append(
            _episode_filter_data(episode, rollout["infos"], rollout["times"])
        )
        if (index + 1) % 25 == 0 or index + 1 == len(batch["x0"]):
            print(
                "[{}] {}/{}: collisions={}, escapes={}, activations={}".format(
                    run_dir_name,
                    index + 1,
                    len(batch["x0"]),
                    sum(ep["outcome"] == "collision" for ep in episodes),
                    sum(ep["outcome"] == "escape" for ep in episodes),
                    sum(ep["safety_filter_activations"] for ep in episodes),
                ),
                flush=True,
            )

    summary = _summarize(episodes)
    data = {
        "schema_version": 1,
        "meta": {
            "script": "test_sac_safetyfilter",
            "started": started_at,
            "finished": datetime.datetime.now().isoformat(),
            "elapsed_s": time.perf_counter() - started,
        },
        "config": config,
        "summary": summary,
        "scenario_batch": {
            key: np.asarray(value).copy() for key, value in batch.items()
        },
        "episodes": episodes,
        "initial_states": np.asarray(
            [episode["trajectory"][0] for episode in episodes]
        ),
        "all_results": {"sac_soft_shell_recovery": episodes},
    }
    test_sac._dump_pickle(data, run_data_path)
    test_sac._dump_json(
        {"config": config, "summary": summary},
        summary_path,
    )
    print(
        "[done] {}: collisions={}, escapes={}, data={}".format(
            agent["run_dir"],
            summary["collision"],
            summary["escape"],
            run_data_path,
        ),
        flush=True,
    )


def main(argv=None):
    args = parse_args(argv)
    if args.mpc_horizon_steps != 1:
        raise ValueError("--mpc-horizon-steps must be exactly 1.")
    if args.collision_margin_m < 0:
        raise ValueError("--collision-margin-m must be non-negative.")
    if args.shell_margin_m < 0:
        raise ValueError("--shell-margin-m must be non-negative.")
    if args.fuel_weight < 0:
        raise ValueError("--fuel-weight must be non-negative.")

    agents = test_sac.discover_agents(args.agents)
    if args.output_dir is None:
        rebuild_root = os.path.dirname(os.path.dirname(agents[0]["run_dir"]))
        args.output_dir = os.path.join(rebuild_root, "safety filter")
    output_root = os.path.abspath(args.output_dir)
    os.makedirs(output_root, exist_ok=True)
    batch, _ = test_sac.load_test_batch(args.scenarios)
    if np.asarray(batch["x0"]).shape != (500, 6):
        raise ValueError("Expected exactly 500 initial scenarios.")
    for agent in agents:
        evaluate_agent(agent, batch, args, output_root)


if __name__ == "__main__":
    main()
