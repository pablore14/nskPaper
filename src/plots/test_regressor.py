"""Compare regressor checkpoints and gate types in closed-loop simulation.

Run from the repository root:

    python -m src.plots.test_regressor

The script evaluates the newest saved regressor run for each cadence on the
shared 500-scenario batch. It compares each regressor's F1-selected hard gate,
a fixed 0.5 hard gate, a probability-weighted soft gate, and no gate. Episode data is written beneath each rebuild's regressor seed directory.
Aggregate reports and figures are written to
``results/rebuilds/plots/regressor/aggregate_<timestamp>/``.

The 500 scenarios are a held-out evaluation batch. Use them to compare fixed
design choices, not to tune thresholds or repeatedly select checkpoints.
Each saved episode includes the full state trajectory, action and execution
series, controller timings, and scenario data for post-hoc plotting.
"""

import argparse
import copy
import csv
import datetime
import glob
import json
import os
import pickle
import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import (
    DATA_DIR,
    PROJECT_ROOT,
    R_REF,
    TF_S,
    V_REF,
)
from src.regressor.PolicyNet import PolicyNet
from src.rl.scenario import build_scenario
from src.utils.plotting_utils import PALETTE, save_figure, set_paper_style
from src.utils.outcomes import OUTCOMES
from src.utils.rollout import DV_OFF_THRESHOLD, run_episode


DEFAULT_SCENARIOS = os.path.join(DATA_DIR, "initial_conditions_500.pkl")
REBUILD_ROOT = os.path.join(PROJECT_ROOT, "results", "rebuilds")
ACROSS_CADENCE_REGRESSOR_ROOT = os.path.join(
    PROJECT_ROOT, "results", "across_cadence", "regressor"
)
NOISE_SEED_STRIDE = 1_000_000
DEFAULT_NOISE_SEED = 123
GATES = ("hard_f1", "hard_0.5", "soft", "ungated")
GATE_COLORS = {
    "hard_f1": PALETTE["blue"],
    "hard_0.5": PALETTE["orange"],
    "soft": PALETTE["green"],
    "ungated": PALETTE["grey"],
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare saved base regressors and gate strategies on the shared "
            "500-scenario batch."
        )
    )
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS)
    parser.add_argument(
        "--regressors",
        nargs="+",
        help=(
            "regressor run directories (each containing best_model.pth, "
            "config.json, and summary.json); default discovers the newest "
            "rebuild for every cadence"
        ),
    )
    parser.add_argument(
        "--cadences",
        nargs="+",
        type=int,
        default=[10, 20, 30, 40],
        help="cadences to discover when --regressors is omitted",
    )
    parser.add_argument("--noise-seed", type=int, default=DEFAULT_NOISE_SEED)
    parser.add_argument(
        "--out-dir",
        help="aggregate output directory (default: under results/across_cadence/regressor)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="save evaluation data and summaries without generating plots",
    )
    return parser.parse_args(argv)


def load_pickle(path):
    with open(path, "rb") as file:
        value = pickle.load(file)
    if not isinstance(value, dict):
        raise ValueError("{} must contain a dictionary.".format(path))
    return value


def load_test_batch(path):
    data = load_pickle(path)
    if not isinstance(data.get("batch"), dict):
        raise ValueError("{} does not contain a batch dictionary.".format(path))
    batch = data["batch"]
    for key in ("x0", "muM", "xyzM"):
        if key not in batch:
            raise ValueError("{} is missing batch['{}'].".format(path, key))
    if np.asarray(batch["x0"]).shape != (500, 6):
        raise ValueError(
            "Expected exactly 500 initial states with shape (500, 6); got {}."
            .format(np.asarray(batch["x0"]).shape)
        )
    if len(batch["muM"]) != 500 or len(batch["xyzM"]) != 500:
        raise ValueError("The test batch must contain 500 matching mascon cases.")
    return batch, data.get("meta", {})


def episode_asteroid(nominal, batch, index):
    asteroid = copy.deepcopy(nominal)
    positions = np.asarray(batch["xyzM"][index], dtype=np.float64)
    asteroid["mascon"]["muM"] = np.asarray(
        batch["muM"][index], dtype=np.float64
    )
    asteroid["mascon"]["xyzM"] = positions
    asteroid["xyzM"] = positions.copy()
    return asteroid


def discover_regressors(cadences):
    """Choose the newest rebuild per cadence and include each saved seed."""
    candidates = {}
    pattern = os.path.join(REBUILD_ROOT, "action_*min_*", "regressors", "seed_*")
    for seed_dir in glob.glob(pattern):
        run_dir = os.path.dirname(os.path.dirname(seed_dir))
        match = re.fullmatch(
            r"action_(\d+)min_(\d{8}_\d{6}_\d+)", os.path.basename(run_dir)
        )
        seed_match = re.fullmatch(r"seed_(\d+)", os.path.basename(seed_dir))
        if not match or not seed_match or int(match.group(1)) not in cadences:
            continue
        minutes = int(match.group(1))
        candidates.setdefault(minutes, []).append(
            (match.group(2), int(seed_match.group(1)), seed_dir)
        )

    selected = []
    for minutes in cadences:
        runs = candidates.get(minutes, [])
        if not runs:
            raise FileNotFoundError(
                "No saved regressor rebuild found for {} minutes under {}."
                .format(minutes, REBUILD_ROOT)
            )
        newest = max(timestamp for timestamp, _, _ in runs)
        selected.extend(
            path for timestamp, _, path in sorted(runs, key=lambda row: row[1])
            if timestamp == newest
        )
    return selected


def load_regressor(run_dir):
    run_dir = os.path.abspath(run_dir)
    checkpoint_path = os.path.join(run_dir, "best_model.pth")
    config_path = os.path.join(run_dir, "config.json")
    summary_path = os.path.join(run_dir, "summary.json")
    for required_path in (checkpoint_path, config_path, summary_path):
        if not os.path.isfile(required_path):
            raise FileNotFoundError(
                "Regressor run is missing required file: {}".format(required_path)
            )

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)
    with open(summary_path, encoding="utf-8") as file:
        summary = json.load(file)
    interval_s = config.get("action_interval_s")
    if interval_s is None or float(interval_s) <= 0:
        raise ValueError(
            "{} must record a positive action_interval_s.".format(config_path)
        )
    ratio = TF_S / float(interval_s)
    n_steps = round(ratio)
    if n_steps < 1 or not np.isclose(ratio, n_steps, rtol=0.0, atol=1e-9):
        raise ValueError(
            "Regressor cadence {} does not divide the episode duration {}."
            .format(interval_s, TF_S)
        )
    threshold = summary.get("best_threshold")
    if threshold is None or not 0 <= float(threshold) <= 1:
        raise ValueError(
            "{} must contain a best_threshold in [0, 1].".format(summary_path)
        )

    model = PolicyNet(
        state_dim=int(config.get("state_dim", 8)),
        hidden_dim=int(config.get("hidden_dim", 256)),
        dv_max=float(config.get("dv_max", 0.2)),
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return {
        "run_dir": run_dir,
        "seed": int(config["seed"]),
        "cadence_min": int(round(float(interval_s) / 60.0)),
        "interval_s": float(interval_s),
        "n_steps": int(n_steps),
        "threshold": float(threshold),
        "model": model,
        "config": config,
        "summary": summary,
    }


def _features(state, step, n_steps):
    """Match the training features while supporting every saved cadence."""
    position = state[:3]
    radius = np.linalg.norm(position)
    r_hat = position / radius
    dr = (radius - R_REF) / R_REF
    velocity = state[3:6] / V_REF
    t_norm = step / n_steps
    return np.concatenate((r_hat, [dr], velocity, [t_norm])).astype(np.float32)


class RegressorPolicy:
    def __init__(self, model, threshold, gate, optim_dict):
        self.model = model
        self.threshold = threshold
        self.gate = gate
        self.n_steps = int(optim_dict["N"])

    def __call__(self, step, state):
        features = torch.as_tensor(_features(state, step, self.n_steps))
        with torch.no_grad():
            logit, dv = self.model(features.unsqueeze(0))
            probability = float(torch.sigmoid(logit).item())
            raw_dv = float(dv.item())

        if self.gate == "hard_f1":
            command = raw_dv if probability > self.threshold else 0.0
        elif self.gate == "hard_0.5":
            command = raw_dv if probability > 0.5 else 0.0
        elif self.gate == "soft":
            command = raw_dv * probability
        elif self.gate == "ungated":
            command = raw_dv
        else:
            raise ValueError("Unknown gate: {}".format(self.gate))
        return command, {
            "probability": probability,
            "dv_raw_m_s": raw_dv,
            "dv_command_m_s": command,
        }


def _regression_metrics(regressor, split):
    metrics = regressor["summary"].get("metrics", {}).get(split, {})
    classification = metrics.get("cls", {})
    return {
        "split": split,
        "threshold": regressor["threshold"],
        "f1": classification.get("f1"),
        "precision": classification.get("precision"),
        "recall": classification.get("recall"),
        "accuracy": classification.get("accuracy"),
    }


def _episode_result(rollout, index, noise_seed, batch, interval_s):
    commands = np.asarray(rollout["dv_cmd"], dtype=np.float64)
    executed_planet = np.asarray(rollout["dv_exec_planet"], dtype=np.float64)
    executed = np.linalg.norm(executed_planet, axis=1)
    trajectory = np.asarray(rollout["trajectory"], dtype=np.float64)
    infos = rollout["infos"]
    action_times = np.asarray(rollout["times"][:-1], dtype=np.float64)
    expected_action_times = (
        np.arange(rollout["n_steps"], dtype=np.float64) * interval_s
    )
    if not np.allclose(
        action_times, expected_action_times, rtol=0.0, atol=1e-6
    ):
        raise ValueError(
            "Regressor actions must be applied every {} seconds.".format(
                interval_s
            )
        )

    raw_dv = np.asarray(
        [info["dv_raw_m_s"] for info in infos], dtype=np.float64
    )
    probabilities = np.asarray(
        [info["probability"] for info in infos], dtype=np.float64
    )
    commands_vnb = np.zeros((len(commands), 3), dtype=np.float64)
    commands_vnb[:, 0] = commands
    scenario = {
        "x0": np.asarray(batch["x0"][index], dtype=np.float64).copy(),
        "muM": np.asarray(batch["muM"][index], dtype=np.float64).copy(),
        "xyzM": np.asarray(batch["xyzM"][index], dtype=np.float64).copy(),
    }
    for key in ("eps", "rho"):
        if key in batch:
            scenario[key] = float(batch[key][index])

    return {
        "ep_idx": index,
        "noise_seed": noise_seed,
        "outcome": rollout["outcome"],
        "terminated": bool(rollout["terminated"]),
        "n_steps": int(rollout["n_steps"]),
        "action_times_s": action_times,
        "times": np.asarray(rollout["times"], dtype=np.float64),
        "trajectory": trajectory,
        "dv_vnb": commands_vnb,
        "dv_exec_vnb": np.asarray(rollout["dv_exec_vnb"], dtype=np.float64),
        "dv_exec_planet": executed_planet,
        "fired": np.asarray(rollout["fired"], dtype=bool),
        "dv_raw_series": raw_dv,
        "probability_series": probabilities,
        "dv_command_series": commands.copy(),
        "compute_times": np.asarray(rollout["compute_times"], dtype=np.float64),
        "final_state": trajectory[-1].copy(),
        "final_radius_m": float(np.linalg.norm(trajectory[-1, :3])),
        "dv_total_sum": float(np.abs(commands).sum()),
        "dv_exec_sum": float(executed.sum()),
        "commanded_dv_m_s": float(np.abs(commands).sum()),
        "executed_dv_m_s": float(executed.sum()),
        "steps_acted": int(np.count_nonzero(np.abs(commands) > DV_OFF_THRESHOLD)),
        "ctrl_time_s": float(np.sum(rollout["compute_times"])),
        "ctrl_time_sum": float(np.sum(rollout["compute_times"])),
        "ctrl_time_mean": float(np.mean(rollout["compute_times"])),
        "ctrl_time_median": float(np.median(rollout["compute_times"])),
        "ctrl_time_max": float(np.max(rollout["compute_times"])),
        "scenario": scenario,
    }


def _bootstrap_ci(values, seed, n_resamples=2000):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, 100):
        size = min(100, n_resamples - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        means[start:start + size] = values[indices].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def _summarize_candidate(regressor, results):
    summaries = {}
    by_gate = {}
    for gate in GATES:
        episodes = results[gate]
        counts = {outcome: sum(row["outcome"] == outcome for row in episodes)
                  for outcome in OUTCOMES}
        successes = [row for row in episodes if row["outcome"] == "success"]
        by_gate[gate] = {row["ep_idx"]: row for row in episodes}
        summaries[gate] = {
            **counts,
            "n_episodes": len(episodes),
            "success_rate": counts["success"] / len(episodes),
            "mean_commanded_dv_m_s": float(np.mean(
                [row["commanded_dv_m_s"] for row in episodes]
            )),
            "mean_executed_dv_m_s": float(np.mean(
                [row["executed_dv_m_s"] for row in episodes]
            )),
            "mean_commanded_dv_success_m_s": (
                float(np.mean([row["commanded_dv_m_s"] for row in successes]))
                if successes else None
            ),
            "mean_steps_acted": float(np.mean(
                [row["steps_acted"] for row in episodes]
            )),
            "mean_final_radius_m": float(np.mean(
                [row["final_radius_m"] for row in episodes]
            )),
            "mean_control_compute_s_per_episode": float(np.mean(
                [row["ctrl_time_s"] for row in episodes]
            )),
        }

    reference = by_gate["hard_f1"]
    paired = {}
    for gate in GATES:
        candidate = by_gate[gate]
        success_delta = []
        dv_delta = []
        transitions = {}
        for index in sorted(reference):
            ref, row = reference[index], candidate[index]
            success_delta.append(
                float(row["outcome"] == "success")
                - float(ref["outcome"] == "success")
            )
            dv_delta.append(row["commanded_dv_m_s"] - ref["commanded_dv_m_s"])
            key = "{}->{}".format(ref["outcome"], row["outcome"])
            transitions[key] = transitions.get(key, 0) + 1
        paired[gate] = {
            "reference_gate": "hard_f1",
            "success_rate_delta": float(np.mean(success_delta)),
            "success_rate_delta_95pct_bootstrap_ci": _bootstrap_ci(
                success_delta, seed=regressor["seed"] + regressor["cadence_min"]
            ),
            "mean_commanded_dv_delta_m_s": float(np.mean(dv_delta)),
            "mean_commanded_dv_delta_95pct_bootstrap_ci": _bootstrap_ci(
                dv_delta, seed=regressor["seed"] + regressor["cadence_min"] + 1
            ),
            "outcome_transitions": transitions,
        }

    return {
        "cadence_min": regressor["cadence_min"],
        "seed": regressor["seed"],
        "regressor_run_dir": regressor["run_dir"],
        "classifier_threshold_f1_validation": regressor["threshold"],
        "offline_metrics": {
            "validation": _regression_metrics(regressor, "val"),
            "test": _regression_metrics(regressor, "test"),
        },
        "closed_loop": summaries,
        "paired_vs_hard_f1": paired,
    }


def _make_scenario(interval_s, n_steps):
    asteroid, optim_dict = build_scenario()
    optim_dict["N"] = n_steps
    optim_dict["action_interval_s"] = interval_s
    if not np.isclose(
        optim_dict["tf"] / optim_dict["N"], interval_s, rtol=0.0, atol=1e-9
    ):
        raise ValueError(
            "Scenario horizon does not match regressor cadence {} s."
            .format(interval_s)
        )
    return asteroid, optim_dict


def evaluate_regressor(
    regressor, batch, batch_meta, scenarios_path, noise_seed, test_id
):
    asteroid, optim_dict = _make_scenario(
        regressor["interval_s"], regressor["n_steps"]
    )
    results = {gate: [] for gate in GATES}
    started = time.perf_counter()
    started_at = datetime.datetime.now().isoformat()
    for gate in GATES:
        for index in range(500):
            seed = int(noise_seed * NOISE_SEED_STRIDE + index)
            scenario = episode_asteroid(asteroid, batch, index)
            policy = RegressorPolicy(
                regressor["model"], regressor["threshold"], gate, optim_dict
            )
            rollout = run_episode(
                policy,
                batch["x0"][index],
                scenario,
                optim_dict,
                np.random.default_rng(seed),
            )
            result = _episode_result(
                rollout, index, seed, batch, regressor["interval_s"]
            )
            results[gate].append(result)
            if (index + 1) % 100 == 0:
                print(
                    "[{} seed={} {}] {}/500: {} | dv={:.4f} m/s".format(
                        regressor["cadence_min"],
                        regressor["seed"],
                        gate,
                        index + 1,
                        result["outcome"],
                        result["commanded_dv_m_s"],
                    ),
                    flush=True,
                )

    summary = _summarize_candidate(regressor, results)
    summary["elapsed_s"] = time.perf_counter() - started
    candidate_dir = os.path.join(
        regressor["run_dir"],
        "tests",
        "regressor_test_{}".format(test_id),
    )
    os.makedirs(candidate_dir, exist_ok=False)
    data = {
        "schema_version": 2,
        "meta": {
            "script": "src.plots.test_regressor",
            "started": started_at,
            "finished": datetime.datetime.now().isoformat(),
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "elapsed_s": time.perf_counter() - started,
        },
        "config": {
            "regressor_run_dir": regressor["run_dir"],
            "scenarios_path": scenarios_path,
            "n_scenarios": 500,
            "noise_seed": noise_seed,
            "noise_seed_stride": NOISE_SEED_STRIDE,
            "gate_modes": list(GATES),
            "episode_duration_s": TF_S,
            "control_step_s": regressor["interval_s"],
            "episode_steps": regressor["n_steps"],
            "regressor_seed": regressor["seed"],
            "regressor_threshold": regressor["threshold"],
            "regressor_config": regressor["config"],
        },
        "summary": summary,
        "scenarios_meta": batch_meta,
        "scenario_batch": {
            key: np.asarray(value).copy() for key, value in batch.items()
        },
        "episodes": results,
        "initial_states": np.asarray(batch["x0"], dtype=np.float64).copy(),
        "all_results": results,
    }
    with open(os.path.join(candidate_dir, "run_data.pkl"), "wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(candidate_dir, "summary.json"), "w", encoding="utf-8") as file:
        json.dump({"config": data["config"], "summary": summary}, file, indent=2)
    print(
        "[done] cadence={} seed={} | hard-F1 success={:.1%} | {}".format(
            regressor["cadence_min"],
            regressor["seed"],
            summary["closed_loop"]["hard_f1"]["success_rate"],
            candidate_dir,
        ),
        flush=True,
    )
    return summary


def _aggregate(summaries):
    groups = {}
    for row in summaries:
        groups.setdefault(row["cadence_min"], []).append(row)
    aggregate = []
    for cadence, rows in sorted(groups.items()):
        if not rows:
            continue
        for gate in GATES:
            success = [row["closed_loop"][gate]["success_rate"] for row in rows]
            dv = [row["closed_loop"][gate]["mean_commanded_dv_m_s"] for row in rows]
            aggregate.append({
                "cadence_min": cadence,
                "gate": gate,
                "n_regressors": len(rows),
                "mean_success_rate": float(np.mean(success)),
                "std_success_rate_across_regressors": (
                    float(np.std(success, ddof=1)) if len(success) > 1 else 0.0
                ),
                "mean_commanded_dv_m_s": float(np.mean(dv)),
                "std_commanded_dv_m_s_across_regressors": (
                    float(np.std(dv, ddof=1)) if len(dv) > 1 else 0.0
                ),
                "mean_collision_rate": float(np.mean(
                    [row["closed_loop"][gate]["collision"] / 500 for row in rows]
                )),
                "mean_escape_rate": float(np.mean(
                    [row["closed_loop"][gate]["escape"] / 500 for row in rows]
                )),
            })
    return aggregate


def _write_csv(rows, path):
    fields = [
        "cadence_min", "seed", "gate", "f1_threshold",
        "validation_f1", "validation_precision", "validation_recall",
        "test_f1", "test_precision", "test_recall",
        "success", "collision", "escape", "partial", "success_rate",
        "mean_commanded_dv_m_s", "mean_executed_dv_m_s",
        "mean_commanded_dv_success_m_s", "mean_steps_acted",
        "success_rate_delta_vs_hard_f1", "success_rate_delta_ci_low",
        "success_rate_delta_ci_high", "mean_dv_delta_vs_hard_f1_m_s",
        "mean_dv_delta_ci_low", "mean_dv_delta_ci_high",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for candidate in rows:
            for gate in GATES:
                offline_val = candidate["offline_metrics"]["validation"]
                offline_test = candidate["offline_metrics"]["test"]
                stats = candidate["closed_loop"][gate]
                paired = candidate["paired_vs_hard_f1"][gate]
                row = {
                    "cadence_min": candidate["cadence_min"],
                    "seed": candidate["seed"],
                    "gate": gate,
                    "f1_threshold": candidate["classifier_threshold_f1_validation"],
                    "validation_f1": offline_val["f1"],
                    "validation_precision": offline_val["precision"],
                    "validation_recall": offline_val["recall"],
                    "test_f1": offline_test["f1"],
                    "test_precision": offline_test["precision"],
                    "test_recall": offline_test["recall"],
                    **{key: stats[key] for key in (
                        "success", "collision", "escape", "partial",
                        "success_rate", "mean_commanded_dv_m_s",
                        "mean_executed_dv_m_s",
                        "mean_commanded_dv_success_m_s", "mean_steps_acted",
                    )},
                    "success_rate_delta_vs_hard_f1": paired["success_rate_delta"],
                    "success_rate_delta_ci_low":
                        paired["success_rate_delta_95pct_bootstrap_ci"][0],
                    "success_rate_delta_ci_high":
                        paired["success_rate_delta_95pct_bootstrap_ci"][1],
                    "mean_dv_delta_vs_hard_f1_m_s":
                        paired["mean_commanded_dv_delta_m_s"],
                    "mean_dv_delta_ci_low":
                        paired["mean_commanded_dv_delta_95pct_bootstrap_ci"][0],
                    "mean_dv_delta_ci_high":
                        paired["mean_commanded_dv_delta_95pct_bootstrap_ci"][1],
                }
                writer.writerow(row)


def _plot_aggregate(aggregate, output_dir):
    set_paper_style()
    cadences = sorted({row["cadence_min"] for row in aggregate})
    x = np.arange(len(cadences))
    width = 0.19
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for gate_index, gate in enumerate(GATES):
        rows = [
            next(row for row in aggregate
                 if row["cadence_min"] == cadence and row["gate"] == gate)
            for cadence in cadences
        ]
        offset = (gate_index - (len(GATES) - 1) / 2) * width
        success = np.asarray([row["mean_success_rate"] for row in rows])
        success_std = np.asarray([
            row["std_success_rate_across_regressors"] for row in rows
        ])
        dv = np.asarray([row["mean_commanded_dv_m_s"] for row in rows])
        dv_std = np.asarray([
            row["std_commanded_dv_m_s_across_regressors"] for row in rows
        ])
        axes[0].bar(
            x + offset, success * 100, width,
            yerr=success_std * 100, capsize=2, label=gate,
            color=GATE_COLORS[gate],
        )
        axes[1].bar(
            x + offset, dv, width, yerr=dv_std, capsize=2, label=gate,
            color=GATE_COLORS[gate],
        )
    axes[0].set_ylabel("successful episodes (%)")
    axes[0].set_title("Closed-loop success (mean ± SD across seeds)")
    axes[1].set_ylabel("commanded delta-v per episode (m/s)")
    axes[1].set_title("Control effort (mean ± SD across seeds)")
    for ax in axes:
        ax.set_xticks(x, ["{} min".format(value) for value in cadences])
        ax.legend()
    save_figure(fig, output_dir, "regressor_gate_comparison.png")


def main(argv=None):
    args = parse_args(argv)
    scenarios_path = os.path.abspath(args.scenarios)
    if not os.path.isfile(scenarios_path):
        raise FileNotFoundError("Scenario batch not found: {}".format(scenarios_path))
    batch, batch_meta = load_test_batch(scenarios_path)
    if args.regressors:
        run_dirs = args.regressors
    else:
        if not args.cadences or any(value < 1 for value in args.cadences):
            raise ValueError("--cadences must contain positive integers.")
        if len(set(args.cadences)) != len(args.cadences):
            raise ValueError("--cadences must not contain duplicates.")
        run_dirs = discover_regressors(args.cadences)

    regressors = [load_regressor(path) for path in run_dirs]
    keys = [(row["cadence_min"], row["seed"]) for row in regressors]
    if len(keys) != len(set(keys)):
        raise ValueError("Regressor runs must have unique cadence/seed pairs.")

    test_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.abspath(
        args.out_dir or os.path.join(
            ACROSS_CADENCE_REGRESSOR_ROOT, "aggregate_{}".format(test_id)
        )
    )
    os.makedirs(output_dir, exist_ok=False)
    started = time.perf_counter()
    summaries = [
        evaluate_regressor(
            row, batch, batch_meta, scenarios_path, args.noise_seed, test_id
        )
        for row in regressors
    ]
    aggregate = _aggregate(summaries)
    report = {
        "meta": {
            "script": "src.plots.test_regressor",
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "elapsed_s": time.perf_counter() - started,
        },
        "config": {
            "scenarios_path": scenarios_path,
            "n_scenarios": 500,
            "noise_seed": args.noise_seed,
            "noise_seed_stride": NOISE_SEED_STRIDE,
            "gates": list(GATES),
            "selection_note": (
                "F1 thresholds are loaded from each checkpoint's saved "
                "validation summary; closed-loop test outcomes are for "
                "comparison and must not be used to retune the gate."
            ),
        },
        "candidates": summaries,
        "aggregate_by_cadence_and_gate": aggregate,
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    _write_csv(summaries, os.path.join(output_dir, "comparison.csv"))
    if not args.no_plots:
        _plot_aggregate(aggregate, output_dir)
    print("[done] results: {}".format(output_dir), flush=True)


if __name__ == "__main__":
    main()
