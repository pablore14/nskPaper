"""Compare MPC and SAC outcomes across the four action cadences.

Run from the project root:

    python -m scripts.plot_across_cadence

The latest complete ``results/rebuilds/action_<cadence>min_*`` run is used for
each cadence. SAC results are averaged across the 10 evaluated agents. If
available, fixed-duration MPC results under ``results/mpc_receding_horizon``
are added to the comparison.
"""

import argparse
import csv
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.config import EXPERIMENT_CADENCES_MINUTES, TF_S
from src.utils.outcomes import OUTCOMES, OUTCOME_COLORS
from src.utils.plotting_utils import PALETTE, save_figure, set_paper_style


DEFAULT_REBUILDS_ROOT = os.path.join("results", "rebuilds")
DEFAULT_RECEDING_ROOT = os.path.join("results", "mpc_receding_horizon")
DEFAULT_OUT_DIR = os.path.join("results", "across_cadence")
EXPECTED_AGENTS = 10
METRICS = (
    "success_rate",
    "mean_dv_total",
    "mean_dv_exec",
    "mean_acts_total",
    "mean_ctrl_time",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Plot MPC and 10-agent SAC comparisons across action cadences."
        )
    )
    parser.add_argument("--rebuilds-root", default=DEFAULT_REBUILDS_ROOT)
    parser.add_argument("--receding-root", default=DEFAULT_RECEDING_ROOT)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    return parser.parse_args(argv)


def read_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def require_summary(path, expected_minutes, label):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {label} summary: {path}")
    document = read_json(path)
    summary = document.get("summary")
    if not isinstance(summary, dict):
        raise ValueError(f"{path} does not contain a summary object")
    n_episodes = summary.get("n_episodes")
    if not isinstance(n_episodes, int) or n_episodes < 1:
        raise ValueError(f"{path} has an invalid n_episodes value")
    if sum(summary.get(outcome, 0) for outcome in OUTCOMES) != n_episodes:
        raise ValueError(
            f"{path}: outcome counts do not sum to n_episodes={n_episodes}"
        )
    config = document.get("config", {})
    interval_s = config.get("action_interval_s")
    if interval_s is None:
        interval_s = config.get("constants", {}).get("action_interval_s")
    if interval_s is not None and not np.isclose(
        float(interval_s), expected_minutes * 60
    ):
        raise ValueError(
            f"{path} uses {interval_s} seconds, expected {expected_minutes * 60}"
        )
    if "success_rate" not in summary:
        summary["success_rate"] = summary["success"] / n_episodes
    return document, summary


def find_cadence_run(root, minutes):
    pattern = os.path.join(root, f"action_{minutes}min_*")
    candidates = sorted(glob.glob(pattern), reverse=True)
    for candidate in candidates:
        mpc_summary = os.path.join(candidate, "mpc", "summary.json")
        agent_summaries = glob.glob(
            os.path.join(candidate, "rl", "agent_*", "tests", "summary.json")
        )
        if os.path.isfile(mpc_summary) and len(agent_summaries) == EXPECTED_AGENTS:
            return candidate
    return None


def outcome_rates(summary):
    n_episodes = summary["n_episodes"]
    return {outcome: summary[outcome] / n_episodes for outcome in OUTCOMES}


def load_experiment(rebuilds_root, minutes):
    run_dir = find_cadence_run(rebuilds_root, minutes)
    if run_dir is None:
        raise FileNotFoundError(
            f"No complete {minutes}-minute run with an MPC summary and "
            f"{EXPECTED_AGENTS} SAC agent summaries under {rebuilds_root}"
        )

    _, mpc = require_summary(
        os.path.join(run_dir, "mpc", "summary.json"), minutes, "MPC"
    )
    mpc_row = make_row(minutes, "MPC", mpc, os.path.join(run_dir, "mpc"))

    agent_files = sorted(
        glob.glob(os.path.join(run_dir, "rl", "agent_*", "tests", "summary.json")),
        key=lambda path: int(
            re.search(r"agent_(\d+)", path).group(1)
        ),
    )
    if len(agent_files) != EXPECTED_AGENTS:
        raise ValueError(
            f"{run_dir} has {len(agent_files)} evaluated agents; expected "
            f"{EXPECTED_AGENTS}"
        )
    agents = []
    agent_ids = []
    for path in agent_files:
        document, summary = require_summary(path, minutes, "SAC")
        control_step_s = document.get("config", {}).get("control_step_s")
        if control_step_s is not None and not np.isclose(
            float(control_step_s), minutes * 60
        ):
            raise ValueError(f"{path} has a mismatched SAC control cadence")
        seed_match = re.search(r"agent_(\d+)", path)
        agent_id = int(seed_match.group(1))
        agent_ids.append(agent_id)
        agents.append({
            "cadence_min": minutes,
            "agent": agent_id,
            "source": path,
            **{metric: float(summary[metric]) for metric in METRICS},
            **{f"{outcome}_rate": rate
               for outcome, rate in outcome_rates(summary).items()},
        })
    if len(set(agent_ids)) != EXPECTED_AGENTS:
        raise ValueError(f"{run_dir} contains duplicate SAC agent IDs")

    rl_row = {"cadence_min": minutes, "method": "SAC"}
    for metric in METRICS:
        values = np.asarray([agent[metric] for agent in agents], dtype=float)
        rl_row[metric] = float(values.mean())
        rl_row[f"{metric}_std"] = float(values.std(ddof=1))
    for outcome in OUTCOMES:
        values = np.asarray([agent[f"{outcome}_rate"] for agent in agents])
        rl_row[f"{outcome}_rate"] = float(values.mean())
        rl_row[f"{outcome}_rate_std"] = float(values.std(ddof=1))
    rl_row["n_agents"] = len(agents)
    rl_row["source"] = os.path.join(run_dir, "rl")
    return {
        "cadence_min": minutes,
        "run_dir": run_dir,
        "mpc": mpc_row,
        "sac": rl_row,
        "agents": agents,
    }


def make_row(minutes, method, summary, source):
    return {
        "cadence_min": minutes,
        "method": method,
        **{metric: float(summary[metric]) for metric in METRICS},
        **{f"{outcome}_rate": rate
           for outcome, rate in outcome_rates(summary).items()},
        "n_episodes": summary["n_episodes"],
        "source": source,
    }


def load_receding(receding_root, minutes):
    path = os.path.join(receding_root, f"{minutes}min", "summary.json")
    if not os.path.isfile(path):
        return None
    document, summary = require_summary(path, minutes, "fixed-duration MPC")
    constants = document.get("config", {}).get("constants", {})
    horizon_steps = constants.get("mpc_horizon_steps")
    expected_steps = round(TF_S / (minutes * 60))
    if horizon_steps is not None and horizon_steps != expected_steps:
        raise ValueError(
            f"{path} has a {horizon_steps}-step horizon; "
            f"{minutes}-minute cadence requires {expected_steps} steps"
        )
    return make_row(minutes, "MPC (fixed-duration horizon)", summary, path)


def plot_success_rate(data, out_dir):
    set_paper_style()
    methods = [
        ("mpc", "MPC", PALETTE["blue"], "o"),
        ("sac", "RL (mean of 10 agents)", PALETTE["orange"], "s"),
    ]
    if any(entry["receding"] is not None for entry in data):
        methods.append(
            ("receding", "MPC (fixed-duration horizon)", PALETTE["green"], "^")
        )

    fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
    for key, label, color, marker in methods:
        entries = [entry for entry in data if key != "receding" or entry[key]]
        x = [entry["cadence_min"] for entry in entries]
        y = [entry[key]["success_rate"] for entry in entries]
        yerr = (
            [entry[key].get("success_rate_std", 0.0) for entry in entries]
            if key == "sac" else None
        )
        ax.errorbar(
            x, y, yerr=yerr, label=label, color=color, marker=marker,
            capsize=4, linewidth=2,
        )
    ax.set(
        xlabel="Control cadence (min)",
        ylabel="Successful episodes (%)",
        title="Success rate by control cadence",
        ylim=(0, 1.05),
        xticks=[entry["cadence_min"] for entry in data],
    )
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend()
    save_figure(fig, out_dir, "success_rate_by_cadence")


def plot_outcome_rates(data, out_dir):
    set_paper_style()
    methods = [
        ("mpc", "MPC", "-", "o"),
        ("sac", "RL (10-agent mean)", "--", "s"),
    ]
    if any(entry["receding"] is not None for entry in data):
        methods.append(
            ("receding", "MPC (fixed-duration horizon)", ":", "^")
        )

    fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    for outcome in OUTCOMES:
        for key, _, linestyle, marker in methods:
            entries = [
                entry for entry in data
                if key != "receding" or entry[key] is not None
            ]
            ax.plot(
                [entry["cadence_min"] for entry in entries],
                [entry[key][f"{outcome}_rate"] for entry in entries],
                color=OUTCOME_COLORS[outcome],
                linestyle=linestyle,
                marker=marker,
                linewidth=2,
                markersize=6,
            )

    outcome_handles = [
        Line2D([0], [0], color=OUTCOME_COLORS[outcome], linewidth=2,
               label=outcome.capitalize())
        for outcome in OUTCOMES
    ]
    method_handles = [
        Line2D([0], [0], color=PALETTE["black"], linestyle=linestyle,
               marker=marker, linewidth=1.8, label=label)
        for _, label, linestyle, marker in methods
    ]
    outcome_legend = ax.legend(
        handles=outcome_handles, title="Outcome", loc="upper right"
    )
    ax.add_artist(outcome_legend)
    ax.legend(handles=method_handles, title="Method", loc="center right")
    ax.set(
        xlabel="Control cadence (min)",
        ylabel="Fraction of episodes (%)",
        title="Outcome rates by control cadence",
        ylim=(0, 1.05),
        xticks=[entry["cadence_min"] for entry in data],
    )
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    save_figure(fig, out_dir, "outcome_rates_by_cadence")


def plot_outcomes(data, out_dir):
    set_paper_style()
    methods = [
        ("mpc", "MPC"),
        ("sac", "RL (10-agent mean)"),
    ]
    if any(entry["receding"] is not None for entry in data):
        methods.append(("receding", "MPC (fixed-duration horizon)"))
    width = 0.8 / len(methods)
    x_base = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(9.0, 5.0), constrained_layout=True)
    tick_positions = []
    tick_labels = []
    for method_index, (key, label) in enumerate(methods):
        x = x_base + (method_index - (len(methods) - 1) / 2) * width
        tick_positions.extend(x)
        short_label = {
            "MPC": "MPC",
            "RL (10-agent mean)": "RL",
            "MPC (fixed-duration horizon)": "MPC-fixed",
        }[label]
        tick_labels.extend(
            f"{entry['cadence_min']}\n{short_label}" for entry in data
        )
        bottom = np.zeros(len(data))
        for outcome in OUTCOMES:
            rates = np.asarray([
                entry[key][f"{outcome}_rate"]
                if entry[key] is not None else np.nan
                for entry in data
            ])
            ax.bar(
                x, rates, width, bottom=bottom,
                color=OUTCOME_COLORS[outcome],
                label=outcome.capitalize() if method_index == 0 else None,
            )
            bottom += rates
    ax.set(
        ylabel="Fraction of episodes",
        title="Outcome distribution by control cadence",
        xticks=tick_positions,
        xticklabels=tick_labels,
        ylim=(0, 1.18),
        xlabel="Control cadence (min) / method",
    )
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend(title="Outcome", ncols=4, loc="upper center")
    save_figure(fig, out_dir, "outcome_distribution")


def plot_delta_v(data, out_dir):
    set_paper_style()
    methods = [
        ("mpc", "MPC", PALETTE["blue"], "o"),
        ("sac", "RL (mean of 10 agents)", PALETTE["orange"], "s"),
    ]
    if any(entry["receding"] is not None for entry in data):
        methods.append(
            ("receding", "MPC (fixed-duration horizon)", PALETTE["green"], "^")
        )

    fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
    for key, label, color, marker in methods:
        entries = [entry for entry in data if key != "receding" or entry[key]]
        x = [entry["cadence_min"] for entry in entries]
        y = [entry[key]["mean_dv_exec"] for entry in entries]
        yerr = (
            [entry[key].get("mean_dv_exec_std", 0.0) for entry in entries]
            if key == "sac" else None
        )
        ax.errorbar(
            x, y, yerr=yerr, label=label, color=color, marker=marker,
            capsize=4, linewidth=2,
        )
    ax.set(
        xlabel="Control cadence (min)",
        ylabel="Mean executed delta-v (m/s)",
        title="Executed delta-v by control cadence",
        xticks=[entry["cadence_min"] for entry in data],
    )
    ax.legend()
    save_figure(fig, out_dir, "executed_delta_v_by_cadence")


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    cadences = sorted(EXPERIMENT_CADENCES_MINUTES)
    data = [load_experiment(args.rebuilds_root, minutes) for minutes in cadences]

    for entry in data:
        entry["receding"] = load_receding(args.receding_root, entry["cadence_min"])
    if not any(entry["receding"] is not None for entry in data):
        print(
            f"[info] No complete fixed-duration MPC summaries found under "
            f"{args.receding_root}; plotting standard MPC and SAC only."
        )

    os.makedirs(args.out_dir, exist_ok=True)
    plot_success_rate(data, args.out_dir)
    plot_outcome_rates(data, args.out_dir)
    plot_outcomes(data, args.out_dir)
    plot_delta_v(data, args.out_dir)

    summary_rows = []
    agent_rows = []
    for entry in data:
        summary_rows.extend([entry["mpc"], entry["sac"]])
        if entry["receding"] is not None:
            summary_rows.append(entry["receding"])
        agent_rows.extend(entry["agents"])
    write_csv(os.path.join(args.out_dir, "cadence_summary.csv"), summary_rows)
    write_csv(os.path.join(args.out_dir, "sac_agent_metrics.csv"), agent_rows)
    print(f"[done] Plots and tables saved in {os.path.abspath(args.out_dir)}")
    for entry in data:
        print(
            f"  {entry['cadence_min']:>2} min: SAC success "
            f"{entry['sac']['success_rate']:.1%} +/- "
            f"{entry['sac']['success_rate_std']:.1%} (n={entry['sac']['n_agents']}), "
            f"MPC {entry['mpc']['success_rate']:.1%}"
        )


if __name__ == "__main__":
    main()
