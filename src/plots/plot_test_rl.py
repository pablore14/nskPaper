"""Generate paper-style plots from SAC test ``run_data.pkl`` files.

Run from the repository root with:

    python -m src.plots.plot_test_rl

The script discovers ``results/rl/sac_*/tests/run_data.pkl`` by default and
saves PNG and PDF figures next to each file. ``--out-dir`` can direct figures
to a shared root, with a separate subdirectory for each agent. If the test
bundle points to an available MPC reference run, paired SAC-vs-MPC figures
are included.

Figures 25-28 and ``excursion_summary.csv`` measure *how badly* each episode
fails, not only whether it fails: the maximum excursion outside the
[SHELL_MIN, SHELL_MAX] band and the time spent outside it. Regenerate only
those with ``--only-excursion``.
"""

import argparse
import csv
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.config import (
    ASTEROID_AXES_M,
    ACTION_INTERVAL_S,
    RESULTS_DIR_RL,
    SHELL_MAX,
    SHELL_MIN,
    TF_S,
)
from src.utils.outcomes import OUTCOMES, OUTCOME_COLORS
from src.utils.plotting_utils import PALETTE, save_figure, set_paper_style


AGENT_COLORS = {"SAC": PALETTE["blue"], "MPC": PALETTE["orange"]}
MAX_TRAJECTORIES = 60
# Outcomes that end the episode before TF_S (mission lost).
TERMINAL_OUTCOMES = ("escape", "collision")
# Linear region of the symlog excursion axes [km]: 10 m.
SYMLOG_KM = 0.01


def _load_pickle(path):
    with open(path, "rb") as file:
        value = pickle.load(file)
    if not isinstance(value, dict):
        raise ValueError("{} must contain a dictionary.".format(path))
    return value


def _episodes(run_data, path):
    episodes = run_data.get("episodes")
    if episodes is None:
        episodes = run_data.get("all_results", {}).get("sac")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("{} does not contain any SAC test episodes.".format(path))
    return episodes


def _episode_index(episode, fallback):
    return int(episode.get("ep_idx", fallback))


def _episode_map(episodes):
    indexed = {_episode_index(episode, i): episode
               for i, episode in enumerate(episodes)}
    if len(indexed) != len(episodes):
        raise ValueError("Episode indices are not unique.")
    return indexed


def _load_reference(data, explicit_path):
    config = data.get("config", {})
    path = explicit_path or config.get("mpc_reference_path")
    if not path:
        return None
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        print("[skip] MPC reference not found: {}".format(path), file=sys.stderr)
        return None
    reference = _load_pickle(path)
    episodes = reference.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("{} does not contain MPC episodes.".format(path))
    return episodes


def _paired_episodes(episodes, reference):
    sac_by_index = _episode_map(episodes)
    mpc_by_index = _episode_map(reference)
    shared = sorted(set(sac_by_index) & set(mpc_by_index))
    if not shared:
        return [], []

    sac = [sac_by_index[index] for index in shared]
    mpc = [mpc_by_index[index] for index in shared]
    for sac_episode, mpc_episode in zip(sac, mpc):
        sac_scenario = sac_episode.get("scenario", {})
        mpc_scenario = mpc_episode.get("scenario", {})
        sac_x0 = sac_scenario.get("x0")
        mpc_x0 = mpc_scenario.get("x0")
        if sac_x0 is not None and mpc_x0 is not None:
            if not np.allclose(sac_x0, mpc_x0, rtol=0.0, atol=1e-8):
                raise ValueError(
                    "SAC and MPC initial states differ for episode {}.".format(
                        _episode_index(sac_episode, -1)
                    )
                )
    return sac, mpc


def _array(episode, key, dtype=float):
    return np.asarray(episode[key], dtype=dtype)


def _dv(episode, key="dv_total_sum"):
    if key in episode:
        return float(episode[key])
    if key == "dv_total_sum" and "dv_sum" in episode:
        return float(episode["dv_sum"])
    series_key = key.replace("_sum", "_series")
    if series_key in episode:
        return float(np.abs(_array(episode, series_key)).sum())
    return 0.0


def _radius(episode):
    states = _array(episode, "trajectory")
    if states.ndim != 2 or states.shape[1] < 3 or not len(states):
        raise ValueError("Episode trajectory must have shape (n, >=3).")
    return np.linalg.norm(states[:, :3], axis=1)


def _save(fig, out_dir, name):
    save_figure(fig, out_dir, name)
    print("[plot] {}".format(os.path.join(out_dir, name)), flush=True)


def _style_3d(ax):
    ax.set_xlabel("X [km]")
    ax.set_ylabel("Y [km]")
    ax.set_zlabel("Z [km]")
    ax.set_xlim(-40, 40)
    ax.set_ylim(-40, 40)
    ax.set_zlim(-40, 40)


def _plot_asteroid(ax):
    axes = ASTEROID_AXES_M / 1000.0
    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 24)
    x = axes[0] * np.outer(np.cos(u), np.sin(v))
    y = axes[1] * np.outer(np.sin(u), np.sin(v))
    z = axes[2] * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color="#b5651d", alpha=0.35,
                    linewidth=0.15, edgecolor="#4a4a4a")


def _plot_outcomes(episodes, reference, out_dir):
    groups = [("SAC", episodes)]
    if reference:
        groups.append(("MPC", reference))
    counts = [[sum(ep.get("outcome") == outcome for ep in rows)
               for outcome in OUTCOMES] for _, rows in groups]

    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    x = np.arange(len(OUTCOMES))
    width = 0.8 / len(groups)
    for i, ((label, rows), values) in enumerate(zip(groups, counts)):
        bars = ax.bar(
            x + (i - (len(groups) - 1) / 2) * width,
            values,
            width,
            label=label,
            color=AGENT_COLORS[label],
        )
        for bar, value in zip(bars, values):
            if value:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    "{}\n{:.1f}%".format(value, 100 * value / len(rows)),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    ax.set_xticks(x, OUTCOMES)
    ax.set_ylabel("episodes")
    ax.set_title("Test outcomes")
    ax.legend()
    _save(fig, out_dir, "01_outcomes.png")

    fig, axes = plt.subplots(
        1, len(groups), figsize=(4.8 * len(groups), 4.8), squeeze=False,
        constrained_layout=True,
    )
    for ax, (label, rows) in zip(axes[0], groups):
        values = [sum(ep.get("outcome") == outcome for ep in rows)
                  for outcome in OUTCOMES]
        present = [(outcome, value) for outcome, value in zip(OUTCOMES, values)
                   if value]
        ax.pie(
            [value for _, value in present],
            labels=[outcome for outcome, _ in present],
            colors=[OUTCOME_COLORS[outcome] for outcome, _ in present],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 1.2},
        )
        ax.set_title(label)
    _save(fig, out_dir, "02_outcome_pies.png")


def _plot_delta_v(episodes, reference, paired_sac, paired_mpc, out_dir):
    groups = [("SAC", episodes)]
    if reference:
        groups.append(("MPC", reference))
    series = [[_dv(ep) for ep in rows] for _, rows in groups]
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    violin = ax.violinplot(series, showmedians=True, showextrema=False)
    for body, (label, _) in zip(violin["bodies"], groups):
        body.set_facecolor(AGENT_COLORS[label])
        body.set_alpha(0.55)
    ax.set_xticks(np.arange(1, len(groups) + 1), [label for label, _ in groups])
    ax.set_ylabel("commanded total $\\Delta v$ per episode [m/s]")
    ax.set_title("Delta-v distribution")
    _save(fig, out_dir, "03_dv_distribution.png")

    acted = [float(ep.get("steps_acted", 0)) for ep in episodes]
    fig, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
    ax.hist(acted, bins=min(30, max(1, len(set(acted)))),
            color=AGENT_COLORS["SAC"], edgecolor="white")
    ax.set_xlabel("steps with an applied action")
    ax.set_ylabel("episodes")
    ax.set_title("SAC action activations")
    _save(fig, out_dir, "04_activations.png")

    if paired_sac and paired_mpc:
        sac_dv = np.asarray([_dv(ep) for ep in paired_sac])
        mpc_dv = np.asarray([_dv(ep) for ep in paired_mpc])
        upper = max(float(sac_dv.max()), float(mpc_dv.max()), 1e-9) * 1.05

        fig, ax = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
        for outcome in OUTCOMES:
            mask = np.asarray([ep.get("outcome") == outcome for ep in paired_sac])
            if mask.any():
                ax.scatter(
                    mpc_dv[mask], sac_dv[mask], s=20, alpha=0.7,
                    color=OUTCOME_COLORS[outcome], label=outcome,
                )
        ax.plot([0, upper], [0, upper], "--", color=PALETTE["grey"])
        ax.set(xlim=(0, upper), ylim=(0, upper),
               xlabel="MPC commanded total $\\Delta v$ [m/s]",
               ylabel="SAC commanded total $\\Delta v$ [m/s]",
               title="Paired delta-v by test scenario")
        ax.set_aspect("equal", adjustable="box")
        ax.legend()
        _save(fig, out_dir, "11_paired_dv_scatter.png")

        savings = mpc_dv - sac_dv
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        ax.hist(savings, bins=40, color=PALETTE["green"], edgecolor="white")
        ax.axvline(0, color=PALETTE["black"], linewidth=1)
        ax.axvline(
            savings.mean(), color=PALETTE["red"], linestyle="--",
            label="mean = {:+.4f} m/s; SAC lower in {:.1f}%".format(
                savings.mean(), 100 * np.mean(savings > 0)
            ),
        )
        ax.set_xlabel("MPC $\\Delta v$ - SAC $\\Delta v$ [m/s]")
        ax.set_ylabel("paired episodes")
        ax.set_title("Paired delta-v savings")
        ax.legend()
        _save(fig, out_dir, "12_dv_savings.png")

    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for label, values in zip((name for name, _ in groups), series):
        sorted_values = np.sort(values)
        cdf = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
        ax.step(sorted_values, cdf, where="post", color=AGENT_COLORS[label],
                label=label)
    ax.set(xlabel="commanded total $\\Delta v$ per episode [m/s]",
           ylabel="cumulative fraction", ylim=(0, 1),
           title="Delta-v cumulative distribution")
    ax.legend()
    _save(fig, out_dir, "13_dv_cdf.png")

    present_outcomes = [
        outcome for outcome in OUTCOMES
        if any(ep.get("outcome") == outcome for ep in episodes)
    ]
    dv_by_outcome = [
        [_dv(ep) for ep in episodes if ep.get("outcome") == outcome]
        for outcome in present_outcomes
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    boxes = ax.boxplot(dv_by_outcome, patch_artist=True, showmeans=True)
    for box, outcome in zip(boxes["boxes"], present_outcomes):
        box.set_facecolor(OUTCOME_COLORS[outcome])
        box.set_alpha(0.55)
    ax.set_xticks(np.arange(1, len(present_outcomes) + 1), present_outcomes)
    ax.set_ylabel("commanded total $\\Delta v$ per episode [m/s]")
    ax.set_title("Delta-v by SAC outcome")
    _save(fig, out_dir, "14_dv_vs_outcome.png")


def _plot_trajectories(episodes, reference, paired_sac, paired_mpc, out_dir):
    indices = np.linspace(
        0, len(episodes) - 1, min(MAX_TRAJECTORIES, len(episodes)), dtype=int
    )
    samples = [episodes[index] for index in indices]
    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    _plot_asteroid(ax)
    for ep in samples:
        trajectory = _array(ep, "trajectory")[:, :3] / 1000.0
        color = OUTCOME_COLORS.get(ep.get("outcome"), PALETTE["grey"])
        ax.plot(*trajectory.T, color=color, alpha=0.28, linewidth=0.8)
    _style_3d(ax)
    ax.set_title("Representative SAC trajectories")
    _save(fig, out_dir, "05_sac_trajectories_3d.png")

    if paired_sac and paired_mpc:
        fig = plt.figure(figsize=(14, 6))
        for panel, (label, rows) in enumerate(
            (("MPC", paired_mpc), ("SAC", paired_sac)), 1
        ):
            ax = fig.add_subplot(1, 2, panel, projection="3d")
            _plot_asteroid(ax)
            for ep in rows[:MAX_TRAJECTORIES]:
                trajectory = _array(ep, "trajectory")[:, :3] / 1000.0
                color = OUTCOME_COLORS.get(ep.get("outcome"), PALETTE["grey"])
                ax.plot(*trajectory.T, color=color, alpha=0.25, linewidth=0.7)
            _style_3d(ax)
            ax.set_title("{} trajectories".format(label))
        _save(fig, out_dir, "06_paired_trajectories_3d.png")

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for ep in episodes:
        times = _array(ep, "times") / 3600.0
        radius = _radius(ep) / 1000.0
        n = min(len(times), len(radius))
        if n:
            ax.plot(times[:n], radius[:n],
                    color=OUTCOME_COLORS.get(ep.get("outcome"), PALETTE["grey"]),
                    alpha=0.12, linewidth=0.65)
    ax.axhline(SHELL_MIN / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.axhline(SHELL_MAX / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.set(xlabel="simulation time [h]", ylabel="orbital radius [km]",
           title="SAC orbital radius histories", xlim=(0, TF_S / 3600.0))
    _save(fig, out_dir, "07_radius_vs_time.png")

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    groups = [("SAC", episodes)]
    if reference:
        groups.append(("MPC", reference))
    for label, rows in groups:
        max_len = max(len(_radius(ep)) for ep in rows)
        values = np.full((len(rows), max_len), np.nan)
        times = np.full((len(rows), max_len), np.nan)
        for i, ep in enumerate(rows):
            radius = _radius(ep) / 1000.0
            episode_times = _array(ep, "times")[:len(radius)] / 3600.0
            values[i, :len(radius)] = radius
            times[i, :len(episode_times)] = episode_times
        valid = np.isfinite(values).any(axis=0)
        lower, median, upper = np.nanpercentile(
            values[:, valid], [10, 50, 90], axis=0
        )
        median_time = np.nanmedian(times[:, valid], axis=0)
        ax.fill_between(median_time, lower, upper,
                        color=AGENT_COLORS[label], alpha=0.16)
        ax.plot(median_time, median, color=AGENT_COLORS[label], label=label)
    ax.axhline(SHELL_MIN / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.axhline(SHELL_MAX / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.set(xlabel="simulation time [h]", ylabel="orbital radius [km]",
           title="Radius median and 10th-90th percentile")
    ax.legend()
    _save(fig, out_dir, "08_radius_envelopes.png")

    initial = np.asarray([_array(ep, "trajectory")[0, :3]
                          for ep in episodes]) / 1000.0
    fig = plt.figure(figsize=(7, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    _plot_asteroid(ax)
    for outcome in OUTCOMES:
        mask = np.asarray([ep.get("outcome") == outcome for ep in episodes])
        if mask.any():
            ax.scatter(*initial[mask].T, color=OUTCOME_COLORS[outcome],
                       s=14, alpha=0.65, label=outcome)
    _style_3d(ax)
    ax.set_title("SAC initial states by outcome")
    ax.legend()
    _save(fig, out_dir, "09_initial_cloud.png")

    final_radius = np.asarray([_radius(ep)[-1] for ep in episodes]) / 1000.0
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ax.hist(final_radius, bins=40, color=AGENT_COLORS["SAC"], alpha=0.8,
            edgecolor="white")
    ax.axvspan(SHELL_MIN / 1000.0, SHELL_MAX / 1000.0,
               color=PALETTE["green"], alpha=0.1)
    ax.axvline(SHELL_MIN / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.axvline(SHELL_MAX / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.set(xlabel="final orbital radius [km]", ylabel="episodes",
           title="Final orbital radius")
    _save(fig, out_dir, "10_final_radius.png")

    theta = np.linspace(0, 2 * np.pi, 300)
    fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    ax.add_patch(plt.Circle((0, 0), SHELL_MAX / 1000.0,
                            color="0.85", zorder=0))
    ax.add_patch(plt.Circle((0, 0), SHELL_MIN / 1000.0,
                            color="white", zorder=0))
    ax.plot(
        (SHELL_MIN / 1000.0) * np.cos(theta),
        (SHELL_MIN / 1000.0) * np.sin(theta),
        color=PALETTE["red"], linestyle="--",
    )
    ax.plot(
        (SHELL_MAX / 1000.0) * np.cos(theta),
        (SHELL_MAX / 1000.0) * np.sin(theta),
        color=PALETTE["red"], linestyle="--",
    )
    for ep in samples:
        trajectory = _array(ep, "trajectory")[:, :2] / 1000.0
        color = OUTCOME_COLORS.get(ep.get("outcome"), PALETTE["grey"])
        ax.plot(trajectory[:, 0], trajectory[:, 1],
                color=color, alpha=0.25, linewidth=0.7)
    ax.set(xlim=(-40, 40), ylim=(-40, 40), xlabel="X [km]", ylabel="Y [km]",
           title="SAC top view (XY)")
    ax.set_aspect("equal", adjustable="box")
    _save(fig, out_dir, "18_topview_sac.png")

    if paired_sac and paired_mpc:
        _plot_paired_topview(paired_mpc, paired_sac, out_dir)


def _plot_paired_topview(mpc_episodes, sac_episodes, out_dir):
    """Plot all paired episodes, emphasizing trajectories outside success."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    for ax, (label, rows) in zip(
        axes, (("MPC", mpc_episodes), ("SAC", sac_episodes))
    ):
        ax.add_patch(plt.Circle((0, 0), SHELL_MAX / 1000.0,
                                color="0.85", zorder=0))
        ax.add_patch(plt.Circle((0, 0), SHELL_MIN / 1000.0,
                                color="white", zorder=0))
        ax.add_patch(plt.Circle((0, 0), SHELL_MIN / 1000.0,
                                fill=False, edgecolor="0.55",
                                linewidth=0.8, zorder=1))
        ax.add_patch(plt.Circle((0, 0), SHELL_MAX / 1000.0,
                                fill=False, edgecolor="0.55",
                                linewidth=0.8, zorder=1))

        counts = {outcome: 0 for outcome in OUTCOMES}
        outcome_order = {
            "success": 0,
            "partial": 1,
            "escape": 2,
            "collision": 3,
        }
        ordered_rows = sorted(
            rows,
            key=lambda episode: outcome_order.get(
                episode.get("outcome"), len(outcome_order)
            ),
        )
        outcome_alpha = {
            "success": 0.14,
            "partial": 0.45,
            "escape": 0.14,
            "collision": 0.85,
        }
        for episode in ordered_rows:
            outcome = episode.get("outcome")
            counts[outcome] = counts.get(outcome, 0) + 1
            trajectory = _array(episode, "trajectory")[:, :2] / 1000.0
            ax.plot(
                trajectory[:, 0],
                trajectory[:, 1],
                color=OUTCOME_COLORS.get(outcome, PALETTE["grey"]),
                alpha=outcome_alpha.get(outcome, 0.14),
                linewidth=0.5,
                zorder=2,
            )

        handles = [
            Line2D(
                [0], [0],
                color=OUTCOME_COLORS[outcome],
                linewidth=1.5,
                label="{}: {}".format(outcome, counts.get(outcome, 0)),
            )
            for outcome in OUTCOMES
            if counts.get(outcome, 0)
        ]
        ax.set(
            xlim=(-40, 40),
            ylim=(-40, 40),
            xlabel="X [km]",
            ylabel="Y [km]",
            title="{} top view — {} trajectories".format(label, len(rows)),
        )
        ax.set_aspect("equal", adjustable="box")
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)
    _save(fig, out_dir, "19_topview_mpc_vs_sac.png")


def _plot_dv_components(episodes, out_dir):
    component_keys = (
        ("dv_base_sum", "Regressor component", PALETTE["blue"]),
        ("dv_res_sum", "SAC residual", PALETTE["orange"]),
        ("dv_total_sum", "Combined command", PALETTE["green"]),
    )
    available = [
        (key, label, color) for key, label, color in component_keys
        if all(key in ep for ep in episodes)
    ]
    if available:
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        values = [[float(ep[key]) for ep in episodes] for key, _, _ in available]
        violin = ax.violinplot(values, showmedians=True, showextrema=False)
        for body, (_, _, color) in zip(violin["bodies"], available):
            body.set_facecolor(color)
            body.set_alpha(0.55)
        ax.set_xticks(np.arange(1, len(available) + 1),
                      [label for _, label, _ in available])
        ax.set_ylabel("$\\sum |\\Delta v|$ per episode [m/s]")
        ax.set_title("SAC delta-v components")
        _save(fig, out_dir, "15_dv_breakdown.png")

    series_keys = (
        ("dv_base_series", "Regressor component", PALETTE["blue"]),
        ("dv_res_series", "SAC residual", PALETTE["orange"]),
        ("dv_total_series", "Combined command", PALETTE["green"]),
    )
    if not all(all(key in ep for ep in episodes) for key, _, _ in series_keys):
        return
    fig, axes = plt.subplots(
        1, len(series_keys), figsize=(15, 4.5), sharey=True,
        constrained_layout=True,
    )
    for ax, (key, label, color) in zip(axes, series_keys):
        curves = []
        for ep in episodes:
            increments = np.abs(_array(ep, key)).ravel()
            curves.append(np.concatenate(([0.0], np.cumsum(increments))))
        width = max(map(len, curves))
        values = np.full((len(curves), width), np.nan)
        for i, curve in enumerate(curves):
            values[i, :len(curve)] = curve
        step = np.arange(width) * ACTION_INTERVAL_S / 3600.0
        valid = np.isfinite(values).any(axis=0)
        low, median, high = np.nanpercentile(values[:, valid],
                                              [10, 50, 90], axis=0)
        ax.fill_between(step[valid], low, high, color=color, alpha=0.18)
        ax.plot(step[valid], median, color=color)
        ax.set_title(label)
        ax.set_xlabel("simulation time [h]")
    axes[0].set_ylabel("cumulative $\\Delta v$ [m/s]")
    _save(fig, out_dir, "16_cumulative_dv.png")

    if all("action_residual" in ep and "dv_res_series" in ep for ep in episodes):
        actions = np.concatenate([
            _array(ep, "action_residual").ravel() for ep in episodes
        ])
        residual = np.concatenate([
            _array(ep, "dv_res_series").ravel() for ep in episodes
        ])
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8),
                                 constrained_layout=True)
        axes[0].hist(actions, bins=60, color=PALETTE["orange"],
                     edgecolor="white")
        axes[0].axvline(0, color=PALETTE["black"], linewidth=1)
        axes[0].set(xlabel="normalized SAC residual action",
                    ylabel="control steps",
                    title="{:.1f}% with |action| < 0.05".format(
                        100 * np.mean(np.abs(actions) < 0.05)
                    ))
        axes[1].hist(residual, bins=60, color=PALETTE["orange"],
                     edgecolor="white")
        axes[1].axvline(0, color=PALETTE["black"], linewidth=1)
        axes[1].set(xlabel="SAC residual $\\Delta v$ [m/s]",
                    ylabel="control steps",
                    title="Mean absolute residual: {:.5g} m/s".format(
                        np.mean(np.abs(residual))
                    ))
        _save(fig, out_dir, "17_sac_residual_distribution.png")


def _compute_times(episode):
    values = episode.get("compute_times")
    if values is None:
        return np.asarray([], dtype=float)
    return np.asarray(values, dtype=float).ravel()


def _plot_compute_time(episodes, meta, out_dir):
    time_arrays = [_compute_times(ep) for ep in episodes]
    nonempty_times = [values for values in time_arrays if values.size]
    all_times = (
        np.concatenate(nonempty_times) if nonempty_times else np.asarray([])
    )
    if all_times.size:
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        ax.hist(all_times * 1000.0, bins=50, color=PALETTE["blue"],
                edgecolor="white")
        ax.axvline(np.median(all_times) * 1000.0, color=PALETTE["red"],
                   linestyle="--", label="median")
        ax.set(xlabel="controller compute time per decision [ms]",
               ylabel="control steps", title="SAC controller latency")
        ax.legend()
        _save(fig, out_dir, "20_controller_time_per_step.png")

    totals = np.asarray([values.sum() for values in
                         (_compute_times(ep) for ep in episodes)])
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ax.hist(totals, bins=40, color=PALETTE["green"], edgecolor="white")
    ax.set(xlabel="controller compute time per episode [s]",
           ylabel="episodes", title="Controller compute time per episode")
    _save(fig, out_dir, "21_controller_time_per_episode.png")

    timed = [(ep.get("outcome", "unknown"), float(ep.get(
        "ctrl_time_sum", _compute_times(ep).sum()
    ))) for ep in episodes]
    outcomes = [outcome for outcome in OUTCOMES
                if any(label == outcome for label, _ in timed)]
    values = [[seconds for label, seconds in timed if label == outcome]
              for outcome in outcomes]
    if outcomes:
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        boxes = ax.boxplot(values, patch_artist=True, showmeans=True)
        for box, outcome in zip(boxes["boxes"], outcomes):
            box.set_facecolor(OUTCOME_COLORS[outcome])
            box.set_alpha(0.55)
        ax.set_xticks(np.arange(1, len(outcomes) + 1), outcomes)
        ax.set(ylabel="controller compute time per episode [s]",
               title="Compute time by SAC outcome")
        _save(fig, out_dir, "22_controller_time_by_outcome.png")

    step_counts = [len(_compute_times(ep)) for ep in episodes]
    if max(step_counts, default=0):
        matrix = np.full((len(episodes), max(step_counts)), np.nan)
        for i, ep in enumerate(episodes):
            values = _compute_times(ep)
            matrix[i, :len(values)] = values * 1000.0
        steps = np.arange(matrix.shape[1])
        valid = np.isfinite(matrix).any(axis=0)
        low, median, high = np.nanpercentile(
            matrix[:, valid], [10, 50, 90], axis=0
        )
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        ax.fill_between(steps[valid], low, high, color=PALETTE["blue"],
                        alpha=0.18, label="10th-90th percentile")
        ax.plot(steps[valid], median, color=PALETTE["blue"], label="median")
        ax.set(xlabel="control step", ylabel="controller compute time [ms]",
               title="Controller latency by step")
        ax.legend()
        _save(fig, out_dir, "23_controller_time_by_step.png")

    elapsed = meta.get("elapsed_s")
    if elapsed is not None:
        controller_total = float(totals.sum())
        fig, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
        ax.bar(
            ["test wall time", "sum of controller calls"],
            [float(elapsed), controller_total],
            color=[PALETTE["grey"], PALETTE["blue"]],
        )
        ax.set(ylabel="seconds", title="Test runtime")
        _save(fig, out_dir, "24_test_runtime.png")


# ---------------------------------------------------------------------------
# Shell-excursion metrics: how badly does each episode fail?
# ---------------------------------------------------------------------------

def _shell_distance(radius):
    """Distance outside the [SHELL_MIN, SHELL_MAX] band [m]; zero inside."""
    return np.maximum(0.0, np.maximum(radius - SHELL_MAX, SHELL_MIN - radius))


def _excursion_metrics(episode):
    """Return (maximum excursion [km], time outside the shell [h]).

    The time outside integrates the out-of-shell indicator with the
    trapezoidal rule over the stored samples. Escapes and collisions end the
    episode before TF_S; the remaining time is counted as outside because the
    spacecraft is lost for the rest of the mission.
    """
    radius = _radius(episode)
    times = _array(episode, "times")
    n = min(len(radius), len(times))
    radius, times = radius[:n], times[:n]
    distance = _shell_distance(radius)
    outside = (distance > 0.0).astype(float)
    time_out = float(np.sum(0.5 * (outside[1:] + outside[:-1])
                            * np.diff(times)))
    if episode.get("outcome") in TERMINAL_OUTCOMES and n:
        time_out += max(0.0, TF_S - float(times[-1]))
    return float(distance.max()) / 1000.0, time_out / 3600.0


def _excursion_groups(episodes, reference, paired_sac, paired_mpc):
    """Excursion metrics per method; paired scenarios when available."""
    if paired_sac and paired_mpc:
        sources = [("SAC", paired_sac), ("MPC", paired_mpc)]
    else:
        sources = [("SAC", episodes)]
        if reference:
            sources.append(("MPC", reference))
    groups = []
    for label, rows in sources:
        metrics = np.asarray([_excursion_metrics(ep) for ep in rows],
                             dtype=float).reshape(-1, 2)
        groups.append({
            "label": label,
            "rows": rows,
            "e_max": metrics[:, 0],
            "t_out": metrics[:, 1],
            "outcomes": np.asarray([ep.get("outcome") for ep in rows],
                                   dtype=object),
        })
    return groups


def _check_sampling(groups, control_interval_s):
    """Warn if the radius is only sampled at the control nodes."""
    spacings = []
    for group in groups:
        for ep in group["rows"]:
            times = _array(ep, "times")
            if len(times) > 1:
                spacings.append(float(np.median(np.diff(times))))
    if not spacings:
        return
    dt = float(np.median(spacings))
    print("[excursion] median trajectory sample spacing: {:.1f} s".format(dt))
    if dt >= 0.5 * control_interval_s:
        print(
            "[warn] trajectory sample spacing ({:.0f} s) is roughly the "
            "recorded control cadence ({:.0f} s); excursions between samples "
            "are not seen. Store the propagated arcs at a finer step for "
            "exact excursion metrics.".format(dt, control_interval_s),
            file=sys.stderr,
        )


def _exceedance(values):
    """Sorted values and P(X >= value) for an exceedance (survival) curve."""
    values = np.sort(np.asarray(values, dtype=float))
    n = len(values)
    return values, (n - np.arange(n)) / max(n, 1)


def _plot_excursion_exceedance(groups, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for group in groups:
        label, color = group["label"], AGENT_COLORS[group["label"]]
        e_max = group["e_max"]
        x, y = _exceedance(e_max)
        positive = x > 0
        legend = "{} ({:.1f}% leave the shell)".format(
            label, 100 * np.mean(e_max > 0)
        )
        if positive.any():
            axes[0].step(x[positive], y[positive], where="pre", color=color,
                         label=legend)
        else:
            axes[0].plot([], [], color=color, label=legend)
        x, y = _exceedance(group["t_out"])
        axes[1].step(x, y, where="pre", color=color, label=label)

    axes[0].set_xscale("log")
    axes[0].set(xlabel="maximum excursion outside the shell [km]",
                ylabel="fraction of episodes with excursion $\\geq x$",
                ylim=(0, 1.02), title="Maximum shell excursion")
    axes[0].legend()
    axes[1].set(xlabel="time outside the shell [h]",
                ylabel="fraction of episodes with time outside $\\geq x$",
                xlim=(0, TF_S / 3600.0), ylim=(0, 1.02),
                title="Time outside the shell")
    axes[1].legend()
    _save(fig, out_dir, "25_excursion_exceedance.png")


def _plot_excursion_by_outcome(groups, out_dir):
    present = [outcome for outcome in OUTCOMES
               if any((group["outcomes"] == outcome).any()
                      for group in groups)]
    if not present:
        return
    rng = np.random.default_rng(0)
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for j, group in enumerate(groups):
        offset = (j - (len(groups) - 1) / 2) * width
        color = AGENT_COLORS[group["label"]]
        for i, outcome in enumerate(present):
            values = group["e_max"][group["outcomes"] == outcome]
            if not values.size:
                continue
            centre = i + offset
            jitter = rng.uniform(-0.35, 0.35, values.size) * width
            ax.scatter(centre + jitter, values, s=10, alpha=0.45,
                       color=color, edgecolors="none")
            ax.hlines(np.median(values), centre - 0.4 * width,
                      centre + 0.4 * width, color=PALETTE["black"],
                      linewidth=1.5)
            ax.text(centre, values.max(), "n={}".format(values.size),
                    ha="center", va="bottom", fontsize=8)
    ax.set_yscale("symlog", linthresh=SYMLOG_KM)
    ax.set_ylim(bottom=0)
    ax.set_xticks(np.arange(len(present)), present)
    ax.set(ylabel="maximum excursion outside the shell [km]",
           title="Shell excursion by outcome (bar = median)")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", linestyle="", color=AGENT_COLORS[g["label"]],
               label=g["label"]) for g in groups
    ])
    _save(fig, out_dir, "26_excursion_by_outcome.png")


def _plot_excursion_scatter(groups, out_dir):
    fig, axes = plt.subplots(
        1, len(groups), figsize=(6.5 * len(groups), 5.2), sharex=True,
        sharey=True, squeeze=False, constrained_layout=True,
    )
    for ax, group in zip(axes[0], groups):
        for outcome in OUTCOMES:
            mask = group["outcomes"] == outcome
            if mask.any():
                ax.scatter(group["t_out"][mask], group["e_max"][mask], s=14,
                           alpha=0.6, color=OUTCOME_COLORS[outcome],
                           label="{}: {}".format(outcome, int(mask.sum())))
        ax.set_yscale("symlog", linthresh=SYMLOG_KM)
        ax.set_ylim(bottom=0)
        ax.set(xlim=(-0.1, TF_S / 3600.0 * 1.02),
               xlabel="time outside the shell [h]",
               title="{} — failure severity".format(group["label"]))
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("maximum excursion outside the shell [km]")
    _save(fig, out_dir, "27_excursion_vs_time_outside.png")


def _plot_paired_excursion(sac, mpc, out_dir):
    sac_e, mpc_e = sac["e_max"], mpc["e_max"]
    upper = max(float(sac_e.max()), float(mpc_e.max()), SYMLOG_KM) * 1.5
    fig, ax = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
    for outcome in OUTCOMES:
        mask = sac["outcomes"] == outcome
        if mask.any():
            ax.scatter(mpc_e[mask], sac_e[mask], s=20, alpha=0.7,
                       color=OUTCOME_COLORS[outcome],
                       label="SAC {}".format(outcome))
    ax.plot([0, upper], [0, upper], "--", color=PALETTE["grey"])
    ax.set_xscale("symlog", linthresh=SYMLOG_KM)
    ax.set_yscale("symlog", linthresh=SYMLOG_KM)
    ax.set(xlim=(0, upper), ylim=(0, upper),
           xlabel="MPC maximum excursion [km]",
           ylabel="SAC maximum excursion [km]",
           title="Paired excursion: SAC worse {:.1f}%, MPC worse {:.1f}%".format(
               100 * np.mean(sac_e > mpc_e), 100 * np.mean(mpc_e > sac_e)))
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=8)
    _save(fig, out_dir, "28_paired_excursion.png")


def _write_excursion_summary(groups, out_dir):
    fields = [
        "method", "outcome", "n", "frac_outside",
        "e_max_mean_km", "e_max_median_km", "e_max_p95_km", "e_max_max_km",
        "t_out_mean_h", "t_out_median_h", "t_out_p95_h", "t_out_max_h",
    ]
    rows = []
    for group in groups:
        for outcome in ("all",) + tuple(OUTCOMES):
            if outcome == "all":
                mask = np.ones(len(group["outcomes"]), dtype=bool)
            else:
                mask = group["outcomes"] == outcome
            if not mask.any():
                continue
            e_max, t_out = group["e_max"][mask], group["t_out"][mask]
            rows.append({
                "method": group["label"],
                "outcome": outcome,
                "n": int(mask.sum()),
                "frac_outside": float(np.mean(e_max > 0)),
                "e_max_mean_km": float(e_max.mean()),
                "e_max_median_km": float(np.median(e_max)),
                "e_max_p95_km": float(np.percentile(e_max, 95)),
                "e_max_max_km": float(e_max.max()),
                "t_out_mean_h": float(t_out.mean()),
                "t_out_median_h": float(np.median(t_out)),
                "t_out_p95_h": float(np.percentile(t_out, 95)),
                "t_out_max_h": float(t_out.max()),
            })
    path = os.path.join(out_dir, "excursion_summary.csv")
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("{:.6g}".format(value)
                                   if isinstance(value, float) else value)
                             for key, value in row.items()})
    for row in rows:
        print(
            "[excursion] {method:>3} {outcome:<9} n={n:<4} "
            "out={pct:5.1f}%  E_max med/p95/max = {e_med:.3f}/{e_p95:.3f}/"
            "{e_max:.3f} km  T_out mean/p95/max = {t_mean:.2f}/{t_p95:.2f}/"
            "{t_max:.2f} h".format(
                pct=100 * row["frac_outside"], e_med=row["e_max_median_km"],
                e_p95=row["e_max_p95_km"], e_max=row["e_max_max_km"],
                t_mean=row["t_out_mean_h"], t_p95=row["t_out_p95_h"],
                t_max=row["t_out_max_h"], **row
            )
        )
    print("[table] {}".format(path), flush=True)


def _plot_excursions(episodes, reference, paired_sac, paired_mpc, out_dir,
                     control_interval_s):
    groups = _excursion_groups(episodes, reference, paired_sac, paired_mpc)
    _check_sampling(groups, control_interval_s)
    _plot_excursion_exceedance(groups, out_dir)
    _plot_excursion_by_outcome(groups, out_dir)
    _plot_excursion_scatter(groups, out_dir)
    if paired_sac and paired_mpc:
        _plot_paired_excursion(groups[0], groups[1], out_dir)
    _write_excursion_summary(groups, out_dir)


def plot_excursion_comparison(episodes, reference, paired_sac, paired_mpc,
                              out_dir, control_interval_s):
    """Write shell-excursion plots and metrics for a set of test episodes."""
    os.makedirs(out_dir, exist_ok=True)
    _plot_excursions(
        episodes, reference, paired_sac, paired_mpc, out_dir,
        control_interval_s,
    )


def _load_run(run_data_path, reference_path=None):
    run_data_path = os.path.abspath(run_data_path)
    if not os.path.isfile(run_data_path):
        raise FileNotFoundError(run_data_path)
    data = _load_pickle(run_data_path)
    episodes = _episodes(data, run_data_path)
    reference = _load_reference(data, reference_path)
    paired_sac, paired_mpc = ([], [])
    if reference:
        paired_sac, paired_mpc = _paired_episodes(episodes, reference)
        if not paired_sac:
            print("[skip] no episode indices shared with the MPC reference",
                  file=sys.stderr)
        else:
            print("[data] paired SAC/MPC episodes: {}".format(len(paired_sac)))
    return data, episodes, reference, paired_sac, paired_mpc


def plot_test_run(run_data_path, reference_path=None, out_dir=None,
                  only_excursion=False):
    data, episodes, reference, paired_sac, paired_mpc = _load_run(
        run_data_path, reference_path
    )
    out_dir = out_dir or os.path.dirname(os.path.abspath(run_data_path))
    os.makedirs(out_dir, exist_ok=True)
    set_paper_style()
    if not only_excursion:
        _plot_outcomes(episodes, reference, out_dir)
        _plot_delta_v(episodes, reference, paired_sac, paired_mpc, out_dir)
        _plot_trajectories(episodes, reference, paired_sac, paired_mpc,
                           out_dir)
        _plot_dv_components(episodes, out_dir)
        _plot_compute_time(episodes, data.get("meta", {}), out_dir)
    config = data.get("config", {})
    control_interval_s = config.get(
        "control_step_s",
        config.get("action_interval_s", ACTION_INTERVAL_S),
    )
    _plot_excursions(
        episodes, reference, paired_sac, paired_mpc, out_dir,
        float(control_interval_s),
    )
    print("[done] {} episodes; figures saved in {}".format(
        len(episodes), out_dir
    ), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot SAC test run_data.pkl files."
    )
    parser.add_argument(
        "--run-data",
        nargs="+",
        help="one or more test run_data.pkl files (default: discover all SAC tests)",
    )
    parser.add_argument(
        "--root",
        default=RESULTS_DIR_RL,
        help="root directory to search when --run-data is omitted",
    )
    parser.add_argument(
        "--mpc-reference",
        help="MPC run_data.pkl to use instead of each test's configured reference",
    )
    parser.add_argument(
        "--out-dir",
        help="shared output root; each test run is saved in its own subdirectory",
    )
    parser.add_argument(
        "--only-paired-topview",
        action="store_true",
        help="regenerate only figure 19, the paired MPC/SAC top view",
    )
    parser.add_argument(
        "--only-excursion",
        action="store_true",
        help="regenerate only the shell-excursion figures (25-28) and "
             "excursion_summary.csv",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_data_paths = args.run_data or sorted(
        os.path.join(directory, "run_data.pkl")
        for directory, _, files in os.walk(args.root)
        if os.path.basename(directory) == "tests" and "run_data.pkl" in files
    )
    if not run_data_paths:
        raise FileNotFoundError(
            "No tests/run_data.pkl files found under {}.".format(args.root)
        )
    failures = []
    for path in run_data_paths:
        agent_name = os.path.basename(
            os.path.dirname(os.path.dirname(os.path.abspath(path)))
        )
        out_dir = (
            os.path.join(args.out_dir, agent_name) if args.out_dir else None
        )
        if out_dir and (args.only_paired_topview or args.only_excursion):
            os.makedirs(out_dir, exist_ok=True)
        try:
            print("[data] {}".format(path), flush=True)
            if args.only_paired_topview:
                data = _load_pickle(path)
                episodes = _episodes(data, path)
                reference = _load_reference(data, args.mpc_reference)
                if not reference:
                    raise ValueError(
                        "{} has no available MPC reference.".format(path)
                    )
                paired_sac, paired_mpc = _paired_episodes(episodes, reference)
                if not paired_sac:
                    raise ValueError(
                        "{} has no episodes paired with its MPC reference."
                        .format(path)
                    )
                _plot_paired_topview(
                    paired_mpc,
                    paired_sac,
                    out_dir or os.path.dirname(os.path.abspath(path)),
                )
                print(
                    "[done] figure 19; {} paired episodes saved in {}".format(
                        len(paired_sac),
                        out_dir or os.path.dirname(os.path.abspath(path)),
                    ),
                    flush=True,
                )
            else:
                plot_test_run(path, args.mpc_reference, out_dir,
                              only_excursion=args.only_excursion)
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures.append((path, error))
            print("[error] {}: {}: {}".format(
                path, type(error).__name__, error
            ), file=sys.stderr, flush=True)
    if failures:
        raise SystemExit("{} test run(s) could not be plotted.".format(
            len(failures)
        ))


if __name__ == "__main__":
    main()