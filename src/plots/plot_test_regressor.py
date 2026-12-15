"""Generate SAC-style figures from saved closed-loop regressor evaluations.

Run from the repository root with:

    python -m src.plots.plot_test_regressor

The script discovers regressor evaluation ``run_data.pkl`` files under
``results/rebuilds`` and saves PNG/PDF figures under each rebuild's
``plots/regressor/seed_N/`` directory. Pass ``--run-data`` to select results.
Trajectory figures are produced for evaluations that saved trajectories.
"""

import argparse
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.config import ASTEROID_AXES_M, SHELL_MAX, SHELL_MIN, TF_S
from src.utils.outcomes import OUTCOMES, OUTCOME_COLORS
from src.utils.plotting_utils import PALETTE, save_figure, set_paper_style


DEFAULT_RESULTS_ROOT = os.path.join("results", "rebuilds")
GATES = ("hard_f1", "hard_0.5", "soft", "ungated")
GATE_COLORS = {
    "hard_f1": PALETTE["blue"],
    "hard_0.5": PALETTE["orange"],
    "soft": PALETTE["green"],
    "ungated": PALETTE["grey"],
}
GATE_LABELS = {
    "hard_f1": "Hard F1",
    "hard_0.5": "Hard 0.5",
    "soft": "Soft",
    "ungated": "Ungated",
}
MAX_TRAJECTORIES = 60
LEGACY_FIGURES = (
    "activations",
    "controller_time_by_outcome",
    "controller_time_per_episode",
    "delta_v_by_outcome",
    "delta_v_cdf",
    "delta_v_comparison",
    "executed_delta_v_comparison",
    "final_radius_by_gate",
    "final_radius_distribution",
    "outcome_pies",
    "outcomes",
    "19_topview_mpc_vs_sac",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot saved closed-loop regressor evaluation results."
    )
    parser.add_argument(
        "--run-data",
        nargs="+",
        help="regressor evaluation run_data.pkl files",
    )
    parser.add_argument(
        "--root",
        default=DEFAULT_RESULTS_ROOT,
        help="results root searched when --run-data is omitted",
    )
    parser.add_argument(
        "--out-dir",
        help="shared output directory; otherwise save under each rebuild",
    )
    return parser.parse_args(argv)


def discover_run_data(root):
    paths = sorted(
        os.path.join(directory, "run_data.pkl")
        for directory, _, files in os.walk(root)
        if "run_data.pkl" in files
        and os.path.basename(directory).startswith("regressor_test_")
        and os.path.isfile(os.path.join(directory, "summary.json"))
    )
    if not paths:
        raise FileNotFoundError(
            "No regressor evaluation run_data.pkl files found under {}."
            .format(root)
        )
    return paths


def load_run_data(path):
    with open(path, "rb") as file:
        data = pickle.load(file)
    if not isinstance(data, dict):
        raise ValueError("{} must contain a dictionary.".format(path))

    episodes_by_gate = data.get("episodes")
    if not isinstance(episodes_by_gate, dict):
        raise ValueError("{} has no per-gate episodes dictionary.".format(path))
    missing = sorted(set(GATES) - set(episodes_by_gate))
    if missing:
        raise ValueError(
            "{} is missing gate results: {}.".format(path, ", ".join(missing))
        )

    reference_indices = None
    for gate in GATES:
        episodes = episodes_by_gate[gate]
        if not isinstance(episodes, list) or not episodes:
            raise ValueError("{} has no episodes for gate {}.".format(path, gate))
        indices = [int(episode["ep_idx"]) for episode in episodes]
        if len(set(indices)) != len(indices):
            raise ValueError(
                "{} has duplicate episode indices for gate {}."
                .format(path, gate)
            )
        if reference_indices is None:
            reference_indices = indices
        elif indices != reference_indices:
            raise ValueError(
                "{} does not use matching episode indices across gates."
                .format(path)
            )
        for episode in episodes:
            for key in ("outcome", "commanded_dv_m_s", "executed_dv_m_s"):
                if key not in episode:
                    raise ValueError(
                        "{} gate {} episode {} is missing {!r}."
                        .format(path, gate, episode.get("ep_idx"), key)
                    )
            if episode["outcome"] not in OUTCOMES:
                raise ValueError(
                    "{} has unknown outcome {!r}."
                    .format(path, episode["outcome"])
                )
    return data, episodes_by_gate


def _save(fig, out_dir, name):
    save_figure(fig, out_dir, name)
    print("[plot] {}".format(os.path.join(out_dir, name)), flush=True)


def _remove_legacy_figures(out_dir):
    for name in LEGACY_FIGURES:
        for extension in ("png", "pdf"):
            path = os.path.join(out_dir, "{}.{}".format(name, extension))
            if os.path.isfile(path):
                os.remove(path)


def _episode_array(episode, key, dtype=float):
    return np.asarray(episode[key], dtype=dtype)


def _radius(episode):
    trajectory = _episode_array(episode, "trajectory")
    if trajectory.ndim != 2 or trajectory.shape[1] < 3 or not len(trajectory):
        raise ValueError("Episode trajectory must have shape (n, >=3).")
    return np.linalg.norm(trajectory[:, :3], axis=1)


def _has_trajectories(episodes_by_gate):
    return all(
        all("trajectory" in episode and "times" in episode
            for episode in episodes_by_gate[gate])
        for gate in GATES
    )


def _plot_asteroid(ax):
    axes = ASTEROID_AXES_M / 1000.0
    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 24)
    x = axes[0] * np.outer(np.cos(u), np.sin(v))
    y = axes[1] * np.outer(np.sin(u), np.sin(v))
    z = axes[2] * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(
        x, y, z, color="#b5651d", alpha=0.35,
        linewidth=0.15, edgecolor="#4a4a4a",
    )


def _style_3d(ax):
    ax.set_xlabel("X [km]")
    ax.set_ylabel("Y [km]")
    ax.set_zlabel("Z [km]")
    ax.set_xlim(-40, 40)
    ax.set_ylim(-40, 40)
    ax.set_zlim(-40, 40)


def _plot_outcomes(episodes_by_gate, out_dir):
    set_paper_style()
    counts = [
        [
            sum(episode["outcome"] == outcome
                for episode in episodes_by_gate[gate])
            for outcome in OUTCOMES
        ]
        for gate in GATES
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    x = np.arange(len(OUTCOMES))
    width = 0.8 / len(GATES)
    for index, gate in enumerate(GATES):
        bars = ax.bar(
            x + (index - (len(GATES) - 1) / 2) * width,
            counts[index],
            width,
            label=GATE_LABELS[gate],
            color=GATE_COLORS[gate],
        )
        n_episodes = len(episodes_by_gate[gate])
        for bar, count in zip(bars, counts[index]):
            if count:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    count,
                    "{}\n{:.1f}%".format(count, 100 * count / n_episodes),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
    ax.set_xticks(x, OUTCOMES)
    ax.set_ylabel("episodes")
    ax.set_title("Test outcomes")
    ax.legend()
    _save(fig, out_dir, "01_outcomes.png")

    fig, axes = plt.subplots(
        1, len(GATES), figsize=(4.8 * len(GATES), 4.8), squeeze=False,
        constrained_layout=True,
    )
    for ax, gate in zip(axes[0], GATES):
        values = [
            sum(episode["outcome"] == outcome
                for episode in episodes_by_gate[gate])
            for outcome in OUTCOMES
        ]
        present = [
            (outcome, value) for outcome, value in zip(OUTCOMES, values)
            if value
        ]
        ax.pie(
            [value for _, value in present],
            labels=[outcome for outcome, _ in present],
            colors=[OUTCOME_COLORS[outcome] for outcome, _ in present],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 1.2},
        )
        ax.set_title(GATE_LABELS[gate])
    _save(fig, out_dir, "02_outcome_pies.png")


def _plot_delta_v(episodes_by_gate, out_dir):
    set_paper_style()
    series = [
        [float(episode["commanded_dv_m_s"])
         for episode in episodes_by_gate[gate]]
        for gate in GATES
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    violin = ax.violinplot(series, showmedians=True, showextrema=False)
    for body, gate in zip(violin["bodies"], GATES):
        body.set_facecolor(GATE_COLORS[gate])
        body.set_alpha(0.55)
    ax.set_xticks(np.arange(1, len(GATES) + 1),
                  [GATE_LABELS[gate] for gate in GATES])
    ax.set_ylabel("commanded total $\\Delta v$ per episode [m/s]")
    ax.set_title("Delta-v distribution")
    _save(fig, out_dir, "03_dv_distribution.png")

    executed = [
        [float(episode["executed_dv_m_s"])
         for episode in episodes_by_gate[gate]]
        for gate in GATES
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    violin = ax.violinplot(executed, showmedians=True, showextrema=False)
    for body, gate in zip(violin["bodies"], GATES):
        body.set_facecolor(GATE_COLORS[gate])
        body.set_alpha(0.55)
    ax.set_xticks(np.arange(1, len(GATES) + 1),
                  [GATE_LABELS[gate] for gate in GATES])
    ax.set_ylabel("executed total $\\Delta v$ per episode [m/s]")
    ax.set_title("Executed delta-v distribution")
    _save(fig, out_dir, "03_executed_dv_distribution.png")

    fig, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
    for gate in GATES:
        acted = [int(episode["steps_acted"])
                 for episode in episodes_by_gate[gate]]
        bins = min(30, max(1, len(set(acted))))
        ax.hist(
            acted, bins=bins, alpha=0.42, color=GATE_COLORS[gate],
            edgecolor="white", label=GATE_LABELS[gate],
        )
    ax.set_xlabel("steps with an applied action")
    ax.set_ylabel("episodes")
    ax.set_title("Regressor action activations")
    ax.legend()
    _save(fig, out_dir, "04_activations.png")


def _sample_indices(episodes):
    return np.linspace(
        0, len(episodes) - 1, min(MAX_TRAJECTORIES, len(episodes)), dtype=int
    )


def _plot_trajectories(episodes_by_gate, out_dir):
    if not _has_trajectories(episodes_by_gate):
        print("[skip] trajectory figures: saved evaluations have no trajectories")
        return

    indices = _sample_indices(episodes_by_gate[GATES[0]])
    fig = plt.figure(figsize=(14, 11))
    for panel, gate in enumerate(GATES, 1):
        ax = fig.add_subplot(2, 2, panel, projection="3d")
        _plot_asteroid(ax)
        for index in indices:
            episode = episodes_by_gate[gate][index]
            trajectory = _episode_array(episode, "trajectory")[:, :3] / 1000.0
            color = OUTCOME_COLORS.get(episode["outcome"], PALETTE["grey"])
            ax.plot(*trajectory.T, color=color, alpha=0.28, linewidth=0.8)
        _style_3d(ax)
        ax.set_title("{} trajectories".format(GATE_LABELS[gate]))
    _save(fig, out_dir, "05_regressor_trajectories_3d.png")

    comparisons = GATES[1:]
    fig = plt.figure(figsize=(15, 5))
    for panel, gate in enumerate(comparisons, 1):
        ax = fig.add_subplot(1, 3, panel, projection="3d")
        _plot_asteroid(ax)
        for index in indices:
            baseline = episodes_by_gate["hard_f1"][index]
            candidate = episodes_by_gate[gate][index]
            for episode, linestyle in ((baseline, "-"), (candidate, "--")):
                trajectory = (
                    _episode_array(episode, "trajectory")[:, :3] / 1000.0
                )
                color = OUTCOME_COLORS.get(
                    episode["outcome"], PALETTE["grey"]
                )
                ax.plot(
                    *trajectory.T, color=color, linestyle=linestyle,
                    alpha=0.24, linewidth=0.65,
                )
        _style_3d(ax)
        ax.set_title("Hard F1 vs {}".format(GATE_LABELS[gate]))
    fig.legend(
        handles=[
            Line2D([0], [0], color=PALETTE["black"], label="Hard F1"),
            Line2D([0], [0], color=PALETTE["black"], linestyle="--",
                   label="Other gate"),
        ],
        loc="upper center",
        ncol=2,
    )
    _save(fig, out_dir, "06_paired_trajectories_3d.png")

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9), squeeze=False, constrained_layout=True,
    )
    for ax, gate in zip(axes.flat, GATES):
        for episode in episodes_by_gate[gate]:
            times = _episode_array(episode, "times") / 3600.0
            radius = _radius(episode) / 1000.0
            n = min(len(times), len(radius))
            if n:
                ax.plot(
                    times[:n], radius[:n],
                    color=OUTCOME_COLORS.get(
                        episode["outcome"], PALETTE["grey"]
                    ),
                    alpha=0.12,
                    linewidth=0.65,
                )
        ax.axhline(SHELL_MIN / 1000.0, color=PALETTE["red"], linestyle="--")
        ax.axhline(SHELL_MAX / 1000.0, color=PALETTE["red"], linestyle="--")
        ax.set(
            xlabel="simulation time [h]",
            ylabel="orbital radius [km]",
            title=GATE_LABELS[gate],
            xlim=(0, TF_S / 3600.0),
        )
    fig.suptitle("Regressor orbital radius histories")
    _save(fig, out_dir, "07_radius_vs_time.png")

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for gate in GATES:
        rows = episodes_by_gate[gate]
        width = max(len(_radius(episode)) for episode in rows)
        values = np.full((len(rows), width), np.nan)
        times = np.full((len(rows), width), np.nan)
        for index, episode in enumerate(rows):
            radius = _radius(episode) / 1000.0
            episode_times = (
                _episode_array(episode, "times")[:len(radius)] / 3600.0
            )
            values[index, :len(radius)] = radius
            times[index, :len(episode_times)] = episode_times
        valid = np.isfinite(values).any(axis=0)
        low, median, high = np.nanpercentile(
            values[:, valid], [10, 50, 90], axis=0
        )
        median_time = np.nanmedian(times[:, valid], axis=0)
        ax.fill_between(
            median_time, low, high, color=GATE_COLORS[gate], alpha=0.14
        )
        ax.plot(
            median_time, median, color=GATE_COLORS[gate],
            label=GATE_LABELS[gate],
        )
    ax.axhline(SHELL_MIN / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.axhline(SHELL_MAX / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.set(
        xlabel="simulation time [h]",
        ylabel="orbital radius [km]",
        title="Radius median and 10th-90th percentile",
    )
    ax.legend()
    _save(fig, out_dir, "08_radius_envelopes.png")

    initial = np.asarray([
        _episode_array(episode, "trajectory")[0, :3]
        for episode in episodes_by_gate["hard_f1"]
    ]) / 1000.0
    fig = plt.figure(figsize=(7, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    _plot_asteroid(ax)
    for outcome in OUTCOMES:
        mask = np.asarray([
            episode["outcome"] == outcome
            for episode in episodes_by_gate["hard_f1"]
        ])
        if mask.any():
            ax.scatter(
                *initial[mask].T, color=OUTCOME_COLORS[outcome],
                s=14, alpha=0.65, label=outcome,
            )
    _style_3d(ax)
    ax.set_title("Initial states by Hard F1 outcome")
    ax.legend()
    _save(fig, out_dir, "09_initial_cloud.png")

    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for gate in GATES:
        final_radius = [
            _radius(episode)[-1] / 1000.0
            for episode in episodes_by_gate[gate]
        ]
        ax.hist(
            final_radius, bins=40, alpha=0.42, color=GATE_COLORS[gate],
            edgecolor="white", label=GATE_LABELS[gate],
        )
    ax.axvspan(SHELL_MIN / 1000.0, SHELL_MAX / 1000.0,
               color=PALETTE["green"], alpha=0.1)
    ax.axvline(SHELL_MIN / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.axvline(SHELL_MAX / 1000.0, color=PALETTE["red"], linestyle="--")
    ax.set(
        xlabel="final orbital radius [km]",
        ylabel="episodes",
        title="Final orbital radius",
    )
    ax.legend()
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
    for episode in episodes_by_gate["hard_f1"]:
        trajectory = _episode_array(episode, "trajectory")[:, :2] / 1000.0
        ax.plot(
            trajectory[:, 0], trajectory[:, 1],
            color=OUTCOME_COLORS.get(episode["outcome"], PALETTE["grey"]),
            alpha=0.25, linewidth=0.7,
        )
    ax.set(
        xlim=(-40, 40), ylim=(-40, 40), xlabel="X [km]", ylabel="Y [km]",
        title="Hard F1 top view (XY)",
    )
    ax.set_aspect("equal", adjustable="box")
    _save(fig, out_dir, "18_topview_regressor.png")

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 10), squeeze=False, constrained_layout=True,
    )
    for ax, gate in zip(axes.flat, GATES):
        counts = {outcome: 0 for outcome in OUTCOMES}
        for episode in sorted(
            episodes_by_gate[gate],
            key=lambda row: OUTCOMES.index(row["outcome"]),
        ):
            outcome = episode["outcome"]
            counts[outcome] += 1
            trajectory = (
                _episode_array(episode, "trajectory")[:, :2] / 1000.0
            )
            alpha = {
                "success": 0.14,
                "partial": 0.45,
                "escape": 0.14,
                "collision": 0.85,
            }.get(outcome, 0.14)
            ax.plot(
                trajectory[:, 0], trajectory[:, 1],
                color=OUTCOME_COLORS.get(outcome, PALETTE["grey"]),
                alpha=alpha, linewidth=0.5, zorder=2,
            )
        ax.add_patch(plt.Circle((0, 0), SHELL_MAX / 1000.0,
                                color="0.85", zorder=0))
        ax.add_patch(plt.Circle((0, 0), SHELL_MIN / 1000.0,
                                color="white", zorder=0))
        ax.set(
            xlim=(-40, 40), ylim=(-40, 40), xlabel="X [km]", ylabel="Y [km]",
            title="{} top view — {} trajectories".format(
                GATE_LABELS[gate], len(episodes_by_gate[gate])
            ),
        )
        ax.set_aspect("equal", adjustable="box")
        handles = [
            Line2D(
                [0], [0], color=OUTCOME_COLORS[outcome], linewidth=1.5,
                label="{}: {}".format(outcome, counts[outcome]),
            )
            for outcome in OUTCOMES if counts[outcome]
        ]
        ax.legend(handles=handles, loc="upper right", fontsize=7)
    _save(fig, out_dir, "19_topview_gate_comparison.png")


def _plot_paired_delta_v(episodes_by_gate, out_dir):
    baseline = episodes_by_gate["hard_f1"]
    candidates = GATES[1:]
    fig, axes = plt.subplots(
        1, len(candidates), figsize=(15, 5), squeeze=False,
        constrained_layout=True,
    )
    for ax, gate in zip(axes[0], candidates):
        base_dv = np.asarray([
            float(episode["commanded_dv_m_s"]) for episode in baseline
        ])
        gate_dv = np.asarray([
            float(episode["commanded_dv_m_s"])
            for episode in episodes_by_gate[gate]
        ])
        upper = max(float(base_dv.max()), float(gate_dv.max()), 1e-9) * 1.05
        for outcome in OUTCOMES:
            mask = np.asarray([
                episode["outcome"] == outcome
                for episode in episodes_by_gate[gate]
            ])
            if mask.any():
                ax.scatter(
                    base_dv[mask], gate_dv[mask], s=18, alpha=0.7,
                    color=OUTCOME_COLORS[outcome], label=outcome,
                )
        ax.plot([0, upper], [0, upper], "--", color=PALETTE["grey"])
        ax.set(
            xlim=(0, upper), ylim=(0, upper),
            xlabel="Hard F1 commanded total $\\Delta v$ [m/s]",
            ylabel="{} commanded total $\\Delta v$ [m/s]".format(
                GATE_LABELS[gate]
            ),
            title="Paired test scenarios",
        )
        ax.set_aspect("equal", adjustable="box")
        ax.legend(fontsize=8)
    _save(fig, out_dir, "11_paired_dv_scatter.png")

    fig, axes = plt.subplots(
        1, len(candidates), figsize=(15, 4.8), squeeze=False,
        constrained_layout=True,
    )
    for ax, gate in zip(axes[0], candidates):
        candidate_dv = np.asarray([
            float(episode["commanded_dv_m_s"])
            for episode in episodes_by_gate[gate]
        ])
        baseline_dv = np.asarray([
            float(episode["commanded_dv_m_s"]) for episode in baseline
        ])
        savings = baseline_dv - candidate_dv
        ax.hist(
            savings, bins=40, color=GATE_COLORS[gate], edgecolor="white"
        )
        ax.axvline(0, color=PALETTE["black"], linewidth=1)
        ax.axvline(
            savings.mean(), color=PALETTE["red"], linestyle="--",
            label="mean = {:+.4f} m/s; lower in {:.1f}%".format(
                savings.mean(), 100 * np.mean(savings > 0)
            ),
        )
        ax.set(
            xlabel="Hard F1 $\\Delta v$ - {} $\\Delta v$ [m/s]".format(
                GATE_LABELS[gate]
            ),
            ylabel="paired episodes",
            title="Paired delta-v savings",
        )
        ax.legend(fontsize=8)
    _save(fig, out_dir, "12_dv_savings.png")


def _plot_delta_v_summaries(episodes_by_gate, out_dir, interval_s):
    set_paper_style()
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for gate in GATES:
        values = np.sort([
            float(episode["commanded_dv_m_s"])
            for episode in episodes_by_gate[gate]
        ])
        fraction = np.arange(1, len(values) + 1) / len(values)
        ax.step(
            values, fraction, where="post", color=GATE_COLORS[gate],
            label=GATE_LABELS[gate],
        )
    ax.set(
        xlabel="commanded total $\\Delta v$ per episode [m/s]",
        ylabel="cumulative fraction",
        ylim=(0, 1),
        title="Delta-v cumulative distribution",
    )
    ax.legend()
    _save(fig, out_dir, "13_dv_cdf.png")

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8), squeeze=False, constrained_layout=True,
    )
    for ax, gate in zip(axes.flat, GATES):
        present = [
            outcome for outcome in OUTCOMES
            if any(
                episode["outcome"] == outcome
                for episode in episodes_by_gate[gate]
            )
        ]
        values = [
            [
                float(episode["commanded_dv_m_s"])
                for episode in episodes_by_gate[gate]
                if episode["outcome"] == outcome
            ]
            for outcome in present
        ]
        boxes = ax.boxplot(values, patch_artist=True, showmeans=True)
        for box, outcome in zip(boxes["boxes"], present):
            box.set_facecolor(OUTCOME_COLORS[outcome])
            box.set_alpha(0.55)
        ax.set_xticks(np.arange(1, len(present) + 1), present)
        ax.set_ylabel("commanded total $\\Delta v$ per episode [m/s]")
        ax.set_title(GATE_LABELS[gate])
    fig.suptitle("Delta-v by outcome")
    _save(fig, out_dir, "14_dv_vs_outcome.png")

    raw_key = "dv_raw_series"
    if all(all(raw_key in episode for episode in episodes_by_gate[gate])
           for gate in GATES):
        raw = [
            [
                float(np.abs(_episode_array(episode, raw_key)).sum())
                for episode in episodes_by_gate[gate]
            ]
            for gate in GATES
        ]
        commanded = [
            [
                float(episode["commanded_dv_m_s"])
                for episode in episodes_by_gate[gate]
            ]
            for gate in GATES
        ]
        fig, axes = plt.subplots(
            1, 2, figsize=(12, 4.8), constrained_layout=True,
        )
        for ax, values, title, ylabel in (
            (
                axes[0], raw, "Raw regressor prediction",
                "sum of absolute raw predictions per episode [m/s]",
            ),
            (
                axes[1], commanded, "Applied gated command",
                "commanded total $\\Delta v$ per episode [m/s]",
            ),
        ):
            violin = ax.violinplot(values, showmedians=True, showextrema=False)
            for body, gate in zip(violin["bodies"], GATES):
                body.set_facecolor(GATE_COLORS[gate])
                body.set_alpha(0.55)
            ax.set_xticks(
                np.arange(1, len(GATES) + 1),
                [GATE_LABELS[gate] for gate in GATES],
            )
            ax.set_ylabel(ylabel)
            ax.set_title(title)
        fig.suptitle("Regressor command components")
        _save(fig, out_dir, "15_dv_breakdown.png")

        fig, axes = plt.subplots(
            1, 2, figsize=(12, 4.8), constrained_layout=True,
        )
        for ax, series_key, title in (
            (axes[0], raw_key, "Raw regressor prediction"),
            (axes[1], "dv_command_series", "Applied gated command"),
        ):
            for gate in GATES:
                curves = []
                for episode in episodes_by_gate[gate]:
                    increments = np.abs(
                        _episode_array(episode, series_key)
                    ).ravel()
                    curves.append(np.concatenate(([0.0], np.cumsum(increments))))
                width = max(map(len, curves))
                values = np.full((len(curves), width), np.nan)
                for index, curve in enumerate(curves):
                    values[index, :len(curve)] = curve
                step_times = np.arange(width) * interval_s / 3600.0
                valid = np.isfinite(values).any(axis=0)
                low, median, high = np.nanpercentile(
                    values[:, valid], [10, 50, 90], axis=0
                )
                ax.fill_between(
                    step_times[valid], low, high,
                    color=GATE_COLORS[gate], alpha=0.12,
                )
                ax.plot(
                    step_times[valid], median, color=GATE_COLORS[gate],
                    label=GATE_LABELS[gate],
                )
            ax.set(
                xlabel="simulation time [h]",
                ylabel="cumulative $\\Delta v$ [m/s]",
                title=title,
            )
            ax.legend(fontsize=8)
        _save(fig, out_dir, "16_cumulative_dv.png")

    if all(
        all("probability_series" in episode for episode in episodes_by_gate[gate])
        for gate in GATES
    ):
        probabilities = [
            np.concatenate([
                _episode_array(episode, "probability_series").ravel()
                for episode in episodes_by_gate[gate]
            ])
            for gate in GATES
        ]
        predictions = [
            np.concatenate([
                _episode_array(episode, raw_key).ravel()
                for episode in episodes_by_gate[gate]
            ])
            for gate in GATES
        ]
        fig, axes = plt.subplots(
            1, 2, figsize=(12, 4.8), constrained_layout=True,
        )
        for ax, values, xlabel, title in (
            (
                axes[0], probabilities, "regressor activation probability",
                "Activation probabilities",
            ),
            (
                axes[1], predictions, "raw regressor $\\Delta v$ [m/s]",
                "Raw regressor predictions",
            ),
        ):
            for gate, series in zip(GATES, values):
                ax.hist(
                    series, bins=60, alpha=0.38, color=GATE_COLORS[gate],
                    edgecolor="white", label=GATE_LABELS[gate],
                )
            ax.axvline(0, color=PALETTE["black"], linewidth=1)
            ax.set(xlabel=xlabel, ylabel="control steps", title=title)
            ax.legend(fontsize=8)
        _save(fig, out_dir, "17_regressor_prediction_distribution.png")


def _plot_compute_time(episodes_by_gate, meta, out_dir):
    set_paper_style()
    compute_arrays = {
        gate: [
            _episode_array(episode, "compute_times")
            for episode in episodes_by_gate[gate]
            if "compute_times" in episode
        ]
        for gate in GATES
    }
    all_times = [
        np.concatenate(rows) for rows in compute_arrays.values() if rows
    ]
    if all_times:
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        for gate in GATES:
            rows = compute_arrays[gate]
            if not rows:
                continue
            values = np.concatenate(rows) * 1000.0
            ax.hist(
                values, bins=50, alpha=0.38, color=GATE_COLORS[gate],
                edgecolor="white", label=GATE_LABELS[gate],
            )
            ax.axvline(
                np.median(values), color=GATE_COLORS[gate], linestyle="--",
                linewidth=1,
            )
        ax.set(
            xlabel="controller compute time per decision [ms]",
            ylabel="control steps",
            title="Regressor controller latency",
        )
        ax.legend()
        _save(fig, out_dir, "20_controller_time_per_step.png")

    totals = {
        gate: np.asarray([
            float(episode.get(
                "ctrl_time_sum",
                _episode_array(episode, "compute_times").sum()
                if "compute_times" in episode else episode["ctrl_time_s"],
            ))
            for episode in episodes_by_gate[gate]
        ])
        for gate in GATES
    }
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for gate in GATES:
        values = totals[gate]
        ax.hist(
            values, bins=40, alpha=0.4, color=GATE_COLORS[gate],
            edgecolor="white", label=GATE_LABELS[gate],
        )
    ax.set(
        xlabel="controller compute time per episode [s]",
        ylabel="episodes",
        title="Controller compute time per episode",
    )
    ax.legend()
    _save(fig, out_dir, "21_controller_time_per_episode.png")

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8), squeeze=False, constrained_layout=True,
    )
    for ax, gate in zip(axes.flat, GATES):
        present = [
            outcome for outcome in OUTCOMES
            if any(
                episode["outcome"] == outcome
                for episode in episodes_by_gate[gate]
            )
        ]
        values = [
            [
                float(episode.get("ctrl_time_sum", episode["ctrl_time_s"]))
                for episode in episodes_by_gate[gate]
                if episode["outcome"] == outcome
            ]
            for outcome in present
        ]
        boxes = ax.boxplot(values, patch_artist=True, showmeans=True)
        for box, outcome in zip(boxes["boxes"], present):
            box.set_facecolor(OUTCOME_COLORS[outcome])
            box.set_alpha(0.55)
        ax.set_xticks(np.arange(1, len(present) + 1), present)
        ax.set_ylabel("controller compute time per episode [s]")
        ax.set_title(GATE_LABELS[gate])
    fig.suptitle("Compute time by outcome")
    _save(fig, out_dir, "22_controller_time_by_outcome.png")

    step_counts = {
        gate: [
            len(_episode_array(episode, "compute_times"))
            for episode in episodes_by_gate[gate]
            if "compute_times" in episode
        ]
        for gate in GATES
    }
    if not any(max(counts, default=0) for counts in step_counts.values()):
        return
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for gate in GATES:
        rows = compute_arrays[gate]
        if not rows:
            continue
        width = max(map(len, rows))
        matrix = np.full((len(rows), width), np.nan)
        for index, values in enumerate(rows):
            matrix[index, :len(values)] = values * 1000.0
        valid = np.isfinite(matrix).any(axis=0)
        low, median, high = np.nanpercentile(
            matrix[:, valid], [10, 50, 90], axis=0
        )
        steps = np.arange(width)[valid]
        ax.fill_between(
            steps, low, high, color=GATE_COLORS[gate], alpha=0.12
        )
        ax.plot(
            steps, median, color=GATE_COLORS[gate],
            label=GATE_LABELS[gate],
        )
    ax.set(
        xlabel="control step",
        ylabel="controller compute time [ms]",
        title="Controller latency by step",
    )
    ax.legend()
    _save(fig, out_dir, "23_controller_time_by_step.png")

    elapsed = meta.get("elapsed_s")
    if elapsed is not None:
        controller_total = sum(float(values.sum()) for values in totals.values())
        fig, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
        ax.bar(
            ["test wall time", "sum of controller calls"],
            [float(elapsed), controller_total],
            color=[PALETTE["grey"], PALETTE["blue"]],
        )
        ax.set(ylabel="seconds", title="Test runtime (all gates)")
        _save(fig, out_dir, "24_test_runtime.png")


def plot_run(path, out_dir, results_root):
    data, episodes_by_gate = load_run_data(path)
    if out_dir is None:
        model_dir = os.path.abspath(data["config"]["regressor_run_dir"])
        rebuild_dir = os.path.dirname(os.path.dirname(model_dir))
        seed = int(data["summary"]["seed"])
        test_name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        output_dir = os.path.join(
            rebuild_dir,
            "plots",
            "regressor",
            "seed_{}".format(seed),
            test_name,
        )
    else:
        run_dir = os.path.relpath(
            os.path.dirname(os.path.abspath(path)),
            os.path.abspath(results_root),
        )
        output_dir = os.path.join(out_dir, run_dir)
    os.makedirs(output_dir, exist_ok=True)

    _remove_legacy_figures(output_dir)
    set_paper_style()
    _plot_outcomes(episodes_by_gate, output_dir)
    _plot_delta_v(episodes_by_gate, output_dir)
    if _has_trajectories(episodes_by_gate):
        _plot_trajectories(episodes_by_gate, output_dir)
        _plot_paired_delta_v(episodes_by_gate, output_dir)
    else:
        print(
            "[skip] trajectory-dependent figures: no saved trajectories",
            flush=True,
        )
    _plot_delta_v_summaries(
        episodes_by_gate,
        output_dir,
        float(data["config"]["control_step_s"]),
    )
    _plot_compute_time(episodes_by_gate, data.get("meta", {}), output_dir)
    print(
        "[done] cadence={} min seed={} episodes={} | plots: {}".format(
            data["summary"]["cadence_min"],
            data["summary"]["seed"],
            len(episodes_by_gate[GATES[0]]),
            os.path.abspath(output_dir),
        ),
        flush=True,
    )


def main(argv=None):
    args = parse_args(argv)
    paths = args.run_data or discover_run_data(args.root)
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        plot_run(path, args.out_dir, args.root)


if __name__ == "__main__":
    main()
