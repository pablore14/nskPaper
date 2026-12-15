#!/usr/bin/env python3
"""Reclassify saved MPC episodes against an explicitly supplied shell."""

import argparse
import csv
import json
import math
import pickle
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


TERMINAL_OUTCOMES = {"collision", "escape"}
OUTCOMES = ("success", "partial", "collision", "escape")


def _final_radius_m(episode):
    if "trajectory" in episode:
        trajectory = episode["trajectory"]
        if len(trajectory) == 0:
            raise ValueError("Episode trajectory is empty.")
        radius = math.sqrt(sum(float(value) ** 2 for value in trajectory[-1][:3]))
    elif "final_state" in episode:
        radius = math.sqrt(sum(float(value) ** 2 for value in episode["final_state"][:3]))
    elif "final_radius_m" in episode:
        radius = float(episode["final_radius_m"])
    else:
        raise ValueError("Episode has no trajectory, final_state, or final_radius_m.")

    if not math.isfinite(radius):
        raise ValueError("Episode final radius is not finite.")
    return radius


def classify_episode(episode, shell_min_m, shell_max_m, fallback_index):
    radius = _final_radius_m(episode)
    previous_outcome = episode.get("outcome")
    if previous_outcome in TERMINAL_OUTCOMES:
        outcome = previous_outcome
    else:
        outcome = (
            "success"
            if shell_min_m <= radius <= shell_max_m
            else "partial"
        )

    return {
        "ep_idx": int(episode.get("ep_idx", fallback_index)),
        "previous_outcome": previous_outcome,
        "outcome": outcome,
        "final_radius_m": radius,
    }


def _shell_label(radius_m):
    value = f"{radius_m / 1000:g}".replace(".", "p")
    return value.replace("-", "m")


def _write_json(path, data):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")
    temporary_path.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reclassify a saved MPC run by its final radius."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="MPC run directory containing run_data.pkl",
    )
    parser.add_argument(
        "--shell-min",
        required=True,
        type=float,
        help="inner evaluation-shell radius in meters",
    )
    parser.add_argument(
        "--shell-max",
        required=True,
        type=float,
        help="outer evaluation-shell radius in meters",
    )
    parser.add_argument(
        "--output-dir",
        help="output directory (default: <run-dir>/test/shell_<min>_<max>)",
    )
    args = parser.parse_args(argv)

    if (
        not math.isfinite(args.shell_min)
        or not math.isfinite(args.shell_max)
        or args.shell_min <= 0
        or args.shell_min >= args.shell_max
    ):
        parser.error("shell bounds must satisfy 0 < shell-min < shell-max")

    run_dir = Path(args.run_dir).expanduser().resolve()
    run_data_path = run_dir / "run_data.pkl"
    with run_data_path.open("rb") as file:
        run_data = pickle.load(file)

    episodes = run_data.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"{run_data_path} contains no saved episodes.")

    classified = [
        classify_episode(episode, args.shell_min, args.shell_max, index)
        for index, episode in enumerate(episodes)
    ]
    indices = [episode["ep_idx"] for episode in classified]
    if len(indices) != len(set(indices)):
        raise ValueError("Saved MPC episodes contain duplicate ep_idx values.")

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        output_dir = (
            run_dir
            / "test"
            / f"shell_{_shell_label(args.shell_min)}_{_shell_label(args.shell_max)}"
        )
    output_dir.mkdir(parents=True, exist_ok=False)

    counts = Counter(episode["outcome"] for episode in classified)
    summary = {
        "n_episodes": len(classified),
        **{outcome: counts[outcome] for outcome in OUTCOMES},
        "success_rate": counts["success"] / len(classified),
        "classification_shell_m": [args.shell_min, args.shell_max],
    }
    source_config = run_data.get("config", {})
    source_shell = (
        source_config.get("constants", {}).get("mpc_shell_bounds_m")
    )
    config = {
        "script": "scripts/classify_mpc.py",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_dir": str(run_dir),
        "source_run_data": str(run_data_path),
        "source_mpc_optimization_shell_m": source_shell,
        "classification_shell_m": [args.shell_min, args.shell_max],
        "criterion": (
            "success iff shell_min <= final_radius_m <= shell_max; "
            "preserve collision/escape outcomes from the source episode"
        ),
        "output_dir": str(output_dir),
        "n_episodes": len(classified),
    }
    _write_json(output_dir / "config.json", config)
    _write_json(output_dir / "summary.json", summary)

    with (output_dir / "episodes.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "ep_idx",
                "previous_outcome",
                "outcome",
                "final_radius_m",
            ),
        )
        writer.writeheader()
        writer.writerows(classified)

    print(f"Classified {len(classified)} episodes against {args.shell_min:g}–"
          f"{args.shell_max:g} m.")
    print(f"Results: {output_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
