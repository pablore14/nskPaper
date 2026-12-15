import argparse
import os
import numpy as np
import multiprocessing as mp
import pickle
import time
from tqdm import tqdm

from src.config import (
    ACTION_INTERVAL_S,
    ACTION_STEPS_PER_EPISODE,
    COLLISION_REWARD,
    DATA_DIR,
    OUT_OF_SHELL_REWARD,
    RMAX_M,
    SHELL_GAMMA,
    SHELL_MAX,
    SHELL_MIN,
    TF_S,
    DV_MAX_REG,
)
from src.optimizers import  integrator3D_casadi
from src.optimizers.optimizersv2 import optimize_safeorbit2
from src.propagators import (integrate3D_dV, make_ellipsoid_event, make_rmax_event)
from src.utils import oe2cartesian


KM2M = 1e3
INTEGRATION_SUBSTEPS = 60


# -------------------------------
# Worker function for one episode
# -------------------------------
def run_episode(oe0, asteroid_dict, optim_dict):
    # Get asteroid physical parameters
    mu = np.sum(asteroid_dict['mascon']['muM'])
    omega = asteroid_dict['omega']

    # Transform to cartesian in inertial frame
    pos0_N, vel0_N = oe2cartesian(oe0, mu)

    # Transform to planetocentric frame
    pos0_P = pos0_N
    vel0_P = vel0_N - np.cross(omega, pos0_P)
    x0 = np.hstack((pos0_P, vel0_P))
    optim_dict['x0'] = x0

    # Extract variables
    tf = optim_dict['tf']
    N = optim_dict['N']

    # Natural-dynamics initial guess evaluated at the OCP time nodes.
    dV_dict = {
        'T': np.linspace(0, tf, N+1),
        'dV': np.zeros((N+1, 3))
    }
    T0, X0, dV0, _, _ = integrate3D_dV(x0,
                                       asteroid_dict,
                                       dV_dict)

    # Initial guess for optimizer
    initguess_dict = {
        'T': T0,
        'X': X0,
        'dV': dV0
    }

    # Create integrator inside worker
    intg = integrator3D_casadi(asteroid_dict,
                               c=optim_dict['c'])

    # Optimize safe orbit
    t0_wall = time.perf_counter()
    results_dict = optimize_safeorbit2(initguess_dict,
                                      optim_dict,
                                      intg)
    t1_wall = time.perf_counter()

    # Final integration with dV
    dV_dict['T'] = results_dict['T']
    dV_dict['dV'] = results_dict['dV']
    # Place event
    event_collision = make_ellipsoid_event(optim_dict['ellip_axes'])
    # event_escape = make_rmax_event(r_max=optim_dict['rmax'])
    event_escape = make_rmax_event(r_max=50 * KM2M)
    events = [event_collision,
              event_escape]
    Tsim, Xsim, _, _, _ = integrate3D_dV(x0,
                                      asteroid_dict,
                                      dV_dict,
                                      N=INTEGRATION_SUBSTEPS,
                                      events=events)
    results_dict['Tsim'] = Tsim
    results_dict['Xsim'] = Xsim
    results_dict['dt_wall'] = t1_wall - t0_wall

    return results_dict


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate OCP trajectories at the shared action cadence."
    )
    parser.add_argument(
        "--input",
        default=os.path.join(DATA_DIR, "test_data_local_same_velocity.pkl"),
        help="pickle containing the source asteroid and initial orbital elements",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            DATA_DIR,
            f"ocp_results_VNBTangential_{ACTION_INTERVAL_S // 60}min.pkl",
        ),
        help="destination pickle for generated OCP trajectories",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="number of source episodes to solve (default: all available)",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"OCP input dataset not found: {args.input}")
    if os.path.exists(args.output):
        raise FileExistsError(
            f"OCP output already exists: {args.output}; choose a new --output path"
        )

    with open(args.input, "rb") as input_file:
        data_dict = pickle.load(input_file)
    if not isinstance(data_dict, dict) or "oe0" not in data_dict:
        raise ValueError(f"{args.input} must contain an 'oe0' array")

    available_episodes = len(data_dict["oe0"])
    n_episodes = (
        available_episodes if args.episodes is None else args.episodes
    )
    if n_episodes > available_episodes:
        raise ValueError(
            f"requested {n_episodes} episodes, but input has "
            f"{available_episodes}"
        )

    asteroid_dict = data_dict["asteroid"]
    mu = np.sum(asteroid_dict["mascon"]["muM"])
    omega = asteroid_dict["omega"]
    r_ad = asteroid_dict["axes"][0]
    v_ad = np.sqrt(mu / r_ad)
    t_ad = r_ad / v_ad
    c = (t_ad, r_ad, v_ad)

    optim_dict = {
        "tf": TF_S,
        "N": ACTION_STEPS_PER_EPISODE,
        "action_interval_s": ACTION_INTERVAL_S,
        "dvmax": DV_MAX_REG * np.array([1, 0, 0]),
        "rmin": SHELL_MIN,
        "rmax": RMAX_M,
        "ellip_axes": asteroid_dict["axes"],
        "c": c,
        "shell": {
            "bounds": (SHELL_MIN / r_ad, SHELL_MAX / r_ad),
            "gam": SHELL_GAMMA,
        },
        "H": COLLISION_REWARD,
        "G": OUT_OF_SHELL_REWARD,
        "omega": omega,
    }

    tasks = [
        (data_dict["oe0"][i], asteroid_dict, optim_dict)
        for i in range(n_episodes)
    ]
    print(
        f"[ocp] episodes={n_episodes} workers={args.workers} "
        f"action_interval_s={ACTION_INTERVAL_S} "
        f"steps={ACTION_STEPS_PER_EPISODE}",
        flush=True,
    )
    with mp.Pool(processes=args.workers) as pool:
        results = list(tqdm(
            pool.starmap(run_episode, tasks),
            total=n_episodes,
            desc="Simulating OCP episodes",
        ))

    output_dict = {
        "initial_dict": data_dict,
        "optim_dict": optim_dict,
        "results_dict": results,
    }
    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "xb") as output_file:
        pickle.dump(output_dict, output_file)
    print(f"[done] saved {len(results)} episodes to {args.output}", flush=True)


if __name__ == "__main__":
    main()
