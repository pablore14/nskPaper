"""Catastrophe monitors and recovery controllers for policy rollouts."""

import copy
import random
import time

import casadi as ca
import numpy as np
import torch

from src.config import MASS_VARIATION, R_REF
from src.optimizers.integrator_casadi import integrator3D_casadi
from src.optimizers.xyz2vnb import xyz2vnb
from src.propagators.events import make_ellipsoid_event, make_rmax_event
from src.propagators.integrator_scipy import integrate3D_scipy
from src.regressor.data_preparation.state_scaling import adimensionalize_state
from src.utils.frames import vnb_to_planetary
from src.utils.rollout import DV_OFF_THRESHOLD, control_dt


class SafetyFilterPolicy:
    """Legacy nominal shell-exit filter. Kept for unchanged reference runs."""

    def __init__(self, policy, mpc, asteroid_dict, optim_dict,
                 shell_margin_m=0.0):
        self.policy = policy
        self.mpc = mpc
        self.asteroid_dict = asteroid_dict
        self.optim_dict = optim_dict
        self.shell_min_m, self.shell_max_m = optim_dict["shell"]["bounds"]
        if shell_margin_m < 0:
            raise ValueError("shell_margin_m must be non-negative.")
        if 2 * shell_margin_m >= self.shell_max_m - self.shell_min_m:
            raise ValueError("shell_margin_m leaves no valid shell.")
        self.shell_min_m += shell_margin_m
        self.shell_max_m -= shell_margin_m

    def _nominal_shell_exit(self, state, dv_cmd):
        """Check the whole control interval using the shared SciPy propagator."""
        state = np.asarray(state, dtype=np.float64).reshape(6)
        radius = float(np.linalg.norm(state[:3]))
        if not self.shell_min_m <= radius <= self.shell_max_m:
            return True

        dv_planet = vnb_to_planetary(
            state[:3], state[3:6], self.asteroid_dict["omega"]
        ) @ np.array([float(dv_cmd), 0.0, 0.0])
        post_impulse = state.copy()
        post_impulse[3:6] += dv_planet

        t_ad, r_ad, v_ad = self.optim_dict["c"]
        x_ad = np.concatenate(
            (post_impulse[:3] / r_ad, post_impulse[3:6] / v_ad)
        )
        lower_event = _make_radius_event(
            (self.shell_min_m / r_ad) ** 2, direction=-1
        )
        upper_event = _make_radius_event(
            (self.shell_max_m / r_ad) ** 2, direction=1
        )
        axes_ad = np.asarray(self.optim_dict["ellip_axes"], dtype=np.float64) / r_ad
        events = [
            make_ellipsoid_event(axes_ad),
            lower_event,
            upper_event,
        ]
        _, _, event_flags, _, _ = integrate3D_scipy(
            x_ad,
            control_dt(self.optim_dict) / t_ad,
            self.asteroid_dict,
            c=self.optim_dict["c"],
            N=1,
            events=events,
        )
        return any(event_flags)

    def __call__(self, step, state):
        proposed, info = self.policy(step, state)
        proposed = float(proposed)
        info = dict(info)
        predicted_exit = self._nominal_shell_exit(state, proposed)

        if not predicted_exit:
            self.mpc.reset()
            applied = proposed
            mpc_status = "not_run"
            recovery_plan = False
            fallback = None
        else:
            self.mpc.reset()
            self.mpc.current_step = step
            candidate = float(np.asarray(self.mpc.solve(state)).reshape(3)[0])
            mpc_status = self.mpc.last_info.get("status", "unknown")
            starts_outside_shell = not (
                self.shell_min_m
                <= float(np.linalg.norm(np.asarray(state)[:3]))
                <= self.shell_max_m
            )
            candidate_exits_shell = self._nominal_shell_exit(state, candidate)
            recovery_plan = (
                starts_outside_shell
                and str(mpc_status).startswith("success")
            )
            solver_succeeded = str(mpc_status).startswith("success")
            if not solver_succeeded:
                applied = 0.0
                fallback = "mpc_failed_zero"
                if self._nominal_shell_exit(state, applied):
                    fallback = "mpc_failed_zero_unsafe"
            elif candidate_exits_shell and not recovery_plan:
                applied = 0.0
                fallback = "zero"
                if self._nominal_shell_exit(state, applied):
                    fallback = "zero_unsafe"
            else:
                applied = candidate
                fallback = None

        info.update({
            "dv_sac_m_s": proposed,
            "dv_filter_m_s": applied - proposed,
            "dv_total_m_s": applied,
            "safety_filter_triggered": predicted_exit,
            "safety_filter_predicted_shell_exit": predicted_exit,
            "safety_filter_mpc_status": mpc_status,
            "safety_filter_mpc_recovery_plan": recovery_plan,
            "safety_filter_mpc_failed": (
                predicted_exit and not str(mpc_status).startswith("success")
            ),
            "safety_filter_fallback": fallback,
            "safety_filter_solver_status_raw": self.mpc.last_info.get(
                "solver_status_raw"
            ),
            "safety_filter_unsafe": bool(
                predicted_exit and fallback is not None
                and str(fallback).endswith("_unsafe")
            ),
            "safety_filter_recovery_mode": bool(predicted_exit),
            "safety_filter_predict_time_s": 0.0,
            "safety_filter_rollout_time_s": 0.0,
            "safety_filter_mpc_solve_time_s": float(
                self.mpc.last_info.get("t_final_solve") or 0.0
            ),
        })
        return applied, info

    def record_transition(self, *args):
        self.policy.record_transition(*args)


def _make_radius_event(radius_squared, direction):
    def radius_event(_time, state):
        return np.dot(state[:3], state[:3]) - radius_squared

    radius_event.terminal = True
    radius_event.direction = direction
    return radius_event


def build_mass_ensemble(nominal_asteroid, mass_variation=MASS_VARIATION):
    """Return nominal and scenario-extreme mascon models without mutating input."""
    if not 0.0 <= mass_variation < 1.0:
        raise ValueError("mass_variation must be in [0, 1).")

    nominal = copy.deepcopy(nominal_asteroid)
    masses = np.asarray(nominal["mascon"]["muM"], dtype=np.float64)
    total_mu = float(masses.sum())
    nominal_fraction = float(masses[0] / total_mu)
    models = [nominal]
    for perturbation in (-mass_variation, mass_variation):
        fraction_1 = nominal_fraction * (1.0 + perturbation)
        if not 0.0 < fraction_1 < 1.0:
            raise ValueError(
                "mass_variation produces an invalid first-mascon fraction."
            )
        fraction_2 = 1.0 - fraction_1
        model = copy.deepcopy(nominal_asteroid)
        model["mascon"]["muM"] = total_mu * np.array(
            [fraction_1, fraction_2], dtype=np.float64
        )
        positions = np.asarray(
            nominal_asteroid["mascon"]["xyzM"], dtype=np.float64
        ).copy()
        separation = positions[0, 0] - positions[1, 0]
        positions[0, 0] = fraction_2 * separation
        positions[1, 0] = -fraction_1 * separation
        model["mascon"]["xyzM"] = positions
        model["xyzM"] = positions.copy()
        models.append(model)
    return models


class SACActionPredictor:
    """Evaluate deterministic SAC actions without changing policy or RNG state."""

    def __init__(self, model, base_policy, classifier_threshold, optim_dict):
        self.model = model
        self.base_policy = base_policy
        self.classifier_threshold = classifier_threshold
        _, self.r_ad, self.v_ad = optim_dict["c"]
        self.dvmax_residual = float(optim_dict["dvmax_SAC"])
        self.device = next(base_policy.parameters()).device

    def predict_action(self, step, state, cumulative_dv_ad):
        numpy_rng_state = np.random.get_state()
        python_rng_state = random.getstate()
        torch_devices = (
            [
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            ]
            if self.device.type == "cuda" else []
        )
        try:
            with torch.random.fork_rng(devices=torch_devices):
                return self._predict_action(step, state, cumulative_dv_ad)
        finally:
            np.random.set_state(numpy_rng_state)
            random.setstate(python_rng_state)

    def _predict_action(self, step, state, cumulative_dv_ad):
        state = np.asarray(state, dtype=np.float64).reshape(6)
        state_ad = np.concatenate(
            (state[:3] / self.r_ad, state[3:6] / self.v_ad)
        )
        features = adimensionalize_state(state[None, :], [step])
        inputs = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits, base_dv = self.base_policy(inputs)
            active = torch.sigmoid(logits) > self.classifier_threshold
            base_dv_m_s = float(torch.where(active, base_dv, 0.0).item())
        observation = np.concatenate(
            (
                state_ad,
                [cumulative_dv_ad, base_dv_m_s / self.v_ad],
            )
        ).astype(np.float32)
        action, _ = self.model.predict(observation, deterministic=True)
        action = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        residual_dv_m_s = action * self.dvmax_residual
        return base_dv_m_s + residual_dv_m_s


class RecoveryMPC:
    """Short-horizon MPC with either shell-return or centering objective."""

    def __init__(self, asteroid_dict, optim_dict, horizon_steps=4,
                 collision_margin_m=100.0, fuel_weight=1e-3,
                 target="center"):
        if horizon_steps < 1:
            raise ValueError("horizon_steps must be positive.")
        if target not in ("center", "shell"):
            raise ValueError("target must be 'center' or 'shell'.")
        if collision_margin_m < 0:
            raise ValueError("collision_margin_m must be non-negative.")
        if fuel_weight < 0:
            raise ValueError("fuel_weight must be non-negative.")
        self.asteroid_dict = copy.deepcopy(asteroid_dict)
        self.optim_dict = optim_dict
        self.horizon_steps = horizon_steps
        self.target = target
        self.collision_margin_m = float(collision_margin_m)
        self.fuel_weight = float(fuel_weight)
        self.dv_max_m_s = float(np.max(np.abs(optim_dict["dvmax_MPC"])))
        self.shell_min_m, self.shell_max_m = optim_dict["shell"]["bounds"]
        self.escape_radius_m = float(optim_dict["rmax"])
        self.last_info = {}
        self._build_problem()

    def _build_problem(self):
        self.t_ad, self.r_ad, self.v_ad = self.optim_dict["c"]
        dt_ad = control_dt(self.optim_dict) / self.t_ad
        omega_ad = np.asarray(self.asteroid_dict["omega"]) * self.t_ad
        axes_ad = (
            np.asarray(self.optim_dict["ellip_axes"], dtype=np.float64)
            + self.collision_margin_m
        ) / self.r_ad
        collision_substeps = 8
        intg = integrator3D_casadi(
            self.asteroid_dict, c=self.optim_dict["c"]
        )

        x0 = ca.MX.sym("recovery_x0", 6)
        states = ca.MX.sym("recovery_states", 6, self.horizon_steps)
        controls = ca.MX.sym("recovery_controls", self.horizon_steps)
        constraints = []
        lower_constraints = []
        upper_constraints = []
        objective = 0
        previous = x0
        for index in range(self.horizon_steps):
            impulse = ca.vertcat(
                controls[index] / self.v_ad, 0.0, 0.0
            )
            impulse_xyz = xyz2vnb(previous, impulse, omega_ad)
            state_after_impulse = ca.vertcat(
                previous[:3], previous[3:6] + impulse_xyz
            )
            substep_state = state_after_impulse
            for _ in range(collision_substeps):
                substep_state = intg(
                    x0=substep_state, p=dt_ad / collision_substeps
                )["xf"]
                ellipsoid_q = ca.sum1((substep_state[:3] / axes_ad) ** 2)
                constraints.append(ellipsoid_q)
                lower_constraints.append(1.0)
                upper_constraints.append(ca.inf)
                radius_squared = ca.sumsqr(substep_state[:3])
                constraints.append(radius_squared)
                lower_constraints.append(0.0)
                upper_constraints.append(
                    (self.escape_radius_m / self.r_ad) ** 2
                )
            state_k = states[:, index]
            constraints.extend([state_k - substep_state])
            lower_constraints.extend([0.0] * 6)
            upper_constraints.extend([0.0] * 6)

            radius_ad = ca.norm_2(state_k[:3])
            horizon_weight = float(index + 1)
            radius_m = radius_ad * self.r_ad
            if self.target == "shell":
                shell_center_m = (
                    self.shell_min_m + self.shell_max_m
                ) / 2.0
                radius_error = (radius_m - shell_center_m) / R_REF
                objective += horizon_weight * radius_error**2
            else:
                radius_error = (radius_m - R_REF) / R_REF
                radial_velocity = (
                    ca.dot(state_k[:3], state_k[3:6])
                    / (radius_ad + 1e-12)
                )
                objective += horizon_weight * (
                    radius_error**2 + radial_velocity**2
                )
            objective += (
                self.fuel_weight * ca.fabs(controls[index])
                / max(self.dv_max_m_s, 1e-12)
            )
            previous = state_k

        decision = ca.vertcat(
            ca.reshape(states, 6 * self.horizon_steps, 1), controls
        )
        parameters = x0
        problem = {
            "f": objective,
            "x": decision,
            "p": parameters,
            "g": ca.vertcat(*constraints),
        }
        self._solver = ca.nlpsol(
            "safety_recovery_mpc", "ipopt", problem,
            {
                "ipopt.print_level": 0,
                "ipopt.max_iter": 150,
                "print_time": False,
            },
        )
        self._lower_constraints = np.asarray(lower_constraints, dtype=np.float64)
        self._upper_constraints = np.asarray(
            upper_constraints, dtype=np.float64
        )
    def solve(self, state, nominal_rollout):
        """Solve from a nominal SAC rollout used as the primal initial guess."""
        started = time.perf_counter()
        state = np.asarray(state, dtype=np.float64).reshape(6)

        x0_ad = np.concatenate(
            (state[:3] / self.r_ad, state[3:6] / self.v_ad)
        )
        guess_states = np.asarray(
            nominal_rollout["states"][1:self.horizon_steps + 1],
            dtype=np.float64,
        )
        if not len(guess_states):
            guess_states = np.repeat(
                np.asarray(nominal_rollout["states"][:1], dtype=np.float64),
                self.horizon_steps,
                axis=0,
            )
        if len(guess_states) < self.horizon_steps:
            guess_states = np.vstack(
                (
                    guess_states,
                    np.repeat(
                        guess_states[-1:],
                        self.horizon_steps - len(guess_states),
                        axis=0,
                    ),
                )
            )
        guess_states_ad = np.vstack(
            (
                guess_states[:, :3].T / self.r_ad,
                guess_states[:, 3:6].T / self.v_ad,
            )
        )
        guess_controls = np.asarray(
            nominal_rollout["controls"][:self.horizon_steps],
            dtype=np.float64,
        )
        if len(guess_controls) < self.horizon_steps:
            guess_controls = np.pad(
                guess_controls,
                (0, self.horizon_steps - len(guess_controls)),
            )
        guess_controls = np.clip(
            guess_controls, -self.dv_max_m_s, self.dv_max_m_s
        )
        initial = np.concatenate(
            (guess_states_ad.reshape(-1, order="F"), guess_controls)
        )
        dv_limit = self.dv_max_m_s
        lower = np.concatenate(
            (
                np.full(6 * self.horizon_steps, -np.inf),
                np.full(self.horizon_steps, -dv_limit),
            )
        )
        upper = np.concatenate(
            (
                np.full(6 * self.horizon_steps, np.inf),
                np.full(self.horizon_steps, dv_limit),
            )
        )
        try:
            solution = self._solver(
                x0=initial,
                p=x0_ad,
                lbx=lower,
                ubx=upper,
                lbg=self._lower_constraints,
                ubg=self._upper_constraints,
            )
            raw_status = str(self._solver.stats().get("return_status", "unknown"))
            succeeded = bool(self._solver.stats().get("success", False))
            controls = np.asarray(solution["x"].full()).reshape(-1)[
                6 * self.horizon_steps:
            ]
            if not np.all(np.isfinite(controls)):
                succeeded = False
                raw_status = "NonFiniteSolution"
            command = float(controls[0]) if succeeded else 0.0
        except RuntimeError as exc:
            raw_status = "RuntimeError: {}".format(exc)
            succeeded = False
            command = 0.0
        elapsed = time.perf_counter() - started
        self.last_info = {
            "status": "success" if succeeded else "fail",
            "solver_status_raw": raw_status,
            "solve_time_s": elapsed,
        }
        return command


class ShellRecoveryMPC(RecoveryMPC):
    """One-step recovery MPC that centers the radius within the shell."""

    def __init__(self, asteroid_dict, optim_dict, horizon_steps=1,
                 collision_margin_m=100.0, fuel_weight=1e-3):
        if horizon_steps != 1:
            raise ValueError("ShellRecoveryMPC uses exactly one control step.")
        super().__init__(
            asteroid_dict,
            optim_dict,
            horizon_steps=horizon_steps,
            collision_margin_m=collision_margin_m,
            fuel_weight=fuel_weight,
            target="shell",
        )

    def solve(self, state):
        """Use a zero-control nominal trajectory as the MPC initial guess."""
        state = np.asarray(state, dtype=np.float64).reshape(6)
        t_ad, r_ad, v_ad = self.optim_dict["c"]
        dt_ad = control_dt(self.optim_dict) / t_ad
        x_ad = np.concatenate((state[:3] / r_ad, state[3:6] / v_ad))
        states = [state.copy()]
        for _ in range(self.horizon_steps):
            _, propagated, flags, _, event_state = integrate3D_scipy(
                x_ad,
                dt_ad,
                self.asteroid_dict,
                c=self.optim_dict["c"],
                N=1,
                events=[
                    make_ellipsoid_event(
                        (
                            np.asarray(self.optim_dict["ellip_axes"])
                            + self.collision_margin_m
                        ) / r_ad
                    ),
                    make_rmax_event(self.escape_radius_m / r_ad),
                ],
            )
            next_ad = (
                event_state if event_state is not None
                else propagated[-1]
            )
            x_ad = np.asarray(next_ad, dtype=np.float64).copy()
            states.append(np.concatenate(
                (x_ad[:3] * r_ad, x_ad[3:6] * v_ad)
            ))
            if any(flags):
                states.extend(
                    [states[-1].copy()]
                    * (self.horizon_steps + 1 - len(states))
                )
                break
        nominal_rollout = {
            "states": np.asarray(states, dtype=np.float64),
            "controls": np.zeros(self.horizon_steps, dtype=np.float64),
        }
        return super().solve(state, nominal_rollout)


def _predict_shell_exit(state, dv_cmd, asteroid_dict, optim_dict,
                        shell_bounds, shell_margin_m=0.0,
                        collision_margin_m=0.0):
    """Predict a single control interval and report shell and fatal events."""
    state = np.asarray(state, dtype=np.float64).reshape(6)
    shell_min_m, shell_max_m = shell_bounds
    shell_min_m += shell_margin_m
    shell_max_m -= shell_margin_m
    radius = float(np.linalg.norm(state[:3]))
    ellipsoid_axes = (
        np.asarray(optim_dict["ellip_axes"], dtype=np.float64)
        + collision_margin_m
    )
    ellipsoid_q = float(np.sum((state[:3] / ellipsoid_axes) ** 2))
    escape_radius_m = float(optim_dict["rmax"])
    if ellipsoid_q <= 1.0 or radius >= escape_radius_m:
        return True, True
    if not shell_min_m <= radius <= shell_max_m:
        return True, False

    dv_planet = np.zeros(3, dtype=np.float64)
    if abs(float(dv_cmd)) > DV_OFF_THRESHOLD:
        dv_planet = vnb_to_planetary(
            state[:3], state[3:6], asteroid_dict["omega"]
        ) @ np.array([float(dv_cmd), 0.0, 0.0])
    post_impulse = state.copy()
    post_impulse[3:6] += dv_planet

    t_ad, r_ad, v_ad = optim_dict["c"]
    x_ad = np.concatenate(
        (post_impulse[:3] / r_ad, post_impulse[3:6] / v_ad)
    )
    axes_ad = ellipsoid_axes / r_ad
    events = [
        make_ellipsoid_event(axes_ad),
        make_rmax_event(escape_radius_m / r_ad),
        _make_radius_event((shell_min_m / r_ad) ** 2, direction=-1),
        _make_radius_event((shell_max_m / r_ad) ** 2, direction=1),
    ]
    _, _, flags, _, _ = integrate3D_scipy(
        x_ad,
        control_dt(optim_dict) / t_ad,
        asteroid_dict,
        c=optim_dict["c"],
        N=1,
        events=events,
    )
    fatal = bool(flags[0] or flags[1])
    return bool(fatal or flags[2] or flags[3]), fatal


class ShellRecoveryFilterPolicy:
    """One-step shell alarm with a soft-shell, hard-catastrophe recovery MPC."""

    def __init__(self, policy, mpc, asteroid_dict, optim_dict,
                 shell_margin_m=0.0, collision_margin_m=100.0):
        if shell_margin_m < 0:
            raise ValueError("shell_margin_m must be non-negative.")
        if collision_margin_m < 0:
            raise ValueError("collision_margin_m must be non-negative.")
        shell_min_m, shell_max_m = optim_dict["shell"]["bounds"]
        if 2 * shell_margin_m >= shell_max_m - shell_min_m:
            raise ValueError("shell_margin_m leaves no valid shell.")
        self.policy = policy
        self.mpc = mpc
        self.asteroid_dict = copy.deepcopy(asteroid_dict)
        self.optim_dict = optim_dict
        self.shell_margin_m = float(shell_margin_m)
        self.collision_margin_m = float(collision_margin_m)
        self.shell_bounds = (shell_min_m, shell_max_m)

    def __call__(self, step, state):
        proposed, info = self.policy(step, state)
        proposed = float(proposed)
        info = dict(info)
        predict_started = time.perf_counter()
        predicted_exit, proposed_catastrophic = _predict_shell_exit(
            state,
            proposed,
            self.asteroid_dict,
            self.optim_dict,
            self.shell_bounds,
            shell_margin_m=self.shell_margin_m,
            collision_margin_m=self.collision_margin_m,
        )
        predict_time = time.perf_counter() - predict_started

        fallback = None
        mpc_status = "not_run"
        solver_status_raw = None
        solve_time = 0.0
        applied = proposed
        unsafe = proposed_catastrophic
        if predicted_exit:
            candidate = self.mpc.solve(state)
            mpc_status = self.mpc.last_info.get("status", "unknown")
            solver_status_raw = self.mpc.last_info.get(
                "solver_status_raw"
            )
            solve_time = float(
                self.mpc.last_info.get("solve_time_s") or 0.0
            )
            if str(mpc_status).startswith("success"):
                _, candidate_catastrophic = _predict_shell_exit(
                    state,
                    candidate,
                    self.asteroid_dict,
                    self.optim_dict,
                    self.shell_bounds,
                    shell_margin_m=self.shell_margin_m,
                    collision_margin_m=self.collision_margin_m,
                )
                if not candidate_catastrophic or proposed_catastrophic:
                    applied = candidate
                    unsafe = candidate_catastrophic
                else:
                    fallback = "sac_command_safer_than_mpc"
                    unsafe = False
            else:
                fallback = "mpc_failed_keep_sac"
                unsafe = proposed_catastrophic

        info.update({
            "dv_sac_m_s": proposed,
            "dv_filter_m_s": applied - proposed,
            "dv_total_m_s": applied,
            "safety_filter_triggered": predicted_exit,
            "safety_filter_predicted_shell_exit": predicted_exit,
            "safety_filter_mpc_status": mpc_status,
            "safety_filter_solver_status_raw": solver_status_raw,
            "safety_filter_mpc_failed": (
                predicted_exit and not str(mpc_status).startswith("success")
            ),
            "safety_filter_mpc_recovery_plan": (
                predicted_exit and str(mpc_status).startswith("success")
            ),
            "safety_filter_fallback": fallback,
            "safety_filter_unsafe": unsafe,
            "safety_filter_recovery_mode": predicted_exit,
            "safety_filter_predict_time_s": predict_time,
            "safety_filter_rollout_time_s": predict_time,
            "safety_filter_mpc_solve_time_s": solve_time,
        })
        return applied, info

    def record_transition(self, *args):
        self.policy.record_transition(*args)


class CatastropheFilterPolicy:
    """Filter SAC commands using one-step or full-episode catastrophe rollouts."""

    def __init__(self, policy, action_predictor, recovery_mpc,
                 nominal_asteroid, optim_dict,
                 lookahead="episode", mass_ensemble=True,
                 mass_variation=MASS_VARIATION, alarm_radius_m=50_000.0,
                 collision_margin_m=100.0):
        if lookahead not in ("step", "episode"):
            raise ValueError("lookahead must be 'step' or 'episode'.")
        if alarm_radius_m <= 0:
            raise ValueError("alarm_radius_m must be positive.")
        if collision_margin_m < 0:
            raise ValueError("collision_margin_m must be non-negative.")
        self.policy = policy
        if not callable(getattr(action_predictor, "predict_action", None)):
            raise TypeError("action_predictor must expose predict_action().")
        self.action_predictor = action_predictor
        self.recovery_mpc = recovery_mpc
        self.nominal_asteroid = copy.deepcopy(nominal_asteroid)
        self.optim_dict = optim_dict
        self.lookahead = lookahead
        self.alarm_radius_m = float(alarm_radius_m)
        self.collision_margin_m = float(collision_margin_m)
        self.mass_models = (
            build_mass_ensemble(nominal_asteroid, mass_variation)
            if mass_ensemble else [copy.deepcopy(nominal_asteroid)]
        )
        self.fallback_mass_models = build_mass_ensemble(
            nominal_asteroid, mass_variation
        )
        self.recovery_mode = False

    def _rollout_member(self, step, state, first_command, asteroid,
                        rollout_steps=None, force_full=False):
        t_ad, r_ad, v_ad = self.optim_dict["c"]
        n_steps = int(self.optim_dict["N"])
        dt = control_dt(self.optim_dict)
        if rollout_steps is not None:
            end_step = min(step + rollout_steps, n_steps)
        elif force_full:
            end_step = n_steps
        else:
            end_step = (
                min(step + 1, n_steps)
                if self.lookahead == "step" else n_steps
            )
        x = np.asarray(state, dtype=np.float64).reshape(6).copy()
        states = [x.copy()]
        controls = []
        cumulative = float(self.policy.cumulative_dv_ad)
        axes = (
            np.asarray(self.optim_dict["ellip_axes"], dtype=np.float64)
            + self.collision_margin_m
        ) / r_ad
        escape_radius = self.alarm_radius_m / r_ad
        events = [
            make_ellipsoid_event(axes),
            make_rmax_event(escape_radius),
        ]
        reason = None

        for rollout_step in range(step, end_step):
            command = (
                float(first_command)
                if rollout_step == step
                else float(self.action_predictor.predict_action(
                    rollout_step, x, cumulative
                ))
            )
            controls.append(command)
            axes_m = axes * r_ad
            if np.dot(x[:3] / axes_m, x[:3] / axes_m) <= 1.0:
                reason = "collision"
                break
            if np.linalg.norm(x[:3]) > escape_radius * r_ad:
                reason = "escape"
                break

            dv_planet = np.zeros(3, dtype=np.float64)
            if abs(command) > DV_OFF_THRESHOLD:
                dv_planet = vnb_to_planetary(
                    x[:3], x[3:6], asteroid["omega"]
                ) @ np.array([command, 0.0, 0.0])
            post_impulse = x.copy()
            post_impulse[3:6] += dv_planet
            x_ad = np.concatenate(
                (post_impulse[:3] / r_ad, post_impulse[3:6] / v_ad)
            )
            _, propagated, flags, _, event_state = integrate3D_scipy(
                x_ad,
                dt / t_ad,
                asteroid,
                c=self.optim_dict["c"],
                N=1,
                events=events,
            )
            if event_state is not None:
                x = np.concatenate(
                    (event_state[:3] * r_ad, event_state[3:6] * v_ad)
                )
                reason = "collision" if flags[0] else "escape"
            else:
                x = np.concatenate(
                    (propagated[-1, :3] * r_ad,
                     propagated[-1, 3:6] * v_ad)
                )
            states.append(x.copy())
            if abs(command) > DV_OFF_THRESHOLD:
                cumulative += abs(command) / v_ad / n_steps
            if reason is not None:
                break
        radii = np.linalg.norm(np.asarray(states)[:, :3], axis=1)
        center_score = float(np.mean(np.abs(radii - R_REF) / R_REF))
        return {
            "catastrophic": reason is not None,
            "reason": reason,
            "states": np.asarray(states, dtype=np.float64),
            "controls": np.asarray(controls, dtype=np.float64),
            "center_score": center_score,
        }

    def _predict(self, step, state, command, force_full=False):
        started = time.perf_counter()
        models = (
            self.fallback_mass_models if force_full else self.mass_models
        )
        results = [
            self._rollout_member(
                step, state, command, asteroid, force_full=force_full
            )
            for asteroid in models
        ]
        elapsed = time.perf_counter() - started
        return {
            "members": results,
            "catastrophic_count": sum(
                result["catastrophic"] for result in results
            ),
            "center_score": float(np.mean(
                [result["center_score"] for result in results]
            )),
            "elapsed_s": elapsed,
            "member_count": len(models),
        }

    def _fallback_sweep(self, step, state):
        best_command = None
        best_prediction = None
        for command in np.linspace(-0.25, 0.25, 51):
            prediction = self._predict(
                step, state, float(command), force_full=True
            )
            key = (
                prediction["catastrophic_count"],
                prediction["center_score"],
                abs(float(command)),
                float(command),
            )
            if best_prediction is None or key < best_key:
                best_key = key
                best_command = float(command)
                best_prediction = prediction
        return best_command, best_prediction

    def __call__(self, step, state):
        proposed, info = self.policy(step, state)
        proposed = float(proposed)
        info = dict(info)
        prediction = self._predict(step, state, proposed)
        total_rollout_time = prediction["elapsed_s"]
        rollout_member_count = prediction["member_count"]
        alarm = prediction["catastrophic_count"] > 0
        mpc_status = "not_run"
        mpc_raw_status = None
        solve_time = 0.0
        fallback = None
        applied_prediction = prediction
        if not alarm:
            applied = proposed
            self.recovery_mode = False
        else:
            self.recovery_mode = True
            nominal_guess = self._rollout_member(
                step,
                state,
                proposed,
                self.nominal_asteroid,
                rollout_steps=self.recovery_mpc.horizon_steps,
            )
            candidate = self.recovery_mpc.solve(state, nominal_guess)
            mpc_status = self.recovery_mpc.last_info.get("status", "unknown")
            mpc_raw_status = self.recovery_mpc.last_info.get(
                "solver_status_raw"
            )
            solve_time = float(
                self.recovery_mpc.last_info.get("solve_time_s") or 0.0
            )
            candidate_prediction = self._predict(step, state, candidate)
            total_rollout_time += candidate_prediction["elapsed_s"]
            rollout_member_count += candidate_prediction["member_count"]
            if (
                str(mpc_status).startswith("success")
                and candidate_prediction["catastrophic_count"] == 0
            ):
                applied = candidate
                applied_prediction = candidate_prediction
            else:
                fallback_started = time.perf_counter()
                applied, applied_prediction = self._fallback_sweep(step, state)
                total_rollout_time += time.perf_counter() - fallback_started
                rollout_member_count += (
                    51 * len(self.fallback_mass_models)
                )
                fallback = (
                    "mpc_failed_ensemble_sweep"
                    if not str(mpc_status).startswith("success")
                    else "mpc_candidate_unsafe_ensemble_sweep"
                )

        info.update({
            "dv_sac_m_s": proposed,
            "dv_filter_m_s": applied - proposed,
            "dv_total_m_s": applied,
            "safety_filter_triggered": alarm,
            "safety_filter_predicted_catastrophe": alarm,
            "safety_filter_predicted_shell_exit": alarm,
            "safety_filter_predicted_members": prediction[
                "catastrophic_count"
            ],
            "safety_filter_mpc_status": mpc_status,
            "safety_filter_solver_status_raw": mpc_raw_status,
            "safety_filter_mpc_failed": (
                alarm and not str(mpc_status).startswith("success")
            ),
            "safety_filter_mpc_recovery_plan": (
                alarm and str(mpc_status).startswith("success")
            ),
            "safety_filter_mpc_solve_time_s": solve_time,
            "safety_filter_fallback": fallback,
            "safety_filter_unsafe": (
                applied_prediction["catastrophic_count"] > 0
            ),
            "safety_filter_unsafe_members": applied_prediction[
                "catastrophic_count"
            ],
            "safety_filter_recovery_mode": self.recovery_mode,
            "safety_filter_predict_time_s": prediction["elapsed_s"],
            "safety_filter_rollout_time_s": total_rollout_time
            / max(rollout_member_count, 1),
            "safety_filter_rollout_count": rollout_member_count,
            "safety_filter_center_score": prediction["center_score"],
        })
        return applied, info

    def record_transition(self, *args):
        self.policy.record_transition(*args)
