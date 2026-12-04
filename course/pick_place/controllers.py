"""Controlled diagnostic on training layouts. Privileged access is isolated in oracle()."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from starter.interfaces.action import (
    motor_to_radians,
    radians_to_motor,
    USD_LOW_DEG,
    USD_HIGH_DEG,
)


def oracle(env):
    state = env.get_privileged_state()
    quat = env._unwrapped.scene["yellow_cube"].data.root_quat_w[0].cpu().numpy()
    yaw = Rotation.from_quat(np.roll(quat, -1)).as_euler("xyz")[2]
    return np.r_[(state.cube_pos - state.robot_base_pos)[:2], yaw], (
        state.zone_pos - state.robot_base_pos
    )[:2]


class Arm:
    def __init__(self):
        chain = json.loads(Path(__file__).with_name("chain.json").read_text())["joints"]
        self.frames = [
            (np.array(j["parent_frame"]), np.linalg.inv(j["child_frame"]))
            for j in chain
        ]
        self.bounds = np.deg2rad([USD_LOW_DEG[:5], USD_HIGH_DEG[:5]])

    def fk(self, q):
        pose = np.eye(4)
        for (a, b), v in zip(self.frames, q):
            rz = np.eye(4)
            rz[:2, :2] = [[np.cos(v), -np.sin(v)], [np.sin(v), np.cos(v)]]
            pose = pose @ a @ rz @ b
        return pose[:3, :3], pose[:3, 3] + pose[:3, :3] @ [0.0095, 0, -0.094]

    def solve(self, q, xyz, axis):
        def err(x):
            R, p = self.fk(x)
            return np.r_[
                p - xyz, 0.045 * (R[:, 0] - axis), 0.018 * (R[:, 2] - [0, 0, 1])
            ]

        fit = least_squares(
            err, np.clip(q, *self.bounds), bounds=self.bounds, max_nfev=75
        )
        return fit.x, np.linalg.norm(fit.fun)


def run(env, mode, layout, cv, arm, seed, delay_steps, sensor):
    privileged = mode == "state"
    obs, initial = env.reset(seed=seed, layout_id=layout)
    if initial["layout_id"] != layout:
        raise RuntimeError("unexpected reset layout")
    if obs.image.shape != (640, 1280, 3):
        raise ValueError(f"Unexpected dual-camera shape {obs.image.shape}")

    def front():
        return obs.image[:, :640]

    done = False
    info = {}
    steps = 0
    log = []
    speed_sq = 0.0
    accel_sq = 0.0
    last_velocity = np.zeros(5)
    previous = obs.proprio[:5].copy()
    from collections import deque

    pending = deque(obs.proprio[:6].copy() for _ in range(delay_steps))

    def step(action):
        nonlocal obs, done, steps, info, previous, last_velocity, speed_sq, accel_sq
        pending.append(action.astype(np.float32, copy=True))
        issued = pending.popleft()
        obs, _, term, trunc, info = env.step(issued)
        done = term or trunc
        steps += 1
        if not done:
            current = obs.proprio[:5].copy()
            velocity = (current - previous) * 30
            speed_sq += float(velocity @ velocity)
            accel_sq += float(np.sum(((velocity - last_velocity) * 30) ** 2))
            previous, last_velocity = current, velocity

    home = obs.proprio[:6].copy()
    for _ in range(4):
        step(home)
        if done:
            break
    attempts = 0
    for attempt in range(4):
        if done:
            break
        target, zone = oracle(env) if privileged else cv.locate(sensor(front()))
        log.append(
            dict(
                step=steps,
                target=None if target is None else target.tolist(),
                zone=None if zone is None else zone.tolist(),
            )
        )
        if not privileged:
            log[-1]["frame"] = cv.frame_audit
        if target is None or zone is None:
            break
        attempts += 1
        zone = zone.copy()
        q = motor_to_radians(obs.proprio[:6])[:5]
        options = []
        for i in range(4):
            yaw = target[2] + i * np.pi / 2
            axis = np.array([np.cos(yaw), np.sin(yaw), 0])
            grasp, cost = arm.solve(q, np.r_[target[:2], 0.010], axis)
            options.append((cost + 0.0003 * np.linalg.norm(grasp - q), i, grasp, axis))
        ranked = sorted(options, key=lambda t: t[0])
        preferred = ranked[0]
        if attempt % 2:
            preferred = next(o for o in ranked if (o[1] - preferred[1]) % 2)
        _, _, grasp, axis = preferred
        opened = 58.0 if attempt == 0 else 64.0
        grip = opened
        table_hits = 0
        empty_steps = 0
        initial_pad = None
        patch = None
        weak_wrist = 0
        wrist_score = None
        openings = []
        for stage, xy, z, n in [
            ("approach", target[:2], 0.085, 38),
            ("descend", target[:2], 0.010, 31),
            ("close", target[:2], 0.010, 28),
            ("lift", target[:2], 0.087, 35),
            ("carry", zone, 0.087, 42),
            ("lower", zone, 0.027, 30),
            ("release", zone, 0.027, 24),
            ("clear", zone, 0.095, 28),
            ("home", zone, 0.095, 40),
        ]:
            if privileged:
                if stage in ("lift", "carry"):
                    z = 0.071
                if stage == "approach":
                    z = 0.070
                if stage == "clear":
                    z = 0.078
                if stage == "lift":
                    n = 32
                if stage == "lower":
                    n = 27
            q = motor_to_radians(obs.proprio[:6])[:5]
            goal, _ = arm.solve(grasp if stage == "descend" else q, np.r_[xy, z], axis)
            if stage in ("descend", "close"):
                goal = grasp
            motor = radians_to_motor(np.r_[goal, 0])
            if stage == "home":
                motor = home.copy()
            start = obs.proprio[:6].copy()
            for k in range(n):
                if stage in ("close", "lift", "carry", "lower"):
                    margin = (
                        8.0
                        if privileged and stage == "close" and obs.proprio[5] > 37
                        else 5.5
                    )
                    grip = max(0, min(grip, obs.proprio[5] - margin))
                elif (
                    privileged
                    and stage == "descend"
                    and k >= 0.78 * n
                    and np.max(abs(obs.proprio[:5] - motor[:5])) < 3
                ):
                    grip = max(44.0, grip - 2.5)
                else:
                    grip = min(opened, obs.proprio[5] + 14) if privileged else opened
                t = min(1, (k + 1) / (n * (1.0 if privileged else 0.94)))
                blend = t * t * (3 - 2 * t)
                u = start + (motor - start) * blend
                u[5] = grip
                step(u)
                if done:
                    break
                retry = None
                if (
                    not privileged
                    and stage == "lower"
                    and k >= 0.75 * n
                    and np.max(np.abs(obs.proprio[:5] - motor[:5])) < 2.5
                ):
                    from wrist_cv import red_edges

                    if red_edges(obs.image[:, 640:]):
                        log.append(dict(wrist_zone_confirmed=True, step=steps))
                        break
                if stage == "release" and obs.proprio[5] >= (40 if privileged else 48):
                    # Object-side contact is already released; start the upward
                    # clearance while the jaws finish opening to the same limit.
                    break
                if stage in ("close", "lift", "carry", "lower"):
                    openings.append(float(obs.proprio[5]))
                    empty_steps = empty_steps + 1 if obs.proprio[5] < 7 else 0
                    if empty_steps >= 3:
                        retry = "closed_empty"
                    if (
                        privileged
                        and stage == "close"
                        and k >= 11
                        and 10 < openings[-1] < 48
                        and np.ptp(openings[-4:]) < 0.9
                    ):
                        break
                    if (
                        not privileged
                        and patch is not None
                        and stage in ("lift", "carry")
                        and k % 3 == 0
                    ):
                        from wrist_cv import pad_surface

                        wrist_score = pad_surface(obs.image[:, 640:], patch)
                        weak_wrist = weak_wrist + 1 if wrist_score < 0.12 else 0
                        if (
                            weak_wrist >= 2
                            and obs.proprio[5] < 16
                            and len(openings) > 5
                            and openings[-5] - openings[-1] > 2
                        ):
                            retry = "wrist_empty_and_closing"
                    if (
                        stage == "lift"
                        and initial_pad is not None
                        and mode == "vision"
                        and k % 3 == 0
                    ):
                        _, pad = arm.fk(motor_to_radians(obs.proprio[:6])[:5])
                        if pad[2] - initial_pad[2] > 0.026:
                            view = sensor(front())
                            table_hits = (
                                table_hits + 1
                                if cv.table_target_visible(view, pad, initial_pad)
                                else 0
                            )
                            if table_hits >= 2 and not (
                                wrist_score is not None
                                and wrist_score > 0.55
                                and obs.proprio[5] > 16
                            ):
                                retry = "brick_on_table"
                    if retry:
                        log.append(
                            dict(
                                retry=retry,
                                stage_failed=stage,
                                step=steps,
                                opening=float(obs.proprio[5]),
                            )
                        )
                        break
            entry = dict(stage=stage, step=steps, opening=float(obs.proprio[5]))
            log.append(entry)
            if done:
                break
            if not privileged and stage in ("approach", "carry") and retry is None:
                from wrist_geometry import correction

                view = obs.image[:, 640:]
                xy = target[:2] if stage == "approach" else zone
                # Slot centers are constants; keep each episode's correction local.
                delta = correction(
                    sensor(view),
                    arm.fk(motor_to_radians(obs.proprio[:6])[:5]),
                    xy,
                    stage,
                    cv.wrist,
                )
                entry["wrist_delta_mm"] = (
                    None if delta is None else (1000 * delta).tolist()
                )
                if delta is not None:
                    xy[:] += delta
                    if stage == "approach":
                        grasp, _ = arm.solve(grasp, np.r_[xy, 0.010], axis)
            if stage == "close":
                _, initial_pad = arm.fk(motor_to_radians(obs.proprio[:6])[:5])
                if not privileged:
                    from wrist_cv import pad_surface

                    patch = pad_surface(obs.image[:, 640:])
                    entry["wrist_reference_visible"] = patch is not None
            if not privileged and stage in ("lift", "carry"):
                entry["wrist_surface_fraction"] = wrist_score
            if retry is not None or (
                (stage in ("close", "lift")) and obs.proprio[5] < 3
            ):
                # Open and clear vertically before returning to the observation pose.
                actual = motor_to_radians(obs.proprio[:6])[:5]
                _, pad = arm.fk(actual)
                raised, _ = arm.solve(actual, np.r_[pad[:2], max(0.083, pad[2])], axis)
                for destination in (radians_to_motor(np.r_[raised, 0]), home.copy()):
                    start = obs.proprio[:6].copy()
                    for j in range(25):
                        t = min(1, (j + 1) / 23)
                        u = start + (destination - start) * (t * t * (3 - 2 * t))
                        u[5] = opened
                        step(u)
                        if done:
                            break
                    if done:
                        break
                break
        if done:
            break
    return dict(
        layout=layout,
        seed=seed,
        mode=mode,
        success=bool(info.get("success")),
        steps=steps,
        attempts=attempts,
        first_attempt_success=attempts == 1 and bool(info.get("success")),
        log=log,
        arm_speed_rms=(speed_sq / (5 * max(1, steps - 1))) ** 0.5,
        arm_acceleration_rms=(accel_sq / (5 * max(1, steps - 1))) ** 0.5,
    )
