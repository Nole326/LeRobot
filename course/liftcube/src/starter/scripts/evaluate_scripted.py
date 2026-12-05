"""Check or evaluate the calibrated RGB and privileged-state LiftCube controllers."""
import argparse
import hashlib
import inspect
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from starter.scripted_liftcube import ScriptedLiftCube, SteadyBiasScriptedLiftCube, load_calibration, _rotation
from starter.adaptive_grip import AdaptiveLiftGrip
from starter.interfaces.action import USD_HIGH_DEG, USD_LOW_DEG, motor_to_radians, radians_to_motor, validate_action


def check_kinematics(policy):
    """Compare FK against independent calibration poses, then test IK round trips."""
    checks = policy.c.get("fk_checks", [])
    if len(checks) < 3:
        raise ValueError("At least three independent FK calibration checks are required")
    seen = set()
    for check in checks:
        q = np.asarray(check["motor"], dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Invalid calibration motor pose")
        validate_action(q, policy.action_spec)
        seen.add(tuple(q[:5]))
        expected = np.asarray(check["tcp_xyz"], dtype=float)
        if expected.shape != (3,) or not np.isfinite(expected).all():
            raise ValueError("Invalid independent TCP position")
        actual = policy._pose(q)
        if np.linalg.norm(actual[:3, 3] - expected) > .003:
            raise ValueError("Independent FK check exceeds 3mm")
        rotation = _rotation(check["tcp_rotation"], "independent TCP rotation")
        angle = np.arccos(np.clip((np.trace(actual[:3, :3].T @ rotation)-1)/2, -1, 1))
        if angle > .15:
            raise ValueError("Independent FK orientation exceeds 0.15rad")
        policy._solve(expected, q, q[5], rotation=rotation)
    if len(seen) < 3:
        raise ValueError("FK checks must cover three distinct arm poses")


class RecordedEnv:
    """Record public observations and execution diagnostics, never feed info to policy."""
    def __init__(self, env, stream, runtime_camera_calibration=False, nominal_camera=None, adaptive_grip=False):
        self.env, self.stream = env, stream
        self.name, self.action_spec = env.name, env.action_spec
        self.grip = AdaptiveLiftGrip() if adaptive_grip else None
        self.frames = []
        self.policy = None
        self.runtime_camera_calibration = runtime_camera_calibration
        self.nominal_camera = nominal_camera

    def reset(self, **kwargs):
        if self.nominal_camera is not None:
            raw = self.env._unwrapped
            camera = raw.scene["front"]
            camera.set_world_poses(*self.nominal_camera, convention="opengl")
            raw.sim.render()
            camera.update(0., force_recompute=True)
        obs, info = self.env.reset(**kwargs)
        if self.grip is not None:
            self.grip.reset()
            self.jaw_angle = float(motor_to_radians(obs.proprio[:6])[-1])
        self.frames = [obs.image.copy()]
        row = {"reset": kwargs, "q": obs.proprio[:6].tolist()}
        if self.runtime_camera_calibration:
            from starter.camera_calibration import read_camera_to_base
            transform = read_camera_to_base(self.env)
            self.policy.c['camera_to_base'] = transform
            row['calibration'] = dict(source='runtime-camera-base-api', camera_to_base=transform.tolist())
        self.stream.write(json.dumps(row) + "\n")
        self.stream.flush()
        return obs, info

    def step(self, action):
        if self.grip is not None:
            command = motor_to_radians(action)
            target = self.grip.target(self.policy.phase, self.jaw_angle, float(command[-1]),
                                      np.deg2rad(USD_LOW_DEG[-1]), np.deg2rad(USD_HIGH_DEG[-1]))
            if self.policy.phase == "lift":
                command[-1] = target
                action = np.asarray(action).copy()
                action[-1] = radians_to_motor(command)[-1]
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.grip is not None:
            self.jaw_angle = float(motor_to_radians(obs.proprio[:6])[-1])
        self.frames.append(obs.image.copy())
        row = {"tick": len(self.frames)-1, "policy": self.policy.telemetry,
               "sent_motor": np.asarray(action).tolist(), "measured_after": obs.proprio[:6].tolist(),
               "command": info.get("command"), "reward": float(reward),
               "success": bool(info.get("success", False)),
               "terminated": bool(terminated), "truncated": bool(truncated)}
        self.stream.write(json.dumps(row) + "\n")
        self.stream.flush()
        return obs, reward, terminated, truncated, info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="Evaluation YAML (required for simulation)")
    parser.add_argument("--output", type=Path, help="New output directory (never overwritten)")
    parser.add_argument("--runtime-camera-calibration", action="store_true",
        help="Opt-in matching simulator camera/base API, not a hardware capability claim")
    parser.add_argument("--privileged-state", "--privileged-teacher", dest="privileged_teacher",
        action="store_true", help="Localize from the simulator's cube position and yaw")
    parser.add_argument("--adaptive-lift-grip", action="store_true",
                        help="Use measured jaw closure during lift for large-cube trials")
    parser.add_argument("--object-scene", type=Path,
        help="Select the team generalization environment and its generated USD scene")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="CPU calibration and IK checks only")
    mode.add_argument("--run-simulation", action="store_true", help="Run episodes in the course simulator")
    args = parser.parse_args(argv)
    c = load_calibration(args.calibration)
    if args.object_scene and not args.object_scene.is_file():
        parser.error("--object-scene requires an existing USD scene")
    if args.object_scene and not args.privileged_teacher and not c.get("grasp_presets"):
        parser.error("Generalization RGB evaluation requires calibrated grasp presets")
    if args.object_scene and not args.privileged_teacher and not args.runtime_camera_calibration:
        parser.error("Generalization RGB evaluation requires --runtime-camera-calibration")
    localization = "privileged_state" if args.privileged_teacher else "front_rgb"
    if c.get("localization", localization) != localization:
        parser.error(f"Calibration selects {c['localization']}, but the command selects {localization}")
    if args.privileged_teacher and args.runtime_camera_calibration:
        parser.error("--runtime-camera-calibration applies to RGB localization")
    if c.get("kinematics_backend", "urdf") == "joint_chain":
        from starter.joint_chain import JointChainKinematics
        kin = JointChainKinematics(c["chain_path"], c["tcp_offset_m"], c["joint_names"])
    else:
        # Optional upstream dependency, not a reason to change the course runtime.
        from lerobot.model.kinematics import RobotKinematics
        kin = RobotKinematics(c["urdf_path"], target_frame_name=c["tcp_frame"], joint_names=c["joint_names"])
    policy_class = SteadyBiasScriptedLiftCube if c.get("gravity_compensation", False) else ScriptedLiftCube
    if c.get('grasp_presets'):
        from starter.scripted_geometry import GeometricLiftCube
        policy_class = GeometricLiftCube
    if args.object_scene and not args.privileged_teacher:
        from starter.feedback_grasp import FeedbackGrasp
        policy_class = FeedbackGrasp
    if args.privileged_teacher:
        from starter.privileged_liftcube import PrivilegedLiftCube
        policy_class = PrivilegedLiftCube
    check_kinematics(policy_class(c, kin))
    if args.check:
        print(json.dumps({"status": "calibration_checks_passed", "simulation_run": False}))
        return
    if args.config is None or args.output is None:
        parser.error("--run-simulation requires --config and --output")
    from starter.config import resolve_config
    from starter.envs.factory import make_env
    from starter.envs.lift_cube import shutdown_sim_app
    from starter.evaluation.evaluate import run_episode
    from starter.logging.metrics import RunManifest, try_git_hash, write_eval_outputs
    from starter.logging.swanlab import ScalarWriter, log_episode
    from starter.utils import seed_all

    cfg = resolve_config(args.config)
    e = cfg.get("env", {})
    if args.object_scene:
        e.update(object_scene=str(args.object_scene.resolve()), refine_contacts=True, restore_nominal_camera=True)
    elif e.get("object_scene") or e.get("refine_contacts"):
        parser.error("Use --object-scene to select the team environment")
    if e.get("control_mode", "joint") != "joint":
        raise ValueError("The LiftCube grasp script emits joints, not planar EE actions; do not relabel its outputs")
    if (e.get("id") != "LeIsaac-SO101-LiftCube-v0" or e.get("camera") != "front"
            or [e.get("image_height"),e.get("image_width"),3] != c["image_shape"]
            or e.get("n_envs") != 1 or e.get("control_hz") != 30):
        raise ValueError("Rule baseline requires matching calibrated front RGB / scalar 30Hz LiftCube")
    count = int(cfg.get("eval", {}).get("num_episodes", 4))
    horizon = int(e.get("max_episode_steps", 640))
    if count < 1 or horizon < 1:
        raise ValueError("Positive episode/tick budgets are required")
    args.output.mkdir(parents=True, exist_ok=False)
    calibration_bytes = args.calibration.read_bytes()
    (args.output / "calibration.json").write_bytes(calibration_bytes)
    manifest = RunManifest.build(seed=int(cfg.get("seed", 0)), env_name=e["id"], env_backend="lift_cube",
        config_path=str(args.config), extra={"git": try_git_hash(),
        "policy": ("privileged-liftcube-teacher-v1" if args.privileged_teacher else
                   "front-contour-feedback" if args.object_scene else "front-rgb-rule-v1"),
        "privileged_teacher": args.privileged_teacher, "automatic_bc_admission": False,
        "adaptive_lift_grip": args.adaptive_lift_grip,
        "environment_profile": "team_generalization" if args.object_scene else "course_red_cube",
        "scene_file": args.object_scene.name if args.object_scene else None,
        "scene_sha256": hashlib.sha256(args.object_scene.read_bytes()).hexdigest() if args.object_scene else None,
        "refine_contacts": e.get("refine_contacts", False),
        "solid_table": e.get("solid_table", False),
        "mesh_spheres": e.get("mesh_spheres", True),
        "restore_nominal_camera": e.get("restore_nominal_camera", False),
        "calibration_sha256": hashlib.sha256(calibration_bytes).hexdigest(),
        "kinematics_backend": c.get("kinematics_backend", "urdf"),
        "kinematics_sha256": c.get("chain_sha256", c.get("urdf_sha256")),
        "kinematics_code_sha256": hashlib.sha256(Path(inspect.getfile(type(kin))).read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "policy_sha256": hashlib.sha256(Path(__file__).parents[1].joinpath("scripted_liftcube.py").read_bytes()).hexdigest(),
        "policy_class": f"{policy_class.__module__}:{policy_class.__name__}",
        "policy_class_sha256": hashlib.sha256(Path(inspect.getfile(policy_class)).read_bytes()).hexdigest(),
        "runtime_camera_calibration": args.runtime_camera_calibration,
        "plan_while_opening": c.get("plan_while_opening", False),
        "parallel_approach": c.get("parallel_approach", False),
        "arm_travel_speed": c.get("arm_travel_speed", 1.),
        "fast_loaded_clearance": c.get("fast_loaded_clearance", False),
        "camera_calibration_code_sha256": (hashlib.sha256(Path(__file__).parents[1].joinpath("camera_calibration.py").read_bytes()).hexdigest()
                                           if args.runtime_camera_calibration else None),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    (args.output / "manifest.json").write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    records, env = [], None
    cfg.setdefault("eval", {})["privileged_teacher"] = args.privileged_teacher
    cfg.setdefault("logging", {})["dir"] = str(args.output)
    writer = ScalarWriter(cfg, "teacher-eval" if args.privileged_teacher else "script-eval")
    status = {"status": "running", "complete_episodes": 0}
    (args.output / "run-status.json").write_text(json.dumps(status), encoding="utf-8")
    try:
        restore_camera = e.get("restore_nominal_camera", False)
        if restore_camera:
            seed_all(manifest.seed)
        env = make_env(cfg)
        nominal_camera = None
        if restore_camera:
            camera = env._unwrapped.scene["front"]
            nominal_camera = tuple(pose.clone() for pose in camera._view.get_world_poses())
        for episode in range(count):
            # A fresh state machine cannot leak target/stage across resets.
            if args.privileged_teacher:
                from starter.privileged_liftcube import read_cube_in_base, read_cube_yaw_in_base
                policy = policy_class(c, kin, read_cube=lambda: read_cube_in_base(env),
                                      read_yaw=lambda: read_cube_yaw_in_base(env))
            else:
                policy = policy_class(c, kin)
            with (args.output / f"episode-{episode:04d}.jsonl").open("x", encoding="utf-8") as stream:
                recorded = RecordedEnv(env, stream, runtime_camera_calibration=args.runtime_camera_calibration,
                                       nominal_camera=nominal_camera, adaptive_grip=args.adaptive_lift_grip)
                recorded.policy = policy
                try:
                    seed = manifest.seed + episode
                    seed_all(seed)
                    record = run_episode(recorded, policy, seed=seed,
                        episode_id=episode, deterministic=True, checkpoint=None, max_episode_steps=horizon)
                    records.append(record)
                    stream.write(json.dumps({"episode_result": record.to_dict(),
                                             "script_failure": policy.failure_reason}) + "\n")
                finally:
                    if recorded.frames:
                        np.savez_compressed(args.output / f"episode-{episode:04d}-rgb.npz",
                                            rgb=np.stack(recorded.frames))
                write_eval_outputs(args.output, manifest=manifest, records=records, config_copy=cfg)
                log_episode(writer, records, hz=env.action_spec.frequency_hz)
        status["status"] = "finished"
    except Exception as exc:
        status.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        status["complete_episodes"] = len(records)
        (args.output / "run-status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        if env is not None:
            env.close()
        writer.close()
        shutdown_sim_app()


if __name__ == "__main__":
    main()
