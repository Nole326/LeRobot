"""Evaluate the published controllers in the course PickPlaceMulti environment."""

import argparse
import json
import random
from pathlib import Path


def configure_mount_event():
    # Isaac Lab 2.1.1 passes None for "all environments" at startup.
    # Normalize only that argument before invoking the original course event.
    import starter.envs.pick_place_cube as adapter

    original_import = adapter._import_pick_place_cube

    def import_with_mount_fix():
        classes = original_import()
        from leisaac.tasks.pick_place_multi import mdp

        event = mdp.randomize_camera_mount

        def mount_event(env, env_ids, asset_cfg, pose_range=None, convention="opengl"):
            if env_ids is None:
                import torch

                env_ids = torch.arange(env.num_envs, device=env.device)
            return event(env, env_ids, asset_cfg, pose_range, convention)

        mdp.randomize_camera_mount = mount_event
        return classes

    adapter._import_pick_place_cube = import_with_mount_fix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controller", choices=("vision", "state"))
    parser.add_argument(
        "--layouts",
        type=int,
        nargs="+",
        required=True,
        choices=range(50),
        metavar="0..49",
    )
    parser.add_argument("--startup-seed", type=int, default=31607)
    parser.add_argument("--seed-base", type=int, default=29000)
    parser.add_argument(
        "--camera", type=Path, default=Path("../calibration/camera.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.layouts)) != len(args.layouts):
        parser.error("layouts must be unique")
    import cv2
    import numpy as np
    import torch
    from starter.config import resolve_config
    from starter.envs.factory import make_env
    from starter.envs.pick_place_cube import shutdown_sim_app
    from controllers import Arm, run
    from front_cv import FrontCV
    from starter.envs.calibration import load_calibration
    from wrist_geometry import optical_parameters

    cfg = resolve_config("configs/pick_place_cube.yaml")
    cfg["env"].update(
        image_height=640,
        image_width=640,
        use_wrist_camera=True,
        randomize_color=True,
        randomize_light=True,
        dr_level="full",
        randomize_camera_mount=True,
        randomize_camera=True,
    )
    calibration = load_calibration(args.camera)
    cfg["env"]["calibration_file"] = str(calibration.path)
    cfg["seed"] = args.seed_base
    random.seed(args.startup_seed)
    np.random.seed(args.startup_seed)
    torch.manual_seed(args.startup_seed)
    configure_mount_event()
    cv = None
    if args.controller == "vision":
        front = vars(calibration.front).copy()
        # The course renderer uses a single, averaged focal length before resizing.
        front["fx"] = front["fy"] = (front["fx"] + front["fy"]) / 2
        cv = FrontCV(front, optical_parameters(calibration.wrist))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        env = make_env(cfg)
        try:
            arm = Arm()
            for layout in args.layouts:
                seed = args.seed_base + layout
                delay = int(np.random.default_rng(seed).integers(3))
                rng = np.random.default_rng([seed, 871])
                gain = rng.uniform(0.92, 1.08, 3)
                gamma = rng.uniform(0.9, 1.1)
                sigma = rng.uniform(0, 0.75)
                lut = np.clip(
                    255 * ((np.arange(256) / 255) ** gamma)[:, None] * gain, 0, 255
                ).astype(np.uint8)

                def sensor(rgb):
                    img = lut[rgb, np.arange(3)]
                    return cv2.GaussianBlur(img, (3, 3), sigma) if sigma > 0.1 else img

                row = run(env, args.controller, layout, cv, arm, seed, delay, sensor)
                row.update(startup_seed=args.startup_seed, action_delay_steps=delay)
                output.write(json.dumps(row) + "\n")
                output.flush()
                print(layout, row["success"], row["steps"], flush=True)
        finally:
            env.close()
            shutdown_sim_app()


if __name__ == "__main__":
    main()
