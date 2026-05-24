# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Isaac Lab simulation evaluation script for pi0.5 (LeRobot) policies.
# Loads checkpoint locally (no GR00T server required).
import argparse
import random
from tqdm import tqdm

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Isaac Lab SO-101 eval with local pi0.5 policy.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument(
    "--task",
    type=str,
    default="Lerobot-So101-Teleop-Vials-To-Rack-Eval",
    help="Isaac Lab gym task name",
)
parser.add_argument("--seed", type=int, default=1984)
parser.add_argument("--num_episodes", type=int, default=20, help="Number of evaluation episodes")
parser.add_argument(
    "--checkpoint",
    type=str,
    default="/home/ubuntu/sim2real/outputs/pi05_so101_expert_cosmos70_exp03_gate/checkpoints/010000/pretrained_model",
    help="Path to pretrained model directory or HF repo ID",
)
parser.add_argument(
    "--action_horizon",
    type=int,
    default=16,
    help="Number of actions to execute from each predicted chunk before re-querying",
)
parser.add_argument(
    "--lang_instruction",
    type=str,
    default="Pick up the vial and place it in the rack",
)
parser.add_argument("--rerun", action="store_true", default=False)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401

from isaaclab_tasks.utils import parse_env_cfg

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils.keyboard import KeyboardControl
from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface


# Camera name mapping: Isaac Sim name → pi05 feature name
# sim has camera_ego and camera_external_D455 (strip "camera_" prefix to get key)
# pi05 expects observation.images.ego and observation.images.external_D455
RENAME_MAP = {
    "ego": "ego",
    "external_D455": "external_D455",
}


def main():
    keyboard_control = KeyboardControl()

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    env_cfg.seed = args_cli.seed

    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    torch.cuda.manual_seed_all(args_cli.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    env = gym.make(args_cli.task, cfg=env_cfg)

    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")

    cameras = {}
    for obj in env.unwrapped.scene.keys():
        if obj.startswith("camera_"):
            camera_cfg = getattr(env.unwrapped.scene.cfg, obj)
            cameras[obj.replace("camera_", "")] = {
                "height": camera_cfg.height,
                "width": camera_cfg.width,
            }
            print(f"[INFO]: Found Camera: {obj.replace('camera_', '')}")

    robot_iface = LeRobotSO101Interface(
        device=env.unwrapped.device,
        port=None,
        id="leader_arm_1",
        cameras=cameras,
        fps=30,
        kind="follower",
        rename_map=RENAME_MAP,
    )
    robot_iface.init_device(visualize=args_cli.rerun)

    print(f"[INFO]: Loading pi0.5 policy from {args_cli.checkpoint}")
    robot_iface.make_policy(args_cli.checkpoint)
    print("[INFO]: Policy loaded successfully")
    # pi05 manages its own internal action chunk queue (n_action_steps=50)
    # select_action() re-queries every 50 steps automatically

    obs, _ = env.reset()

    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    # Warmup pose (same as lerobot_eval.py)
    initial_action = torch.tensor(
        [-0.2736, -0.6109, -0.0745, 1.5148, -1.6034, -0.1465],
        device=env.unwrapped.device,
    )

    step = 0
    num_episodes = 0
    num_successes = 0
    success_rate = 0.0
    pbar = None

    while simulation_app.is_running():
        with torch.inference_mode():

            if step == 0:
                robot_iface.policy.reset()
                pbar = tqdm(
                    total=env.unwrapped.max_episode_length,
                    desc=f"Rollout (ep {num_episodes + 1}, success: {success_rate:.1f}%)",
                    unit="step",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                )

            if step < 10:
                actions[:] = initial_action
            else:
                joint_positions = obs["policy"]["joint_pos_obs"][0].clone()
                obs_frame = robot_iface.sim_obs_to_policy_processor(
                    joint_positions, obs["visual"]
                )
                action_values = robot_iface.predict_action(obs_frame)
                # pi05.select_action() returns one step per call (handles chunk queue internally)
                actions[:] = robot_iface.prediction_to_sim_processor(
                    action_values, obs_frame, log=args_cli.rerun
                )

            obs, rewards, terminated, truncated, info = env.step(actions)
            step += 1

            if pbar is not None:
                pbar.update(1)

            is_terminated = terminated.item() if terminated.numel() == 1 else terminated.any().item()
            is_truncated = truncated.item() if truncated.numel() == 1 else truncated.any().item()

            if is_terminated or is_truncated:
                if pbar is not None:
                    pbar.close()
                    pbar = None

                num_episodes += 1
                if is_terminated and not is_truncated:
                    num_successes += 1
                success_rate = (num_successes / num_episodes) * 100

                print(
                    f"[Episode {num_episodes}] "
                    f"{'SUCCESS' if (is_terminated and not is_truncated) else 'TIMEOUT'} "
                    f"| Running: {num_successes}/{num_episodes} ({success_rate:.1f}%)"
                )

                obs, _ = env.reset()
                step = 0
                continue

            if keyboard_control.reset_world:
                keyboard_control.reset_world = False
                if pbar is not None:
                    pbar.close()
                    pbar = None
                print(f"[MANUAL RESET] at step {step}")
                obs, _ = env.reset()
                step = 0
                continue

            if num_episodes >= args_cli.num_episodes:
                if pbar is not None:
                    pbar.close()
                print(f"\n[FINAL] Episodes: {args_cli.num_episodes}")
                print(f"[FINAL] Success: {num_successes}/{args_cli.num_episodes} ({success_rate:.1f}%)")
                env.close()
                simulation_app.close()
                break

    env.close()


if __name__ == "__main__":
    main()

    while True:
        simulation_app.update()

    simulation_app.close()
