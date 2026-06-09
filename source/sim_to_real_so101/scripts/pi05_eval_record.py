# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Headless-friendly PI0.5 eval with per-episode JSON/CSV records."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Isaac Lab SO-101 eval with PI0.5 record output.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Lerobot-So101-Teleop-Vials-To-Rack-Eval")
parser.add_argument("--seed", type=int, default=1984)
parser.add_argument("--num_episodes", type=int, default=25)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--model_label", type=str, default="")
parser.add_argument("--action_horizon", type=int, default=16)
parser.add_argument("--lang_instruction", type=str, default="Pick up the vial and place it in the rack")
parser.add_argument("--output_json", type=Path, required=True)
parser.add_argument("--output_csv", type=Path, default=None)
parser.add_argument("--rerun", action="store_true", default=False)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
import isaaclab.utils.math as math_utils
from isaaclab_tasks.utils import parse_env_cfg

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils.keyboard import KeyboardControl
from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface


RENAME_MAP = {
    "ego": "ego",
    "external_D455": "external_D455",
}

VIALS = ["vial_1", "vial_2", "vial_3"]
RACK = "rack_left"


def _to_bool(value) -> bool:
    if value is None:
        return False
    if torch.is_tensor(value):
        return bool(value.detach().flatten()[0].item())
    return bool(value)


def _obs_bool(obs: dict, group: str, key: str) -> bool:
    try:
        return _to_bool(obs[group][key])
    except Exception:
        return False


def _tensor_list(value) -> list[float]:
    return [float(x) for x in value.detach().flatten().cpu().tolist()]


def scene_metrics(env) -> dict:
    base_env = env.unwrapped
    device = base_env.device
    metrics = {
        "max_vial_z": None,
        "max_contact_force": 0.0,
        "min_rack_xy_outside_dist": None,
        "min_rack_center_xy_dist": None,
        "any_vial_in_rack_xy": False,
        "any_vial_below_slot_z": False,
        "any_vial_vertical": False,
        "best_vial": None,
        "best_vial_local_xyz": None,
    }

    rack_obj = base_env.scene[RACK]
    rack_pos_w = rack_obj.data.root_pos_w
    rack_quat_inv = math_utils.quat_inv(rack_obj.data.root_quat_w)
    unit_z = torch.zeros(base_env.num_envs, 3, device=device)
    unit_z[:, 2] = 1.0

    contact_per_filter = None
    try:
        contact_sensor = base_env.scene["contact_grasp"]
        contact_force_norm = torch.linalg.vector_norm(contact_sensor.data.force_matrix_w, dim=-1)
        contact_per_filter = contact_force_norm.sum(dim=1)
        metrics["max_contact_force"] = float(contact_per_filter.max().detach().cpu().item())
    except Exception:
        contact_per_filter = None

    best_outside = None
    best_center = None
    max_z = None
    for vial_idx, vial_name in enumerate(VIALS):
        vial_obj = base_env.scene[vial_name]
        vial_pos_w = vial_obj.data.root_pos_w
        vial_local = math_utils.quat_apply(rack_quat_inv, vial_pos_w - rack_pos_w)
        vial_up_world = math_utils.quat_apply(vial_obj.data.root_quat_w, unit_z)

        local = vial_local[0]
        x = float(local[0].detach().cpu().item())
        y = float(local[1].detach().cpu().item())
        z = float(local[2].detach().cpu().item())
        dx = max(0.0 - x, 0.0, x - 0.12)
        dy = max(0.0 - y, 0.0, y - 0.12)
        outside_dist = float((dx * dx + dy * dy) ** 0.5)
        center_dist = float(((x - 0.06) ** 2 + (y - 0.06) ** 2) ** 0.5)
        vertical = abs(float(vial_up_world[0, 2].detach().cpu().item())) > 0.7

        vial_z = float(vial_pos_w[0, 2].detach().cpu().item())
        max_z = vial_z if max_z is None else max(max_z, vial_z)
        metrics["any_vial_in_rack_xy"] |= 0.0 <= x <= 0.12 and 0.0 <= y <= 0.12
        metrics["any_vial_below_slot_z"] |= z < 0.1
        metrics["any_vial_vertical"] |= vertical

        if best_outside is None or outside_dist < best_outside:
            best_outside = outside_dist
            metrics["best_vial"] = vial_name
            metrics["best_vial_local_xyz"] = [x, y, z]
        if best_center is None or center_dist < best_center:
            best_center = center_dist

        if contact_per_filter is not None and vial_idx < contact_per_filter.shape[1]:
            metrics[f"{vial_name}_contact_force"] = float(contact_per_filter[0, vial_idx].detach().cpu().item())

    metrics["max_vial_z"] = max_z
    metrics["min_rack_xy_outside_dist"] = best_outside
    metrics["min_rack_center_xy_dist"] = best_center
    return metrics


def start_episode_record(index: int) -> dict:
    return {
        "episode": index,
        "outcome": None,
        "steps": 0,
        "success": False,
        "timeout": False,
        "manual_reset": False,
        "ever_grasped_obs": False,
        "ever_placed_obs": False,
        "ever_lifted": False,
        "ever_contact": False,
        "ever_in_rack_xy": False,
        "ever_below_slot_z": False,
        "ever_vertical": False,
        "max_vial_z": None,
        "max_contact_force": 0.0,
        "min_rack_xy_outside_dist": None,
        "min_rack_center_xy_dist": None,
        "best_vial": None,
        "best_vial_local_xyz": None,
        "classification": None,
    }


def update_episode_record(record: dict, obs: dict, metrics: dict) -> None:
    grasped_obs = _obs_bool(obs, "subtask_terms", "vial_grasped")
    placed_obs = _obs_bool(obs, "subtask_terms", "vial_placed")
    record["ever_grasped_obs"] |= grasped_obs
    record["ever_placed_obs"] |= placed_obs
    record["ever_lifted"] |= (metrics["max_vial_z"] or 0.0) > 0.055
    record["ever_contact"] |= metrics["max_contact_force"] > 2.0
    record["ever_in_rack_xy"] |= metrics["any_vial_in_rack_xy"]
    record["ever_below_slot_z"] |= metrics["any_vial_below_slot_z"]
    record["ever_vertical"] |= metrics["any_vial_vertical"]
    record["max_contact_force"] = max(record["max_contact_force"], metrics["max_contact_force"])

    if metrics["max_vial_z"] is not None:
        record["max_vial_z"] = (
            metrics["max_vial_z"]
            if record["max_vial_z"] is None
            else max(record["max_vial_z"], metrics["max_vial_z"])
        )
    for key in ["min_rack_xy_outside_dist", "min_rack_center_xy_dist"]:
        value = metrics[key]
        if value is not None and (record[key] is None or value < record[key]):
            record[key] = value
            if key == "min_rack_xy_outside_dist":
                record["best_vial"] = metrics["best_vial"]
                record["best_vial_local_xyz"] = metrics["best_vial_local_xyz"]


def classify(record: dict) -> str:
    if record["success"]:
        return "success"
    if record["ever_placed_obs"]:
        return "near_miss_placed_unconfirmed"
    close_to_rack = (
        record["min_rack_xy_outside_dist"] is not None
        and record["min_rack_xy_outside_dist"] <= 0.03
        and record["ever_below_slot_z"]
    )
    if (record["ever_grasped_obs"] or record["ever_contact"] or record["ever_lifted"]) and close_to_rack:
        return "near_miss_at_rack"
    if record["ever_grasped_obs"] or record["ever_contact"] or record["ever_lifted"]:
        return "grasped_or_lifted_only"
    return "no_grasp"


def write_outputs(payload: dict, records: list[dict]) -> None:
    args_cli.output_json.parent.mkdir(parents=True, exist_ok=True)
    args_cli.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args_cli.output_csv is None:
        return
    args_cli.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "episode",
        "outcome",
        "classification",
        "success",
        "steps",
        "ever_grasped_obs",
        "ever_placed_obs",
        "ever_lifted",
        "ever_contact",
        "max_vial_z",
        "max_contact_force",
        "min_rack_xy_outside_dist",
        "min_rack_center_xy_dist",
        "best_vial",
        "best_vial_local_xyz",
    ]
    with args_cli.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in fieldnames})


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
    robot_iface.policy.config.n_action_steps = min(args_cli.action_horizon, robot_iface.policy.config.chunk_size)
    print(f"[INFO]: Runtime n_action_steps/action_horizon set to {robot_iface.policy.config.n_action_steps}")
    print("[INFO]: Policy loaded successfully")

    obs, _ = env.reset()
    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    initial_action = torch.tensor(
        [-0.2736, -0.6109, -0.0745, 1.5148, -1.6034, -0.1465],
        device=env.unwrapped.device,
    )

    start_time = time.time()
    step = 0
    num_episodes = 0
    num_successes = 0
    records: list[dict] = []
    record = start_episode_record(1)

    while simulation_app.is_running():
        with torch.inference_mode():
            if step == 0:
                robot_iface.policy.reset()

            if step < 10:
                actions[:] = initial_action
            else:
                joint_positions = obs["policy"]["joint_pos_obs"][0].clone()
                obs_frame = robot_iface.sim_obs_to_policy_processor(joint_positions, obs["visual"])
                action_values = robot_iface.predict_action(obs_frame)
                actions[:] = robot_iface.prediction_to_sim_processor(
                    action_values, obs_frame, log=args_cli.rerun
                )

            obs, rewards, terminated, truncated, info = env.step(actions)
            step += 1
            record["steps"] = step
            update_episode_record(record, obs, scene_metrics(env))

            is_terminated = terminated.item() if terminated.numel() == 1 else terminated.any().item()
            is_truncated = truncated.item() if truncated.numel() == 1 else truncated.any().item()

            if is_terminated or is_truncated:
                num_episodes += 1
                success = bool(is_terminated and not is_truncated)
                if success:
                    num_successes += 1
                record["success"] = success
                record["timeout"] = bool(is_truncated)
                record["outcome"] = "SUCCESS" if success else "TIMEOUT"
                record["classification"] = classify(record)
                records.append(record)
                success_rate = (num_successes / num_episodes) * 100
                print(
                    f"[Episode {num_episodes}] {record['outcome']} "
                    f"| class={record['classification']} "
                    f"| Running: {num_successes}/{num_episodes} ({success_rate:.1f}%)"
                )

                obs, _ = env.reset()
                step = 0
                record = start_episode_record(num_episodes + 1)

            if keyboard_control.reset_world:
                keyboard_control.reset_world = False
                record["manual_reset"] = True
                record["outcome"] = "MANUAL_RESET"
                record["classification"] = classify(record)
                records.append(record)
                print(f"[MANUAL RESET] at step {step}")
                obs, _ = env.reset()
                step = 0
                record = start_episode_record(num_episodes + 1)

            if num_episodes >= args_cli.num_episodes:
                elapsed_s = time.time() - start_time
                payload = {
                    "model_label": args_cli.model_label,
                    "checkpoint": args_cli.checkpoint,
                    "task": args_cli.task,
                    "seed": args_cli.seed,
                    "num_episodes": args_cli.num_episodes,
                    "num_successes": num_successes,
                    "success_rate": num_successes / args_cli.num_episodes,
                    "elapsed_s": elapsed_s,
                    "records": records,
                }
                write_outputs(payload, records)
                print(f"\n[FINAL] Episodes: {args_cli.num_episodes}")
                print(f"[FINAL] Success: {num_successes}/{args_cli.num_episodes} ({payload['success_rate'] * 100:.1f}%)")
                print(f"[FINAL] JSON: {args_cli.output_json}")
                env.close()
                simulation_app.close()
                break

    env.close()


if __name__ == "__main__":
    main()
    while True:
        simulation_app.update()
    simulation_app.close()
