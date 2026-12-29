import argparse
import os
import pickle
from pathlib import Path

import torch
from envs.hover_env import HoverEnv
from point_rl import PPO
from point_rl.point_rl.adapters import TorchRLEnvAdapter

import genesis as gs
from datetime import datetime
from utils.config import process_config
from utils.rl_builder import build_policy_and_runner


def _run_preflight_checks(env, algo_cfg, runner_cfg, args):
    num_envs = int(args.num_envs)
    num_steps_per_env = int(runner_cfg.num_steps_per_env)
    num_minibatches = int(algo_cfg.get("num_mini_batches", 4))
    min_frames = num_envs * num_steps_per_env
    if min_frames < num_minibatches:
        raise ValueError(
            f"Invalid PPO batch split: num_envs({num_envs}) * num_steps_per_env({num_steps_per_env}) "
            f"< num_mini_batches({num_minibatches})."
        )

    if env.dt <= 0:
        raise ValueError(f"Invalid sim dt: {env.dt}.")
    if env.max_episode_length <= 0:
        raise ValueError(f"Invalid max_episode_length: {env.max_episode_length}.")
    if env.num_actions != 4:
        raise ValueError(f"Expected 4 actions for quad mixer, got {env.num_actions}.")

    check_tensors = {
        "base_init_pos": env.base_init_pos,
        "base_init_quat": env.base_init_quat,
    }
    for name, tensor in check_tensors.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite tensor in preflight: {name}.")

    obs_zero = env.observation_spec.zero(device=str(env.device))
    lidar_vector_dim = int(getattr(PPO, "LIDAR_VECTOR_DIM", 3200))
    if int(getattr(env, "lidar_sector_dim", -1)) != lidar_vector_dim:
        raise ValueError(
            f"Sector CNN requires lidar_sector_dim={lidar_vector_dim}, "
            f"got {getattr(env, 'lidar_sector_dim', None)}."
        )
    lidar_type = str(getattr(env, "lidar_cfg", {}).get("type", "")).lower()
    livox_types = {"avia", "horizon", "hap", "mid360", "mid40", "mid70", "tele"}
    if lidar_type not in livox_types:
        raise ValueError(
            f"Paper lidar pipeline only supports Livox solid-state sensors, got lidar.type={lidar_type!r}."
        )
    min_lidar_rays = 10000
    lidar_num_rays = int(getattr(env, "lidar_num_rays", 0))
    if lidar_num_rays < min_lidar_rays:
        raise ValueError(
            f"Lidar ray count too low for Mid-360 pipeline: got {lidar_num_rays}, "
            f"expected >= {min_lidar_rays}."
        )
    lidar_shape = (num_envs, lidar_vector_dim)
    required_obs_shapes = {
        ("observation", "state"): (num_envs, 17),
        ("observation", "lidar"): lidar_shape,
        ("observation", "history"): (num_envs, 5, 3218),
    }
    for key, expected_shape in required_obs_shapes.items():
        value = obs_zero.get(key)
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"Observation spec mismatch for {'.'.join(key)}: "
                f"expected {expected_shape}, got {tuple(value.shape)}."
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite zeros in observation spec for {'.'.join(key)}.")

    strict_finite_monitor = bool(algo_cfg.get("strict_finite_monitor", True))

    # Guard against impossible start states: fixed respawn + goal ranges outside rel termination bounds.
    respawn_mode = str(getattr(env, "episode_cfg", {}).get("respawn_mode", "outer_ring"))
    if respawn_mode == "fixed":
        init_x = float(env.base_init_pos[0].item())
        init_y = float(env.base_init_pos[1].item())
        init_z = float(env.base_init_pos[2].item())
        cmd_cfg = getattr(env, "command_cfg", {})
        term_cfg = getattr(env, "termination_cfg", {})

        x_range = cmd_cfg.get("pos_x_range", [init_x, init_x])
        y_range = cmd_cfg.get("pos_y_range", [init_y, init_y])
        z_range = cmd_cfg.get("pos_z_range", [init_z, init_z])

        max_init_rel_x = max(abs(float(x_range[0]) - init_x), abs(float(x_range[1]) - init_x))
        max_init_rel_y = max(abs(float(y_range[0]) - init_y), abs(float(y_range[1]) - init_y))
        max_init_rel_z = max(abs(float(z_range[0]) - init_z), abs(float(z_range[1]) - init_z))

        max_rel_x = float(term_cfg.get("max_rel_x", 8.0))
        max_rel_y = float(term_cfg.get("max_rel_y", 8.0))
        max_rel_z = float(term_cfg.get("max_rel_z", 2.0))

        viols = []
        if max_init_rel_x > max_rel_x:
            viols.append(f"x: init_rel_max={max_init_rel_x:.3f} > max_rel_x={max_rel_x:.3f}")
        if max_init_rel_y > max_rel_y:
            viols.append(f"y: init_rel_max={max_init_rel_y:.3f} > max_rel_y={max_rel_y:.3f}")
        if max_init_rel_z > max_rel_z:
            viols.append(f"z: init_rel_max={max_init_rel_z:.3f} > max_rel_z={max_rel_z:.3f}")
        if viols:
            raise ValueError(
                "Inconsistent fixed-respawn config: goal command ranges can violate termination bounds at reset. "
                + "; ".join(viols)
            )

    print(
        "[preflight] "
        f"num_envs={num_envs}, num_steps_per_env={num_steps_per_env}, "
        f"num_mini_batches={num_minibatches}, strict_finite_monitor={strict_finite_monitor}"
    )
    physical_steps_per_update = num_steps_per_env * int(getattr(env, "hold_steps", 1))
    print(
        "[preflight] rollout="
        f"policy_steps_per_update={num_steps_per_env}, "
        f"hold_steps={getattr(env, 'hold_steps', 1)}, "
        f"physical_steps_per_update={physical_steps_per_update}"
    )
    print(
        "[preflight] control_timing="
        f"dt={env.dt}, policy_dt={getattr(env, 'policy_dt', env.dt)}, "
        f"control_hz={getattr(env, 'control_hz', 0.0)}, "
        f"effective_control_hz={getattr(env, 'effective_control_hz', 1.0 / env.dt)}"
    )
    print(
        "[preflight] lidar_representation="
        f"sector({env.sector_az_bins}x{env.sector_el_bins}={env.lidar_sector_dim}), "
        f"lidar_type={lidar_type}, lidar_num_rays={lidar_num_rays}, "
        f"history_hz={env.history_hz}, history_k={env.history_k}, "
        f"distance_cap_m={env.distance_cap_m}, unknown_base={env.unknown_base}, "
        f"no_hit_threshold={env.no_hit_threshold}, sample_interval={env.history_sample_interval}"
    )
    print("[preflight] sector_cnn=True, history=5x100ms, gru=128, shared_backbone=False, action_head=beta")
    return strict_finite_monitor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="navigation3d")
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("-B", "--num_envs", type=int, default=64)
    parser.add_argument("--max_iterations", type=int, default=3000)
    parser.add_argument(
        "--resume_ckpt",
        type=str,
        default=None,
        help="Path to checkpoint file (e.g., logs/.../model_3000.pt) to resume training from.",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gs.init(seed=args.seed, backend=gs.cpu if args.device == "cpu" else gs.gpu, logging_level="error")

    # 带时间戳的日志目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    log_dir = f"{current_dir}/logs/{args.exp_name}_{timestamp}"

    os.makedirs(log_dir, exist_ok=False)
    args.log_dir = log_dir

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = process_config(
        args, current_dir
    )
    # 创建 HoverEnv（point_rl TensorDict-native）
    env = HoverEnv(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=args.vis, device=args.device,
    )

    # 包装为 TorchRLEnvAdapter
    env_adapter = TorchRLEnvAdapter(env)

    algo_cfg, _, runner_cfg, policy, runner = build_policy_and_runner(
        train_cfg=train_cfg,
        env_adapter=env_adapter,
        device=args.device,
        log_dir=log_dir,
        max_iterations=args.max_iterations,
    )
    strict_finite_monitor = _run_preflight_checks(env, algo_cfg, runner_cfg, args)

    if algo_cfg.get("hover_init", False) and not args.resume_ckpt:
        # A symmetric Beta distribution centers each action at 0.5.
        assert env_cfg['action']['twr_max'] == 2.0
        for layer in (policy.actor_head.alpha_layer, policy.actor_head.beta_layer):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.constant_(layer.bias, 4.)

    if args.resume_ckpt:
        resume_path = Path(args.resume_ckpt)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        ckpt_meta = torch.load(str(resume_path), map_location="cpu")
        expected_arch = getattr(policy, "arch_version", None)
        ckpt_arch = ckpt_meta.get("arch_version", None)
        if expected_arch is not None and ckpt_arch != expected_arch:
            raise ValueError(
                f"Checkpoint arch_version mismatch: expected {expected_arch}, got {ckpt_arch}. "
                "Legacy checkpoints are not supported by the current network; please retrain."
            )
        runner.load(str(resume_path))
        print(f"resumed from checkpoint: {resume_path} (iteration={runner._iter})")
        if runner_cfg.max_iterations <= runner._iter:
            raise ValueError(
                f"--max_iterations ({runner_cfg.max_iterations}) must be greater than loaded iteration ({runner._iter})."
            )
    runner.strict_finite_monitor = strict_finite_monitor

    # 保存配置
    pickle.dump(
        [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg],
        open(f"{log_dir}/cfgs.pkl", "wb"),
    )

    # 训练循环
    start_iter = runner._iter
    for _ in range(start_iter + 1, runner_cfg.max_iterations + 1):
        runner.learn()
        if env.on_iteration_end(runner._iter):
            runner.reset_rollout()

        if runner._iter % runner_cfg.save_interval == 0:
            runner.save(f"{log_dir}/model_{runner._iter}.pt")

    # 最终保存
    runner.save(f"{log_dir}/model_{runner_cfg.max_iterations}.pt")
    runner.close()
    print(f"model saved to {log_dir}/model_{runner_cfg.max_iterations}.pt")


if __name__ == "__main__":
    main()
