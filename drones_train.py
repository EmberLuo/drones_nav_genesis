import argparse
import os
import pickle
import shutil
from pathlib import Path

import torch
from envs.hover_env import HoverEnv
from navrl_rl.navrl_rl import PPO, PPOConfig, RunnerConfig, OnPolicyRunner, ActorConfig, CriticConfig
from navrl_rl.navrl_rl.adapters import TorchRLEnvAdapter

import genesis as gs
from datetime import datetime
from utils.config import process_config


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
    if not bool(getattr(env, "use_sector_representation", False)):
        raise ValueError("Vector-lidar network requires use_sector_representation=true.")
    if int(getattr(env, "lidar_sector_dim", -1)) != 3200:
        raise ValueError(
            f"Vector-lidar network requires lidar_sector_dim=3200, got {getattr(env, 'lidar_sector_dim', None)}."
        )
    lidar_shape = (num_envs, 3200)
    required_obs_shapes = {
        ("agents", "observation", "state"): (num_envs, 14),
        ("agents", "observation", "lidar"): lidar_shape,
        ("agents", "observation", "dynamic_obstacle"): (num_envs, 1, int(env.num_dynamic_obstacles), 10),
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
        f"history_hz={env.history_hz}, history_k={env.history_k}, "
        f"distance_cap_m={env.distance_cap_m}, unknown_base={env.unknown_base}, "
        f"no_hit_threshold={env.no_hit_threshold}, sample_interval={env.history_sample_interval}"
    )
    print("[preflight] vector_lidar_net=True, shared_backbone=False, action_head=beta")
    return strict_finite_monitor


def main():
    envkey = {
        "waypoint_passing": "s3_env_config",
    }
    trainkey = {
        "waypoint_passing": "s2_train_config",
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="waypoint_passing")
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("-B", "--num_envs", type=int, default=1024)
    parser.add_argument("--max_iterations", type=int, default=30000)
    parser.add_argument(
        "--resume_ckpt",
        type=str,
        default=None,
        help="Path to checkpoint file (e.g., logs/.../model_3000.pt) to resume training from.",
    )
    args = parser.parse_args()

    gs.init(logging_level="error")

    # 带时间戳的日志目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    log_dir = f"logs/{args.exp_name}_{timestamp}"

    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = process_config(
        args, current_dir, envkey, trainkey
    )

    if args.vis:
        env_cfg["scene"]["show_target"] = True

    # 创建 HoverEnv（navrl_rl TensorDict-native）
    env = HoverEnv(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=args.vis,
    )

    # 包装为 TorchRLEnvAdapter
    env_adapter = TorchRLEnvAdapter(env)

    # 提取算法配置
    algo_cfg = train_cfg.get("algorithm", train_cfg)
    policy_cfg = train_cfg.get("policy", {})

    actor_hidden_dims = policy_cfg.get("actor_hidden_dims", [256, 256, 128])
    critic_hidden_dims = policy_cfg.get("critic_hidden_dims", actor_hidden_dims)
    if actor_hidden_dims != critic_hidden_dims:
        print(
            f"[INFO] actor_hidden_dims={actor_hidden_dims}, critic_hidden_dims={critic_hidden_dims} "
            "(network_arch active: these fields are deprecated for network topology)."
        )

    # 构建 PPOConfig（使用嵌套 dataclass）
    ppo_cfg = PPOConfig(
        actor=ActorConfig(
            learning_rate=algo_cfg.get("learning_rate", 0.0003),
            clip_ratio=algo_cfg.get("clip_param", 0.2),
        ),
        critic=CriticConfig(
            learning_rate=algo_cfg.get("learning_rate", 0.0003),
            clip_ratio=algo_cfg.get("clip_param", 0.2),
        ),
        entropy_loss_coefficient=algo_cfg.get("entropy_coef", 0.002),
        training_epoch_num=algo_cfg.get("num_learning_epochs", 5),
        num_minibatches=algo_cfg.get("num_mini_batches", 4),
        gamma=algo_cfg.get("gamma", 0.99),
        lam=algo_cfg.get("lam", 0.95),
        max_grad_norm=algo_cfg.get("max_grad_norm", 1.0),
        log_ratio_clip=algo_cfg.get("log_ratio_clip", 20.0),
        action_eps=algo_cfg.get("action_eps", 1e-4),
        skip_nonfinite_update=bool(algo_cfg.get("skip_nonfinite_update", True)),
        mlp_hidden_dims=list(actor_hidden_dims),
    )

    runner_cfg = RunnerConfig(
        num_steps_per_env=train_cfg.get("runner", {}).get("num_steps_per_env", 100),
        max_iterations=args.max_iterations,
        save_interval=train_cfg.get("runner", {}).get("save_interval", 100),
        gamma=algo_cfg.get("gamma", 0.99),
        lam=algo_cfg.get("lam", 0.95),
        device="cuda:0",
        log_dir=log_dir,
    )
    strict_finite_monitor = _run_preflight_checks(env, algo_cfg, runner_cfg, args)

    # 创建 PPO 和 Runner
    policy = PPO(
        ppo_cfg,
        env_adapter.observation_spec,
        env_adapter.action_spec,
        device="cuda:0"
    )
    runner = OnPolicyRunner(env_adapter, policy, runner_cfg)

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
        env.on_iteration_end()

        if runner._iter % runner_cfg.save_interval == 0:
            runner.save(f"{log_dir}/model_{runner._iter}.pt")

    # 最终保存
    runner.save(f"{log_dir}/model_{runner_cfg.max_iterations}.pt")
    runner.close()
    print(f"model saved to {log_dir}/model_{runner_cfg.max_iterations}.pt")


if __name__ == "__main__":
    main()
