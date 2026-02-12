import argparse
import os
import pickle
import shutil

from envs.hover_env import HoverEnv
from navrl_rl.navrl_rl import PPO, PPOConfig, RunnerConfig, OnPolicyRunner, FeatureExtractorConfig, ActorConfig, CriticConfig
from navrl_rl.navrl_rl.adapters import TorchRLEnvAdapter

import genesis as gs
from datetime import datetime
from utils.config import process_config


def main():
    envkey = {
        "waypoint_passing": "s2_env_config",
    }
    trainkey = {
        "waypoint_passing": "s2_train_config",
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="waypoint_passing")
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("-B", "--num_envs", type=int, default=1024)
    parser.add_argument("--max_iterations", type=int, default=800)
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

    # 构建 PPOConfig（使用嵌套 dataclass）
    ppo_cfg = PPOConfig(
        feature_extractor=FeatureExtractorConfig(
            learning_rate=algo_cfg.get("learning_rate", 0.0003),
            dyn_obs_num=env.dyn_obs_num,
        ),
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

    # 创建 PPO 和 Runner
    policy = PPO(
        ppo_cfg,
        env_adapter.observation_spec,
        env_adapter.action_spec,
        device="cuda:0"
    )
    runner = OnPolicyRunner(env_adapter, policy, runner_cfg)

    # 保存配置
    pickle.dump(
        [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg],
        open(f"{log_dir}/cfgs.pkl", "wb"),
    )

    # 训练循环
    for iter in range(1, runner_cfg.max_iterations + 1):
        runner.learn()
        env.on_iteration_end()

        if iter % runner_cfg.save_interval == 0:
            runner.save(f"{log_dir}/model_{iter}.pt")

    # 最终保存
    runner.save(f"{log_dir}/model_{runner_cfg.max_iterations}.pt")
    runner.close()
    print(f"model saved to {log_dir}/model_{runner_cfg.max_iterations}.pt")


if __name__ == "__main__":
    main()
