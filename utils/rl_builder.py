from navrl_rl.navrl_rl import (
    PPO,
    PPOConfig,
    RunnerConfig,
    OnPolicyRunner,
    ActorConfig,
    CriticConfig,
)


def build_policy_and_runner(train_cfg, env_adapter, device="cuda:0", log_dir=None, max_iterations=None):
    algo_cfg = train_cfg.get("algorithm", train_cfg)
    runner_cfg_dict = train_cfg.get("runner", {})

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
    )

    runner_max_iterations = int(max_iterations) if max_iterations is not None else int(
        runner_cfg_dict.get("max_iterations", 800)
    )
    runner_cfg = RunnerConfig(
        num_steps_per_env=int(runner_cfg_dict.get("num_steps_per_env", 100)),
        max_iterations=runner_max_iterations,
        save_interval=int(runner_cfg_dict.get("save_interval", 100)),
        device=device,
        log_dir=log_dir,
    )

    policy = PPO(
        ppo_cfg,
        env_adapter.observation_spec,
        env_adapter.action_spec,
        device=device,
    )
    runner = OnPolicyRunner(env_adapter, policy, runner_cfg)
    return algo_cfg, ppo_cfg, runner_cfg, policy, runner
