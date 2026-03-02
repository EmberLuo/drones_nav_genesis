import argparse
import pickle
from pathlib import Path

import torch
from tensordict import TensorDict
from envs.hover_env import HoverEnv
from point_rl.point_rl.adapters import TorchRLEnvAdapter

import genesis as gs
from utils.rl_builder import build_policy_and_runner


def resolve_log_dir(exp_name: str) -> Path:
    """解析日志目录，查找对应的 cfgs.pkl 文件。"""
    base = Path("logs")
    direct = base / exp_name
    if (direct / "cfgs.pkl").is_file():
        return direct

    candidates = sorted(base.glob(f"{exp_name}_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        if (path / "cfgs.pkl").is_file():
            return path

    raise FileNotFoundError(
        f"No cfgs.pkl found for exp_name '{exp_name}'. "
        f"Checked {direct} and {len(candidates)} timestamped directories."
    )


def find_latest_checkpoint(log_dir: Path) -> int:
    """查找最新的 checkpoint iteration number。

    Args:
        log_dir: 日志目录

    Returns:
        最新的 iteration 编号
    """
    ckpt_files = list(log_dir.glob("model_*.pt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoint files found in {log_dir}")

    # 提取 iteration number 并排序
    iterations = []
    for f in ckpt_files:
        try:
            it = int(f.name.replace("model_", "").replace(".pt", ""))
            iterations.append((it, f))
        except ValueError:
            continue

    if not iterations:
        raise FileNotFoundError(f"Cannot parse checkpoint files in {log_dir}")

    # 返回最新的
    latest_iter, _ = sorted(iterations, key=lambda x: x[0], reverse=True)[0]
    return latest_iter


def get_deterministic_action(policy, obs_td):
    """获取确定性动作（由策略分布的确定性模式输出）。"""
    policy.eval()
    with torch.no_grad():
        td = policy.act(obs_td.clone(), deterministic=True)
    # 返回归一化动作（已经在 [0,1] 范围内）
    return td["agents", "action"]


def build_action_td(action: torch.Tensor, num_envs: int, device: str = "cuda:0") -> TensorDict:
    """构建 point_rl 格式的 action TensorDict。

    Args:
        action: 动作张量，shape [1, 4] 或 [4]
        num_envs: 环境数量
        device: 设备

    Returns:
        TensorDict with ("agents", "action"): [num_envs, 4]
    """
    if action.dim() == 1:
        action = action.unsqueeze(0)  # [1, 4]

    return TensorDict({
        ("agents", "action"): action.expand(num_envs, -1).to(device),
    }, batch_size=num_envs)


def get_termination_reasons(env, env_id: int = 0) -> list[str]:
    """Collect active termination reason keys for one environment index."""
    reasons = getattr(env, "termination_reasons", None)
    if not isinstance(reasons, dict):
        return []

    active = []
    for key, value in reasons.items():
        if not torch.is_tensor(value) or value.dtype != torch.bool:
            continue
        if value.ndim == 0:
            is_active = bool(value.item())
        else:
            if value.shape[0] <= env_id:
                continue
            is_active = bool(value[env_id].item())
        if is_active:
            active.append(key)
    return active


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="waypoint_passing")
    parser.add_argument("--ckpt", type=int, default=-1, help="Checkpoint iteration number, -1 for latest")
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--num_episodes", type=int, default=0, help="Number of episodes to run, 0 for infinite loop")
    args = parser.parse_args()

    gs.init()

    log_dir = resolve_log_dir(args.exp_name)

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(log_dir / "cfgs.pkl", "rb"))
    reward_cfg["reward_scales"] = {}

    env_cfg.setdefault("scene", {})
    env_cfg["scene"]["show_target"] = True
    env_cfg["scene"]["show_camera"] = args.record
    env_cfg["scene"]["max_visualize_fps"] = 60
    env_cfg["scene"]["rendered_envs"] = 1

    # 创建 HoverEnv（point_rl TensorDict-native）
    env = HoverEnv(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
    )

    # 包装为 TorchRLEnvAdapter
    env_adapter = TorchRLEnvAdapter(env)

    _, _, _, policy, runner = build_policy_and_runner(
        train_cfg=train_cfg,
        env_adapter=env_adapter,
        device="cuda:0",
        log_dir=None,
    )

    # 加载 checkpoint
    if args.ckpt == -1:
        args.ckpt = find_latest_checkpoint(log_dir)
    ckpt_path = log_dir / f"model_{args.ckpt}.pt"
    print(f"Loading checkpoint: {ckpt_path}")
    runner.load(str(ckpt_path))

    # 评估
    max_sim_step = int(env_cfg["episode"]["length_s"] * env_cfg["scene"]["max_visualize_fps"])

    with torch.no_grad():
        if args.record:
            env.cam.start_recording()

        episode_count = 0
        step_count = 0

        while True:
            # 如果指定了 episode 数量且达到则退出
            if args.num_episodes > 0 and episode_count >= args.num_episodes:
                break

            episode_count += 1
            step_count = 0

            obs = env.reset()  # TensorDict

            while step_count < max_sim_step:
                # 获取确定性动作
                action = get_deterministic_action(policy, obs)

                # 构造 action TensorDict
                action_td = build_action_td(action, env.num_envs, "cuda:0")

                # 执行 step
                transition = env.step(action_td)

                # 检查是否结束
                if transition["next", "done"].item():
                    terminated = transition["next", "terminated"].item()
                    truncated = transition["next", "truncated"].item()

                    if terminated:
                        reasons = get_termination_reasons(env, env_id=0)
                        reasons_text = ", ".join(reasons) if reasons else "unknown"
                        print(
                            f"Episode {episode_count}: terminated at step {step_count} "
                            f"(reasons: {reasons_text})"
                        )
                    elif truncated:
                        print(f"Episode {episode_count}: truncated (timeout) at step {step_count}")
                    else:
                        print(f"Episode {episode_count}: done at step {step_count}")
                    break

                step_count += 1
                obs = transition["next"]

                if args.record:
                    env.cam.render()

        if args.record:
            env.cam.stop_recording(
                save_to_filename=str(log_dir / "video.mp4"),
                fps=env_cfg["scene"]["max_visualize_fps"],
            )
            print(f"Video saved to {log_dir / 'video.mp4'}")

        print(f"Completed {episode_count} episodes")


if __name__ == "__main__":
    main()
