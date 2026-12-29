import json
import math
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from envs.hover_env import HoverEnv
from point_rl.point_rl.adapters import TorchRLEnvAdapter

import genesis as gs
from utils.rl_builder import build_policy_and_runner


def resolve_log_dir(exp_name: str) -> Path:
    """Resolve experiment log directory containing cfgs.pkl."""
    base = Path("logs")
    direct = base / exp_name
    if (direct / "cfgs.pkl").is_file():
        return direct

    candidates = sorted(
        base.glob(f"{exp_name}_*"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for path in candidates:
        if (path / "cfgs.pkl").is_file():
            return path

    raise FileNotFoundError(
        f"No cfgs.pkl found for exp_name '{exp_name}'. "
        f"Checked {direct} and {len(candidates)} timestamped directories."
    )


def find_latest_checkpoint(log_dir: Path) -> int:
    """Find latest checkpoint iteration."""
    ckpt_files = list(log_dir.glob("model_*.pt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoint files found in {log_dir}")

    iterations = []
    for f in ckpt_files:
        try:
            it = int(f.name.replace("model_", "").replace(".pt", ""))
            iterations.append((it, f))
        except ValueError:
            continue

    if not iterations:
        raise FileNotFoundError(f"Cannot parse checkpoint files in {log_dir}")

    latest_iter, _ = sorted(iterations, key=lambda x: x[0], reverse=True)[0]
    return latest_iter


def get_deterministic_action(policy, obs_td):
    """Get deterministic policy action."""
    policy.eval()
    with torch.no_grad():
        td = policy.act(obs_td.clone(), deterministic=True)
    return td["action"]


def build_action_td(
    action: torch.Tensor, num_envs: int, device: str = "cuda:0"
) -> TensorDict:
    """Build point_rl action TensorDict."""
    if action.dim() == 1:
        action = action.unsqueeze(0)
    return TensorDict(
        {
            "action": action.expand(num_envs, -1).to(device),
        },
        batch_size=num_envs,
    )


def get_termination_reasons(env, env_id: int = 0) -> list[str]:
    """Collect active termination reasons for one environment."""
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    core = parser.add_argument_group("Core")
    core.add_argument("-e", "--exp_name", type=str, default="navigation3d")
    core.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    core.add_argument('--headless', action='store_true')
    core.add_argument('--seed', type=int, default=10042)
    core.add_argument('--final_stage', action='store_true')
    core.add_argument(
        "--ckpt",
        type=int,
        default=-1,
        help="Checkpoint iteration number, -1 for latest.",
    )
    core.add_argument("--record", action="store_true", default=False)
    core.add_argument(
        "--num_episodes", type=int, default=10, help="Number of episodes, 0 for infinite."
    )

    genesis_debug = parser.add_argument_group("Genesis Debug")
    genesis_debug.add_argument(
        "--genesis_draw_sector_nearest",
        action="store_true",
        default=False,
        help="Draw history-chain per-sector nearest points in Genesis viewer.",
    )
    genesis_debug.add_argument(
        "--genesis_draw_radius",
        type=float,
        default=0.0,
        help="Point radius for Genesis debug spheres; <=0 means auto.",
    )

    plot_debug = parser.add_argument_group("Matplotlib Debug")
    plot_debug.add_argument(
        "--plot_enable",
        action="store_true",
        default=False,
        help="Enable live matplotlib debug plots.",
    )
    plot_debug.add_argument(
        "--plot_start_step",
        type=int,
        default=300,
        help="Start plotting at this policy-step index in each episode.",
    )
    plot_debug.add_argument(
        "--plot_stride_policy",
        type=int,
        default=1,
        help="Plot/save every N policy steps after plot_start_step.",
    )
    plot_debug.add_argument(
        "--plot_hist_max_points",
        type=int,
        default=30000,
        help="Max history points to keep for plotting/saving per step.",
    )
    plot_debug.add_argument(
        "--plot_frame",
        type=str,
        default="both",
        choices=("body", "world", "both"),
        help="Which coordinate frame views to draw in matplotlib.",
    )

    export = parser.add_argument_group("Data Export")
    export.add_argument(
        "--plot_save_npz",
        action="store_true",
        default=False,
        help="Save plotted debug arrays to compressed NPZ files.",
    )
    export.add_argument(
        "--plot_save_dir",
        type=str,
        default="",
        help="Directory for NPZ files; default: <log_dir>/eval_debug_npz.",
    )

    # Legacy aliases (kept for backward compatibility).
    parser.add_argument(
        "--plot_hist_body",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--plot_hist_step",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--show_sector_nearest",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )

    return parser


def apply_legacy_aliases(args):
    if args.plot_hist_body:
        if not args.plot_enable:
            args.plot_enable = True
        print("[deprecation] --plot_hist_body is deprecated; use --plot_enable.")
    if args.plot_hist_step is not None:
        args.plot_start_step = int(args.plot_hist_step)
        print("[deprecation] --plot_hist_step is deprecated; use --plot_start_step.")
    if args.show_sector_nearest:
        if not args.genesis_draw_sector_nearest:
            args.genesis_draw_sector_nearest = True
        print(
            "[deprecation] --show_sector_nearest is deprecated; "
            "use --genesis_draw_sector_nearest."
        )
    args.plot_stride_policy = max(1, int(args.plot_stride_policy))


def _sample_points(points: torch.Tensor, max_points: int) -> torch.Tensor:
    if points.numel() == 0:
        return points
    if int(points.shape[0]) <= int(max_points):
        return points
    sample_idx = torch.randperm(points.shape[0], device=points.device)[: int(max_points)]
    return points[sample_idx]


def _empty_points(device: torch.device) -> torch.Tensor:
    return torch.zeros((0, 3), device=device, dtype=torch.float32)


def _gather_step_debug(
    env,
    env_id: int = 0,
    max_history_points: int = 30000,
):
    """Run history-chain debug once and prepare all reusable arrays for this step."""
    if not hasattr(env, "_compute_single_env_history_sector_debug"):
        return None

    bundle = env._compute_single_env_history_sector_debug(
        env_id=env_id, include_world_points=True
    )
    if bundle is None:
        return None

    endpoint_body = bundle["endpoint_body"]
    hit_mask = bundle["hit_mask"]
    history_points_body = endpoint_body[hit_mask]
    history_points_body = _sample_points(history_points_body, max_history_points)

    nearest_points_body = bundle["nearest_points_body"]
    nearest_points_world = bundle["nearest_points_world"]
    nearest_sector_idx = bundle["nearest_sector_idx"]
    has_hit = bundle["has_hit"]

    return {
        "history_points_body": history_points_body,
        "nearest_points_body": nearest_points_body,
        "nearest_points_world": nearest_points_world,
        "nearest_sector_idx": nearest_sector_idx,
        "has_hit": has_hit,
        "sector_values": bundle.get("sector_values", None),
    }


def _plot_set_3d_equal_aspect(ax, pts: torch.Tensor):
    if pts.numel() == 0:
        ax.set_box_aspect((1.0, 1.0, 1.0))
        return
    spans = torch.clamp(pts.max(dim=0).values - pts.min(dim=0).values, min=1e-3)
    ax.set_box_aspect((float(spans[0]), float(spans[1]), float(spans[2])))


def _init_plot_context(plt):
    plt.ion()
    fig = plt.figure(figsize=(14, 10))
    ax_hist_3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax_near_3d = fig.add_subplot(2, 2, 2, projection="3d")
    ax_body_xy = fig.add_subplot(2, 2, 3)
    ax_world_xy = fig.add_subplot(2, 2, 4)
    plot_state = {"closed": False}

    def _on_close(_event):
        plot_state["closed"] = True

    fig.canvas.mpl_connect("close_event", _on_close)
    plt.show(block=False)
    fig.canvas.draw()
    fig.canvas.flush_events()
    return {
        "fig": fig,
        "ax_hist_3d": ax_hist_3d,
        "ax_near_3d": ax_near_3d,
        "ax_body_xy": ax_body_xy,
        "ax_world_xy": ax_world_xy,
        "plt": plt,
        "state": plot_state,
    }


def _plot_ctx_alive(plot_ctx) -> bool:
    state = plot_ctx.get("state", {})
    if bool(state.get("closed", False)):
        return False
    fig = plot_ctx.get("fig", None)
    if fig is None:
        return False
    try:
        return bool(plot_ctx["plt"].fignum_exists(fig.number))
    except Exception:
        return False


def _update_plot_context(
    plot_ctx,
    history_points_body: torch.Tensor,
    nearest_points_body: torch.Tensor,
    nearest_points_world: torch.Tensor,
    episode_idx: int,
    step_idx: int,
    frame_mode: str = "both",
):
    if not _plot_ctx_alive(plot_ctx):
        return False

    fig = plot_ctx["fig"]
    ax_hist_3d = plot_ctx["ax_hist_3d"]
    ax_near_3d = plot_ctx["ax_near_3d"]
    ax_body_xy = plot_ctx["ax_body_xy"]
    ax_world_xy = plot_ctx["ax_world_xy"]
    plt = plot_ctx["plt"]

    ax_hist_3d.cla()
    ax_near_3d.cla()
    ax_body_xy.cla()
    ax_world_xy.cla()

    body_enabled = frame_mode in ("body", "both")
    world_enabled = frame_mode in ("world", "both")

    if body_enabled:
        if history_points_body.numel() > 0:
            pts = history_points_body.detach().cpu()
            ax_hist_3d.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, c="tab:gray", alpha=0.8)
            _plot_set_3d_equal_aspect(ax_hist_3d, pts)
            ax_hist_3d.set_proj_type("ortho")
        else:
            ax_hist_3d.text2D(0.2, 0.5, "No history hit points", transform=ax_hist_3d.transAxes)
        ax_hist_3d.set_title("A. History Points (Body, 3D)")
        ax_hist_3d.set_xlabel("x_body")
        ax_hist_3d.set_ylabel("y_body")
        ax_hist_3d.set_zlabel("z_body")

        if nearest_points_body.numel() > 0:
            pts = nearest_points_body.detach().cpu()
            ax_near_3d.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=5, c="tab:red", alpha=0.9)
            _plot_set_3d_equal_aspect(ax_near_3d, pts)
            ax_near_3d.set_proj_type("ortho")
        else:
            ax_near_3d.text2D(0.15, 0.5, "No nearest sector points", transform=ax_near_3d.transAxes)
        ax_near_3d.set_title("B. History Sector-Nearest (Body, 3D)")
        ax_near_3d.set_xlabel("x_body")
        ax_near_3d.set_ylabel("y_body")
        ax_near_3d.set_zlabel("z_body")

        if history_points_body.numel() > 0:
            pts_h = history_points_body.detach().cpu()
            ax_body_xy.scatter(pts_h[:, 0], pts_h[:, 1], s=1, c="tab:gray", alpha=0.35, label="history")
        if nearest_points_body.numel() > 0:
            pts_n = nearest_points_body.detach().cpu()
            ax_body_xy.scatter(pts_n[:, 0], pts_n[:, 1], s=8, c="tab:red", alpha=0.9, label="sector-nearest")
        ax_body_xy.set_title("C. Body XY Overlay")
        ax_body_xy.set_xlabel("x_body")
        ax_body_xy.set_ylabel("y_body")
        ax_body_xy.set_aspect("equal", adjustable="box")
        ax_body_xy.grid(True, alpha=0.3)
        if history_points_body.numel() > 0 or nearest_points_body.numel() > 0:
            ax_body_xy.legend(loc="upper right", fontsize=8)
    else:
        ax_hist_3d.text2D(0.2, 0.5, "Disabled by --plot_frame", transform=ax_hist_3d.transAxes)
        ax_hist_3d.set_title("A. History Points (Body, 3D)")
        ax_near_3d.text2D(0.2, 0.5, "Disabled by --plot_frame", transform=ax_near_3d.transAxes)
        ax_near_3d.set_title("B. History Sector-Nearest (Body, 3D)")
        ax_body_xy.text(0.2, 0.5, "Disabled by --plot_frame", transform=ax_body_xy.transAxes)
        ax_body_xy.set_title("C. Body XY Overlay")

    if world_enabled:
        if nearest_points_world.numel() > 0:
            pts_w = nearest_points_world.detach().cpu()
            ax_world_xy.scatter(pts_w[:, 0], pts_w[:, 1], s=8, c="tab:orange", alpha=0.9)
        else:
            ax_world_xy.text(0.2, 0.5, "No world nearest points", transform=ax_world_xy.transAxes)
        ax_world_xy.set_title("D. History Sector-Nearest (World XY)")
        ax_world_xy.set_xlabel("x_world")
        ax_world_xy.set_ylabel("y_world")
        ax_world_xy.set_aspect("equal", adjustable="box")
        ax_world_xy.grid(True, alpha=0.3)
    else:
        ax_world_xy.text(0.2, 0.5, "Disabled by --plot_frame", transform=ax_world_xy.transAxes)
        ax_world_xy.set_title("D. History Sector-Nearest (World XY)")

    fig.suptitle(
        f"Episode {episode_idx}, policy_step {step_idx} | "
        f"history={history_points_body.shape[0]} nearest={nearest_points_body.shape[0]}"
    )
    try:
        plt.tight_layout()
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(0.001)
    except Exception:
        return False
    return True


def _save_debug_npz(
    save_dir: Path,
    episode_idx: int,
    step_idx: int,
    history_points_body: torch.Tensor,
    nearest_points_body: torch.Tensor,
    nearest_points_world: torch.Tensor,
    nearest_sector_idx: torch.Tensor,
    env,
):
    save_dir.mkdir(parents=True, exist_ok=True)
    file_path = save_dir / f"ep_{episode_idx:04d}_step_{step_idx:05d}.npz"
    np.savez_compressed(
        file_path,
        history_points_body=history_points_body.detach().cpu().numpy().astype(np.float32, copy=False),
        nearest_points_body=nearest_points_body.detach().cpu().numpy().astype(np.float32, copy=False),
        nearest_points_world=nearest_points_world.detach().cpu().numpy().astype(np.float32, copy=False),
        nearest_sector_idx=nearest_sector_idx.detach().cpu().numpy().astype(np.int64, copy=False),
        episode_idx=np.asarray([episode_idx], dtype=np.int32),
        step_idx=np.asarray([step_idx], dtype=np.int32),
        policy_dt=np.asarray([float(getattr(env, "policy_dt", 0.0))], dtype=np.float32),
        history_sample_interval=np.asarray(
            [int(getattr(env, "history_sample_interval", 0))], dtype=np.int32
        ),
        lidar_num_rays=np.asarray([int(getattr(env, "lidar_num_rays", 0))], dtype=np.int32),
        sector_az_bins=np.asarray([int(getattr(env, "sector_az_bins", 0))], dtype=np.int32),
        sector_el_bins=np.asarray([int(getattr(env, "sector_el_bins", 0))], dtype=np.int32),
    )


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    apply_legacy_aliases(args)

    plt = None
    plot_ctx = None
    if args.plot_enable:
        try:
            import matplotlib.pyplot as _plt  # type: ignore

            plt = _plt
            plot_ctx = _init_plot_context(plt)
        except Exception as exc:
            print(f"[plot_enable] matplotlib unavailable, disable plotting: {exc}")
            args.plot_enable = False

    if args.num_episodes < 0 or (args.headless and (args.plot_enable or args.genesis_draw_sector_nearest)):
        parser.error('Check episode count and disable interactive plots in headless mode')
    gs.init(seed=args.seed, backend=gs.cpu if args.device == 'cpu' else gs.gpu, logging_level="error")

    log_dir = resolve_log_dir(args.exp_name)
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(
        open(log_dir / "cfgs.pkl", "rb")
    )
    if "gates" not in env_cfg.get("obstacles", {}).get("static", {}):
        raise ValueError("Select a 3D navigation run with -e navigation3d. Legacy maps lack 3D geometry.")
    reward_cfg["reward_scales"] = {}

    env_cfg.setdefault("scene", {})
    env_cfg["scene"]["show_target"] = not args.headless
    env_cfg["scene"]["show_camera"] = args.record
    env_cfg["scene"]["max_visualize_fps"] = 60
    env_cfg["scene"]["rendered_envs"] = 1

    env = HoverEnv(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=not args.headless, device=args.device,
    )
    if args.genesis_draw_sector_nearest:
        # Avoid mixing raw lidar points with sector-nearest debug points.
        env.enable_lidar_vis = False

    env_adapter = TorchRLEnvAdapter(env)

    _, _, _, policy, runner = build_policy_and_runner(
        train_cfg=train_cfg,
        env_adapter=env_adapter,
        device=args.device,
        log_dir=None,
    )

    if args.ckpt == -1:
        args.ckpt = find_latest_checkpoint(log_dir)
    ckpt_path = log_dir / f"model_{args.ckpt}.pt"
    print(f"Loading checkpoint: {ckpt_path}")
    runner.load(str(ckpt_path))

    if args.final_stage:
        env.restore_curriculum(dict(env.curriculum_state(), distance=len(env.goal_distance_stages_m)-1,
                                    density=len(env.static_curriculum_stages)-1, history=[]))
    max_sim_step = math.ceil(env.max_episode_length / env.hold_steps)
    counts = dict.fromkeys(('target_reached', 'static_collision', 'crash', 'timeout', 'world_boundary_violation'), 0)
    completed = 0
    debug_enabled = bool(
        args.genesis_draw_sector_nearest or args.plot_enable or args.plot_save_npz
    )

    if args.plot_save_npz:
        if args.plot_save_dir:
            npz_dir = Path(args.plot_save_dir)
        else:
            npz_dir = log_dir / "eval_debug_npz"
        npz_dir.mkdir(parents=True, exist_ok=True)
        print(f"[npz] saving debug data to: {npz_dir}")
    else:
        npz_dir = None

    with torch.no_grad():
        if args.record:
            env.cam.start_recording(save_to_filename=str(log_dir / 'video.mp4'), fps=1/env.policy_dt)

        episode_count = 0
        no_history_warned = False
        plot_refresh_count = 0
        stop_eval = False

        while True:
            if stop_eval:
                break
            if args.num_episodes > 0 and episode_count >= args.num_episodes:
                break

            episode_count += 1
            step_count = 0
            env.refresh_map()
            obs = env.reset()

            while step_count < max_sim_step:
                action = get_deterministic_action(policy, obs)
                action_td = build_action_td(action, env.num_envs, args.device)
                try:
                    transition = env.step(action_td)
                except gs.GenesisException as exc:
                    if "Viewer closed" in str(exc):
                        print("[eval] Genesis viewer closed by user. Stop evaluation loop.")
                        stop_eval = True
                        break
                    raise
                curr_step = step_count + 1

                debug_bundle = None
                if debug_enabled:
                    debug_bundle = _gather_step_debug(
                        env,
                        env_id=0,
                        max_history_points=int(args.plot_hist_max_points),
                    )

                if args.genesis_draw_sector_nearest:
                    env.scene.clear_debug_objects()
                    if (
                        debug_bundle is not None
                        and debug_bundle["nearest_points_world"] is not None
                        and debug_bundle["nearest_points_world"].numel() > 0
                    ):
                        draw_radius = float(args.genesis_draw_radius)
                        if draw_radius <= 0.0:
                            draw_radius = max(
                                0.5 * float(getattr(env, "lidar_point_radius", 0.015)),
                                0.005,
                            )
                        env.scene.draw_debug_spheres(
                            poss=debug_bundle["nearest_points_world"],
                            radius=draw_radius,
                            color=(1.0, 0.45, 0.2, 0.85),
                        )

                due = (
                    curr_step >= int(args.plot_start_step)
                    and ((curr_step - int(args.plot_start_step)) % int(args.plot_stride_policy) == 0)
                )
                if due and (args.plot_enable or args.plot_save_npz):
                    if debug_bundle is None or not bool(debug_bundle["has_hit"].any().item()):
                        if not no_history_warned:
                            print(
                                f"[history_debug] episode={episode_count} step={curr_step}: "
                                "no valid history/hit points."
                            )
                            no_history_warned = True
                        history_points_body = _empty_points(env.device)
                        nearest_points_body = _empty_points(env.device)
                        nearest_points_world = _empty_points(env.device)
                        nearest_sector_idx = torch.zeros(
                            (0,), device=env.device, dtype=torch.long
                        )
                    else:
                        history_points_body = debug_bundle["history_points_body"]
                        nearest_points_body = debug_bundle["nearest_points_body"]
                        nearest_points_world = debug_bundle["nearest_points_world"]
                        nearest_sector_idx = debug_bundle["nearest_sector_idx"]

                    if args.plot_enable and plot_ctx is not None:
                        updated = _update_plot_context(
                            plot_ctx=plot_ctx,
                            history_points_body=history_points_body,
                            nearest_points_body=nearest_points_body,
                            nearest_points_world=nearest_points_world,
                            episode_idx=episode_count,
                            step_idx=curr_step,
                            frame_mode=str(args.plot_frame),
                        )
                        if not updated:
                            print("[plot] figure closed/unavailable, disable matplotlib plotting.")
                            args.plot_enable = False
                            plot_ctx = None
                        else:
                            plot_refresh_count += 1
                            if plot_refresh_count == 1 or (plot_refresh_count % 25 == 0):
                                print(
                                    f"[plot] refresh#{plot_refresh_count} "
                                    f"ep={episode_count} step={curr_step} "
                                    f"hist={history_points_body.shape[0]} "
                                    f"nearest={nearest_points_body.shape[0]}",
                                    flush=True,
                                )

                    if args.plot_save_npz and npz_dir is not None:
                        _save_debug_npz(
                            save_dir=npz_dir,
                            episode_idx=episode_count,
                            step_idx=curr_step,
                            history_points_body=history_points_body,
                            nearest_points_body=nearest_points_body,
                            nearest_points_world=nearest_points_world,
                            nearest_sector_idx=nearest_sector_idx,
                            env=env,
                        )

                if transition["next", "done"].item():
                    completed += 1
                    for key in counts:
                        counts[key] += int(env.termination_reasons[key][0].item())
                    terminated = transition["next", "terminated"].item()
                    truncated = transition["next", "truncated"].item()

                    if terminated:
                        reasons = get_termination_reasons(env, env_id=0)
                        reasons_text = ", ".join(reasons) if reasons else "unknown"
                        print(
                            f"Episode {episode_count}: terminated at step {curr_step} "
                            f"(reasons: {reasons_text})"
                        )
                    elif truncated:
                        print(f"Episode {episode_count}: truncated (timeout) at step {curr_step}")
                    else:
                        print(f"Episode {episode_count}: done at step {curr_step}")
                    break

                step_count += 1
                obs = transition["next"]

        if args.record:
            env.cam.stop_recording()
            print(f"Video saved to {log_dir / 'video.mp4'}")

        if args.plot_enable and plot_ctx is not None:
            try:
                plot_ctx["plt"].ioff()
            except Exception:
                pass

        print(json.dumps(dict(episodes=completed, seed=args.seed, distance=env.current_goal_distance_m,
                              obstacles=env.current_static_obstacle_count,
                              rates={k: v/completed for k,v in counts.items()} if completed else {})))
        runner.close()


if __name__ == "__main__":
    main()
