from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

from POR_test.replay import make_row, summarize

from .environment import (
    DatasetBundle,
    POROnlineEnvironment,
    create_test_env,
    create_validation_env,
)


def _select_policy_action(
    agent: Any,
    observation: np.ndarray,
    deterministic: bool = True,
) -> np.ndarray:
    """统一适配 SACAgent 的策略接口。"""
    if hasattr(agent, "select_action"):
        action = agent.select_action(
            observation,
            deterministic=deterministic,
        )
    elif hasattr(agent, "actor"):
        tensor = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=agent.device,
        ).unsqueeze(0)
        action = agent.actor.act(
            tensor,
            deterministic=deterministic,
        ).squeeze(0)
    else:
        raise TypeError(
            "agent 需要提供 select_action() 或 actor 属性"
        )

    if torch.is_tensor(action):
        action = action.detach().cpu().numpy()

    return np.asarray(action, dtype=np.float32).reshape(-1)


@torch.no_grad()
def evaluate_closed_loop(
    agent: Any,
    env: POROnlineEnvironment,
    split: str | None = None,
    deterministic: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """在指定环境中按连续时间段完整回放策略。

    Returns:
        metrics:
            包含 Total Reward、冷却能耗、冷却电费、高低温越界率等指标。
        trajectory:
            每个环境时间步的详细记录。
    """
    if split is None:
        split = env.split
    elif split != env.split:
        raise ValueError(f"评估 split={split!r} 与环境 split={env.split!r} 不一致")

    segments = list(env.iter_segments())

    if not segments:
        raise ValueError(
            f"split={split!r} 下没有可评估的连续时间段"
        )

    was_training = getattr(agent, "training", None)
    if hasattr(agent, "eval"):
        agent.eval()

    original_max_episode_steps = env.max_episode_steps
    rows: list[dict[str, Any]] = []
    total_steps = sum(end - start for _, start, end in segments)

    try:
        for month, start_idx, end_idx in segments:
            if end_idx <= start_idx:
                continue

            # 确保完整走完当前连续时间段，不被 episode 长度提前截断
            env.max_episode_steps = int(end_idx - start_idx)

            observation, _ = env.reset(
                options={
                    "month": month,
                    "start_index": int(start_idx),
                }
            )

            while True:
                timestamp = pd.Timestamp(env.current_time)

                action = _select_policy_action(
                    agent,
                    observation,
                    deterministic=deterministic,
                )

                (
                    next_observation,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(action)

                # 评估仅使用原始 reward，避免 reward_scale 影响指标
                raw_reward = float(info.get("raw_reward", reward))

                rack_temperature = np.asarray(
                    env.get_raw_observation()["T_r"],
                    dtype=np.float32,
                ).reshape(-1)

                cooling_power_kw = float(info["cooling_power"])
                cooling_energy_kwh = (
                    cooling_power_kw * float(env.cfg.dt_hours)
                )

                row = make_row(
                    env_cfg=env.cfg,
                    month=month,
                    timestamp=timestamp,
                    reward=raw_reward,
                    cost=float(info["energy_cost"]),
                    rack_temps=rack_temperature,
                )

                row["split"] = split
                row["cooling_power_kw"] = cooling_power_kw
                row["cooling_energy_kwh"] = cooling_energy_kwh
                rows.append(row)
                if progress_callback is not None:
                    progress_callback(len(rows), total_steps)

                observation = next_observation

                if terminated:
                    raise RuntimeError(
                        f"{split} 策略在 {month} {timestamp} "
                        "产生非有限状态并提前终止"
                    )

                if truncated:
                    if env.sample_idx < int(end_idx):
                        raise RuntimeError(
                            f"{split} 策略在 {month} {timestamp} "
                            "因最大步数限制提前截断"
                        )
                    break

    finally:
        env.max_episode_steps = original_max_episode_steps

        if (
            was_training is not None
            and hasattr(agent, "train")
        ):
            agent.train(was_training)

    frame = pd.DataFrame(rows)

    if frame.empty:
        raise ValueError("评估没有产生任何时间步")

    # 复用 POR_test/replay.py 的统计逻辑
    base_metrics, daily = summarize(frame, env.cfg)

    # 补充冷却能耗指标
    total_cooling_energy_kwh = float(
        frame["cooling_energy_kwh"].sum()
    )

    daily_cooling_energy_kwh = float(
        frame.groupby(
            ["month", "date"],
            as_index=False,
        )["cooling_energy_kwh"]
        .sum()["cooling_energy_kwh"]
        .mean()
    )

    metrics: dict[str, float] = {
        **base_metrics,
        "evaluated_days": int(len(daily)),
        "mean_daily_high_violation_count": float(daily["high_count"].mean()),
        "mean_daily_low_violation_count": float(daily["low_count"].mean()),
        "mean_high_violation_count": float(frame["high_count"].mean()),
        "mean_low_violation_count": float(frame["low_count"].mean()),
        "total_cooling_energy_kwh": total_cooling_energy_kwh,
        "mean_daily_cooling_energy_kwh": (
            daily_cooling_energy_kwh
        ),
    }

    # 添加语义明确的别名
    metrics["cooling_energy_consumption"] = (
        total_cooling_energy_kwh
    )
    metrics["cooling_electricity_cost"] = float(
        metrics["total_cooling_cost"]
    )
    metrics["high_temperature_violation_pct"] = float(
        metrics["high_violation_pct"]
    )
    metrics["low_temperature_violation_pct"] = float(
        metrics["low_violation_pct"]
    )

    return metrics, frame


@torch.no_grad()
def evaluate_validation_policy(
    agent: Any,
    env_cfg=None,
    data_config=None,
    bundle: DatasetBundle | None = None,
    deterministic: bool = True,
) -> tuple[dict[str, float], pd.DataFrame]:
    """创建验证环境并评估。

    优先使用独立 validation split，否则复用 test split，
    reward_scale=1.0 以保证指标与 POR 评估可比。
    """
    env = create_validation_env(
        env_cfg=env_cfg,
        data_config=data_config,
        reward_scale=1.0,
        bundle=bundle,
    )

    try:
        return evaluate_closed_loop(
            agent=agent,
            env=env,
            split=env.split,
            deterministic=deterministic,
        )
    finally:
        env.close()


@torch.no_grad()
def evaluate_test_policy(
    agent: Any,
    env_cfg=None,
    data_config=None,
    bundle: DatasetBundle | None = None,
    deterministic: bool = True,
) -> tuple[dict[str, float], pd.DataFrame]:
    """创建测试环境并评估最终策略。"""
    env = create_test_env(
        env_cfg=env_cfg,
        data_config=data_config,
        reward_scale=1.0,
        bundle=bundle,
    )

    try:
        return evaluate_closed_loop(
            agent=agent,
            env=env,
            split="test",
            deterministic=deterministic,
        )
    finally:
        env.close()
