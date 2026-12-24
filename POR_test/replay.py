from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from Env.env import DCThermalManagement
from utils.data_split import evaluation_indices


def initialize_environment_at_index(env, month, dataset, start_index):
    """用指定位置的历史样本初始化闭环环境。"""
    start_index = int(start_index)

    if start_index < 0:
        raise ValueError("start_index不能小于0")
    if start_index >= len(dataset):
        raise IndexError("start_index超出数据范围")

    sample = dataset[start_index]

    env.month = month
    env.sample_idx = start_index
    env.current_step = 0
    env.episode_reward = 0.0
    env.current_time = pd.Timestamp(sample["timestamp"])

    env.T_r_hist = sample["temp_rack_hist"].clone().to(env.device)
    env.T_c_hist = sample["ret_air_temp_hist"].clone().to(env.device)
    env.fan_speed_hist = sample["fan_speed_hist"].clone().to(env.device)
    env.T_air_sup_hist = sample["sup_air_temp_hist"].clone().to(env.device)
    env.T_wat_sup_hist = sample["sup_wat_temp_hist"].clone().to(env.device)
    env.V_wat_sup_hist = sample["wat_speed_hist"].clone().to(env.device)
    env.power_rack_hist = sample["power_rack_hist"].clone().to(env.device)

    env.last_crac_power = sample["crac_power"][-1].clone().to(env.device).reshape(-1)
    env.last_cdu_power = sample["cdu_power"][-1].clone().to(env.device).reshape(-1)
    env.last_chiller_power = (
        sample["chiller_power_measured"][-1].clone().to(env.device).reshape(-1)
    )
    env.ambient = sample["ambient"].clone().to(env.device)

    return env._get_observation()

def make_row(env_cfg, month, timestamp, reward, cost, rack_temps):
    temps = np.asarray(rack_temps).reshape(-1)
    if temps.size != 49 or not np.isfinite(temps).all():
        raise ValueError(f"{month} {timestamp} 的机架温度无效")
    if not (np.isfinite(reward) and np.isfinite(cost)):
        raise ValueError(f"{month} {timestamp} 的奖励或成本无效")
    return {
        "month": month,
        "timestamp": timestamp,
        "date": timestamp.date(),
        "reward": float(reward),
        "cost": float(cost),
        "rack_count": temps.size,
        "high_count": int((temps > env_cfg.temp_max_limit).sum()),
        "low_count": int((temps < env_cfg.temp_min_limit).sum()),
    }


def summarize(frame, env_cfg):
    if frame.empty:
        raise ValueError("没有可统计的测试时间步")

    daily = frame.groupby(["month", "date"], as_index=False).agg(
        steps=("reward", "size"),
        daily_reward=("reward", "sum"),
        daily_cost=("cost", "sum"),
        rack_count=("rack_count", "sum"),
        high_count=("high_count", "sum"),
        low_count=("low_count", "sum"),
    )
    daily["hours"] = daily["steps"] * env_cfg.dt_hours
    daily["high_violation_pct"] = 100 * daily["high_count"] / daily["rack_count"]
    daily["low_violation_pct"] = 100 * daily["low_count"] / daily["rack_count"]

    total_steps = int(daily["steps"].sum())
    total_hours = float(daily["hours"].sum())
    total_reward = float(daily["daily_reward"].sum())
    total_cost = float(daily["daily_cost"].sum())
    rack_count = daily["rack_count"].sum()

    return {
        "steps": total_steps,
        "hours": total_hours,
        "total_reward": total_reward,
        "total_cooling_cost": total_cost,
        "mean_daily_reward": float(daily["daily_reward"].mean()),
        "mean_daily_cooling_cost": float(daily["daily_cost"].mean()),
        "high_violation_pct": float(100 * daily["high_count"].sum() / rack_count),
        "low_violation_pct": float(100 * daily["low_count"].sum() / rack_count),
    }, daily


class HistoryEnvironment(DCThermalManagement):
    """仅用于历史物理动作回放。POR 使用原环境的归一化入口。"""

    def _process_action(self, action):
        physical, smooth = action
        n = self.cfg.n_crac
        if physical.shape != (2 * n + 2,) or not np.isfinite(physical).all():
            raise ValueError(f"Invalid historical action at {self.current_time}")
        return {
            "fan_speed": physical[:n],
            "sup_air_temp": physical[n:2*n],
            "wat_speed": physical[-2:-1],
            "sup_wat_temp": physical[-1:],
            "smooth_penalty": smooth,
        }


def make_environment(cls, cfg, datasets):
    env = cls(cfg)
    env.max_episode_steps = cfg.max_episode_steps
    env.data_pool = SimpleNamespace(
        get=lambda month, index: datasets[month][index],
        month_len=lambda month: len(datasets[month]),
    )
    return env


# @torch.no_grad()
# def replay(env, datasets, reference, mode, agent=None):
#     """每月独立回放，按动作时间对齐实测记录。"""
#     if mode not in ("Baseline-OneStep", "Baseline-Rollout", "POR"):
#         raise ValueError(mode)
#     historical = mode != "POR"
#     if historical != isinstance(env, HistoryEnvironment) or historical != (agent is None):
#         raise ValueError("回放模式、环境和策略不匹配")
#     rows = []
#     if agent is not None:
#         was_training = agent.training
#         agent.eval()
#     try:
#         for month, data in datasets.items():
#             # print(mode, month, flush=True)
#             observation = initialize_environment_at_index(env, month, data, 0)
#             for i in range(len(data) - 1):
#                 if mode == "Baseline-OneStep" and i:
#                     initialize_environment_at_index(env, month, data, i)
#                 timestamp = pd.Timestamp(env.current_time)
#                 if historical:
#                     action = reference["physical"][len(rows)], reference["smooth"][len(rows)]
#                 else:
#                     tensor = torch.as_tensor(observation, dtype=torch.float32, device=agent.device)
#                     prediction, _ = agent.predict_action(tensor, clamp_action=True)
#                     action = prediction.cpu().numpy()
#                 observation, reward, terminated, truncated, info = env.step(action)
#                 if terminated or (truncated and i < len(data) - 2):
#                     raise RuntimeError(f"{mode} {month} {timestamp} 提前终止")
#                 rows.append(make_row(env.cfg, month, timestamp, reward, info["energy_cost"],
#                                      env.get_raw_observation()["T_r"]))
#     finally:
#         if agent is not None:
#             agent.train(was_training)
#     frame = pd.DataFrame(rows)
#     keys = ["month", "timestamp"]
#     if not frame[keys].equals(reference[keys]):
#         raise ValueError(f"{mode} 时间戳与实测数据不一致")
#     frame["split"] = reference["split"]
#     return frame




@torch.no_grad()
def replay(env, datasets, reference, mode, agent=None, split=None):

    if mode not in ("Baseline-OneStep", "Baseline-Rollout", "POR"):
        raise ValueError(mode)

    historical = mode != "POR"
    rows = []
    original_max_episode_steps = env.max_episode_steps

    if agent is not None:
        was_training = agent.training
        agent.eval()

    try:
        for month, data in datasets.items():

            month_ref = reference[
                reference["month"] == month
            ].reset_index(drop=True)

            assert len(month_ref) == len(data) - 1

            # 选择需要评估的时间步
            indices = evaluation_indices(month_ref, split)

            if len(indices) == 0:
                continue

            # 将不连续的时间步划分为多个连续区间
            segments = np.split(
                indices,
                np.where(np.diff(indices) != 1)[0] + 1
            )

            for segment in segments:

                # 评估完整连续区间，独立于训练 episode 长度。
                env.max_episode_steps = len(segment)
                # 每个连续区间独立初始化环境
                observation = initialize_environment_at_index(
                    env, month, data, segment[0]
                )

                for i in segment:

                    if mode == "Baseline-OneStep":
                        observation = initialize_environment_at_index(
                            env, month, data, i
                        )

                    timestamp = pd.Timestamp(env.current_time)

                    assert timestamp == month_ref.iloc[i]["timestamp"]

                    if historical:
                        action = (
                            month_ref.iloc[i]["physical"],
                            month_ref.iloc[i]["smooth"]
                        )
                    else:
                        tensor = torch.as_tensor(
                            observation,
                            dtype=torch.float32,
                            device=agent.device
                        )

                        prediction, _ = agent.predict_action(
                            tensor, clamp_action=True
                        )

                        action = prediction.cpu().numpy()

                    observation, reward, terminated, truncated, info = (
                        env.step(action)
                    )

                    if terminated or (truncated and i != segment[-1]):
                        raise RuntimeError(
                            f"{mode} {month} {timestamp} 提前终止：terminated={terminated}, truncated={truncated}, step={env.current_step}/{env.max_episode_steps}"
                        )

                    row = make_row(
                        env.cfg,
                        month,
                        timestamp,
                        reward,
                        info["energy_cost"],
                        env.get_raw_observation()["T_r"]
                    )

                    row["split"] = month_ref.iloc[i]["split"]

                    rows.append(row)

    finally:
        env.max_episode_steps = original_max_episode_steps
        if agent is not None:
            agent.train(was_training)

    return pd.DataFrame(rows)


def report(frame, cfg, mode, step, directory, splits=("train", "test")):
    records = []

    for split in splits:
        metrics, daily = summarize(
            frame.iloc[evaluation_indices(frame, split)], cfg
        )

        daily.to_csv(
            directory / f"{mode}_{split}_{step}_daily.csv",
            index=False
        )

        records.append(dict(
            strategy=mode,
            split=split,
            step=step,
            days=len(daily),
            **metrics
        ))

    return records
