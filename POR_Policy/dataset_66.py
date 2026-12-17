from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from Env.cfg import EnvConfig
from Env.env_data import DatasetPool

from .config_66 import DataConfig


def to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class PriceProvider:
    """
    复用原环境的电价时间序列构造方法。
    """

    def __init__(self, price_path: Path):
        price_df = pd.read_csv(price_path)

        price_index = pd.date_range(
            "2021-01-01 00:00:00",
            periods=len(price_df),
            freq="15min",
        )

        self.price = pd.Series(
            price_df["price"].to_numpy(dtype=np.float32),
            index=price_index,
        )

    def get_price(
        self,
        timestamp,
        tariff_mode: str,
        flat_price: float,
    ) -> float:
        if tariff_mode == "flat":
            return float(flat_price)

        timestamp = pd.Timestamp(timestamp)

        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_localize(None)

        if timestamp not in self.price.index:
            raise KeyError(
                f"Price not found for timestamp: {timestamp}"
            )

        return float(self.price.loc[timestamp])


class ObservationBuilder:
    """
    构造64维状态，离线训练与闭环评估共用。

    0:49   49个机架入口温度
    49:55  6台CRAC回风温度
    55:58  Chiller、CRAC、CDU功耗
    58:64  6台CRAC回风温度变化率
    """

    state_dim = 64

    def __init__(
        self,
        env_cfg,
        price_provider=None,
        tariff_mode="tou",
    ):
        self.cfg = env_cfg
        self.price_provider = price_provider
        self.tariff_mode = tariff_mode

    @staticmethod
    def normalize(value, mean, std):
        return (
            np.asarray(value, dtype=np.float32) - mean
        ) / (std + 1e-8)

    def _build_from_values(
        self,
        rack_history,
        return_history,
        chiller_power,
        crac_power,
        cdu_power,
    ):
        rack_history = np.asarray(
            to_numpy(rack_history),
            dtype=np.float32,
        )

        return_history = np.asarray(
            to_numpy(return_history),
            dtype=np.float32,
        )

        # 计算机架温度变化率至少需要两个历史时刻。
        if (
            rack_history.ndim != 2
            or rack_history.shape[0] < 2
            or rack_history.shape[1] != 49
        ):
            raise ValueError(
                "机架温度历史必须为[历史长度, 49]，"
                "并至少包含两个时刻"
            )

        if (
            return_history.ndim != 2
            or return_history.shape[0] < 2
            or return_history.shape[1] != 6
        ):
            raise ValueError(
                "回风温度历史必须为[历史长度, 6]，"
                "并至少包含两个时刻"
            )

        dt_hours = float(self.cfg.dt_hours)

        if dt_hours <= 0:
            raise ValueError(
                "dt_hours必须为正数"
            )

        stats = self.cfg.obs_stats

        # 6台CRAC回风温度变化率，单位为℃/小时。
        return_rate = (
            return_history[-1]
            - return_history[-2]
        ) / dt_hours

        return_rate_scale = (
            stats["T_c_std"] / dt_hours
        )

        observation = np.concatenate(
            [
                # 0:49，机架入口温度。
                self.normalize(
                    rack_history[-1],
                    stats["T_r_mean"],
                    stats["T_r_std"],
                ),

                # 49:55，CRAC回风温度。
                self.normalize(
                    return_history[-1],
                    stats["T_c_mean"],
                    stats["T_c_std"],
                ),

                # 55:58，三类制冷设备功耗。
                self.normalize(
                    to_numpy(chiller_power),
                    stats["chiller_power_mean"],
                    stats["chiller_power_std"],
                ).reshape(-1),

                self.normalize(
                    to_numpy(crac_power),
                    stats["crac_power_mean"],
                    stats["crac_power_std"],
                ).reshape(-1),

                self.normalize(
                    to_numpy(cdu_power),
                    stats["cdu_power_mean"],
                    stats["cdu_power_std"],
                ).reshape(-1),

                # 58:64，CRAC回风温度变化率。
                self.normalize(
                    return_rate,
                    0.0,
                    return_rate_scale,
                ),

            ],
            axis=0,
        ).astype(np.float32)

        if observation.shape != (self.state_dim,):
            raise ValueError(
                f"Expected ({self.state_dim},), "
                f"got {observation.shape}"
            )

        return observation

    def build(self, sample):
        """从离线样本构造64维状态。"""
        return self._build_from_values(
            rack_history=sample["temp_rack_hist"],
            return_history=sample["ret_air_temp_hist"],
            chiller_power=to_numpy(
                sample["chiller_power_new"]
            )[-1],
            crac_power=to_numpy(
                sample["crac_power"]
            )[-1],
            cdu_power=to_numpy(
                sample["cdu_power"]
            )[-1],
        )

    def build_from_environment(self, env):
        """从闭环环境的模拟温度历史构造64维状态。"""
        return self._build_from_values(
            rack_history=env.T_r_hist,
            return_history=env.T_c_hist,
            chiller_power=env.last_chiller_power,
            crac_power=env.last_crac_power,
            cdu_power=env.last_cdu_power,
        )


class ActionBuilder:
    """
    将物理动作转换为原环境的 [-1, 1] 动作空间。
    """

    def __init__(
        self,
        env_cfg: EnvConfig,
        clip_actions: bool = True,
    ):
        self.cfg = env_cfg
        self.clip_actions = clip_actions

        self.total_count = 0
        self.clipped_count = np.zeros(
            env_cfg.action_dim,
            dtype=np.int64,
        )

    @staticmethod
    def normalize_physical(
        value: np.ndarray,
        lower: float,
        upper: float,
    ) -> np.ndarray:
        return (
            2.0
            * (np.asarray(value, dtype=np.float32) - lower)
            / (upper - lower)
            - 1.0
        )

    @staticmethod
    def current_vector(
        sample: dict,
        key: str,
    ) -> np.ndarray:
        value = to_numpy(sample[key])
        return np.asarray(
            value[0],
            dtype=np.float32,
        ).reshape(-1)

    @staticmethod
    def previous_vector(
        sample: dict,
        key: str,
    ) -> np.ndarray:
        value = to_numpy(sample[key])

        if len(value) < 2:
            raise ValueError(
                f"{key} requires at least two history steps"
            )

        return np.asarray(
            value[-2],
            dtype=np.float32,
        ).reshape(-1)

    def get_physical_action(
        self,
        sample: dict,
    ) -> np.ndarray:
        return np.concatenate(
            [
                self.current_vector(
                    sample,
                    "fan_speed_fut",
                ),
                self.current_vector(
                    sample,
                    "sup_air_temp_fut",
                ),
                self.current_vector(
                    sample,
                    "wat_speed_fut",
                ),
                self.current_vector(
                    sample,
                    "sup_wat_temp_fut",
                ),
            ],
            axis=0,
        ).astype(np.float32)

    def get_previous_physical_action(
        self,
        sample: dict,
    ) -> np.ndarray:
        return np.concatenate(
            [
                self.previous_vector(
                    sample,
                    "fan_speed_hist",
                ),
                self.previous_vector(
                    sample,
                    "sup_air_temp_hist",
                ),
                self.previous_vector(
                    sample,
                    "wat_speed_hist",
                ),
                self.previous_vector(
                    sample,
                    "sup_wat_temp_hist",
                ),
            ],
            axis=0,
        ).astype(np.float32)

    def normalize_action(
        self,
        physical_action: np.ndarray,
    ) -> np.ndarray:
        n_crac = self.cfg.n_crac

        fan = self.normalize_physical(
            physical_action[:n_crac],
            self.cfg.fan_speed_min,
            self.cfg.fan_speed_max,
        )

        supply_air = self.normalize_physical(
            physical_action[n_crac:2 * n_crac],
            self.cfg.sup_air_temp_min,
            self.cfg.sup_air_temp_max,
        )

        water_flow = self.normalize_physical(
            physical_action[
                2 * n_crac:2 * n_crac + 1
            ],
            self.cfg.wat_speed_min,
            self.cfg.wat_speed_max,
        )

        supply_water = self.normalize_physical(
            physical_action[
                2 * n_crac + 1:2 * n_crac + 2
            ],
            self.cfg.sup_wat_temp_min,
            self.cfg.sup_wat_temp_max,
        )

        action = np.concatenate(
            [
                fan,
                supply_air,
                water_flow,
                supply_water,
            ],
            axis=0,
        ).astype(np.float32)

        outside = np.logical_or(
            action < -1.0,
            action > 1.0,
        )

        self.clipped_count += outside.astype(np.int64)
        self.total_count += 1

        if self.clip_actions:
            action = np.clip(
                action,
                -1.0,
                1.0,
            )

        return action.astype(np.float32)

    def get_clip_statistics(self) -> dict:
        denominator = max(self.total_count, 1)

        return {
            "total_transitions": self.total_count,
            "clipped_count_per_dimension":
                self.clipped_count.copy(),
            "clipped_percent_per_dimension":
                100.0
                * self.clipped_count
                / denominator,
        }


class RewardBuilder:
    """
    使用原环境奖励函数的结构计算离线奖励。

    功耗来自真实历史数据，而不是热模型反事实预测。
    """

    def __init__(
        self,
        env_cfg: EnvConfig,
        price_provider: PriceProvider,
        tariff_mode: str,
    ):
        self.cfg = env_cfg
        self.price_provider = price_provider
        self.tariff_mode = tariff_mode

    def action_smooth_penalty(
        self,
        action: np.ndarray,
        previous_action: np.ndarray,
    ) -> float:
        n = self.cfg.n_crac

        fan_change = (
            action[:n] - previous_action[:n]
        ) / (
            self.cfg.fan_speed_max
            - self.cfg.fan_speed_min
        )

        air_change = (
            action[n:2 * n]
            - previous_action[n:2 * n]
        ) / (
            self.cfg.sup_air_temp_max
            - self.cfg.sup_air_temp_min
        )

        water_flow_change = (
            action[2 * n:2 * n + 1]
            - previous_action[2 * n:2 * n + 1]
        ) / (
            self.cfg.wat_speed_max
            - self.cfg.wat_speed_min
        )

        water_temp_change = (
            action[2 * n + 1:2 * n + 2]
            - previous_action[2 * n + 1:2 * n + 2]
        ) / (
            self.cfg.sup_wat_temp_max
            - self.cfg.sup_wat_temp_min
        )

        all_changes = np.concatenate(
            [
                fan_change,
                air_change,
                water_flow_change,
                water_temp_change,
            ]
        )

        return float(
            np.mean(all_changes ** 2)
        )

    @staticmethod
    def scalar_from_sample(
        sample: dict,
        key: str,
    ) -> float:
        value = to_numpy(sample[key])
        return float(
            np.asarray(value).reshape(-1)[-1]
        )

    def build(
        self,
        sample: dict,
        next_rack_temperature: np.ndarray,
        physical_action: np.ndarray,
        previous_physical_action: np.ndarray,
    ) -> tuple[float, dict]:
        timestamp = sample["timestamp"]

        price = self.price_provider.get_price(
            timestamp=timestamp,
            tariff_mode=self.tariff_mode,
            flat_price=self.cfg.flat_price,
        )

        crac_power = self.scalar_from_sample(
            sample,
            "crac_power",
        )

        cdu_power = self.scalar_from_sample(
            sample,
            "cdu_power",
        )

        # 使用原始数据中测量的冷水机功耗，
        # 不再使用根据水侧冷量和固定COP计算的chiller_power_new。
        chiller_power = self.scalar_from_sample(
            sample,
            "chiller_power_measured",
        )

        cooling_power = (
            crac_power
            + cdu_power
            + chiller_power
        )

        energy_cost = (
            price
            * cooling_power
            * self.cfg.dt_hours
        )

        next_temperature = np.asarray(
            next_rack_temperature,
            dtype=np.float32,
        )

        soft_high = np.maximum(
            next_temperature
            - self.cfg.temp_soft_max,
            0.0,
        )

        soft_low = np.maximum(
            self.cfg.temp_soft_min
            - next_temperature,
            0.0,
        )

        soft_penalty = float(
            np.mean(soft_high ** 2)
            + np.mean(soft_low ** 2)
        )

        hard_high = np.maximum(
            next_temperature
            - self.cfg.temp_max_limit,
            0.0,
        )

        hard_low = np.maximum(
            self.cfg.temp_min_limit
            - next_temperature,
            0.0,
        )

        hard_penalty = float(
            np.mean(hard_high ** 2)
            + np.mean(hard_low ** 2)
        )

        smooth_penalty = self.action_smooth_penalty(
            physical_action,
            previous_physical_action,
        )

        energy_component = (
            -self.cfg.energy_weight
            * energy_cost
        )

        soft_component = (
            -self.cfg.soft_temp_weight
            * soft_penalty
        )

        hard_component = (
            -self.cfg.temp_weight
            * hard_penalty
        )

        smooth_component = (
            -self.cfg.action_smooth_weight
            * smooth_penalty
        )

        reward = (
            energy_component
            + soft_component
            + hard_component
            + smooth_component
        )

        info = {
            "energy_cost": energy_cost,
            "cooling_power": cooling_power,
            "soft_temp_penalty": soft_penalty,
            "hard_temp_penalty": hard_penalty,
            "action_smooth_penalty":
                smooth_penalty,
        }

        return float(reward), info


class OfflineTransitionDataset(Dataset):
    def __init__(self, data: dict[str, torch.Tensor]):
        self.data = data

        lengths = {
            key: len(value)
            for key, value in data.items()
        }

        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"Transition lengths do not agree: {lengths}"
            )

    def __len__(self) -> int:
        return len(self.data["observations"])

    def __getitem__(
        self,
        index: int,
    ) -> dict[str, torch.Tensor]:
        return {
            key: value[index]
            for key, value in self.data.items()
        }


def _build_split(
    data_config: DataConfig,
    env_cfg: EnvConfig,
    split: str,
) -> tuple[OfflineTransitionDataset, dict]:
    if split not in {"train", "test"}:
        raise ValueError(
            "split must be 'train' or 'test'"
        )

    months = (
        data_config.train_months
        if split == "train"
        else data_config.test_months
    )

    pool = DatasetPool(
        months=months,
        test=(split == "test"),
        train_size=data_config.train_size,
    )

    price_provider = PriceProvider(
        data_config.price_path
    )

    observation_builder = ObservationBuilder(
        env_cfg=env_cfg,
        price_provider=price_provider,
        tariff_mode=data_config.tariff_mode,
    )

    action_builder = ActionBuilder(
        env_cfg=env_cfg,
        clip_actions=data_config.clip_actions,
    )

    reward_builder = RewardBuilder(
        env_cfg=env_cfg,
        price_provider=price_provider,
        tariff_mode=data_config.tariff_mode,
    )

    observations = []
    actions = []
    next_observations = []
    rewards = []
    terminals = []

    reward_components = {
        "energy_cost": [],
        "cooling_power": [],
        "soft_temp_penalty": [],
        "hard_temp_penalty": [],
        "action_smooth_penalty": [],
    }

    for month in months:
        month_dataset = pool.datasets[month]

        # 不连接月份边界。
        for index in range(len(month_dataset) - 1):
            sample = month_dataset[index]
            next_sample = month_dataset[index + 1]

            state = observation_builder.build(
                sample
            )

            next_state = observation_builder.build(
                next_sample
            )

            physical_action = (
                action_builder.get_physical_action(
                    sample
                )
            )

            previous_physical_action = (
                action_builder
                .get_previous_physical_action(
                    sample
                )
            )

            normalized_action = (
                action_builder.normalize_action(
                    physical_action
                )
            )

            next_rack_temperature = (
                to_numpy(
                    sample["temp_rack_fut"]
                )[0]
            )

            reward, reward_info = (
                reward_builder.build(
                    sample=sample,
                    next_rack_temperature=(
                        next_rack_temperature
                    ),
                    physical_action=(
                        physical_action
                    ),
                    previous_physical_action=(
                        previous_physical_action
                    ),
                )
            )

            observations.append(state)
            actions.append(normalized_action)
            next_observations.append(next_state)
            rewards.append(reward)

            # 原环境只在温度出现NaN/Inf时终止。
            terminal = not (
                np.isfinite(state).all()
                and np.isfinite(next_state).all()
            )

            terminals.append(float(terminal))

            for key in reward_components:
                reward_components[key].append(
                    reward_info[key]
                )

    tensor_data = {
        "observations": torch.as_tensor(
            np.stack(observations),
            dtype=torch.float32,
        ),
        "actions": torch.as_tensor(
            np.stack(actions),
            dtype=torch.float32,
        ),
        "next_observations": torch.as_tensor(
            np.stack(next_observations),
            dtype=torch.float32,
        ),
        "rewards": torch.as_tensor(
            np.asarray(rewards),
            dtype=torch.float32,
        ),
        "terminals": torch.as_tensor(
            np.asarray(terminals),
            dtype=torch.float32,
        ),
    }

    metadata = {
        "split": split,
        "months": tuple(months),
        "num_transitions": len(rewards),
        "action_clip_statistics":
            action_builder.get_clip_statistics(),
        "reward_mean": float(
            np.mean(rewards)
        ),
        "reward_std": float(
            np.std(rewards)
        ),
        "reward_min": float(
            np.min(rewards)
        ),
        "reward_max": float(
            np.max(rewards)
        ),
        "reward_components": {
            key: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
            for key, values
            in reward_components.items()
        },
    }

    return (
        OfflineTransitionDataset(tensor_data),
        metadata,
    )


def build_offline_dataset(
    data_config: DataConfig,
    env_cfg: EnvConfig,
    split: str,
    use_cache: bool = True,
) -> tuple[OfflineTransitionDataset, dict]:
    data_config.cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    months = (
        data_config.train_months
        if split == "train"
        else data_config.test_months
    )

    month_name = "_".join(months)

    cache_path = (
        data_config.cache_dir
        / (
            f"por_66_{split}_"
            f"{month_name}_"
            f"split_{data_config.train_size:.2f}.pt"
        )
    )

    if use_cache and cache_path.exists():
        payload = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=False,
        )

        dataset = OfflineTransitionDataset(
            payload["data"]
        )

        return dataset, payload["metadata"]

    dataset, metadata = _build_split(
        data_config=data_config,
        env_cfg=env_cfg,
        split=split,
    )

    torch.save(
        {
            "data": dataset.data,
            "metadata": metadata,
        },
        cache_path,
    )

    return dataset, metadata
