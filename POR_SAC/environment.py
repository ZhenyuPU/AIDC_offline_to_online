from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import gymnasium as gym
import numpy as np
import pandas as pd

from Env.cfg import EnvConfig
from Env.env import DCThermalManagement
from Env.env_data import MONTH_CREATORS
from POR_test.config import DataConfig
from POR_test.splits import load_date_split, transition_is_eligible
from utils.seed import set_random_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class DatasetBundle:
    """POR 一致的月度数据集与日期划分结果。"""

    monthly_datasets: dict[str, Any]
    date_split: dict[str, dict[Any, str]]

    # segments[split][month] = [(start_transition_idx, end_transition_idx), ...]
    # transition i 表示 sample[i] -> sample[i + 1]
    segments: dict[str, dict[str, list[tuple[int, int]]]]

    @property
    def validation_split(self) -> str:
        return "validation" if "validation" in self.segments else "test"
    
    
class SplitDataPool:
    """供 DCThermalManagement 使用的数据池。

    通过动态返回当前 episode 所属连续段的结束位置，使原环境在
    step() 中基于 month_len 计算的 truncated 自动在数据段边界生效。
    """
    def __init__(self, datasets: dict[str, Any], segments: dict[str, list[tuple[int, int]]],) -> None:
        self.datasets = datasets
        self.segments = segments

        self._active_month: str | None = None
        self._active_end_sample_idx: int | None = None

    def get(self, month: str, index: int) -> Any:
        return self.datasets[month][index]


    def activate_segment(self, month: str, start_transition_idx: int, end_transition_idx: int,) -> None:
        self._active_month = month
        # 最后一步是 sample[end_transition_idx] -> sample[end_transition_idx + 1]
        self._active_end_sample_idx = int(end_transition_idx) + 1

    def month_len(self, month: str) -> int:
        if (
            month == self._active_month
            and self._active_end_sample_idx is not None
        ):
            return self._active_end_sample_idx + 1
        return len(self.datasets[month])

    
def _build_contiguous_segments(
    indices: list[int],
) -> list[tuple[int, int]]:
    if not indices:
        return []

    segments: list[tuple[int, int]] = []
    segment_start = indices[0]
    previous = indices[0]

    for index in indices[1:]:
        if index != previous + 1:
            segments.append((segment_start, previous))
            segment_start = index
        previous = index

    segments.append((segment_start, previous))
    return segments


def build_dataset_bundle(
    data_config: DataConfig,
    env_cfg: EnvConfig,
) -> DatasetBundle:
    """保留 POR 的训练日期，可选地将原测试日期划分为验证和测试。

    注意：这里必须保持与 POR_test/train_por.ipynb 相同的月份顺序、
    随机数生成器使用顺序和日期划分逻辑。
    """
    project_root = Path(data_config.project_root)
    rng = np.random.default_rng(data_config.split_seed)
    expected_dt = pd.Timedelta(hours=env_cfg.dt_hours)
    validation_ratio = getattr(data_config, "validation_ratio", None)
    validation_ratio = 0.0 if validation_ratio is None else float(validation_ratio)
    if not 0.0 < data_config.train_ratio < 1.0:
        raise ValueError("train_ratio 必须在 (0, 1) 内")
    if not 0.0 <= validation_ratio < 1.0 - data_config.train_ratio:
        raise ValueError("validation_ratio 必须非负，且 train_ratio + validation_ratio < 1")
    source_path = getattr(data_config, "date_split_path", None)
    source_split = load_date_split(source_path) if source_path is not None else None
    has_saved_validation = source_split is not None and any(
        "validation" in dates.values() for dates in source_split.values()
    )
    independent_validation = has_saved_validation or validation_ratio > 0
    splits = ("train", "validation", "test") if independent_validation else ("train", "test")

    monthly_datasets: dict[str, Any] = {}
    date_split: dict[str, dict[Any, str]] = {}

    for month in data_config.months:
        _, _, _, month_data, _ = MONTH_CREATORS[month]().process_batch(
            T=env_cfg.T,
            H=env_cfg.H,
            stride=1,
            test_size=0.0,
            val_size=0.0,
            batch_size=64,
        )

        if len(month_data) < 2:
            raise ValueError(f"{month} 不足两个可用状态")

        monthly_datasets[month] = month_data

        mm, yy = month.split("_")
        rack_csv = (
            project_root
            / "Data"
            / f"processed_data_{mm}_20{yy}"
            / "temp_rack.csv"
        )

        if not rack_csv.is_file():
            raise FileNotFoundError(f"找不到历史温度文件: {rack_csv}")

        raw_times = pd.read_csv(
            rack_csv,
            usecols=["timestamp"],
        )["timestamp"]

        dates = sorted(
            {pd.Timestamp(t).date() for t in raw_times}
        )

        if len(dates) < 2:
            raise ValueError(f"{month} 不足两个可划分日期")

        shuffled_dates = [dates[i] for i in rng.permutation(len(dates))]
        if source_split is not None:
            saved_month = source_split.get(month, {})
            if set(saved_month) != set(dates):
                raise ValueError(f"{month} 的日期与已保存划分文件不一致")
            train_dates = {day for day, split in saved_month.items() if split == "train"}
        else:
            n_train = int(np.floor(len(dates) * data_config.train_ratio + 0.5))
            train_dates = set(shuffled_dates[:n_train])

        if has_saved_validation:
            date_split[month] = saved_month.copy()
            continue

        n_validation = int(np.floor(len(dates) * validation_ratio + 0.5))
        if not train_dates or len(train_dates) + n_validation >= len(dates):
            raise ValueError(f"{month} 划分后训练集或测试集为空，请调整数据比例")
        held_out_dates = [day for day in shuffled_dates if day not in train_dates]
        validation_dates = set(held_out_dates[:n_validation])
        month_split = dict.fromkeys(dates, "test")
        month_split.update(dict.fromkeys(train_dates, "train"))
        month_split.update(dict.fromkeys(validation_dates, "validation"))
        date_split[month] = month_split

    segments: dict[str, dict[str, list[tuple[int, int]]]] = {split: {} for split in splits}

    for month, month_data in monthly_datasets.items():
        month_split = date_split[month]
        allowed: dict[str, list[int]] = {split: [] for split in splits}

        for i in range(len(month_data) - 1):
            sample = month_data[i]
            next_sample = month_data[i + 1]

            timestamp = pd.Timestamp(sample["timestamp"])
            next_timestamp = pd.Timestamp(next_sample["timestamp"])

            if next_timestamp - timestamp != expected_dt:
                raise ValueError(
                    f"{month} 时间不连续: "
                    f"{timestamp} -> {next_timestamp}"
                )

            split = month_split[timestamp.date()]

            if not transition_is_eligible(
                month_split, timestamp, next_timestamp, env_cfg.T, expected_dt,
                independent_validation,
            ):
                continue

            allowed[split].append(i)

        for split in splits:
            segments[split][month] = _build_contiguous_segments(
                allowed[split]
            )

    for split, monthly_segments in segments.items():
        if not any(monthly_segments.values()):
            raise ValueError(f"split={split!r} 没有可用的连续 transition，请调整数据比例")

    return DatasetBundle(
        monthly_datasets=monthly_datasets,
        date_split=date_split,
        segments=segments,
    )



class POROnlineEnvironment(DCThermalManagement):
    """用于 POR-SAC 在线微调与闭环评估的环境封装。"""

    def __init__(
        self,
        cfg: EnvConfig,
        bundle: DatasetBundle,
        split: str,
        reward_scale: float = 1.0,
        max_episode_steps: int | None = None,
    ) -> None:
        super().__init__(cfg)

        if split not in bundle.segments:
            raise ValueError(f"split={split!r} 不存在于当前数据划分")

        self.split = split
        self.dataset_bundle = bundle
        self.monthly_datasets = bundle.monthly_datasets
        self.segments_for_split = {
            month: list(segments)
            for month, segments in bundle.segments[split].items()
        }

        self.reward_scale = float(reward_scale)
        if (
            not math.isfinite(self.reward_scale)
            or self.reward_scale <= 0.0
        ):
            raise ValueError(
                f"reward_scale 必须是有限正数，收到: {reward_scale}"
            )

        self.max_episode_steps = (
            int(cfg.max_episode_steps)
            if max_episode_steps is None
            else int(max_episode_steps)
        )

        if self.max_episode_steps <= 0:
            raise ValueError("max_episode_steps 必须大于 0")

        self.data_pool = SplitDataPool(
            datasets=self.monthly_datasets,
            segments=self.segments_for_split,
        )

        # 每个 episode 的有效 transition 索引缓存
        self._allowed_transitions: dict[str, list[int]] = {}
        for month, segments in self.segments_for_split.items():
            indices: list[int] = []
            for start, end in segments:
                indices.extend(range(start, end + 1))
            self._allowed_transitions[month] = indices

        self._segment_start_transition_idx: int | None = None
        self._segment_end_transition_idx: int | None = None
        self._segment_start_sample_idx: int | None = None
        self._segment_end_sample_idx: int | None = None

        self.scaled_episode_reward = 0.0

    # ------------------------------------------------------------------
    # Episode 起始位置与初始化
    # ------------------------------------------------------------------
    def _find_segment(
        self,
        month: str,
        transition_idx: int,
    ) -> tuple[int, int]:
        if month not in self.segments_for_split:
            raise KeyError(f"未知月份: {month}")

        for start, end in self.segments_for_split[month]:
            if start <= transition_idx <= end:
                return start, end

        raise ValueError(
            f"{month} 中 transition_idx={transition_idx} "
            f"不属于 split={self.split!r} 的连续可用时间段"
        )

    def _sample_training_start(self) -> tuple[str, int]:
        valid_months = [
            month
            for month, indices in self._allowed_transitions.items()
            if len(indices) > 0
        ]

        if not valid_months:
            raise ValueError(
                f"split={self.split!r} 没有任何可用的连续时间段"
            )

        month_index = int(
            self.np_random.integers(len(valid_months))
        )
        month = valid_months[month_index]

        transitions = self._allowed_transitions[month]
        transition_pos = int(
            self.np_random.integers(len(transitions))
        )
        transition_idx = transitions[transition_pos]

        return month, transition_idx

    def _initialize_episode(
        self,
        month: str,
        transition_idx: int,
        segment_start: int,
        segment_end: int,
    ) -> np.ndarray:
        dataset = self.monthly_datasets[month]
        sample = dataset[transition_idx]

        self.month = month
        self.sample_idx = int(transition_idx)
        self.current_step = 0
        self.episode_reward = 0.0
        self.scaled_episode_reward = 0.0
        self.current_time = pd.Timestamp(sample["timestamp"])

        self._segment_start_transition_idx = int(segment_start)
        self._segment_end_transition_idx = int(segment_end)
        self._segment_start_sample_idx = int(transition_idx)
        self._segment_end_sample_idx = int(segment_end) + 1

        self.data_pool.activate_segment(
            month=month,
            start_transition_idx=segment_start,
            end_transition_idx=segment_end,
        )

        self.T_r_hist = sample["temp_rack_hist"].clone().to(self.device)
        self.T_c_hist = sample["ret_air_temp_hist"].clone().to(self.device)
        self.fan_speed_hist = (
            sample["fan_speed_hist"].clone().to(self.device)
        )
        self.T_air_sup_hist = (
            sample["sup_air_temp_hist"].clone().to(self.device)
        )
        self.T_wat_sup_hist = (
            sample["sup_wat_temp_hist"].clone().to(self.device)
        )
        self.V_wat_sup_hist = (
            sample["wat_speed_hist"].clone().to(self.device)
        )
        self.power_rack_hist = (
            sample["power_rack_hist"].clone().to(self.device)
        )

        self.last_crac_power = (
            sample["crac_power"][-1]
            .clone()
            .to(self.device)
            .reshape(-1)
        )
        self.last_cdu_power = (
            sample["cdu_power"][-1]
            .clone()
            .to(self.device)
            .reshape(-1)
        )
        self.last_chiller_power = (
            sample["chiller_power_measured"][-1]
            .clone()
            .to(self.device)
            .reshape(-1)
        )
        self.ambient = sample["ambient"].clone().to(self.device)

        return self._get_observation()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        gym.Env.reset(self, seed=seed)
        set_random_seed(seed)

        options = {} if options is None else dict(options)

        explicit_month = options.get("month")
        explicit_start = options.get("start_index")

        if (explicit_month is None) != (explicit_start is None):
            raise ValueError(
                "显式指定起始位置时，month 和 start_index 必须同时提供"
            )

        if explicit_month is not None:
            month = str(explicit_month)
            transition_idx = int(explicit_start)
            segment_start, segment_end = self._find_segment(
                month,
                transition_idx,
            )
            explicit = True
        else:
            month, transition_idx = self._sample_training_start()
            segment_start, segment_end = self._find_segment(
                month,
                transition_idx,
            )
            explicit = False

        observation = self._initialize_episode(
            month=month,
            transition_idx=transition_idx,
            segment_start=segment_start,
            segment_end=segment_end,
        )

        info = {
            "month": month,
            "split": self.split,
            "sample_idx": int(transition_idx),
            "current_time": str(self.current_time),
            "segment_start_transition_sidx": int(segment_start),
            "segment_end_transition_idx": int(segment_end),
            "segment_end_sample_idx": int(self._segment_end_sample_idx),
            "explicit_start": explicit,
            "reward_scale": self.reward_scale,
        }

        return observation, info

    # ------------------------------------------------------------------
    # 环境交互
    # ------------------------------------------------------------------
    def step(
        self,
        action,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, raw_reward, terminated, truncated, info = (
            super().step(action)
        )

        scaled_reward = float(raw_reward) / self.reward_scale
        self.scaled_episode_reward += scaled_reward

        info["split"] = self.split
        info["raw_reward"] = float(raw_reward)
        info["reward_scale"] = self.reward_scale
        info["episode_reward"] = float(self.scaled_episode_reward)
        info["raw_episode_reward"] = float(self.episode_reward)
        info["episode_step"] = int(self.current_step)

        rack_temperatures = self.T_r_hist[-1].detach().cpu().numpy()
        info["rack_count"] = int(rack_temperatures.size)
        info["high_violation_count"] = int(np.count_nonzero(rack_temperatures > self.cfg.temp_max_limit))
        info["low_violation_count"] = int(np.count_nonzero(rack_temperatures < self.cfg.temp_min_limit))

        info["segment_start_sample_idx"] = int(
            self._segment_start_sample_idx
        )
        info["segment_end_sample_idx"] = int(
            self._segment_end_sample_idx
        )
        info["reached_segment_boundary"] = bool(
            self.sample_idx >= self._segment_end_sample_idx
        )
        info["reached_month_end"] = bool(
            self.sample_idx
            >= len(self.monthly_datasets[self.month]) - 1
        )

        return (
            observation,
            scaled_reward,
            bool(terminated),
            bool(truncated),
            info,
        )

    # ------------------------------------------------------------------
    # 评估辅助接口
    # ------------------------------------------------------------------
    def iter_segments(self) -> Iterator[tuple[str, int, int]]:
        """遍历当前 split 下所有连续时间段。

        Yields:
            (month, start_sample_idx, end_sample_idx)
            其中 start_sample_idx 是可作为 reset 起点的样本索引，
            end_sample_idx 是该连续段最后一个样本索引。
        """
        for month, segments in self.segments_for_split.items():
            for start_transition, end_transition in segments:
                yield (
                    month,
                    int(start_transition),
                    int(end_transition) + 1,
                )

    def reset_to_segment(
        self,
        month: str,
        start_sample_idx: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """从指定连续段起点初始化环境。"""
        if month not in self.segments_for_split:
            raise KeyError(f"未知月份: {month}")

        if start_sample_idx is None:
            segments = self.segments_for_split[month]
            if not segments:
                raise ValueError(
                    f"{month} 在 split={self.split!r} 下没有可用时间段"
                )
            start_sample_idx = int(segments[0][0])

        return self.reset(
            options={
                "month": month,
                "start_index": int(start_sample_idx),
            }
        )


def _resolve_configs(
    env_cfg: EnvConfig | None,
    data_config: DataConfig | None,
) -> tuple[EnvConfig, DataConfig]:
    if env_cfg is None:
        env_cfg = EnvConfig()

    if data_config is None:
        data_config = DataConfig(project_root=PROJECT_ROOT)

    if env_cfg.obs_dim not in (env_cfg.base_observation_dim, env_cfg.base_observation_dim + env_cfg.action_dim):
        raise ValueError(f"不支持的观测维度: {env_cfg.obs_dim}")

    if env_cfg.action_dim != 14:
        raise ValueError(
            f"当前环境实现要求 action_dim=14，收到: {env_cfg.action_dim}"
        )

    return env_cfg, data_config


def _create_env(
    split: str,
    env_cfg: EnvConfig | None = None,
    data_config: DataConfig | None = None,
    max_episode_steps: int | None = None,
    reward_scale: float = 1.0,
    bundle: DatasetBundle | None = None,
) -> POROnlineEnvironment:
    env_cfg, data_config = _resolve_configs(env_cfg, data_config)

    if bundle is None:
        bundle = build_dataset_bundle(data_config, env_cfg)

    return POROnlineEnvironment(
        cfg=env_cfg,
        bundle=bundle,
        split=split,
        reward_scale=reward_scale,
        max_episode_steps=max_episode_steps,
    )


def create_train_env(
    env_cfg: EnvConfig | None = None,
    data_config: DataConfig | None = None,
    max_episode_steps: int | None = None,
    reward_scale: float = 1.0,
    bundle: DatasetBundle | None = None,
) -> POROnlineEnvironment:
    """创建在线训练环境。

    使用与 POR 一致的 train 日期划分，在连续可用时间段内随机采样起点。
    """
    return _create_env(
        split="train",
        env_cfg=env_cfg,
        data_config=data_config,
        max_episode_steps=max_episode_steps,
        reward_scale=reward_scale,
        bundle=bundle,
    )


def estimate_online_observation_stats(
    env: POROnlineEnvironment, steps: int = 4096, seed: int = 42,
) -> dict[str, float]:
    """仅在训练集环境随机探索，使用原始物理观测估计固定归一化参数。"""
    if env.split != "train" or steps <= 0:
        raise ValueError("在线统计量需要正数步数和 train 环境")
    rng = np.random.default_rng(seed)
    keys = (
        "T_r", "T_c", "rack_power", "chiller_power", "crac_power",
        "cdu_power", "price", "ambient",
    )
    samples = {key: [] for key in keys}
    env.reset(seed=seed)
    for _ in range(steps):
        raw = env.get_raw_observation()
        for key in keys:
            values = np.asarray(raw[key], dtype=np.float64).reshape(-1)
            if not np.isfinite(values).all():
                raise ValueError(f"在线观测校准遇到非有限值: {key}")
            samples[key].append(values.copy())
        action = rng.uniform(-1.0, 1.0, env.cfg.action_dim).astype(np.float32)
        _, reward, terminated, truncated, _ = env.step(action)
        if not np.isfinite(reward) or terminated:
            raise ValueError("在线观测校准遇到非有限环境状态")
        if truncated:
            env.reset()

    stats = dict(env.cfg.obs_stats)
    for key, values in samples.items():
        values = np.concatenate(values)
        mean, std = float(values.mean()), float(values.std())
        stats[f"{key}_mean"] = mean
        stats[f"{key}_std"] = std if std > 1e-6 else stats[f"{key}_std"]
    return stats


def create_validation_env(
    env_cfg: EnvConfig | None = None,
    data_config: DataConfig | None = None,
    max_episode_steps: int | None = None,
    reward_scale: float = 1.0,
    bundle: DatasetBundle | None = None,
) -> POROnlineEnvironment:
    """创建验证环境。

    有独立 validation 日期时使用该划分，否则复用 test 日期。
    验证默认 reward_scale=1.0，返回与 POR 评估可比的原始 reward。
    """
    env_cfg, data_config = _resolve_configs(env_cfg, data_config)
    if bundle is None:
        bundle = build_dataset_bundle(data_config, env_cfg)

    return _create_env(
        split=bundle.validation_split,
        env_cfg=env_cfg,
        data_config=data_config,
        max_episode_steps=max_episode_steps,
        reward_scale=reward_scale,
        bundle=bundle,
    )


def create_test_env(
    env_cfg: EnvConfig | None = None,
    data_config: DataConfig | None = None,
    max_episode_steps: int | None = None,
    reward_scale: float = 1.0,
    bundle: DatasetBundle | None = None,
) -> POROnlineEnvironment:
    """创建最终测试环境，使用与 POR 一致的 test 日期划分。"""
    return _create_env(
        split="test",
        env_cfg=env_cfg,
        data_config=data_config,
        max_episode_steps=max_episode_steps,
        reward_scale=reward_scale,
        bundle=bundle,
    )
