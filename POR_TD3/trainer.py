from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

from POR_test.dataset import (
    ActionBuilder, ObservationBuilder, OfflineTransitionDataset,
    PriceProvider, RewardBuilder, to_numpy,
)
from POR_test.splits import load_date_split
from utils.seed import set_random_seed
from .config import PORDT3Config
from .environment import (
    DatasetBundle, build_dataset_bundle, create_test_env,
    create_train_env, create_validation_env,
)
from .evaluation import evaluate_closed_loop
from .replay_buffer import MixedReplayBuffer, OnlineReplayBuffer
from .td3_agent import TD3Agent, find_pretrained_por_checkpoint
from .training_display import TrainingDisplay

_BATCH_KEYS = ("observations", "actions", "next_observations", "rewards", "terminals")


def build_offline_transition_dataset(
    config: PORDT3Config,
    bundle: DatasetBundle,
    reward_scale: float | None = None,
) -> tuple[OfflineTransitionDataset, float]:
    """按照 POR_test 的逻辑构造离线训练数据集。

    仅保留日期级 train split 内、前后时间连续的 transition。
    返回 (dataset, reward_scale)，其中 dataset 内的 rewards 已缩放。
    """
    price_provider = PriceProvider(config.data.price_path)
    observation_builder = ObservationBuilder(
        env_cfg=config.env,
        price_provider=price_provider,
        tariff_mode=config.data.tariff_mode,
    )
    action_builder = ActionBuilder(config.env, config.data.clip_actions)
    reward_builder = RewardBuilder(
        config.env, price_provider, config.data.tariff_mode,
    )
    expected_dt = pd.Timedelta(hours=config.env.dt_hours)
    storage: dict[str, list[Any]] = {key: [] for key in _BATCH_KEYS}

    for month in config.data.months:
        month_data = bundle.monthly_datasets[month]
        month_split = bundle.date_split[month]
        for i in range(len(month_data) - 1):
            sample = month_data[i]
            next_sample = month_data[i + 1]
            timestamp = pd.Timestamp(sample["timestamp"])
            next_timestamp = pd.Timestamp(next_sample["timestamp"])
            if next_timestamp - timestamp != expected_dt:
                raise ValueError(f"{month} 时间不连续: {timestamp} -> {next_timestamp}")
            # 与 POR 离线数据一致：只保留 train -> train
            if (
                month_split[timestamp.date()] != "train"
                or month_split[next_timestamp.date()] != "train"
            ):
                continue

            physical_action = action_builder.get_physical_action(sample)
            previous_action = action_builder.get_previous_physical_action(sample)
            next_rack_temperature = to_numpy(sample["temp_rack_fut"])[0]
            reward, _ = reward_builder.build(
                sample, next_rack_temperature, physical_action, previous_action,
            )
            state = observation_builder.build(sample)
            next_state = observation_builder.build(next_sample)
            action = action_builder.normalize_action(physical_action)
            if not all(
                np.isfinite(x).all()
                for x in (state, next_state, action, reward)
            ):
                raise ValueError(f"{month} {timestamp} 存在无效 transition")

            values = (state, action, next_state, float(reward), 0.0)
            for key, value in zip(_BATCH_KEYS, values):
                storage[key].append(value)

    if not storage["rewards"]:
        raise ValueError("当前划分没有可用的 train transition")

    dataset = OfflineTransitionDataset({
        key: torch.as_tensor(np.stack(values), dtype=torch.float32)
        for key, values in storage.items()
    })
    raw_scale = float(dataset.data["rewards"].std().item())
    if not math.isfinite(raw_scale) or raw_scale <= 0.0:
        raw_scale = 1.0

    if reward_scale is None:
        resolved_scale = raw_scale
    else:
        resolved_scale = float(reward_scale)

    if not math.isfinite(resolved_scale) or resolved_scale <= 0.0:
        raise ValueError("reward_scale 必须是有限正数")

    dataset.data["rewards"] = dataset.data["rewards"] / resolved_scale
    return dataset, resolved_scale


def sample_offline_batch(
    offline_dataset: OfflineTransitionDataset,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    """从离线数据集中随机采样一个 batch。"""
    data = offline_dataset.data
    size = len(offline_dataset)
    if size == 0:
        raise ValueError("离线数据集为空")

    missing = [key for key in _BATCH_KEYS if key not in data]
    if missing:
        raise KeyError(f"离线数据集缺少字段: {missing}")

    indices = torch.randint(low=0, high=size, size=(int(batch_size),))
    batch: dict[str, torch.Tensor] = {}
    for key in _BATCH_KEYS:
        tensor = torch.as_tensor(data[key])
        batch[key] = tensor[indices].to(dtype=torch.float32)

    batch["rewards"] = batch["rewards"].reshape(-1)
    batch["terminals"] = batch["terminals"].reshape(-1)
    return batch


class PORDT3Trainer:
    """POR-TD3 在线微调训练器。"""

    def __init__(
        self,
        config: PORDT3Config,
        offline_dataset: OfflineTransitionDataset | None = None,
        reward_scale: float | None = None,
        bundle: DatasetBundle | None = None,
        run_name: str | None = None,
    ) -> None:
        self.config = config
        # Notebook 会在 dataclass 初始化后修改参数，训练前重新校验。
        config.online.__post_init__()
        config.td3.__post_init__()
        config.replay.offline_ratio_at_step(0, config.online.online_warmup_steps)
        if config.replay.batch_size <= 0 or config.replay.capacity <= 0:
            raise ValueError("batch_size 和 replay capacity 必须为正数")
        if config.online.online_warmup_steps > config.replay.capacity:
            raise ValueError("online_warmup_steps 不能大于 replay capacity")
        if config.por.state_dim != config.env.obs_dim or config.por.action_dim != config.env.action_dim:
            raise ValueError("POR 的状态、动作维度必须与环境一致")
        if config.td3.action_limit != 1.0:
            raise ValueError("当前环境要求 TD3 action_limit=1.0")
        set_random_seed(config.online.seed)
        self.device = torch.device(config.online.device)

        # 数据集与环境划分
        source_checkpoint = config.online.resume_from or config.online.pretrained_por_path
        if config.data.date_split_path is None and source_checkpoint is not None:
            saved_split_path = Path(source_checkpoint).parent / "date_split.csv"
            if saved_split_path.is_file():
                config.data.date_split_path = saved_split_path
        self.bundle = (
            bundle if bundle is not None
            else build_dataset_bundle(config.data, config.env)
        )
        if config.data.date_split_path is not None and bundle is not None:
            saved_split = load_date_split(config.data.date_split_path)
            for month, current in self.bundle.date_split.items():
                previous = saved_split.get(month, {})
                if set(previous) != set(current) or any(
                    (previous[day] == "train") != (current[day] == "train") for day in current
                ):
                    raise ValueError(f"{month} 的训练日期与 checkpoint 日期划分不一致")
        if offline_dataset is None:
            specified_scale = (
                reward_scale if reward_scale is not None
                else config.online.reward_scale
            )
            self.offline_dataset, self.reward_scale = (
                build_offline_transition_dataset(
                    config=config,
                    bundle=self.bundle,
                    reward_scale=specified_scale,
                )
            )
        else:
            resolved_scale = (
                reward_scale if reward_scale is not None
                else config.online.reward_scale
            )
            if resolved_scale is None:
                raise ValueError(
                    "外部传入 offline_dataset 时，必须显式提供 "
                    "reward_scale 或 config.online.reward_scale。"
                    "请确保 offline_dataset 的 rewards 已按该尺度缩放。"
                )
            resolved_scale = float(resolved_scale)
            if not math.isfinite(resolved_scale) or resolved_scale <= 0.0:
                raise ValueError("reward_scale 必须是有限正数")
            self.offline_dataset = offline_dataset
            self.reward_scale = resolved_scale

        config.online.reward_scale = self.reward_scale

        # 探索噪声默认按总环境步数比例衰减
        config.td3.exploration_noise_decay_steps = (
            config.td3.resolve_exploration_decay_steps(
                config.online.total_env_steps
            )
        )

        # 输出目录
        timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        run_name = run_name or "por_td3"
        self.output_dir = Path(config.online.output_root) / run_name / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self._save_config()
        pd.DataFrame([
            {"month": month, "date": day, "split": split}
            for month, dates in self.bundle.date_split.items()
            for day, split in sorted(dates.items())
        ]).to_csv(self.output_dir / "date_split.csv", index=False)

        # TD3 Agent
        self.agent = TD3Agent(
            por_config=config.por,
            td3_config=config.td3,
            device=self.device,
        )
        if config.online.resume_from is not None:
            checkpoint = self.agent.load_checkpoint(
                config.online.resume_from, load_optimizers=True,
            )
            self.env_steps = int(checkpoint.get("step", 0))
        else:
            if config.online.pretrained_por_path is None:
                raise ValueError(
                    "未设置 config.online.pretrained_por_path，"
                    "无法加载预训练 POR 模型"
                )
            migration = self.agent.load_pretrained_por(config.online.pretrained_por_path)
            print("Pretrained Execute distribution:", migration["execute_distribution"])
            self.env_steps = 0

        # 记录实际迁移后的策略分布与旧版兼容配置。
        self._save_config()

        # Replay Buffer
        self.online_buffer = OnlineReplayBuffer(
            capacity=config.replay.capacity,
            state_dim=config.por.state_dim,
            action_dim=config.por.action_dim,
        )
        self.mixed_buffer = MixedReplayBuffer(
            offline_dataset=self.offline_dataset,
            online_buffer=self.online_buffer,
            offline_ratio=config.replay.offline_ratio_at_step(
                self.env_steps, config.online.online_warmup_steps,
            ),
        )

        # 环境
        self.train_env = create_train_env(
            env_cfg=config.env,
            data_config=config.data,
            max_episode_steps=config.online.episode_length,
            reward_scale=self.reward_scale,
            bundle=self.bundle,
        )
        self.validation_env = create_validation_env(
            env_cfg=config.env,
            data_config=config.data,
            reward_scale=1.0,
            bundle=self.bundle,
        )

        # 日志与统计
        self.train_history: list[dict[str, Any]] = []
        self.validation_history: list[dict[str, Any]] = []
        self.critic_warmup_history: list[dict[str, Any]] = []
        self.episode_count = 0
        self.best_val_reward = -math.inf
        self._update_sums: dict[str, float] = defaultdict(float)
        self._update_counts: dict[str, int] = defaultdict(int)
        self._interval_reward_sum = 0.0
        self._interval_raw_reward_sum = 0.0
        self._interval_reward_count = 0
        self._interval_cost_sum = 0.0
        self._interval_high_count = 0
        self._interval_low_count = 0
        self._interval_rack_count = 0
        self._interval_episode_returns: list[float] = []
        self._interval_episode_lengths: list[int] = []
        
        self.step_history: dict[str, list[Any]] = defaultdict(list)  # 每一步数据
        self.loss_history: dict[str, list[Any]] = defaultdict(list)  # 每一步更新的网络loss

    def _save_config(self) -> None:
        config_dict = (
            self.config.to_dict() if hasattr(self.config, "to_dict") else {}
        )
        with open(
            self.output_dir / "config.json", "w", encoding="utf-8",
        ) as file:
            json.dump(
                config_dict, file, ensure_ascii=False,
                indent=2, default=str,
            )
            
    def _append_step_record(self, **record: Any) -> None:
        for key, value in record.items():
            self.step_history[key].append(value)
            
    def _append_loss_record(self, **record: Any) -> None:
        for key, value in record.items():
            self.loss_history[key].append(value)

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        pd.DataFrame(rows).to_csv(path, index=False)

    def _save_checkpoint(
        self,
        step: int,
        filename: str,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        path = self.output_dir / filename
        checkpoint_extra = {
            "env_steps": int(step),
            "episode_count": int(self.episode_count),
            "reward_scale": float(self.reward_scale),
            "best_val_reward": float(self.best_val_reward),
            "online_buffer_size": int(self.online_buffer.size),
        }
        if extra:
            checkpoint_extra.update(extra)

        self.agent.save_checkpoint(
            path=path, step=int(step), extra=checkpoint_extra,
        )
        return path

    # Critic Warm-up
    def _run_critic_warmup(self, display: TrainingDisplay) -> None:
        total_updates = int(self.config.online.critic_warmup_updates)
        if total_updates <= 0:
            return

        sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        log_every = 100
        display.start("Critic Warm-up", total_updates)
        for update_idx in range(1, total_updates + 1):
            batch = sample_offline_batch(
                self.offline_dataset, self.config.replay.batch_size,
            )
            info = self.agent.update_critic(batch)
            # Critic-only warm-up 时只同步目标 Critic
            self.agent.update_target(update_actor=False)
            for key, value in info.items():
                if isinstance(value, (int, float)):
                    value = float(value)
                    if math.isfinite(value):
                        sums[key] += value
                        counts[key] += 1
            row: dict[str, Any] = {"warmup_update": int(update_idx)}
            for key in sums:
                row[f"mean_{key}"] = sums[key] / max(counts[key], 1)
            display.update(update_idx, row)
            if update_idx % log_every == 0 or update_idx == total_updates:
                self.critic_warmup_history.append(row)
                self._write_csv(
                    self.output_dir / "critic_warmup_history.csv",
                    self.critic_warmup_history,
                )
                display.table("warmup", self.critic_warmup_history)
        display.update(total_updates, row, force=True)

    # 训练日志
    def _accumulate_update(self, info: dict[str, float]) -> None:
        for key, value in info.items():
            if not isinstance(value, (int, float)):
                continue
            value = float(value)
            if not math.isfinite(value):
                continue
            self._update_sums[key] += value
            self._update_counts[key] += 1

    def _training_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "step": int(self.env_steps),
            "episode_count": int(self.episode_count),
            "online_buffer_size": int(self.online_buffer.size),
            "offline_ratio": float(self.mixed_buffer.offline_ratio),
        }
        if self._interval_reward_count > 0:
            # 与 episode 累计量 / TRAIN_DAYS 同义，但按实际交互时长计算，兼容短 episode。
            interaction_days = self._interval_reward_count * self.config.env.dt_hours / 24.0
            row["interaction_days"] = interaction_days
            row["mean_daily_reward"] = self._interval_raw_reward_sum / interaction_days
            row["mean_daily_cooling_cost"] = self._interval_cost_sum / interaction_days
            row["mean_daily_high_violation_count"] = self._interval_high_count / interaction_days
            row["mean_daily_low_violation_count"] = self._interval_low_count / interaction_days
            row["mean_online_reward"] = (
                self._interval_reward_sum / self._interval_reward_count
            )
            row["mean_raw_online_reward"] = (
                self._interval_raw_reward_sum / self._interval_reward_count
            )
            row["mean_online_cost"] = self._interval_cost_sum / self._interval_reward_count
            row["mean_high_violation_count"] = self._interval_high_count / self._interval_reward_count
            row["mean_low_violation_count"] = self._interval_low_count / self._interval_reward_count
            row["total_online_cost"] = self._interval_cost_sum
            row["high_violation_count"] = self._interval_high_count
            row["low_violation_count"] = self._interval_low_count
            row["rack_count"] = self._interval_rack_count
            if self._interval_rack_count > 0:
                row["high_violation_pct"] = 100.0 * self._interval_high_count / self._interval_rack_count
                row["low_violation_pct"] = 100.0 * self._interval_low_count / self._interval_rack_count
        if self._interval_episode_returns:
            row["mean_episode_return"] = float(
                np.mean(self._interval_episode_returns)
            )
            row["mean_episode_length"] = float(
                np.mean(self._interval_episode_lengths)
            )
        for key in sorted(self._update_sums):
            count = self._update_counts[key]
            row[f"mean_{key}"] = (
                self._update_sums[key] / count if count > 0 else float("nan")
            )

        return row

    def _log_training(self, display: TrainingDisplay) -> None:
        row = self._training_row()
        self.train_history.append(row)
        self._write_csv(
            self.output_dir / "train_history.csv", self.train_history,
        )
        display.update(self.env_steps, row, force=True)
        display.table("training", self.train_history)

        # 重置当前日志区间统计
        self._update_sums = defaultdict(float)
        self._update_counts = defaultdict(int)
        self._interval_reward_sum = 0.0
        self._interval_raw_reward_sum = 0.0
        self._interval_reward_count = 0
        self._interval_cost_sum = 0.0
        self._interval_high_count = 0
        self._interval_low_count = 0
        self._interval_rack_count = 0
        self._interval_episode_returns = []
        self._interval_episode_lengths = []

    # 周期性验证
    def _run_validation(self, display: TrainingDisplay) -> dict[str, float]:
        display.set_activity(f"Validating {self.validation_env.split} at step {self.env_steps:,}")
        metrics, _ = evaluate_closed_loop(
            agent=self.agent,
            env=self.validation_env,
            split=self.validation_env.split,
            deterministic=True,
            progress_callback=lambda done, total: display.set_activity(
                f"Validating {self.validation_env.split} at step {self.env_steps:,}: {done:,}/{total:,}",
                force=done == total,
            ),
        )
        row: dict[str, Any] = {
            "step": int(self.env_steps),
            "split": self.validation_env.split,
        }
        row.update({
            f"val_{key}": float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        })
        self.validation_history.append(row)
        self._write_csv(
            self.output_dir / "validation_history.csv",
            self.validation_history,
        )
        display.table("validation", self.validation_history)

        score = float(metrics["total_reward"])
        if math.isfinite(score) and score > self.best_val_reward:
            self.best_val_reward = score
            self._save_checkpoint(
                step=self.env_steps,
                filename="best.pt",
                extra={
                    "reason": "best_validation",
                    "validation_total_reward": score,
                    "validation_split": self.validation_env.split,
                },
            )
        display.set_activity("")
        return metrics
    
    def _save_step_history(self) -> None:
        if self.step_history:
            np.savez_compressed(
                self.output_dir / "step_history.npz",
                **{k: np.asarray(v) for k, v in self.step_history.items()},
            )
        if self.loss_history:
            np.savez_compressed(
                self.output_dir / "loss_history.npz",
                **{k: np.asarray(v) for k, v in self.loss_history.items()},
            )

    # 在线训练闭环
    def train(self) -> dict[str, Any]:
        with TrainingDisplay() as display:
            return self._train(display)

    def _train(self, display: TrainingDisplay) -> dict[str, Any]:
        config = self.config

        # 1. Critic Warm-up（纯离线）
        self._run_critic_warmup(display)

        # 2. 初始化训练环境
        observation, _ = self.train_env.reset(seed=config.online.seed)
        display.start("Online Training", config.online.total_env_steps, self.env_steps)
        display.set_activity("Collecting online experience" if self.online_buffer.size < config.online.online_warmup_steps else "")
        try:
            # 3. 在线交互与更新
            while self.env_steps < config.online.total_env_steps:
                self.agent.set_env_steps(self.env_steps)
                action = self.agent.select_action(
                    observation, deterministic=False,
                )
                (
                    next_observation, reward, terminated, truncated, info,
                ) = self.train_env.step(action)

                # 环境返回的 reward 已按 reward_scale 缩放
                self.online_buffer.add(
                    observation=observation,
                    action=action,
                    reward=reward,
                    next_observation=next_observation,
                    terminated=terminated,
                    truncated=truncated,
                )
                self._interval_reward_sum += float(reward)
                self._interval_raw_reward_sum += float(
                    info.get("raw_reward", reward)
                )
                self._interval_reward_count += 1
                self._interval_cost_sum += float(info["energy_cost"])
                self._interval_high_count += int(info["high_violation_count"])
                self._interval_low_count += int(info["low_violation_count"])
                self._interval_rack_count += int(info["rack_count"])
                self.env_steps += 1
                
                self._append_step_record(
                    env_step   = int(self.env_steps),
                    episode    = int(self.episode_count),
                    reward     = float(reward),
                    raw_reward = float(info.get("raw_reward", reward)),
                    cost       = float(info["energy_cost"]),
                    high_violation_count = int(info["high_violation_count"]),
                    low_violation_count  = int(info["low_violation_count"]),
                    exploration_noise = float(self.agent.current_exploration_noise()),
                )

                if terminated or truncated:
                    self.episode_count += 1
                    episode_return = float(
                        info.get("episode_reward", reward)
                    )
                    episode_length = int(
                        info.get("episode_step", self.train_env.current_step)
                    )
                    self._interval_episode_returns.append(episode_return)
                    self._interval_episode_lengths.append(episode_length)
                    observation, _ = self.train_env.reset()
                else:
                    observation = next_observation

                # 在线 warm-up 完成后开始 TD3 更新
                self.mixed_buffer.offline_ratio = config.replay.offline_ratio_at_step(
                    self.env_steps, config.online.online_warmup_steps,
                )
                warmup_ready = (
                    self.online_buffer.size
                    >= config.online.online_warmup_steps
                )
                should_update = (
                    warmup_ready
                    and self.env_steps % config.online.update_interval == 0
                )
                if should_update:
                    if display.activity == "Collecting online experience":
                        display.set_activity("")
                    for update_idx in range(config.online.updates_per_step):
                        batch = self.mixed_buffer.sample(
                            config.replay.batch_size
                        )
                        update_info = self.agent.update(batch)
                        update_info["offline_ratio"] = self.mixed_buffer.last_offline_fraction
                        self._accumulate_update(update_info)
                        
                        self._append_loss_record(
                            env_step   = int(self.env_steps),
                            update_idx = int(update_idx),
                            
                            critic_loss=float(update_info.get("critic_loss", float("nan"))),
                            actor_loss=float(update_info.get("actor_loss", float("nan"))),
                            actor_q_mean=float(update_info.get("actor_q_mean", float("nan"))),
                            td_abs_mean=float(update_info.get("td_abs_mean", float("nan"))),
                            actor_updated=int(update_info["actor_updated"]),
                            offline_ratio=float(update_info["offline_ratio"]),
                        )

                display.update(self.env_steps, self._training_row())

                # 日志
                if self.env_steps % config.online.log_interval == 0:
                    self._log_training(display)

                # 周期验证
                if self.env_steps % config.online.eval_interval == 0:
                    self._run_validation(display)

                # 周期保存
                if (
                    self.env_steps % config.online.checkpoint_interval == 0
                ):
                    self._save_checkpoint(
                        step=self.env_steps,
                        filename=f"por_td3_step_{self.env_steps}.pt",
                    )

            # 记录最后不足一个日志区间的数据
            if self._interval_reward_count > 0 or self._update_sums:
                self._log_training(display)

            # 4. 保存最后一步模型，最终测试优先使用本次训练的最佳验证模型。
            best_path = self.output_dir / "best.pt"
            final_path = self._save_checkpoint(
                step=self.env_steps,
                filename="final.pt",
            )
            
            # save the step history
            self._save_step_history()
            
            test_checkpoint = final_path
            test_model_step = self.env_steps
            if best_path.is_file():
                checkpoint = self.agent.load_checkpoint(best_path, load_optimizers=True)
                test_checkpoint = best_path
                test_model_step = int(checkpoint["step"])

            test_env = create_test_env(
                env_cfg=config.env,
                data_config=config.data,
                reward_scale=1.0,
                bundle=self.bundle,
            )
            display.set_activity(f"Final testing: {test_checkpoint.name} (step {test_model_step:,})")
            try:
                test_metrics, test_frame = evaluate_closed_loop(
                    agent=self.agent,
                    env=test_env,
                    split="test",
                    deterministic=True,
                    progress_callback=lambda done, total: display.set_activity(
                        f"Final testing: {test_checkpoint.name} | {done:,}/{total:,}",
                        force=done == total,
                    ),
                )
            finally:
                test_env.close()

            test_row = {
                "step": int(test_model_step),
                "training_end_step": int(self.env_steps),
                "checkpoint": test_checkpoint.name,
                **test_metrics,
            }
            pd.DataFrame([test_row]).to_csv(
                self.output_dir / "test_metrics.csv", index=False,
            )
            test_frame.to_csv(
                self.output_dir / "test_trajectory.csv", index=False,
            )
            display.table("test", [test_row])
            display.set_activity("Training and final testing completed")
            return {
                "final_test_metrics": test_metrics,
                "test_checkpoint": str(test_checkpoint),
                "test_model_step": int(test_model_step),
                "train_history": self.train_history,
                "validation_history": self.validation_history,
                "critic_warmup_history": self.critic_warmup_history,
                "output_dir": str(self.output_dir),
            }
        finally:
            self.train_env.close()
            self.validation_env.close()


def main() -> None:
    """在仓库根目录中通过 python -m POR_TD3.trainer 启动训练。"""
    import argparse

    parser = argparse.ArgumentParser(description="POR-TD3 online training")
    parser.add_argument("--pretrained-por-path", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--total-env-steps", type=int, default=20_000)
    parser.add_argument("--validation-ratio", type=float, default=0.0)
    parser.add_argument("--offline-ratio", type=float, default=0.2,
                        help="Initial offline sample fraction")
    parser.add_argument("--offline-ratio-decay-steps", type=int, default=0,
                        help="Environment steps after online warm-up to decay to zero; 0 keeps the ratio fixed")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=5_000)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000)
    args = parser.parse_args()

    config = PORDT3Config()
    config.env.tariff_mode = config.data.tariff_mode
    config.data.validation_ratio = args.validation_ratio
    config.online.device = args.device
    config.online.pretrained_por_path = args.pretrained_por_path or find_pretrained_por_checkpoint(
        config.data.project_root / "POR_test" / "loggers"
    )
    config.online.total_env_steps = args.total_env_steps
    config.online.log_interval = args.log_interval
    config.online.eval_interval = args.eval_interval
    config.online.checkpoint_interval = args.checkpoint_interval
    config.online.__post_init__()
    config.replay.capacity = 100_000
    config.replay.offline_ratio = args.offline_ratio
    config.replay.offline_ratio_decay_steps = args.offline_ratio_decay_steps

    trainer = PORDT3Trainer(config=config, run_name=args.run_name)
    print("Output directory:", trainer.output_dir, flush=True)
    result = trainer.train()
    print("Test checkpoint:", result["test_checkpoint"])
    print("Output directory:", result["output_dir"])


if __name__ == "__main__":
    main()
