from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from Env.cfg import EnvConfig
from POR_test.config import PORConfig
from utils.data_split import DataConfig


# 自动定位仓库根目录，避免像原 POR_test/config.py 那样写死本机路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PORDT3DataConfig(DataConfig):
    # 占全部日期的比例，从原 POR 的 test 日期中划出；0 或 None 表示复用 test 验证。
    validation_ratio: float | None = 0.0


@dataclass
class TD3Config:
    """TD3 算法配置。

    Actor 由预训练 POR 的 Guide 和 Execute 组成，其网络维度由
    PORConfig 决定；这里只配置 Critic、TD3 更新和探索相关参数。
    """

    # Critic: Twin Q(s, a)
    critic_hidden_dim: int = 256
    critic_hidden_layers: int = 2

    # 优化器
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4

    # RL 参数
    discount: float = 0.99
    tau: float = 0.01          # Target Critic / Target Actor 软更新系数

    # TD3 延迟 Actor 更新与目标策略平滑
    policy_delay: int = 5
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5

    # 在线探索：确定性动作叠加的高斯噪声标准差。
    # 默认从 exploration_noise 按 env_steps 指数衰减到 exploration_noise_min。
    exploration_noise: float = 0.05
    exploration_noise_min: float = 0.02
    # 衰减完成比例：1.0 表示在 total_env_steps 处到达下限；
    # 0.5 表示在训练进行到一半时到达下限。
    exploration_noise_decay_ratio: float = 1.0
    # 可直接指定衰减步数；None 时按 decay_ratio * total_env_steps 自动计算。
    exploration_noise_decay_steps: int | None = None

    # 与 POR GaussianPolicy 保持一致的 log_std 范围
    # 仅用于兼容预训练 checkpoint 的参数结构，不参与 TD3 损失。
    log_std_min: float = -5.0
    log_std_max: float = 2.0

    # 环境动作空间为 [-1, 1]
    action_limit: float = 1.0

    # 梯度裁剪；None 表示不裁剪
    grad_clip_norm: float | None = 20.0

    # 默认继承 Gaussian + Clamp POR 的确定性动作，迁移时按 checkpoint 自动设置。
    preserve_por_action_mean: bool = True

    # Critic loss 类型与 Huber delta
    critic_loss_type: str = "mse"   # "mse" 或 "huber"
    huber_delta: float = 1.0          # |TD error| < delta 用平方，超过则线性

    def __post_init__(self) -> None:
        if not isinstance(self.policy_delay, int) or self.policy_delay < 1:
            raise ValueError("policy_delay 必须为正整数")
        for name in ("actor_lr", "critic_lr"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为有限正数")
        if not 0.0 <= self.discount <= 1.0:
            raise ValueError("discount 必须在 [0, 1] 内")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau 必须在 (0, 1] 内")
        if self.critic_loss_type not in ("mse", "huber"):
            raise ValueError("critic_loss_type 必须为 mse 或 huber")
        if self.critic_loss_type == "huber" and (not math.isfinite(self.huber_delta) or self.huber_delta <= 0):
            raise ValueError("huber_delta 必须为有限正数")
        for name in ("target_policy_noise", "target_noise_clip", "grad_clip_norm"):
            value = getattr(self, name)
            if value is not None and float(value) < 0.0:
                raise ValueError(f"{name} 不能小于 0")
        if float(self.exploration_noise) < 0.0:
            raise ValueError("exploration_noise 不能小于 0")
        if float(self.exploration_noise_min) <= 0.0:
            raise ValueError("exploration_noise_min 必须大于 0")
        if float(self.exploration_noise_min) > float(self.exploration_noise):
            raise ValueError("exploration_noise_min 不能大于 exploration_noise")
        if float(self.exploration_noise_decay_ratio) <= 0.0:
            raise ValueError("exploration_noise_decay_ratio 必须大于 0")
        if self.exploration_noise_decay_steps is not None:
            self.exploration_noise_decay_steps = int(self.exploration_noise_decay_steps)
            if self.exploration_noise_decay_steps <= 0:
                raise ValueError("exploration_noise_decay_steps 必须大于 0")

    def resolve_exploration_decay_steps(self, total_env_steps: int) -> int:
        if self.exploration_noise_decay_steps is not None:
            return int(self.exploration_noise_decay_steps)
        return max(
            1,
            int(round(
                float(total_env_steps) * float(self.exploration_noise_decay_ratio)
            )),
        )


@dataclass
class ReplayConfig:
    """在线经验池与离线/在线混合采样配置。"""

    # 在线经验池容量（按 transition 数量计）
    capacity: int = 1_000_000

    # 每次 TD3 更新的 batch size
    batch_size: int = 1024

    # 每个 batch 中离线样本的初始比例，例如 0.5 表示各一半。
    offline_ratio: float = 0.2
    # 在线经验预热结束后，用多少个环境步将离线比例线性降至 0。
    # 0 保留固定比例，便于复用旧实验配置。
    offline_ratio_decay_steps: int = 0

    def offline_ratio_at_step(self, env_steps: int, online_warmup_steps: int) -> float:
        if not 0.0 <= self.offline_ratio <= 1.0:
            raise ValueError("offline_ratio 必须在 [0, 1] 内")
        if self.offline_ratio_decay_steps < 0:
            raise ValueError("offline_ratio_decay_steps 必须不小于 0")
        if self.offline_ratio_decay_steps == 0:
            return float(self.offline_ratio)
        elapsed = max(0, env_steps - max(1, online_warmup_steps))
        remaining = max(0.0, 1.0 - elapsed / self.offline_ratio_decay_steps)
        return float(self.offline_ratio * remaining)


@dataclass
class OnlineTrainingConfig:
    """在线微调闭环配置。"""

    seed: int = 42
    device: str = "cpu"

    # 在线环境交互总步数
    total_env_steps: int = 100_000

    # 每个在线 episode 的最大步数；10 天 = 10 * 96 = 960 步
    episode_length: int = 960

    # 先收集多少条在线经验后，才开始执行 TD3 更新
    online_warmup_steps: int = 10_000

    # 在环境交互前，仅用离线数据对 Critic 做 warm-up 的梯度步数
    critic_warmup_updates: int = 10_000

    # 每隔多少个环境步执行一次参数更新
    update_interval: int = 1

    # 每次更新时执行多少轮 TD3 更新
    updates_per_step: int = 1

    # 周期性验证、日志与保存间隔，单位均为环境步
    eval_interval: int = 10_000
    log_interval: int = 100
    checkpoint_interval: int = 10_000

    # 奖励缩放。
    # None 表示由 trainer 使用离线训练集 rewards 的标准差自动计算，
    # 与 POR 离线训练保持一致；在线 reward 也必须除以同一个值。
    reward_scale: float | None = None

    # 预训练 POR checkpoint，例如 POR_test/loggers/.../por_step_3000.pt
    pretrained_por_path: Path | None = None

    # 断点续训 checkpoint；None 表示从头开始
    resume_from: Path | None = None

    # 在线训练日志、评估结果与 checkpoint 输出目录
    output_root: Path = field(
        default_factory=lambda: PROJECT_ROOT / "POR_TD3" / "loggers"
    )

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed 必须不小于 0")

        if self.total_env_steps <= 0:
            raise ValueError("total_env_steps 必须大于 0")

        if self.episode_length <= 0:
            raise ValueError("episode_length 必须大于 0")

        if self.online_warmup_steps < 0:
            raise ValueError("online_warmup_steps 不能小于 0")

        if self.critic_warmup_updates < 0:
            raise ValueError("critic_warmup_updates 不能小于 0")

        for name in (
            "update_interval",
            "updates_per_step",
            "eval_interval",
            "log_interval",
            "checkpoint_interval",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须大于 0")

        if self.reward_scale is not None and self.reward_scale <= 0.0:
            raise ValueError("reward_scale 必须大于 0，或设为 None")

        # 统一转换为 Path，允许 notebook 中直接传字符串
        if self.pretrained_por_path is not None:
            self.pretrained_por_path = Path(self.pretrained_por_path).expanduser()
        if self.resume_from is not None:
            self.resume_from = Path(self.resume_from).expanduser()
        self.output_root = Path(self.output_root).expanduser()


@dataclass
class PORDT3Config:
    """POR-TD3 完整实验配置。"""

    env: EnvConfig = field(default_factory=EnvConfig)
    data: PORDT3DataConfig = field(
        default_factory=lambda: PORDT3DataConfig(project_root=PROJECT_ROOT)
    )
    por: PORConfig = field(default_factory=PORConfig)
    td3: TD3Config = field(default_factory=TD3Config)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    online: OnlineTrainingConfig = field(
        default_factory=OnlineTrainingConfig
    )

    def to_dict(self) -> dict[str, Any]:
        """用于保存训练配置或写入日志。"""
        return asdict(self)
