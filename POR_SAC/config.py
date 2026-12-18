from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from Env.cfg import EnvConfig
from POR_test.config import DataConfig, PORConfig


# 自动定位仓库根目录，避免像原 POR_test/config.py 那样写死本机路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PORSACDataConfig(DataConfig):
    # 占全部日期的比例，从原 POR 的 test 日期中划出；0 或 None 表示复用 test 验证。
    validation_ratio: float | None = 0.0


@dataclass
class SACConfig:
    """SAC 算法配置。

    Actor 由预训练 POR 的 Guide 和 Execute 组成，其网络维度由
    PORConfig 决定；这里只配置 Critic 和 SAC 优化相关参数。
    """

    # Critic: Twin Q(s, a)
    critic_hidden_dim: int = 256
    critic_hidden_layers: int = 2

    # 优化器
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4

    # RL 参数
    discount: float = 0.99
    tau: float = 0.005          # Target Critic 软更新系数

    # 熵正则
    init_alpha: float = 0.2
    automatic_entropy_tuning: bool = True
    # None 表示使用 -action_dim 作为目标熵
    target_entropy: float | None = None

    # 与 POR GaussianPolicy 保持一致的 log_std 范围
    log_std_min: float = -5.0
    log_std_max: float = 2.0

    # 环境动作空间为 [-1, 1]
    action_limit: float = 1.0

    # 梯度裁剪；None 表示不裁剪
    grad_clip_norm: float | None = 10.0

    # 默认继承 Gaussian + Clamp POR 的确定性动作，迁移时按 checkpoint 自动设置。
    preserve_por_action_mean: bool = True

    def __post_init__(self) -> None:
        if self.critic_hidden_dim <= 0 or self.critic_hidden_layers <= 0:
            raise ValueError("Critic hidden_dim / hidden_layers 必须大于 0")

        for name in ("actor_lr", "critic_lr", "alpha_lr"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} 必须大于 0")

        if not 0.0 < self.discount <= 1.0:
            raise ValueError("discount 必须在 (0, 1] 内")

        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau 必须在 (0, 1] 内")

        if self.init_alpha <= 0.0:
            raise ValueError("init_alpha 必须大于 0")

        if self.log_std_min >= self.log_std_max:
            raise ValueError("log_std_min 必须小于 log_std_max")

        if self.action_limit <= 0.0:
            raise ValueError("action_limit 必须大于 0")

        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm 必须大于 0，或设为 None")


@dataclass
class ReplayConfig:
    """在线经验池与离线/在线混合采样配置。"""

    # 在线经验池容量（按 transition 数量计）
    capacity: int = 1_000_000

    # 每次 SAC 更新的 batch size
    batch_size: int = 256

    # 每个 batch 中离线样本所占比例，例如 0.5 表示各一半
    offline_ratio: float = 0.5

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("capacity 必须大于 0")

        if self.batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")

        if not 0.0 <= self.offline_ratio <= 1.0:
            raise ValueError("offline_ratio 必须在 [0, 1] 内")


@dataclass
class OnlineTrainingConfig:
    """在线微调闭环配置。"""

    seed: int = 42
    device: str = "cpu"

    # 在线环境交互总步数
    total_env_steps: int = 100_000

    # 每个在线 episode 的最大步数；10 天 = 10 * 96 = 960 步
    episode_length: int = 960

    # 先收集多少条在线经验后，才开始执行 SAC 更新
    online_warmup_steps: int = 1_000

    # 在环境交互前，仅用离线数据对 Critic 做 warm-up 的梯度步数
    critic_warmup_updates: int = 1_000

    # 每隔多少个环境步执行一次参数更新
    update_interval: int = 1

    # 每次更新时执行多少轮 SAC 更新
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
        default_factory=lambda: PROJECT_ROOT / "POR_SAC" / "loggers"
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
class PORSACConfig:
    """POR-SAC 完整实验配置。"""

    env: EnvConfig = field(default_factory=EnvConfig)
    data: PORSACDataConfig = field(
        default_factory=lambda: PORSACDataConfig(project_root=PROJECT_ROOT)
    )
    por: PORConfig = field(default_factory=PORConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    online: OnlineTrainingConfig = field(
        default_factory=OnlineTrainingConfig
    )

    def to_dict(self) -> dict[str, Any]:
        """用于保存训练配置或写入日志。"""
        return asdict(self)
    
    
