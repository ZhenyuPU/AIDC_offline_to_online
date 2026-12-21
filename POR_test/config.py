from dataclasses import dataclass
from pathlib import Path


@dataclass
class DataConfig:
    project_root: Path = Path(r"E:\AI Data Center Thermal\aidc_management")
    months: tuple[str, ...] = ("04_21", "05_21", "06_21", "02_22", "03_22", "04_22", "09_22")
    split_seed: int = 42
    train_ratio: float = 0.70
    tariff_mode: str = "tou"
    clip_actions: bool = True
    # 可复用已有实验的日期划分；None 时按随机种子划分。
    date_split_path: Path | None = None

    @property
    def price_path(self):
        return self.project_root / "Data" / "price_sequence.csv"


@dataclass
class PORConfig:
    """
    POR-Residual 模型配置。
    """

    # 完整状态维度。
    state_dim: int = 113

    # 原环境动作维度。
    action_dim: int = 14

    # Guide预测与当前状态相同顺序的完整113维下一状态。
    goal_indices: tuple[int, ...] = tuple(
        range(state_dim)
    )

    hidden_dim: int = 512
    hidden_layers: int = 3

    discount: float = 0.99
    expectile: float = 0.6

    # 数据中心奖励数值可能明显大于D4RL奖励。
    # 第一版采用较小值，后续根据advantage分布调整。
    advantage_temperature: float = 0.2  # 0.01

    max_advantage_weight: float = 20.0  # 100.0
    target_ema_rate: float = 0.002

    value_lr: float = 1e-4
    guide_lr: float = 1e-4
    execute_lr: float = 1e-4
    # POR 默认恢复原始高斯行为克隆，tanh_gaussian 仅用于兼容已有实验。
    execute_distribution: str = "gaussian"

    @property
    def goal_dim(self) -> int:
        return len(self.goal_indices)


@dataclass
class TrainingConfig:
    seed: int = 42
    device: str = "cpu"

    batch_size: int = 256
    train_steps: int = 100000

    log_interval: int = 100
    evaluation_interval: int = 100
    checkpoint_interval: int = 100
    num_workers: int = 0
