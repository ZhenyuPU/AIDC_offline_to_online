from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    """
    离线数据集配置。

    02_22 暂时未加入，因为该月份的功耗数据结构需要进一步核对。
    """

    project_root: Path = Path(
        r"E:\AI Data Center Thermal\aidc_management"
    )

    train_months: tuple[str, ...] = (
        "04_21",
        "05_21",
        "06_21",
        "03_22",
        "04_22",
        "09_22",
    )

    test_months: tuple[str, ...] = (
        "04_21",
        "05_21",
        "06_21",
        "03_22",
        "04_22",
        "09_22",
    )

    train_size: float = 0.8

    # 是否使用已有的分时电价。
    tariff_mode: str = "tou"

    # 是否将历史物理动作裁剪到现有环境动作边界。
    # 当前应保持 True，后续需要专门检查被裁剪的比例。
    clip_actions: bool = True

    cache_dir: Path = field(
        default_factory=lambda: Path(
            r"E:\AI Data Center Thermal"
            r"\aidc_management\POR_Policy\cache"
        )
    )

    @property
    def price_path(self) -> Path:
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

    # z_(t+1)：
    # 0:49   下一时刻49个机架温度
    # 49:55  下一时刻6个CRAC回风温度
    # 104:107 下一时刻3个制冷功耗
    # z_(t+1) 使用完整的113维下一时刻状态。
    goal_indices: tuple[int, ...] = tuple(
        range(state_dim)
    )

    hidden_dim: int = 256
    hidden_layers: int = 2

    discount: float = 0.99
    expectile: float = 0.9

    # 数据中心奖励数值可能明显大于D4RL奖励。
    # 第一版采用较小值，后续根据advantage分布调整。
    advantage_temperature: float = 0.01

    max_advantage_weight: float = 100.0
    target_ema_rate: float = 0.002

    value_lr: float = 1e-4
    guide_lr: float = 1e-4
    execute_lr: float = 1e-4

    @property
    def goal_dim(self) -> int:
        return len(self.goal_indices)


@dataclass
class TrainingConfig:
    seed: int = 42
    device: str = "cpu"

    batch_size: int = 128
    train_steps: int = 1_000

    log_interval: int = 100
    evaluation_interval: int = 100
    checkpoint_interval: int = 100
    num_workers: int = 0

    # 113维完整目标状态模型的单独保存目录。
    checkpoint_dir: Path = field(
        default_factory=lambda: Path(
            r"E:\AI Data Center Thermal"
            r"\aidc_management\POR_Policy"
            r"\checkpoints_full_113_goal"
        )
    )