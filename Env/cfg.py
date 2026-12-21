import numpy as np
from dataclasses import dataclass, field


@dataclass
class EnvConfig:

    # =========================
    # Environment dimensions
    # =========================
    n_rack: int = 49  #机架数量
    n_crac: int = 6  #空调数量

    obs_dim: int = 113  #状态维度
    
    action_dim: int = 14  #动作维度

    # RL action统一为[-1, 1]
    action_low: float = -1.0  
    action_high: float = 1.0  

    # =========================
    # Thermal model
    # =========================
    T: int = 4  #最近4个采样点的历史数据点 跨度45min 
    H: int = 1  #模型每次向未来预测1步 15分钟后的温度
    #和论文好像说的不太一样？？？问一下师兄

    # =========================
    # Episode
    # =========================
    max_episode_steps: int = 96 * 10    #1小时4步 每回合最多960步=10天
    dt_hours: float = 0.25  #1步对应多少小时，为什么不是0.25？？？   

    # =========================
    # Electricity tariff
    # =========================
    # "tou": use the time-of-use price in the observation and reward.
    # "flat": use flat_price in the observation and reward.  The original
    # time-of-use price is still retained by the environment for common-basis
    # billing and evaluation.
    tariff_mode: str = "tou"
    flat_price: float = 0.5

    # =========================
    # Physical action bounds  #空调转速/温度 水流速/水温 4者物理意义动作边界
    # =========================
    fan_speed_min: float = 20.0
    fan_speed_max: float = 100.0

    sup_air_temp_min: float = 7.0
    sup_air_temp_max: float = 26.0

    wat_speed_min: float = 20.0
    wat_speed_max: float = 120.0

    sup_wat_temp_min: float = 6.0
    sup_wat_temp_max: float = 20.0

    # =========================
    # Thermal limits 温度限制和极限温度范围
    # =========================
    temp_min_limit: float = 18.0
    temp_max_limit: float = 27.0

    temp_hard_min: float = 15.0
    temp_hard_max: float = 32.0

    # =========================
    # Reward 奖励中各部分权重
    # =========================
    energy_weight: float = 1.0
    temp_weight: float = 500 # 750.0
    action_smooth_weight: float = 0.1

    # # =========================
    # # 新奖励函数参数
    # # =========================

    # 软安全边界
    temp_soft_min: float = 19.0
    temp_soft_max: float = 25.5

    # 接近边界时的软惩罚权重
    soft_temp_weight: float = 20.0 # 20.0


    # =========================
    # Chiller
    # =========================
    chiller_cop: float = 2.0 #冷水机的制冷系数cop 算功耗用的
    # 旧实验配置缺少该字段，保留其原始计算口径。新 SAC 使用经历史数据
    # 核对的 0.75 下限，防止多项式外推至零或负 COP。
    crac_cop_min: float = 0.05

    # =========================
    # Observation normalization #定义个状态变量在归一化时候需要的均值和标准差
    # =========================
    obs_stats: dict = field(default_factory=lambda: {
        "T_r_mean": 25.0,
        "T_r_std": 5.0,

        "T_c_mean": 28.0,
        "T_c_std": 5.0,

        "rack_power_mean": 14.0,
        "rack_power_std": 5.0,

        "chiller_power_mean": 100.0,
        "chiller_power_std": 30.0,

        "crac_power_mean": 50.0,
        "crac_power_std": 15.0,

        "cdu_power_mean": 20.0,
        "cdu_power_std": 5.0,

        "price_mean": 0.5,
        "price_std": 0.3,

        "ambient_mean": 20.0,
        "ambient_std": 10.0,
    })

    @property
    def base_observation_dim(self) -> int:
        return 2 * self.n_rack + self.n_crac + 9

    @property
    def include_previous_action(self) -> bool:
        return self.obs_dim == self.base_observation_dim + self.action_dim

    def normalize_physical_action(self, action: np.ndarray) -> np.ndarray:
        """按现有物理动作边界归一化，保留历史实测的边界外取值。"""
        lower = np.array(
            [self.fan_speed_min] * self.n_crac
            + [self.sup_air_temp_min] * self.n_crac
            + [self.wat_speed_min, self.sup_wat_temp_min],
            dtype=np.float32,
        )
        upper = np.array(
            [self.fan_speed_max] * self.n_crac
            + [self.sup_air_temp_max] * self.n_crac
            + [self.wat_speed_max, self.sup_wat_temp_max],
            dtype=np.float32,
        )
        return 2.0 * (np.asarray(action, dtype=np.float32) - lower) / (upper - lower) - 1.0
