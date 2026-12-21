import importlib.util
import math
import sys
import time
from dataclasses import dataclass, field
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import pandas as pd
import gymnasium as gym
import numpy as np
import torch
import yaml
from gymnasium import spaces
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


from Env.env_data import DatasetPool
from utils.seed import set_random_seed

#定义模型加载函数 得到强化学习中用于状态转移的热模型
def load_model():
    
    with open('utils/config.yaml', 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    
    model_path = f'Env/model_pth/thermal_dynamics_model_hist_gru.py'
    module_name = "thermal_dynamics_model_hist_gru"

    spec = importlib.util.spec_from_file_location(module_name, model_path)
    model_module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = model_module
    spec.loader.exec_module(model_module)

    # 使用类
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_module.DCThermalModel(cfg, device=device)
    
    model = model.to(device)
    checkpoint_path = "Env/model_pth/model.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()
    return model


    

class DCThermalManagement(gym.Env):
    """
    Gymnasium environment for data center thermal management using the learned model.

    Action vector:
        [fan_speed(M), supply_air_temp(M), water_flow(1), supply_water_temp(1)]
        It can be given either in physical scale or normalized to [-1, 1].

    Observation vector:
        [rack_inlet_temp(N), crac_return_temp(M), rack_power(N),
        previous_cooling_power(3), current_price(1), time_of_day(2)]
    """
    def __init__(self, cfg=None,):
        super().__init__()

        # 加载模型
        self.model = load_model()
        self.cfg = cfg
        self.T = cfg.T
        self.obs_stats = cfg.obs_stats
        if cfg.obs_dim not in (cfg.base_observation_dim, cfg.base_observation_dim + cfg.action_dim):
            raise ValueError(f"Unsupported observation dimension: {cfg.obs_dim}")
        if cfg.include_previous_action and cfg.T < 2:
            raise ValueError("Previous action observation requires T >= 2")
        if not math.isfinite(cfg.crac_cop_min) or cfg.crac_cop_min <= 0:
            raise ValueError("crac_cop_min must be finite and positive")

        self.tariff_mode = str(
            getattr(cfg, "tariff_mode", "tou")
        ).strip().lower()

        if self.tariff_mode not in {"tou", "flat"}:
            raise ValueError(
                "cfg.tariff_mode must be 'tou' or 'flat', "
                f"got {self.tariff_mode!r}"
            )

        self.flat_price = float(
            getattr(cfg, "flat_price", 0.5)
        )

        if (
            not np.isfinite(self.flat_price)
            or self.flat_price < 0.0
        ):
            raise ValueError(
                "cfg.flat_price must be finite and non-negative, "
                f"got {self.flat_price!r}"
            )
        
        self.device = next(self.model.parameters()).device
        self.max_episode_steps = cfg.max_episode_steps

        # -------------------------
        # obs and action definition
        # -------------------------
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(cfg.obs_dim,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=cfg.action_low,
            high=cfg.action_high,
            shape=(cfg.action_dim,),
            dtype=np.float32,
        )
        #读取电价序列 创建以时间为索引的电价序列
        price_df = pd.read_csv("Data/price_sequence.csv")
        price_index = pd.date_range("2021-01-01 00:00:00", periods=len(price_df), freq="15min")
        self.price = pd.Series(price_df["price"].to_numpy(dtype=np.float32), index=price_index)
        
        


    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        set_random_seed(seed)
        
        self.current_step = 0
        self.episode_reward = 0.0

        options = {} if options is None else options
        month_list = list(options.get("month_list", ["04_21", "05_21", "06_21"]))
        test = bool(options.get("test", False)) #是否使用测试集
        train_size = float(options.get("train_size", 0.8))
        #判断是否需要重新创建数据集池 如果月份列表、测试集标志或训练集大小发生变化，则重新创建数据集池。pool_changed为True表示需要重新创建数据集池
        pool_changed = (
            not hasattr(self, "data_pool")
            or self.data_pool.months != month_list
            or self.data_pool.test != test
            or self.data_pool.train_size != train_size
        )
        #重新创建
        if pool_changed:
            self.data_pool = DatasetPool(month_list, test=test, train_size=train_size)

        self.month, self.sample_idx, sample = self.data_pool.sample_episode_start(self.max_episode_steps, self.np_random)
        self.current_time = sample["timestamp"]


        self.T_r_hist = sample["temp_rack_hist"].clone().to(self.device)
        self.T_c_hist = sample["ret_air_temp_hist"].clone().to(self.device) #空调回风口温度
        self.fan_speed_hist = sample["fan_speed_hist"].clone().to(self.device)
        self.T_air_sup_hist = sample["sup_air_temp_hist"].clone().to(self.device)
        self.T_wat_sup_hist = sample["sup_wat_temp_hist"].clone().to(self.device)
        self.V_wat_sup_hist = sample["wat_speed_hist"].clone().to(self.device)
        self.power_rack_hist = sample["power_rack_hist"].clone().to(self.device)
        self.last_crac_power = sample["crac_power"][-1].clone().to(self.device).reshape(-1)
        self.last_cdu_power = sample["cdu_power"][-1].clone().to(self.device).reshape(-1)
        self.last_chiller_power = sample["chiller_power_measured"][-1].clone().to(self.device).reshape(-1)
        self.ambient = sample["ambient"].clone().to(self.device)    #历史时刻温度

        obs = self._get_observation()
        info = {
            "month": self.month, 
            "split": "test" if test else "train",
            "train_size": train_size,
            "sample_idx": self.sample_idx, 
            "current_time": str(self.current_time)
        }
        return obs, info
    
    
    def _get_price(self, timestamp):
        t = pd.Timestamp(timestamp) #转换成pandas的时间戳对象
        if t.tzinfo is not None: 
            t = t.tz_localize(None) #处理时区信息，确保时间戳是无时区的
        if t not in self.price.index:   #检查时间戳是否在电价序列的索引中，如果不在则抛出异常
            raise ValueError(f"Price not found for timestamp: {t}")
        return float(self.price.loc[t])

    def _get_control_price(self, timestamp):
        """
        返回智能体状态和奖励函数使用的电价。

        tou模式：返回真实分时电价；
        flat模式：返回固定电价。
        """
        if self.tariff_mode == "flat":
            return self.flat_price

        return self._get_price(timestamp)


    #获取真实物理含义的原始状态信息 存入字典并返回
    def get_raw_observation(self):
        """
        获取当前时刻的状态
        Observation vector:
            [rack_inlet_temp(N), crac_return_temp(M), rack_power(N),
            previous_cooling_power(3), current_price(1), time_of_day(2), 历史控制量？
        """
        T_r = self.T_r_hist[-1].cpu().numpy()  # (N,)
        T_c = self.T_c_hist[-1].cpu().numpy()  # (M,)
        rack_power = self.power_rack_hist[-1].cpu().numpy()  # (N,)
        
        crac_power = self.last_crac_power.cpu().numpy()  # (1,)
        cdu_power = self.last_cdu_power.cpu().numpy()  # (1,)
        chiller_power = self.last_chiller_power.cpu().numpy()  # (1,)
        
        # price_t = np.array([self._get_price(self.current_time)], dtype=np.float32)  # (1,)
        price_t = np.array([self._get_control_price(self.current_time)],dtype=np.float32,)

        ambient = self.ambient[-1].cpu().numpy().reshape(-1)  # (1,)
        
        # self.obs_stats
        obs = {
            "T_r": T_r,
            "T_c": T_c,
            "rack_power": rack_power,
            "chiller_power": chiller_power,
            "crac_power": crac_power,
            "cdu_power": cdu_power,
            "price": price_t,
            "ambient": ambient, #室外温度
            "time": self.current_time,
        }
        
        return obs

    #将物理层面的状态信息归一化 生成智能体使用的状态信息
    def _get_observation(self):
        raw_obs = self.get_raw_observation() #上个函数返回的状态信息字典
        T_r = self._normalize(raw_obs["T_r"], self.obs_stats["T_r_mean"], self.obs_stats["T_r_std"])
        T_c = self._normalize(raw_obs["T_c"], self.obs_stats["T_c_mean"], self.obs_stats["T_c_std"])
        rack_power = self._normalize(raw_obs["rack_power"], self.obs_stats["rack_power_mean"], self.obs_stats["rack_power_std"])
        chiller_power = self._normalize(raw_obs["chiller_power"], self.obs_stats["chiller_power_mean"], self.obs_stats["chiller_power_std"])
        crac_power = self._normalize(raw_obs["crac_power"], self.obs_stats["crac_power_mean"], self.obs_stats["crac_power_std"])
        cdu_power = self._normalize(raw_obs["cdu_power"], self.obs_stats["cdu_power_mean"], self.obs_stats["cdu_power_std"])
        price_t = self._normalize(raw_obs["price"], self.obs_stats["price_mean"], self.obs_stats["price_std"])
        ambient = self._normalize(raw_obs["ambient"], self.obs_stats["ambient_mean"], self.obs_stats["ambient_std"])
        time_obs = self._get_time_features()    #获取时间特征 将当前时间转换为周期性特征，使用正弦和余弦函数表示时间的循环性质，在强化学习中有助于捕捉时间相关的模式
        #将所有归一化后的状态信息拼接成一个一维数组，作为智能体的观测向量
        obs = np.concatenate([T_r, T_c, rack_power, chiller_power, crac_power, cdu_power, price_t, ambient, time_obs])
        if self.cfg.include_previous_action:
            obs = np.concatenate([obs, self.cfg.normalize_physical_action(self._previous_physical_action())])
        return obs.astype(np.float32)

    def _previous_physical_action(self):
        # 历史窗口末尾是当前控制时刻的占位量，倒数第二项是 t-1 的实际动作。
        # reset 使用实测历史；step 后窗口滑动，倒数第二项成为刚执行的动作。
        return np.concatenate([
            self.fan_speed_hist[-2].cpu().numpy().reshape(-1),
            self.T_air_sup_hist[-2].cpu().numpy().reshape(-1),
            self.V_wat_sup_hist[-2].cpu().numpy().reshape(-1),
            self.T_wat_sup_hist[-2].cpu().numpy().reshape(-1),
        ])
    
    
    def _get_time_features(self):   #将当前时间转换为周期性特征，使用正弦和余弦函数表示时间的循环性质，在强化学习中有助于捕捉时间相关的模式
        t = self.current_time
        hour = t.hour + t.minute / 60
        day = t.dayofyear
        weakday = t.weekday()  # TODO: 当前并未放入周，有待商榷
        return np.array([
            np.sin(2*np.pi*hour/24),
            np.cos(2*np.pi*hour/24),
            
            np.sin(2*np.pi*day/365.25),
            np.cos(2*np.pi*day/365.25),  
        ], dtype=np.float32)
    
    
    def _normalize(self, x, mean, std):
        return (x - mean) / (std + 1e-8)
    
    def _denormalize(self, x, mean, std):
        return x * (std + 1e-8) + mean
        
        
    def step(self, action):
        action = self._process_action(action) #得到实际物理意义的action
        T_r_next, T_c_next, step_data = self._simulate(action) #把实际物理意义的action用到环境中 get到下一个时刻的状态和step_data

        reward, reward_info = self._compute_reward(T_r_next, step_data)
        self.current_step += 1
        self.episode_reward += reward

        terminated = self._is_terminated(T_r_next, T_c_next)#检查模型输出的温度是否异常 温度超过安全范围不会导致True 超出任务本身定义的范围导致终止
        month_end = self.sample_idx >= self.data_pool.month_len(self.month) - 1 #检查月份数据是否用完
        truncated = self.current_step >= self.max_episode_steps or month_end #超过人为设置的时间上限or数据不足 导致episode结束

        obs = self._get_observation()
        info = self._get_info(T_r_next, T_c_next, step_data, reward_info, terminated, truncated)
        return obs, reward, terminated, truncated, info


    #将智能体给出的动作转换成具有真实物理意义的控制量 返回物理动作字典
    def _process_action(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)   #将动作数组重塑为一维数组
        n = self.fan_speed_hist.shape[-1] #风机数量
        #检查动作维度是否正确 如果不正确则抛出异常
        if action.size != 2*n + 2: raise ValueError(f"Expected action dim {2*n+2}, got {action.size}")
        
        action = np.clip(action, -1.0, 1.0)

        #定义线性映射函数scale 将[-1,1]映射到[low,high]
        def scale(x, low, high):
            return low + (x + 1.0) * 0.5 * (high - low)

        fan = scale(action[:n], self.cfg.fan_speed_min, self.cfg.fan_speed_max)
        T_air = scale(action[n:2*n], self.cfg.sup_air_temp_min, self.cfg.sup_air_temp_max)
        V_wat = scale(action[2*n:2*n+1], self.cfg.wat_speed_min, self.cfg.wat_speed_max)
        T_wat = scale(action[2*n+1:2*n+2], self.cfg.sup_wat_temp_min, self.cfg.sup_wat_temp_max)

        #读取上一时刻实际采用的物理控制量，用于计算动作平滑性惩罚
        if self.cfg.include_previous_action:
            fan_prev, T_air_prev, V_wat_prev, T_wat_prev = np.split(
                self._previous_physical_action(), [n, 2*n, 2*n+1]
            )
        else:
            fan_prev = self.fan_speed_hist[-1].cpu().numpy()
            T_air_prev = self.T_air_sup_hist[-1].cpu().numpy()
            V_wat_prev = self.V_wat_sup_hist[-1].cpu().numpy()
            T_wat_prev = self.T_wat_sup_hist[-1].cpu().numpy()

        fan_change = (fan-fan_prev) / (self.cfg.fan_speed_max-self.cfg.fan_speed_min)
        T_air_change = (T_air-T_air_prev) / (self.cfg.sup_air_temp_max-self.cfg.sup_air_temp_min)
        V_wat_change = (V_wat-V_wat_prev) / (self.cfg.wat_speed_max-self.cfg.wat_speed_min)
        T_wat_change = (T_wat-T_wat_prev) / (self.cfg.sup_wat_temp_max-self.cfg.sup_wat_temp_min)

        smooth_penalty = float(np.mean(np.concatenate([fan_change, T_air_change, V_wat_change, T_wat_change])**2))

        return {
            "fan_speed": fan,
            "sup_air_temp": T_air,
            "wat_speed": V_wat,
            "sup_wat_temp": T_wat,
            "smooth_penalty": smooth_penalty,
        }

    def _simulate(self, action):    #在当前时刻t，执行智能体给出的冷却动作，用热模型预测下一时刻温度，然后更新环境状态信息 （就是依靠物理模型往下做一步仿真）
        sample = self.data_pool.get(self.month, self.sample_idx)
        time_t = self.current_time
        sample_idx_t = self.sample_idx

        # 当前 t 的真实外生变量
        P_t = sample["power_rack_fut"][0].to(self.device)
        ambient_t = sample["ambient"][-1].to(self.device)
        #price_t = self._get_price(time_t)

        control_price_t = self._get_control_price(time_t)
        billing_price_t = self._get_price(time_t)

        # 取出智能体给出的动作 并将其转换为张量形式，确保与历史控制量的形状一致
        fan_t = torch.as_tensor(action["fan_speed"], dtype=torch.float32, device=self.device).reshape_as(self.fan_speed_hist[-1])
        T_air_t = torch.as_tensor(action["sup_air_temp"], dtype=torch.float32, device=self.device).reshape_as(self.T_air_sup_hist[-1])
        T_wat_t = torch.as_tensor(action["sup_wat_temp"], dtype=torch.float32, device=self.device).reshape_as(self.T_wat_sup_hist[-1])
        V_wat_t = torch.as_tensor(action["wat_speed"], dtype=torch.float32, device=self.device).reshape_as(self.V_wat_sup_hist[-1])

        self.power_rack_hist[-1] = P_t
        self.fan_speed_hist[-1] = fan_t
        self.T_air_sup_hist[-1] = T_air_t
        self.T_wat_sup_hist[-1] = T_wat_t
        self.V_wat_sup_hist[-1] = V_wat_t

        # 使用热模型预测下一时刻的温度 T_r_next, T_c_next, Q_t
        with torch.inference_mode():
            T_r_next, T_c_next, Q_t = self.model(
                P_t[None, None, :], V_wat_t[None, None, :],
                self.T_r_hist[None, :, :], self.T_c_hist[None, :, :],
                T_air_t[None, None, :], T_wat_t[None, None, :], fan_t[None, None, :],
                self.fan_speed_hist[None, :, :], self.power_rack_hist[None, :, :],
                self.T_air_sup_hist[None, :, :], self.T_wat_sup_hist[None, :, :], self.V_wat_sup_hist[None, :, :]
            )

        T_r_next, T_c_next, Q_t = T_r_next[0, 0], T_c_next[0, 0], Q_t[0, 0]

        # 计算各个冷却设备的功耗
        crac_power_t = self._crac_power(T_air_t, fan_t)
        cdu_power_t = self._cdu_power(V_wat_t)
        chiller_power_t = self._chiller_power(Q_t, T_wat_t)
        # 更新历史功耗信息
        self.last_crac_power = crac_power_t.reshape(-1)
        self.last_cdu_power = cdu_power_t.reshape(-1)
        self.last_chiller_power = chiller_power_t.reshape(-1)

        # 记录当前时刻的状态信息，存入step_data字典中，包括时间、样本索引、环境温度、各个设备的功耗、电价以及动作平滑性惩罚
        step_data = {
            "time_t": time_t,
            "sample_idx_t": sample_idx_t,
            "ambient_t": float(ambient_t.mean().item()),
            "rack_power_t": float(P_t.sum().item()),
            "crac_power_t": float(crac_power_t.sum().item()),
            "cdu_power_t": float(cdu_power_t.sum().item()),
            "chiller_power_t": float(chiller_power_t.sum().item()),
            #"price_t": price_t,
            # 保留price_t，兼容原来的奖励和测试代码
            "price_t": control_price_t,

            # 明确记录两种价格
            "control_price_t": control_price_t,
            "billing_price_t": billing_price_t,
            "action_smooth_penalty": action["smooth_penalty"],
        }

        # thermal state: ... t -> ... t+1
        self.T_r_hist = torch.cat([self.T_r_hist[1:], T_r_next[None, :]], dim=0)
        self.T_c_hist = torch.cat([self.T_c_hist[1:], T_c_next[None, :]], dim=0)

        # control history
        self.fan_speed_hist = torch.cat([self.fan_speed_hist[1:], fan_t[None, :]], dim=0)
        self.T_air_sup_hist = torch.cat([self.T_air_sup_hist[1:], T_air_t[None, :]], dim=0)
        self.T_wat_sup_hist = torch.cat([self.T_wat_sup_hist[1:], T_wat_t[None, :]], dim=0)
        self.V_wat_sup_hist = torch.cat([self.V_wat_sup_hist[1:], V_wat_t[None, :]], dim=0)

        # 推进到 t+1
        self.sample_idx += 1
        next_sample = self.data_pool.get(self.month, self.sample_idx)
        self.current_time = next_sample["timestamp"]

        # 更新历史功耗信息
        P_next = next_sample["power_rack_fut"][0].to(self.device)
        self.power_rack_hist = torch.cat([self.power_rack_hist[1:], P_next[None, :]], dim=0)
        self.ambient = next_sample["ambient"].clone().to(self.device)

        return T_r_next, T_c_next, step_data


    def _compute_reward(self, T_r_next, step_data):
        rack_power = step_data["rack_power_t"]
        crac_power = step_data["crac_power_t"]
        cdu_power = step_data["cdu_power_t"]
        chiller_power = step_data["chiller_power_t"]
        cooling_power = crac_power + cdu_power + chiller_power
        total_power = rack_power + cooling_power
        energy_cost = step_data["price_t"] * cooling_power * self.cfg.dt_hours
        billing_energy_cost = (step_data["billing_price_t"]* cooling_power* self.cfg.dt_hours)
        # ============================================================
        # 软安全区惩罚
        # ============================================================

        soft_temp_high = torch.relu(
            T_r_next - self.cfg.temp_soft_max
        )

        soft_temp_low = torch.relu(
            self.cfg.temp_soft_min - T_r_next
        )

        soft_temp_high_penalty = float(
            torch.mean(
                soft_temp_high ** 2
            ).item()
        )

        soft_temp_low_penalty = float(
            torch.mean(
                soft_temp_low ** 2
            ).item()
        )

        soft_temp_penalty = (
            soft_temp_high_penalty
            + soft_temp_low_penalty
        )


        # ============================================================
        # 18～27℃硬越界惩罚
        # ============================================================

        hard_temp_high = torch.relu(
            T_r_next - self.cfg.temp_max_limit
        )

        hard_temp_low = torch.relu(
            self.cfg.temp_min_limit - T_r_next
        )

        hard_temp_high_penalty = float(
            torch.mean(
                hard_temp_high ** 2
            ).item()
        )

        hard_temp_low_penalty = float(
            torch.mean(
                hard_temp_low ** 2
            ).item()
        )

        hard_temp_penalty = (
            hard_temp_high_penalty
            + hard_temp_low_penalty
        )


        # ============================================================
        # 动作平滑惩罚
        # ============================================================

        action_smooth_penalty = (
            step_data["action_smooth_penalty"]
        )


        # ============================================================
        # 总奖励
        # ============================================================

        energy_reward_component = (
            -self.cfg.energy_weight
            * energy_cost
        )

        soft_temp_reward_component = (
            -self.cfg.soft_temp_weight
            * soft_temp_penalty
        )

        hard_temp_reward_component = (
            -self.cfg.temp_weight
            * hard_temp_penalty
        )

        action_smooth_reward_component = (
            -self.cfg.action_smooth_weight
            * action_smooth_penalty
        )

        reward = (
            energy_reward_component
            + soft_temp_reward_component
            + hard_temp_reward_component
            + action_smooth_reward_component
        )


        # ============================================================
        # 安全越界标志
        # 注意：这里仍使用真正的硬安全边界
        # ============================================================

        safety_violation = bool(
            torch.max(T_r_next).item()
            >= self.cfg.temp_hard_max
            or
            torch.min(T_r_next).item()
            <= self.cfg.temp_hard_min
        )

        return float(reward), {
            "rack_power": rack_power,
            "crac_power": crac_power,
            "cdu_power": cdu_power,
            "chiller_power": chiller_power,
            "cooling_power": cooling_power,
            "total_power": total_power,
            "energy_cost": energy_cost,
            "billing_energy_cost": (billing_energy_cost),

            # 软安全区惩罚
            "soft_temp_penalty": (
                soft_temp_penalty
            ),
            "soft_temp_high_penalty": (
                soft_temp_high_penalty
            ),
            "soft_temp_low_penalty": (
                soft_temp_low_penalty
            ),

            # 18～27℃硬越界惩罚
            "temp_penalty": (
                hard_temp_penalty
            ),
            "temp_high_penalty": (
                hard_temp_high_penalty
            ),
            "temp_low_penalty": (
                hard_temp_low_penalty
            ),

            # 动作惩罚
            "action_smooth_penalty": (
                action_smooth_penalty
            ),

            # 各部分对最终奖励的实际贡献
            "energy_reward_component": float(
                energy_reward_component
            ),
            "soft_temp_reward_component": float(
                soft_temp_reward_component
            ),
            "hard_temp_reward_component": float(
                hard_temp_reward_component
            ),
            "action_smooth_reward_component": float(
                action_smooth_reward_component
            ),

            "safety_violation": (
                safety_violation
            ),
        }

        

        
    # def _crac_power(self, T_air_t, fan_t):
    #     T_ret_t = self.T_c_hist[-1]
    #     T_amb_t = self.ambient[-1]

    #     m_dot = fan_t * 0.02112
    #     P_fan = torch.sum(892.948 * m_dot ** 3) / 1000.0

    #     delta_T = torch.clamp(T_ret_t - T_air_t, min=0.0)
    #     Q_air = 1005.0 * m_dot * delta_T

    #     COP = 0.0047 - 0.340949*T_amb_t + 0.009051*T_amb_t**2 + 0.631916*T_air_t - 0.009809*T_air_t**2 - 0.009316*T_amb_t*T_air_t
    #     COP = torch.clamp(COP, min=0.05)

    #     P_cooling = torch.sum(Q_air / COP) / 1000.0

    #     return (P_fan + P_cooling).reshape(1)
    
    
    def _crac_power(self, T_air_t, fan_t):
        T_ret_t = self.T_c_hist[-1]
        T_amb_t = self.ambient[-1]
        k_f, b0, b1, b2, b3, b4, b5 = 1030.699651, 5.526319, -0.691102, 0.015676, 0.541207, -0.007597, -0.009373
        m_k = 0.02112
        cp_air = 1005.0
        # 空气质量流量
        m_dot = fan_t * m_k
        # 风机功耗
        P_fan = torch.sum(k_f * m_dot ** 3) / 1000
        # 空气侧制冷量
        delta_T = torch.clamp(T_ret_t - T_air_t, min=0.0)
        Q_air = cp_air * m_dot * delta_T
        # CRAC COP
        COP = (
            b0
            + b1 * T_amb_t
            + b2 * T_amb_t ** 2
            + b3 * T_air_t
            + b4 * T_air_t ** 2
            + b5 * T_amb_t * T_air_t
        )
        COP = torch.clamp(COP, min=self.cfg.crac_cop_min)
        # 制冷功耗
        P_cooling = torch.sum(Q_air / COP) / 1000.0
        return (P_fan + P_cooling).reshape(1)


    # def _chiller_power(self, Q_t):
    #     COP = 2.0
    #     return torch.clamp(Q_t / COP, min=0.0).reshape(1)
    
    def _chiller_power(self, q_water, supply_water_temp):
        T_amb_t = self.ambient[-1]
        eta, delta_T_cond = 0.25240027, 25.69025755
        delta_T_evap = 3.0
        # 蒸发侧等效温度，单位K
        T_evap = supply_water_temp + 273.15 - delta_T_evap
        # 冷凝侧等效温度，单位K
        T_cond = T_amb_t + 273.15 + delta_T_cond
        # 保证有效温升为正
        delta_T = torch.clamp(T_cond - T_evap, min=2.0)
        cop = eta * T_evap / delta_T
        P_chiller = q_water / cop
        return torch.clamp(P_chiller, min=0.0).reshape(1)
    
    # def _cdu_power(self, V_wat_t):
    #     q = V_wat_t / 3600.0  # m3/h -> m3/s
    #     H = 5.3707 + 1.7936e4 * q ** 2
    #     P_cdu = 14.9932 + 997.0 * 9.81 * q * H / 0.65 / 1000.0
    #     return torch.clamp(P_cdu, min=0.0).reshape(1)
    
    
    def _cdu_power(self, V_wat_t):
        P0, H0, k_H = 15.965051, 2.727064, 18377.881101
        rho = 997.0
        g = 9.81
        eta = 0.65
        # m3/h -> m3/s
        q = V_wat_t / 3600.0
        # 水泵扬程
        H = H0 + k_H * q ** 2
        # CDU总电功率，单位kW
        P_cdu = P0 + rho * g * q * H / eta / 1000
        return torch.clamp(P_cdu, min=0.0).reshape(1)
    

    def _is_terminated(self, T_r_next, T_c_next):
        finite = torch.isfinite(T_r_next).all() & torch.isfinite(T_c_next).all()
        return not bool(finite.item())


    def _get_info(self, T_r_next, T_c_next, step_data, reward_info, terminated, truncated):
        return {
            "month": self.month,
            "time_t": str(step_data["time_t"]),
            "time_next": str(self.current_time),
            "sample_idx": step_data["sample_idx_t"],
            "T_r_min": float(T_r_next.min().item()),
            "T_r_max": float(T_r_next.max().item()),
            "T_r_mean": float(T_r_next.mean().item()),
            "T_c_max": float(T_c_next.max().item()),
            "rack_power": reward_info["rack_power"],
            "crac_power": reward_info["crac_power"],
            "cdu_power": reward_info["cdu_power"],
            "chiller_power": reward_info["chiller_power"],
            "cooling_power": reward_info["cooling_power"],
            "total_power": reward_info["total_power"],
            # "price": step_data["price_t"],
            # "energy_cost": reward_info["energy_cost"],
            
            # 兼容原有代码：price表示训练控制电价
            "price": step_data["price_t"],

            # 新增明确字段
            "control_price": (step_data["control_price_t"]),
            "billing_price": (step_data["billing_price_t"]),
            # 奖励函数使用的成本
            "energy_cost": (reward_info["energy_cost"]),
            # 按真实TOU电价计算的统一结算成本
            "billing_energy_cost": (reward_info["billing_energy_cost"]),
            "tariff_mode": self.tariff_mode,

            "temp_penalty": reward_info["temp_penalty"],
            "temp_high_penalty": reward_info["temp_high_penalty"],
            "temp_low_penalty": reward_info["temp_low_penalty"],
            "action_smooth_penalty": reward_info["action_smooth_penalty"],

            "episode_reward": float(self.episode_reward),
            "safety_violation": reward_info["safety_violation"],
            "terminated": terminated,
            "truncated": truncated,
        }

    def render(self):
        pass


    def close(self):
        pass
    
    
