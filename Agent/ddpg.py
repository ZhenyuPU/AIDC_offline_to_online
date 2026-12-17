"""
SB3 DDPG在数据中心温度控制项目中的创建入口。

本文件负责：
1. 定义Actor/Critic网络结构；
2. 设置DDPG经验回放、目标网络和动作噪声参数；
3. 创建及加载DDPG模型；
4. 提供整个训练过程的环境交互进度条。
"""

from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from stable_baselines3 import DDPG
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import (OrnsteinUhlenbeckActionNoise,)


class TrainingProgressCallback(BaseCallback):
    """显示DDPG训练过程的环境交互进度。"""

    def __init__(self, requested_timesteps, verbose=0):
        super().__init__(verbose)
        self.requested_timesteps = int(requested_timesteps)
        self.progress_bar = None
        self.start_timesteps = 0
        self.last_timesteps = 0

    def _on_training_start(self):
        self.start_timesteps = int(self.model.num_timesteps)
        self.last_timesteps = self.start_timesteps
        self.progress_bar = tqdm(
            total=self.requested_timesteps,
            desc="DDPG training",
            unit="step",
            dynamic_ncols=True,
        )

    def _on_step(self):
        current_timesteps = int(self.model.num_timesteps)
        increment = current_timesteps - self.last_timesteps

        if increment > 0:
            remaining = self.requested_timesteps - self.progress_bar.n
            self.progress_bar.update(min(increment, max(remaining, 0)))
            self.last_timesteps = current_timesteps

        if len(self.model.ep_info_buffer) > 0:
            mean_reward = np.mean(
                [episode["r"] for episode in self.model.ep_info_buffer]
            )
            self.progress_bar.set_postfix(
                mean_reward=f"{mean_reward:.2f}",
                replay_size=self.model.replay_buffer.size(),
                refresh=False,
            )

        return True

    def _on_training_end(self):
        if self.progress_bar is not None:
            self.progress_bar.close()


def create_ddpg_agent(
    env,
    tensorboard_log,
    seed=42,
    device="cpu",
):
    """创建适用于连续14维动作空间的SB3 DDPG智能体。"""

    action_dimension = int(env.action_space.shape[-1])

    # 环境动作已归一化到[-1, 1]，0.1表示标准差为动作范围的5%。
    action_noise = (
        OrnsteinUhlenbeckActionNoise(
            mean=np.zeros(action_dimension,dtype=np.float32,),
            # 从0.1降低到0.05
            sigma=0.1 * np.ones(action_dimension,dtype=np.float32,),
            theta=0.15,
            dt=1e-2,
        )
    )

    policy_kwargs = {
        "activation_fn": torch.nn.ReLU,
        "net_arch": {
            "pi": [256, 256],
            "qf": [256, 256],
        },
    }

    model = DDPG(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=30_000,
        batch_size=1024,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=1,

        n_steps=5,

        action_noise=action_noise,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(tensorboard_log),
        seed=seed,
        device=device,
        verbose=1,
    )

    return model


def load_ddpg_agent(
    model_path,
    env=None,
    device="cpu",
):
    """加载训练完成的DDPG模型。"""

    return DDPG.load(
        Path(model_path),
        env=env,
        device=device,
    )
