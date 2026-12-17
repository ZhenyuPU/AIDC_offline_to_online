"""
SB3 TD3在数据中心温度控制项目中的创建入口。

本文件负责：
1. 定义Actor和双Critic网络结构；
2. 设置经验回放、目标策略平滑和延迟策略更新参数；
3. 创建及加载TD3模型；
4. 提供整个训练过程的环境交互进度条。
"""

from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise


class TrainingProgressCallback(BaseCallback):
    """显示TD3训练过程的环境交互进度。"""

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
            desc="TD3 training",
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


def create_td3_agent(
    env,
    tensorboard_log,
    seed=42,
    device="cpu",
):
    """创建适用于连续14维动作空间的SB3 TD3智能体。"""

    action_dimension = int(env.action_space.shape[-1])

    # 环境动作已归一化到[-1, 1]。较小的独立高斯噪声用于探索，
    # TD3内部还会通过target_policy_noise执行目标策略平滑。
    action_noise = NormalActionNoise(
        mean=np.zeros(action_dimension, dtype=np.float32),
        sigma=0.1 * np.ones(action_dimension, dtype=np.float32),
    )

    policy_kwargs = {
        "activation_fn": torch.nn.ReLU,
        "net_arch": {
            "pi": [256, 256],
            "qf": [256, 256],
        },
        # TD3默认使用两个Critic；显式写出便于保存实验配置。
        "n_critics": 2,
    }

    model = TD3(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=20_000,
        batch_size=1024,
        tau=0.002,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=1,
        action_noise=action_noise,

        n_steps=5,

        policy_delay=3,
        target_policy_noise=0.2,
        target_noise_clip=0.5,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(tensorboard_log),
        seed=seed,
        device=device,
        verbose=1,
    )

    return model


def load_td3_agent(
    model_path,
    env=None,
    device="cpu",
):
    """加载训练完成的TD3模型。"""

    return TD3.load(
        Path(model_path),
        env=env,
        device=device,
    )
