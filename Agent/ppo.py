"""
SB3 PPO在数据中心温度控制项目中的创建入口。

本文件负责：
1. 定义Actor/Critic网络结构；
2. 设置PPO超参数；
3. 创建PPO模型；
4. 加载PPO模型。

"""

from pathlib import Path
import math

import torch
from tqdm.auto import tqdm

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback


class ProgressPPO(PPO):
    """
    在SB3 PPO基础上增加每次PPO更新后的训练指标输出。

    一次PPO更新包括：
    1. 收集n_steps个环境交互样本；
    2. 对这些样本执行n_epochs轮优化；
    3. 打印本次更新的汇总指标。
    """

    def train(self):
        # 调用SB3原始PPO训练过程
        super().train()

        log_values = self.logger.name_to_value

        def format_value(key):
            value = log_values.get(key)

            if value is None:
                return "N/A"

            try:
                return f"{float(value):.6f}"
            except (TypeError, ValueError):
                return str(value)

        # self._n_updates记录累计内部epoch数
        update_iteration = (
            self._n_updates // self.n_epochs
        )

        # 最近若干训练回合的平均奖励和长度
        if len(self.ep_info_buffer) > 0:
            mean_episode_reward = sum(
                episode_info["r"]
                for episode_info
                in self.ep_info_buffer
            ) / len(self.ep_info_buffer)

            mean_episode_length = sum(
                episode_info["l"]
                for episode_info
                in self.ep_info_buffer
            ) / len(self.ep_info_buffer)
        else:
            mean_episode_reward = float("nan")
            mean_episode_length = float("nan")

        print()
        print("=" * 72)
        print(
            f"PPO update iteration {update_iteration} finished"
        )
        print("=" * 72)
        print(
            f"Total environment steps : {self.num_timesteps}"
        )
        print(
            f"Internal epochs/update  : {self.n_epochs}"
        )
        print(
            f"Cumulative epochs       : {self._n_updates}"
        )
        print(
            f"Recent mean reward       : {mean_episode_reward:.6f}"
        )
        print(
            f"Recent mean episode len  : {mean_episode_length:.2f}"
        )
        print(
            "Policy gradient loss     :",
            format_value(
                "train/policy_gradient_loss"
            ),
        )
        print(
            "Value loss               :",
            format_value(
                "train/value_loss"
            ),
        )
        print(
            "Entropy loss             :",
            format_value(
                "train/entropy_loss"
            ),
        )
        print(
            "Approximate KL           :",
            format_value(
                "train/approx_kl"
            ),
        )
        print(
            "Clip fraction            :",
            format_value(
                "train/clip_fraction"
            ),
        )
        print(
            "Explained variance       :",
            format_value(
                "train/explained_variance"
            ),
        )
        print("=" * 72)


class TrainingProgressCallback(BaseCallback):
    """
    显示整个PPO训练过程的环境交互进度条。
    """

    def __init__(
        self,
        requested_timesteps,
        verbose=0,
    ):
        super().__init__(verbose)

        self.requested_timesteps = int(
            requested_timesteps
        )

        self.progress_bar = None
        self.last_timesteps = 0
        self.expected_timesteps = None

    def _on_training_start(self):
        # PPO按完整rollout训练，因此实际步数可能超过设定值
        rollout_size = (
            self.model.n_steps
            * self.training_env.num_envs
        )

        self.expected_timesteps = (
            math.ceil(
                self.requested_timesteps
                / rollout_size
            )
            * rollout_size
        )

        self.progress_bar = tqdm(
            total=self.expected_timesteps,
            desc="PPO training",
            unit="step",
            dynamic_ncols=True,
        )

        self.last_timesteps = (
            self.model.num_timesteps
        )

    def _on_step(self):
        current_timesteps = (
            self.model.num_timesteps
        )

        increment = (
            current_timesteps
            - self.last_timesteps
        )

        if increment > 0:
            remaining = (
                self.expected_timesteps
                - self.progress_bar.n
            )

            self.progress_bar.update(
                min(increment, remaining)
            )

            self.last_timesteps = (
                current_timesteps
            )

        return True

    def _on_training_end(self):
        if self.progress_bar is not None:
            remaining = (
                self.expected_timesteps
                - self.progress_bar.n
            )

            if remaining > 0:
                self.progress_bar.update(
                    remaining
                )

            self.progress_bar.close()


def create_ppo_agent(
    env,
    tensorboard_log,
    seed=42,
    device="cpu",
):
    """
    创建SB3 PPO智能体。
    """

    policy_kwargs = {
        "activation_fn": torch.nn.Tanh,
        "net_arch": {
            "pi": [256, 256],
            "vf": [256, 256],
        },
    }

    model = ProgressPPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=512,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        target_kl=0.05,
        ent_coef=0.001,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(
            tensorboard_log
        ),
        seed=seed,
        device=device,
        verbose=1,
    )

    return model


def load_ppo_agent(
    model_path,
    env=None,
    device="cpu",
):
    """
    加载训练完成的PPO模型。
    """

    return ProgressPPO.load(
        Path(model_path),
        env=env,
        device=device,
    )