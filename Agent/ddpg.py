"""标准 DDPG，使用与 SAC 一致的环境、在线经验池和评估流程。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from Agent.td3 import TD3Agent, TD3ExperimentConfig, TD3NetworkConfig, TD3Trainer
from Env.cfg import EnvConfig
from POR_SAC.config import PROJECT_ROOT, OnlineTrainingConfig, PORSACDataConfig, ReplayConfig
from POR_TD3.config import TD3Config
from POR_test.models import build_mlp


@dataclass
class DDPGNetworkConfig(TD3NetworkConfig):
    """与 SAC、TD3 使用相同的 MLP 隐藏层配置。"""


@dataclass
class DDPGConfig(TD3Config):
    """DDPG 使用单 Critic，每次更新 Actor 和两个目标网络。"""

    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    policy_delay: int = 1
    target_policy_noise: float = 0.0
    target_noise_clip: float = 0.0
    preserve_por_action_mean: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.policy_delay != 1 or self.target_policy_noise != 0:
            raise ValueError("DDPG 每次更新 Actor，且目标动作不添加噪声")


@dataclass
class DDPGExperimentConfig:
    env: EnvConfig = field(default_factory=lambda: EnvConfig(obs_dim=127, crac_cop_min=0.75))
    data: PORSACDataConfig = field(default_factory=lambda: PORSACDataConfig(project_root=PROJECT_ROOT))
    network: DDPGNetworkConfig | None = None
    ddpg: DDPGConfig = field(default_factory=DDPGConfig)
    replay: ReplayConfig = field(default_factory=lambda: ReplayConfig(capacity=100_000, offline_ratio=0.0))
    online: OnlineTrainingConfig = field(default_factory=lambda: OnlineTrainingConfig(
        critic_warmup_updates=0, output_root=PROJECT_ROOT / "Agent" / "loggers",
    ))
    reference_run: Path | None = None
    observation_calibration_steps: int = 4096

    def __post_init__(self):
        if self.network is None:
            self.network = DDPGNetworkConfig(state_dim=self.env.obs_dim, action_dim=self.env.action_dim)
        if self.observation_calibration_steps < 0:
            raise ValueError("observation_calibration_steps 必须不小于 0")

    @classmethod
    def from_por_sac_run(cls, run_dir=None, project_root: Path = PROJECT_ROOT):
        source = TD3ExperimentConfig.from_por_sac_run(run_dir, project_root)
        algorithm = asdict(source.td3)
        algorithm.update(policy_delay=1, target_policy_noise=0.0, target_noise_clip=0.0)
        return cls(
            env=source.env, data=source.data,
            network=DDPGNetworkConfig(**asdict(source.network)),
            ddpg=DDPGConfig(**algorithm),
            replay=source.replay, online=source.online,
            reference_run=source.reference_run,
            observation_calibration_steps=source.observation_calibration_steps,
        )

    def to_dict(self):
        return asdict(self)


class DDPGCritic(nn.Module):
    """单一 Q(s, a) 网络。"""

    def __init__(self, state_dim, action_dim, hidden_dim=256, hidden_layers=2):
        super().__init__()
        self.q_network = build_mlp(state_dim + action_dim, 1, hidden_dim, hidden_layers)

    def forward(self, states, actions):
        return self.q_network(torch.cat([states, actions], dim=-1)).squeeze(-1)


class DDPGAgent(TD3Agent):
    """确定性策略梯度，复用动作探索、目标网络软更新与 checkpoint 接口。"""

    algorithm = "ddpg"
    critic_class = DDPGCritic

    def __init__(self, network_config: DDPGNetworkConfig, ddpg_config: DDPGConfig,
                 device: str | torch.device = "cpu"):
        ddpg_config.__post_init__()
        super().__init__(network_config, ddpg_config, device)
        self.ddpg_config = ddpg_config

    def update_critic(self, batch):
        batch = self._prepare_batch(batch)
        config = self.ddpg_config
        with torch.no_grad():
            next_actions = self.target_actor(batch["next_observations"])
            next_q = self.target_critic(batch["next_observations"], next_actions)
            target_q = batch["rewards"] + (1.0 - batch["terminals"]) * config.discount * next_q

        q = self.critic(batch["observations"], batch["actions"])
        if config.critic_loss_type == "huber":
            critic_loss = F.huber_loss(q, target_q, delta=config.huber_delta)
        else:
            critic_loss = F.mse_loss(q, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self._clip_gradients(self.critic.parameters())
        self.critic_optimizer.step()
        return {
            "critic_loss": critic_loss.item(),
            "td_abs_mean": (q.detach() - target_q).abs().mean().item(),
            "q1_mean": q.detach().mean().item(),
            "target_q_mean": target_q.mean().item(),
        }

    def _update_actor_from_states(self, states):
        actions = self.actor(states)
        self.critic.requires_grad_(False)
        try:
            q = self.critic(states, actions)
            actor_loss = -q.mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self._clip_gradients(self.actor.parameters())
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)
        return {"actor_loss": actor_loss.item(), "actor_q_mean": q.detach().mean().item()}, actions.detach()


class DDPGTrainer(TD3Trainer):
    """复用确定性策略的在线训练、验证与最终测试流程。"""

    algorithm = "ddpg"
    agent_class = DDPGAgent


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Standard DDPG comparison training")
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--run-name", default="ddpg")
    parser.add_argument("--total-env-steps", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--recent-ratio", type=float)
    parser.add_argument("--recent-window", type=int)
    args = parser.parse_args()
    config = DDPGExperimentConfig.from_por_sac_run(args.reference_run)
    config.online.device = args.device
    if args.total_env_steps is not None:
        config.online.total_env_steps = args.total_env_steps
    if args.recent_ratio is not None:
        config.replay.recent_ratio = args.recent_ratio
    if args.recent_window is not None:
        config.replay.recent_window = args.recent_window
    trainer = DDPGTrainer(config, run_name=args.run_name)
    print("Output directory:", trainer.output_dir, flush=True)
    result = trainer.train()
    print("Test checkpoint:", result["test_checkpoint"])


if __name__ == "__main__":
    main()
