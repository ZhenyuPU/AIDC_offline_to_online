"""标准 SAC 对照实验，复用现有 POR-SAC 的环境、损失更新和日志框架。"""

from __future__ import annotations

import copy
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import torch
from torch import nn
from torch.distributions import Independent, Normal

from Env.cfg import EnvConfig
from POR_test.models import SquashedGaussianDistribution, build_mlp
from utils.data_split import load_date_split
from POR_SAC.config import (
    PROJECT_ROOT, OnlineTrainingConfig, PORSACDataConfig, ReplayConfig, SACConfig,
)
from POR_SAC.environment import (
    DatasetBundle, build_dataset_bundle, create_train_env, create_validation_env,
    estimate_online_observation_stats,
)
from POR_SAC.models import TwinQCritic
from POR_SAC.replay_buffer import MixedReplayBuffer, OnlineReplayBuffer
from POR_SAC.sac_agent import SACAgent as SharedSACAgent
from POR_SAC.trainer import PORSACTrainer, build_offline_transition_dataset
from utils.seed import set_random_seed


@dataclass
class SACNetworkConfig:
    state_dim: int = 113
    action_dim: int = 14
    hidden_dim: int = 256
    hidden_layers: int = 2

    def __post_init__(self):
        if min(self.state_dim, self.action_dim, self.hidden_dim, self.hidden_layers) <= 0:
            raise ValueError("SAC 网络维度及层数必须大于 0")


def find_por_sac_run(project_root: Path = PROJECT_ROOT) -> Path | None:
    """定位最近一次具有实际日期划分和配置的 POR-SAC 实验。"""
    candidates = [
        path for path in (project_root / "POR_SAC" / "loggers").rglob("date_split.csv")
        if (path.parent / "config.json").is_file()
    ]
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns, str(p))).parent if candidates else None


@dataclass
class SACExperimentConfig:
    env: EnvConfig = field(default_factory=lambda: EnvConfig(obs_dim=127, crac_cop_min=0.75))
    data: PORSACDataConfig = field(default_factory=lambda: PORSACDataConfig(project_root=PROJECT_ROOT))
    network: SACNetworkConfig | None = None
    sac: SACConfig = field(default_factory=lambda: SACConfig(preserve_por_action_mean=False))
    replay: ReplayConfig = field(default_factory=lambda: ReplayConfig(capacity=100_000, offline_ratio=0.0))
    online: OnlineTrainingConfig = field(default_factory=lambda: OnlineTrainingConfig(
        critic_warmup_updates=0, output_root=PROJECT_ROOT / "Agent" / "loggers",
    ))
    reference_run: Path | None = None
    observation_calibration_steps: int = 4096

    def __post_init__(self):
        if self.network is None:
            self.network = SACNetworkConfig(state_dim=self.env.obs_dim, action_dim=self.env.action_dim)
        if self.observation_calibration_steps < 0:
            raise ValueError("observation_calibration_steps 必须不小于 0")

    @classmethod
    def from_por_sac_run(cls, run_dir: str | Path | None = None,
                         project_root: Path = PROJECT_ROOT) -> SACExperimentConfig:
        """留空时使用当前配置，指定实验目录时复用其保存的配置及日期划分。"""
        if run_dir is None or (isinstance(run_dir, str) and not run_dir.strip()):
            config = cls()
            config.data.project_root = project_root
            config.online.output_root = project_root / "Agent" / "loggers"
            return config

        run_dir = Path(run_dir).expanduser().resolve()
        source = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        split_path = run_dir / "date_split.csv"
        if not split_path.is_file():
            raise FileNotFoundError(split_path)
        data = dict(source["data"])
        data.update(project_root=project_root, date_split_path=split_path)
        data["months"] = tuple(data["months"])
        algorithm = dict(source["sac"])
        algorithm["preserve_por_action_mean"] = False
        replay = dict(source["replay"])
        replay["offline_ratio"] = 0.0
        online = dict(source["online"])
        online.update(
            pretrained_por_path=None, resume_from=None, critic_warmup_updates=0,
            output_root=project_root / "Agent" / "loggers",
        )
        network = {key: source["por"][key] for key in (
            "state_dim", "action_dim", "hidden_dim", "hidden_layers",
        )}
        return cls(
            env=EnvConfig(**source["env"]), data=PORSACDataConfig(**data),
            network=SACNetworkConfig(**network), sac=SACConfig(**algorithm),
            replay=ReplayConfig(**replay), online=OnlineTrainingConfig(**online),
            reference_run=run_dir, observation_calibration_steps=0,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SACActor(nn.Module):
    """单一状态条件高斯 Actor，输出均值和状态相关的 log_std。"""

    def __init__(self, network: SACNetworkConfig, config: SACConfig):
        super().__init__()
        self.feature_network = nn.Sequential(
            build_mlp(network.state_dim, network.hidden_dim, network.hidden_dim, network.hidden_layers - 1),
            nn.ReLU(),
        )
        self.mean_network = nn.Linear(network.hidden_dim, network.action_dim)
        self.log_std_network = nn.Linear(network.hidden_dim, network.action_dim)
        self.log_std_min = config.log_std_min
        self.log_std_max = config.log_std_max
        self.action_limit = config.action_limit

    def distribution(self, states: torch.Tensor) -> SquashedGaussianDistribution:
        features = self.feature_network(states)
        mean = self.mean_network(features)
        log_std = self.log_std_network(features).clamp(self.log_std_min, self.log_std_max)
        base = Independent(Normal(mean, log_std.exp()), 1)
        return SquashedGaussianDistribution(base, self.action_limit)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.distribution(states).sample_with_log_prob()

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution(states).log_prob(actions.to(states))

    @torch.no_grad()
    def act(self, states: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        distribution = self.distribution(states)
        return distribution.mean if deterministic else distribution.sample()


class SACAgent(SharedSACAgent):
    """直接状态策略的标准 SAC，继承相同的 Critic/Actor/Alpha 损失及软更新。"""

    def __init__(self, network_config: SACNetworkConfig, sac_config: SACConfig,
                 device: str | torch.device = "cpu"):
        nn.Module.__init__(self)
        self.network_config = network_config
        self.sac_config = sac_config
        self._online_update_count = 0
        self.actor = SACActor(network_config, sac_config)
        self.critic = TwinQCritic(
            state_dim=network_config.state_dim, action_dim=network_config.action_dim,
            hidden_dim=sac_config.critic_hidden_dim, hidden_layers=sac_config.critic_hidden_layers,
        )
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)
        self.automatic_entropy_tuning = sac_config.automatic_entropy_tuning
        self.target_entropy = float(
            -network_config.action_dim if sac_config.target_entropy is None else sac_config.target_entropy
        )
        log_alpha = torch.tensor(math.log(sac_config.init_alpha), dtype=torch.float32)
        if self.automatic_entropy_tuning:
            self.log_alpha = nn.Parameter(log_alpha)
        else:
            self.register_buffer("log_alpha", log_alpha)
        self.to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=sac_config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=sac_config.critic_lr)
        self.alpha_optimizer = (
            torch.optim.Adam([self.log_alpha], lr=sac_config.alpha_lr)
            if self.automatic_entropy_tuning else None
        )

    def load_pretrained_por(self, *args, **kwargs):
        raise ValueError("标准 SAC 对照实验从随机初始化开始，请勿加载 POR Actor 权重")

    def save_checkpoint(self, path: str | Path, step: int, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "algorithm": "sac", "step": int(step),
            "network_config": asdict(self.network_config), "sac_config": asdict(self.sac_config),
            "agent_state_dict": self.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "target_entropy": self.target_entropy,
            "online_update_count": self._online_update_count, "extra": extra or {},
        }
        if self.alpha_optimizer is not None:
            checkpoint["alpha_optimizer_state_dict"] = self.alpha_optimizer.state_dict()
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = True) -> dict[str, Any]:
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        if checkpoint.get("algorithm") != "sac":
            raise ValueError("请选择标准 SAC checkpoint")
        self.load_state_dict(checkpoint["agent_state_dict"])
        self.target_entropy = float(checkpoint["target_entropy"])
        self._online_update_count = int(checkpoint.get("online_update_count", 0))
        if load_optimizers:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
            if self.alpha_optimizer is not None:
                self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer_state_dict"])
        return checkpoint


class SACTrainer(PORSACTrainer):
    """标准 SAC 初始化，继承相同在线训练循环、日均统计、验证与最终测试。"""

    def __init__(self, config: SACExperimentConfig, bundle: DatasetBundle | None = None,
                 run_name: str | None = None):
        config.replay.__post_init__()
        if config.online.pretrained_por_path is not None:
            raise ValueError("标准 SAC 不加载预训练 POR checkpoint")
        if config.replay.offline_ratio == 0 and config.online.critic_warmup_updates > 0:
            raise ValueError("纯在线 SAC 的离线 Critic 预热次数应为 0")
        if config.online.online_warmup_steps > config.replay.capacity:
            raise ValueError("在线预热步数不能超过经验池容量")
        if (config.network.state_dim, config.network.action_dim) != (config.env.obs_dim, config.env.action_dim):
            raise ValueError("SAC 网络维度与环境不一致")
        if config.sac.action_limit != 1.0:
            raise ValueError("当前环境要求归一化动作范围 [-1, 1]")
        self.config = config
        set_random_seed(config.online.seed)
        self.device = torch.device(config.online.device)
        if config.online.resume_from is not None and config.data.date_split_path is None:
            config.data.date_split_path = Path(config.online.resume_from).parent / "date_split.csv"
        self.bundle = bundle if bundle is not None else build_dataset_bundle(config.data, config.env)
        if config.data.date_split_path is not None:
            saved_split = load_date_split(config.data.date_split_path)
            if any(saved_split.get(month) != dates for month, dates in self.bundle.date_split.items()):
                raise ValueError("SAC 实际日期划分与对照实验日期划分不一致")

        # 先估计在线状态统计量，再构造数据与 Agent，训练和评估共用固定尺度。
        if config.online.resume_from is not None:
            saved_path = Path(config.online.resume_from).parent / "config.json"
            if saved_path.is_file():
                saved_env = json.loads(saved_path.read_text(encoding="utf-8"))["env"]
                if saved_env["obs_dim"] != config.env.obs_dim:
                    raise ValueError("续训观测维度与已保存配置不一致")
                config.env.obs_stats = saved_env["obs_stats"]
                config.env.crac_cop_min = saved_env.get("crac_cop_min", 0.05)
        elif config.observation_calibration_steps > 0:
            calibration_env = create_train_env(
                env_cfg=config.env, data_config=config.data,
                max_episode_steps=config.online.episode_length, bundle=self.bundle,
            )
            try:
                config.env.obs_stats = estimate_online_observation_stats(
                    calibration_env, config.observation_calibration_steps, config.online.seed,
                )
            finally:
                calibration_env.close()
            print("Online observation statistics:", config.env.obs_stats)
            set_random_seed(config.online.seed)

        # 纯在线基线也使用相同的历史训练奖励尺度，历史 transition 不进入在线优化。
        offline_dataset, self.reward_scale = build_offline_transition_dataset(
            config, self.bundle, config.online.reward_scale,
        )
        self.offline_dataset = offline_dataset if config.replay.offline_ratio > 0 else None
        config.online.reward_scale = self.reward_scale
        config.sac.preserve_por_action_mean = False

        timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        self.output_dir = Path(config.online.output_root) / (run_name or "sac") / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self._save_config()
        pd.DataFrame([
            {"month": month, "date": day, "split": split}
            for month, dates in self.bundle.date_split.items()
            for day, split in sorted(dates.items())
        ]).to_csv(self.output_dir / "date_split.csv", index=False)

        self.agent = SACAgent(config.network, config.sac, self.device)
        self.env_steps = 0
        if config.online.resume_from is not None:
            checkpoint = self.agent.load_checkpoint(config.online.resume_from)
            self.env_steps = int(checkpoint["step"])
        self.online_buffer = OnlineReplayBuffer(
            config.replay.capacity, config.network.state_dim, config.network.action_dim,
            recent_ratio=config.replay.recent_ratio,
            recent_window=config.replay.recent_window,
        )
        self.mixed_buffer = MixedReplayBuffer(self.offline_dataset, self.online_buffer, config.replay.offline_ratio)
        self.train_env = create_train_env(
            env_cfg=config.env, data_config=config.data, max_episode_steps=config.online.episode_length,
            reward_scale=self.reward_scale, bundle=self.bundle,
        )
        self.validation_env = create_validation_env(
            env_cfg=config.env, data_config=config.data, reward_scale=1.0, bundle=self.bundle,
        )

        self.train_history = []
        self.validation_history = []
        self.critic_warmup_history = []
        self.episode_count = 0
        self.best_val_reward = -math.inf
        self._update_sums = defaultdict(float)
        self._update_counts = defaultdict(int)
        self._interval_reward_sum = 0.0
        self._interval_raw_reward_sum = 0.0
        self._interval_reward_count = 0
        self._interval_cost_sum = 0.0
        self._interval_high_count = 0
        self._interval_low_count = 0
        self._interval_rack_count = 0
        self._current_alpha = float(self.agent.alpha.detach().cpu())
        self._interval_episode_returns = []
        self._interval_episode_lengths = []
        
        self.step_history = defaultdict(list)
        self.loss_history = defaultdict(list)


    def _save_checkpoint(self, step: int, filename: str, extra: dict[str, Any] | None = None) -> Path:
        if filename.startswith("por_sac_step_"):
            filename = filename.replace("por_sac_step_", "sac_step_", 1)
        return super()._save_checkpoint(step, filename, extra)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Standard SAC comparison training")
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--run-name", default="sac")
    parser.add_argument("--total-env-steps", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--offline-ratio", type=float, default=0.0)
    parser.add_argument("--recent-ratio", type=float)
    parser.add_argument("--recent-window", type=int)
    args = parser.parse_args()
    config = SACExperimentConfig.from_por_sac_run(args.reference_run)
    config.online.device = args.device
    if args.total_env_steps is not None:
        config.online.total_env_steps = args.total_env_steps
    config.replay.offline_ratio = args.offline_ratio
    if args.recent_ratio is not None:
        config.replay.recent_ratio = args.recent_ratio
    if args.recent_window is not None:
        config.replay.recent_window = args.recent_window
    config.replay.__post_init__()
    config.online.__post_init__()
    trainer = SACTrainer(config, run_name=args.run_name)
    print("Output directory:", trainer.output_dir, flush=True)
    result = trainer.train()
    print("Test checkpoint:", result["test_checkpoint"])
    print("Output directory:", result["output_dir"])


if __name__ == "__main__":
    main()
