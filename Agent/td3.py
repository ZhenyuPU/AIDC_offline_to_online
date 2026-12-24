"""标准 TD3 对照实验，复用现有 POR-TD3 的环境、损失更新和日志框架。"""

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

from Env.cfg import EnvConfig
from POR_test.models import build_mlp
from utils.data_split import load_date_split
from POR_SAC.config import (
    PROJECT_ROOT, OnlineTrainingConfig, PORSACDataConfig, ReplayConfig,
)
from POR_TD3.config import TD3Config
from Agent.sac import SACExperimentConfig
from POR_SAC.environment import (
    DatasetBundle, build_dataset_bundle, create_train_env, create_validation_env,
    estimate_online_observation_stats,
)
from POR_TD3.models import TwinQCritic
from POR_SAC.replay_buffer import MixedReplayBuffer, OnlineReplayBuffer
from POR_TD3.td3_agent import TD3Agent as SharedTD3Agent
from POR_TD3.trainer import PORDT3Trainer
from POR_SAC.trainer import build_offline_transition_dataset
from utils.seed import set_random_seed


@dataclass
class TD3NetworkConfig:
    state_dim: int = 113
    action_dim: int = 14
    hidden_dim: int = 256
    hidden_layers: int = 2

    def __post_init__(self):
        if min(self.state_dim, self.action_dim, self.hidden_dim, self.hidden_layers) <= 0:
            raise ValueError("TD3 网络维度及层数必须大于 0")


def find_por_td3_run(project_root: Path = PROJECT_ROOT) -> Path | None:
    """定位最近一次具有实际日期划分和配置的 POR-TD3 实验。"""
    candidates = [
        path for path in (project_root / "POR_TD3" / "loggers").rglob("date_split.csv")
        if (path.parent / "config.json").is_file()
    ]
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns, str(p))).parent if candidates else None


@dataclass
class TD3ExperimentConfig:
    env: EnvConfig = field(default_factory=lambda: EnvConfig(obs_dim=127, crac_cop_min=0.75))
    data: PORSACDataConfig = field(default_factory=lambda: PORSACDataConfig(project_root=PROJECT_ROOT))
    network: TD3NetworkConfig | None = None
    td3: TD3Config = field(default_factory=lambda: TD3Config(
        actor_lr=1e-4, critic_lr=1e-4, preserve_por_action_mean=False,
    ))
    replay: ReplayConfig = field(default_factory=lambda: ReplayConfig(capacity=100_000, offline_ratio=0.0))
    online: OnlineTrainingConfig = field(default_factory=lambda: OnlineTrainingConfig(
        critic_warmup_updates=0, output_root=PROJECT_ROOT / "Agent" / "loggers",
    ))
    reference_run: Path | None = None
    observation_calibration_steps: int = 4096

    def __post_init__(self):
        if self.network is None:
            self.network = TD3NetworkConfig(state_dim=self.env.obs_dim, action_dim=self.env.action_dim)
        if self.observation_calibration_steps < 0:
            raise ValueError("observation_calibration_steps 必须不小于 0")

    @classmethod
    def from_por_td3_run(cls, run_dir: str | Path | None = None,
                         project_root: Path = PROJECT_ROOT) -> TD3ExperimentConfig:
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
        algorithm = dict(source["td3"])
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
            network=TD3NetworkConfig(**network), td3=TD3Config(**algorithm),
            replay=ReplayConfig(**replay), online=OnlineTrainingConfig(**online),
            reference_run=run_dir, observation_calibration_steps=0,
        )

    @classmethod
    def from_por_sac_run(cls, run_dir=None, project_root: Path = PROJECT_ROOT):
        source = SACExperimentConfig.from_por_sac_run(run_dir, project_root)
        return cls(
            env=source.env, data=source.data,
            network=TD3NetworkConfig(**asdict(source.network)),
            td3=TD3Config(
                **{key: getattr(source.sac, key) for key in (
                    "critic_hidden_dim", "critic_hidden_layers", "actor_lr",
                    "critic_lr", "discount", "tau", "action_limit",
                    "grad_clip_norm", "critic_loss_type", "huber_delta",
                )},
                preserve_por_action_mean=False,
            ),
            replay=source.replay, online=source.online,
            reference_run=source.reference_run,
            observation_calibration_steps=source.observation_calibration_steps,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TD3Actor(nn.Module):
    """确定性 Actor，从当前状态直接输出 tanh 压缩后的动作。"""

    def __init__(self, network: TD3NetworkConfig, config: TD3Config):
        super().__init__()
        self.action_limit = float(config.action_limit)
        self.network = build_mlp(
            input_dim=network.state_dim,
            output_dim=network.action_dim,
            hidden_dim=network.hidden_dim,
            hidden_layers=network.hidden_layers,
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.action_limit * torch.tanh(self.network(states))

    @torch.no_grad()
    def act(self, states: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        return self.forward(states)


class TD3Agent(SharedTD3Agent):
    """直接状态确定性策略的标准 TD3，继承相同的 Critic/Actor 损失及软更新。"""

    algorithm = "td3"
    critic_class = TwinQCritic

    def __init__(self, network_config: TD3NetworkConfig, td3_config: TD3Config,
                 device: str | torch.device = "cpu"):
        nn.Module.__init__(self)
        self.network_config = network_config
        self.td3_config = td3_config
        self._online_update_count = 0
        self._env_steps = 0
        self.actor = TD3Actor(network_config, td3_config)
        self.critic = self.critic_class(
            state_dim=network_config.state_dim, action_dim=network_config.action_dim,
            hidden_dim=td3_config.critic_hidden_dim, hidden_layers=td3_config.critic_hidden_layers,
        )
        self.target_actor = copy.deepcopy(self.actor)
        self.target_actor.requires_grad_(False)
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)
        self.to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=td3_config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=td3_config.critic_lr)

    def load_pretrained_por(self, *args, **kwargs):
        raise ValueError(f"标准 {self.algorithm.upper()} 对照实验从随机初始化开始，请勿加载 POR Actor 权重")

    def save_checkpoint(self, path: str | Path, step: int, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "algorithm": self.algorithm, "step": int(step),
            "network_config": asdict(self.network_config), f"{self.algorithm}_config": asdict(self.td3_config),
            "agent_state_dict": self.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "online_update_count": self._online_update_count, "extra": extra or {},
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = True) -> dict[str, Any]:
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        if checkpoint.get("algorithm") != self.algorithm:
            raise ValueError(f"请选择标准 {self.algorithm.upper()} checkpoint")
        self.load_state_dict(checkpoint["agent_state_dict"])
        self._online_update_count = int(checkpoint.get("online_update_count", 0))
        self.set_env_steps(int(checkpoint["step"]))
        if load_optimizers:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
        return checkpoint


class TD3Trainer(PORDT3Trainer):
    """标准 TD3 初始化，继承相同在线训练循环、日均统计、验证与最终测试。"""

    algorithm = "td3"
    agent_class = TD3Agent

    def __init__(self, config: TD3ExperimentConfig, bundle: DatasetBundle | None = None,
                 run_name: str | None = None):
        config.replay.__post_init__()
        config.online.__post_init__()
        algorithm_config = getattr(config, self.algorithm)
        algorithm_config.__post_init__()
        if config.replay.offline_ratio != 0:
            raise ValueError("纯在线实验要求 offline_ratio 为 0")
        if config.online.pretrained_por_path is not None:
            raise ValueError(f"标准 {self.algorithm.upper()} 不加载预训练 POR checkpoint")
        if config.online.critic_warmup_updates > 0:
            raise ValueError("纯在线实验的离线 Critic 预热次数应为 0")
        if config.online.online_warmup_steps > config.replay.capacity:
            raise ValueError("在线预热步数不能超过经验池容量")
        if (config.network.state_dim, config.network.action_dim) != (config.env.obs_dim, config.env.action_dim):
            raise ValueError("网络维度与环境不一致")
        if algorithm_config.action_limit != 1.0:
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
                raise ValueError("实际日期划分与对照实验日期划分不一致")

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
        self.reward_scale = config.online.reward_scale
        if self.reward_scale is None:
            _, self.reward_scale = build_offline_transition_dataset(config, self.bundle)
        self.offline_dataset = None
        config.online.reward_scale = self.reward_scale
        algorithm_config.preserve_por_action_mean = False

        timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        algorithm_config.exploration_noise_decay_steps = (
            algorithm_config.resolve_exploration_decay_steps(
                config.online.total_env_steps
            )
        )
        self.output_dir = Path(config.online.output_root) / (run_name or self.algorithm) / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self._save_config()
        pd.DataFrame([
            {"month": month, "date": day, "split": split}
            for month, dates in self.bundle.date_split.items()
            for day, split in sorted(dates.items())
        ]).to_csv(self.output_dir / "date_split.csv", index=False)

        self.agent = self.agent_class(config.network, algorithm_config, self.device)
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
        self._interval_episode_returns = []
        self._interval_episode_lengths = []

        self.step_history = defaultdict(list)
        self.loss_history = defaultdict(list)


    def _append_loss_record(self, **record: Any) -> None:
        record["recent_online_fraction"] = self.mixed_buffer.last_recent_online_fraction
        super()._append_loss_record(**record)

    def _save_checkpoint(self, step: int, filename: str, extra: dict[str, Any] | None = None) -> Path:
        if filename.startswith("por_td3_step_"):
            filename = filename.replace("por_td3_step_", f"{self.algorithm}_step_", 1)
        return super()._save_checkpoint(step, filename, extra)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Standard TD3 comparison training")
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--run-name", default="td3")
    parser.add_argument("--total-env-steps", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--recent-ratio", type=float)
    parser.add_argument("--recent-window", type=int)
    args = parser.parse_args()
    if args.reference_run is not None and "td3" in json.loads(
        (args.reference_run / "config.json").read_text(encoding="utf-8")
    ):
        config = TD3ExperimentConfig.from_por_td3_run(args.reference_run)
    else:
        config = TD3ExperimentConfig.from_por_sac_run(args.reference_run)
    config.online.device = args.device
    if args.total_env_steps is not None:
        config.online.total_env_steps = args.total_env_steps
    if args.recent_ratio is not None:
        config.replay.recent_ratio = args.recent_ratio
    if args.recent_window is not None:
        config.replay.recent_window = args.recent_window
    config.replay.__post_init__()
    config.online.__post_init__()
    trainer = TD3Trainer(config, run_name=args.run_name)
    print("Output directory:", trainer.output_dir, flush=True)
    result = trainer.train()
    print("Test checkpoint:", result["test_checkpoint"])
    print("Output directory:", result["output_dir"])


if __name__ == "__main__":
    main()
