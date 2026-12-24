from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from POR_test.config import PORConfig

from .config import SACConfig
from .models import PORActor, TwinQCritic


_BATCH_KEYS = (
    "observations",
    "actions",
    "next_observations",
    "rewards",
    "terminals",
)


def find_pretrained_por_checkpoint(log_root: str | Path, split_mode: str | None = None) -> Path:
    """自动选择最近一次 Gaussian + Clamp POR 实验的 checkpoint，可按划分模式筛选。"""
    log_root = Path(log_root)
    for run_dir in sorted(log_root.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        if split_mode is not None:
            config_path = run_dir / "env_config.json"
            if not config_path.is_file() or not (run_dir / "date_split.csv").is_file():
                continue
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
            if metadata.get("data", {}).get("split_mode", "random_days") != split_mode:
                continue
        final_path = run_dir / "por_final.pt"
        if final_path.is_file():
            candidate = final_path
        else:
            step_paths = [
                path for path in run_dir.glob("por_step_*.pt")
                if path.stem.removeprefix("por_step_").isdigit()
            ]
            if not step_paths:
                continue
            candidate = max(step_paths, key=lambda path: int(path.stem.removeprefix("por_step_")))

        checkpoint = torch.load(candidate, map_location="cpu", weights_only=True)
        if checkpoint.get("config", {}).get("execute_distribution", "gaussian") == "gaussian":
            return candidate

    raise FileNotFoundError(f"未找到 Gaussian + Clamp POR checkpoint: {log_root}, split_mode={split_mode}")


class SACAgent(nn.Module):
    """基于预训练 POR 策略的 SAC Agent。

    Actor:
        state -> guide_policy(mean) -> goal
        [state, goal] -> execute_policy -> tanh-squashed action

    Critic:
        TwinQCritic(states, actions) -> (Q1, Q2)

    Batch 契约与 OfflineTransitionDataset / PORResidualAgent 保持一致：
        observations      (B, state_dim)
        actions           (B, action_dim)
        next_observations (B, state_dim)
        rewards           (B,) 或 (B, 1)
        terminals         (B,) 或 (B, 1)
    """
    def __init__(self, por_config: PORConfig, sac_config: SACConfig, device: str | torch.device = "cpu") -> None:
        super().__init__()

        self.por_config = por_config
        self.sac_config = sac_config
        self._online_update_count = 0
        target_device = torch.device(device)

        # ------------------------------------------------------------------
        # 网络
        # ------------------------------------------------------------------
        self.actor = PORActor(
            por_config=por_config,
            sac_config=sac_config,
        )
        self.critic = TwinQCritic(
            state_dim=por_config.state_dim,
            action_dim=por_config.action_dim,
            hidden_dim=sac_config.critic_hidden_dim,
            hidden_layers=sac_config.critic_hidden_layers,
        )
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)
        
        # 冻结预训练 POR 的 guide_policy
        if getattr(sac_config, "freeze_guide_policy", False):
            self.actor.guide_policy.requires_grad_(False)
    
        # ------------------------------------------------------------------
        # 优化器
        # ------------------------------------------------------------------
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=sac_config.actor_lr,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=sac_config.critic_lr,
        )

        # ------------------------------------------------------------------
        # 熵系数 alpha
        # ------------------------------------------------------------------
        self.automatic_entropy_tuning = bool(
            sac_config.automatic_entropy_tuning
        )
        
        # 默认目标熵为动作维度的负数
        if sac_config.target_entropy is None:
            self.target_entropy = float(-por_config.action_dim)
        else:
            self.target_entropy = float(sac_config.target_entropy)

        log_alpha_init = torch.tensor(
            math.log(sac_config.init_alpha),
            dtype=torch.float32,
            device=target_device,
        )

        if self.automatic_entropy_tuning:
            self.log_alpha = nn.Parameter(log_alpha_init)
            self.alpha_optimizer: torch.optim.Optimizer | None = (
                torch.optim.Adam(
                    [self.log_alpha],
                    lr=sac_config.alpha_lr,
                )
            )
        else:
            # 非自动调节时作为 buffer，随 state_dict 一起保存/加载
            self.register_buffer("log_alpha", log_alpha_init)
            self.alpha_optimizer = None

        self.to(target_device)
        
    
    # ------------------------------------------------------------------
    # 基础属性
    # ------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()
    
    
    
    # ------------------------------------------------------------------
    # 预训练 POR 加载
    # ------------------------------------------------------------------
    @staticmethod
    def _upgrade_legacy_log_std(
        state_dict: Mapping[str, torch.Tensor],
        expected_state: Mapping[str, torch.Tensor],
        prefix: str,
    ) -> tuple[Mapping[str, torch.Tensor], bool]:
        """旧权重缺少整个方差残差层时，补上零参数以保持原分布。"""
        keys = (prefix + "log_std_network.weight", prefix + "log_std_network.bias")
        if all(key in expected_state for key in keys) and all(key not in state_dict for key in keys):
            upgraded = dict(state_dict)
            upgraded.update({key: torch.zeros_like(expected_state[key]) for key in keys})
            return upgraded, True
        return state_dict, False

    def load_pretrained_por(self, path: str | Path, strict: bool = True,) -> dict[str, Any]:
        """只加载 POR checkpoint 中的 Guide / Execute 参数。

        POR checkpoint 同时包含 value、target_value、优化器等参数，
        这里只迁移 guide_policy.* 和 execute_policy.*。
        """
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"找不到预训练 POR checkpoint: {path}")

        checkpoint = torch.load(path, map_location=self.device, weights_only=False,)
        
        if isinstance(checkpoint, Mapping):
            if "model_state_dict" in checkpoint:
                por_state = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                por_state = checkpoint["state_dict"]
            else:
                por_state = checkpoint
        else:
            raise TypeError(f"无法识别的 checkpoint 类型: {type(checkpoint)}")
        
        if not isinstance(por_state, Mapping):
            raise TypeError("checkpoint 中的模型参数不是 state_dict")

        execute_distribution = checkpoint.get("config", {}).get("execute_distribution", "gaussian")
        if execute_distribution not in {"gaussian", "tanh_gaussian"}:
            raise ValueError(f"未知预训练 Execute 策略分布: {execute_distribution}")
        if execute_distribution == "tanh_gaussian" and (
            self.sac_config.action_limit != 1.0
            or self.sac_config.log_std_min != -5.0
            or self.sac_config.log_std_max != 2.0
        ):
            raise ValueError("迁移 Tanh POR 时，SAC 的 action_limit 和 log_std 范围必须为 1.0、[-5, 2]")
        
        actor_state = self.actor.state_dict()

        compatible = {
            key: value for key, value in por_state.items() 
            if key.startswith("guide_policy.") 
            or key.startswith("execute_policy.")
        }
        compatible, upgraded = self._upgrade_legacy_log_std(
            compatible, actor_state, "execute_policy.",
        )

        missing_keys = [key for key in actor_state if key not in compatible]
        unexpected_keys = [key for key in compatible if key not in actor_state]

        if strict and (missing_keys or unexpected_keys):
            raise KeyError(
                "预训练 POR 参数与 PORActor 不匹配:\n"
                f"missing_keys={missing_keys}\n"
                f"unexpected_keys={unexpected_keys}"
            )

        filtered_state = {
            key: compatible[key] for key in actor_state 
            if key in compatible
        }
        self.actor.load_state_dict(filtered_state, strict=strict)
        
        if getattr(self.sac_config, "freeze_guide_policy", False):
            self.actor.guide_policy.requires_grad_(False)

        # 新版 POR 的 Execute 已在 tanh 前的空间训练，直接迁移其高斯参数。
        preserve_mean = execute_distribution == "gaussian"
        self.por_config.execute_distribution = execute_distribution
        self.sac_config.preserve_por_action_mean = preserve_mean
        self.actor.execute_policy.preserve_por_action_mean = preserve_mean

        step = checkpoint.get("step") if isinstance(checkpoint, Mapping) else None

        return {
            "path": str(path),
            "step": int(step) if step is not None else None,
            "loaded_keys": len(filtered_state) - (2 if upgraded else 0),
            "execute_distribution": execute_distribution,
            "preserve_por_action_mean": preserve_mean,
            "state_dependent_log_std": self.sac_config.state_dependent_log_std,
        }
        
    
    # ------------------------------------------------------------------
    # 动作选择
    # ------------------------------------------------------------------
    @torch.no_grad()
    def select_action(self, states: torch.Tensor | np.ndarray | list | tuple, deterministic: bool = False, return_numpy: bool = True,) -> np.ndarray | torch.Tensor:
        """生成冷却动作。

        Args:
            states: 单个状态 (state_dim,) 或 batch (B, state_dim)
            deterministic: True 时输出确定性均值动作，False 时随机采样
            return_numpy: 默认返回 numpy，便于直接传入 Env.step
        """
        if isinstance(states, torch.Tensor):
            states_tensor = states.to(device=self.device, dtype=torch.float32,)
        else:
            states_tensor = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device,)

        single_state = states_tensor.ndim == 1
        if single_state:
            states_tensor = states_tensor.unsqueeze(0)

        actions = self.actor.act(states_tensor, deterministic=deterministic,)
        actions = actions.clamp(min=-self.actor.action_limit, max=self.actor.action_limit,)

        if single_state:
            actions = actions.squeeze(0)

        if return_numpy:
            return actions.detach().cpu().numpy()

        return actions
    
    # ------------------------------------------------------------------
    # Batch 与 state 准备
    # ------------------------------------------------------------------
    def _prepare_batch(self, batch: Mapping[str, torch.Tensor],) -> dict[str, torch.Tensor]:
        if not isinstance(batch, Mapping):
            raise TypeError("batch 必须是 dict / Mapping")

        missing = [key for key in _BATCH_KEYS if key not in batch]
        if missing:
            raise KeyError(f"batch 缺少字段: {missing}")

        prepared = {
            key: torch.as_tensor(batch[key], dtype=torch.float32, device=self.device,)
            for key in _BATCH_KEYS
        }

        prepared["rewards"] = prepared["rewards"].reshape(-1)
        prepared["terminals"] = prepared["terminals"].reshape(-1).clamp(0.0, 1.0)

        batch_size = prepared["observations"].shape[0]
        if prepared["rewards"].shape[0] != batch_size:
            raise ValueError(
                "rewards 与 observations 的 batch 大小不一致: "
                f"{prepared['rewards'].shape[0]} vs {batch_size}"
            )
        if prepared["terminals"].shape[0] != batch_size:
            raise ValueError(
                "terminals 与 observations 的 batch 大小不一致: "
                f"{prepared['terminals'].shape[0]} vs {batch_size}"
            )

        return prepared

    def _prepare_states(self, states_or_batch: torch.Tensor | np.ndarray | Mapping[str, torch.Tensor],) -> torch.Tensor:
        if isinstance(states_or_batch, Mapping):
            if "observations" not in states_or_batch:
                raise KeyError("batch 缺少字段: observations")
            states = states_or_batch["observations"]
        else:
            states = states_or_batch

        if isinstance(states, torch.Tensor):
            states_tensor = states.to(device=self.device, dtype=torch.float32,)
        else:
            states_tensor = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device,)

        if states_tensor.ndim == 1:
            states_tensor = states_tensor.unsqueeze(0)

        return states_tensor

    def _clip_gradients(self, parameters) -> None:
        max_norm = self.sac_config.grad_clip_norm
        if max_norm is not None:
            nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)
            
    
    # ------------------------------------------------------------------
    # Critic 更新
    # ------------------------------------------------------------------
    def update_critic(self, batch: Mapping[str, torch.Tensor],) -> dict[str, float]:
        batch = self._prepare_batch(batch)
        states = batch["observations"]
        actions = batch["actions"]
        next_states = batch["next_observations"]
        rewards = batch["rewards"]
        terminals = batch["terminals"]

        with torch.no_grad():
            next_actions, next_log_probs = self.actor(next_states)
            next_q1, next_q2 = self.target_critic(next_states, next_actions,)
            next_q = torch.minimum(next_q1, next_q2)
            next_q = next_q - self.alpha.detach() * next_log_probs
            target_q = rewards + (1.0 - terminals) * self.sac_config.discount * next_q

        q1, q2 = self.critic(states, actions)
        # 使用hubber loss
        delta = float(self.sac_config.huber_delta)
        if self.sac_config.critic_loss_type == "huber":
            q1_loss = F.huber_loss(q1, target_q, delta=delta)
            q2_loss = F.huber_loss(q2, target_q, delta=delta)
        elif self.sac_config.critic_loss_type == "mse":
            q1_loss = F.mse_loss(q1, target_q)
            q2_loss = F.mse_loss(q2, target_q)
        else:
            raise ValueError(f"未知 critic_loss_type: {self.sac_config.critic_loss_type!r}")
        critic_loss = 0.5 * (q1_loss + q2_loss)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self._clip_gradients(self.critic.parameters())
        self.critic_optimizer.step()
        td_error = (q1.detach() - target_q.detach()).abs()
        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "td_abs_mean": float(td_error.mean().cpu()),  # 新增
            "q1_mean": float(q1.detach().mean().cpu()),
            "q2_mean": float(q2.detach().mean().cpu()),
            "target_q_mean": float(target_q.detach().mean().cpu()),
            "next_log_prob_mean": float(
                next_log_probs.detach().mean().cpu()
            ),
        }
        
    # ------------------------------------------------------------------
    # Actor 更新
    # ------------------------------------------------------------------
    def _update_actor_from_states(self, states: torch.Tensor,) -> tuple[dict[str, float], torch.Tensor]:
        actions, log_probs = self.actor(states)

        q1, q2 = self.critic(states, actions)
        min_q = torch.minimum(q1, q2)

        actor_loss = (self.alpha.detach() * log_probs - min_q).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self._clip_gradients(self.actor.parameters())
        self.actor_optimizer.step()

        info = {
            "actor_loss": float(actor_loss.detach().cpu()),
            "actor_q_mean": float(min_q.detach().mean().cpu()),
            "log_prob_mean": float(log_probs.detach().mean().cpu()),
            "entropy_mean": float((-log_probs).detach().mean().cpu()),
        }

        return info, log_probs.detach()

    def update_actor(self, states_or_batch: torch.Tensor | np.ndarray | Mapping[str, torch.Tensor],) -> dict[str, float]:
        states = self._prepare_states(states_or_batch)
        info, _ = self._update_actor_from_states(states)
        return info

    
    # ------------------------------------------------------------------
    # 熵系数更新
    # ------------------------------------------------------------------
    def update_alpha(self, log_probs: torch.Tensor | None = None, states: torch.Tensor | np.ndarray | Mapping[str, torch.Tensor] | None = None,) -> dict[str, float]:
        if not self.automatic_entropy_tuning:
            return {
                "alpha_loss": 0.0,
                "alpha": float(self.alpha.detach().cpu()),
            }

        if log_probs is None:
            if states is None:
                raise ValueError("自动熵调节需要提供 log_probs 或 states")
            states_tensor = self._prepare_states(states)
            with torch.no_grad():
                _, log_probs = self.actor(states_tensor)

        log_probs = log_probs.detach().to(device=self.device, dtype=torch.float32,)

        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy)).mean()

        assert self.alpha_optimizer is not None
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        return {
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": float(self.log_alpha.exp().detach().cpu()),
        }

    # ------------------------------------------------------------------
    # Target Critic 软更新
    # ------------------------------------------------------------------
    @torch.no_grad()
    def update_target(self) -> None:
        tau = self.sac_config.tau
        for target_parameter, parameter in zip(self.target_critic.parameters(), self.critic.parameters(),):
            target_parameter.data.mul_(1.0 - tau)
            target_parameter.data.add_(parameter.data, alpha=tau)

    # ------------------------------------------------------------------
    # 完整 SAC 更新
    # ------------------------------------------------------------------
    def update(self, batch: Mapping[str, torch.Tensor],) -> dict[str, float]:
        interval = self.sac_config.actor_update_interval
        if not isinstance(interval, int) or interval < 1:
            raise ValueError("actor_update_interval 必须为正整数")

        prepared_batch = self._prepare_batch(batch)
        info = self.update_critic(prepared_batch)
        self._online_update_count += 1

        # Critic 每次更新；Actor 和 Alpha 每隔 interval 次 Critic 更新一次。
        if self._online_update_count % interval == 0:
            actor_info, log_probs = self._update_actor_from_states(prepared_batch["observations"])
            info.update(actor_info)
            info.update(self.update_alpha(log_probs=log_probs))
            info["actor_updated"] = 1.0
        else:
            # 跳过的 Actor/Alpha loss 不参与均值，Alpha 数值仍持续记录。
            info["alpha"] = float(self.alpha.detach().cpu())
            info["actor_updated"] = 0.0

        self.update_target()
        return info
    
    
    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str | Path, step: int, extra: dict[str, Any] | None = None,) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint: dict[str, Any] = {
            "step": int(step),
            "por_config": asdict(self.por_config),
            "sac_config": asdict(self.sac_config),
            "agent_state_dict": self.state_dict(),
            "actor_optimizer_state_dict": (
                self.actor_optimizer.state_dict()
            ),
            "critic_optimizer_state_dict": (
                self.critic_optimizer.state_dict()
            ),
            "target_entropy": self.target_entropy,
            "online_update_count": self._online_update_count,
            "extra": extra or {},
        }

        if self.alpha_optimizer is not None:
            checkpoint["alpha_optimizer_state_dict"] = self.alpha_optimizer.state_dict()

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = True,) -> dict[str, Any]:
        path = Path(path).expanduser()

        checkpoint = torch.load(path, map_location=self.device, weights_only=False,)

        if "agent_state_dict" not in checkpoint:
            raise KeyError(
                "checkpoint 中缺少 agent_state_dict，"
                "请确认这是 POR-SAC 的 checkpoint"
            )

        agent_state, upgraded = self._upgrade_legacy_log_std(
            checkpoint["agent_state_dict"], self.state_dict(), "actor.execute_policy.",
        )
        self.load_state_dict(agent_state)
        self._online_update_count = int(checkpoint.get("online_update_count", 0))

        # 老版 SAC checkpoint 没有均值转换，恢复其原有动作语义。
        preserve_mean = bool(checkpoint.get("sac_config", {}).get("preserve_por_action_mean", False))
        self.sac_config.preserve_por_action_mean = preserve_mean
        self.actor.execute_policy.preserve_por_action_mean = preserve_mean
        self.por_config.execute_distribution = checkpoint.get("por_config", {}).get("execute_distribution", "gaussian")

        if load_optimizers:
            if "actor_optimizer_state_dict" in checkpoint:
                optimizer_state = checkpoint["actor_optimizer_state_dict"]
                if upgraded:
                    # 旧版 Adam 参数顺序与新版相同，残差层的两个参数追加在末尾。
                    # 保留历史动量，新参数在首次梯度更新时创建 Adam 状态。
                    groups = optimizer_state["param_groups"]
                    current_groups = self.actor_optimizer.state_dict()["param_groups"]
                    if (
                        len(groups) != 1
                        or len(current_groups) != 1
                        or len(current_groups[0]["params"]) != len(groups[0]["params"]) + 2
                    ):
                        raise ValueError("旧 POR-SAC Actor 优化器的参数结构不匹配")
                    params = groups[0]["params"]
                    first_new_id = max(params) + 1
                    optimizer_state = {
                        **optimizer_state,
                        "param_groups": [
                            {**groups[0], "params": [*params, first_new_id, first_new_id + 1]}
                        ],
                    }
                self.actor_optimizer.load_state_dict(optimizer_state)

            if "critic_optimizer_state_dict" in checkpoint:
                self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])

            if (self.alpha_optimizer is not None and "alpha_optimizer_state_dict" in checkpoint):
                self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer_state_dict"])

        return checkpoint

