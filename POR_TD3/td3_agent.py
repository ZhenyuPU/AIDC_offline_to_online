from __future__ import annotations

import copy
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

from .config import TD3Config
from .models import PORActor, TwinQCritic


_BATCH_KEYS = (
    "observations",
    "actions",
    "next_observations",
    "rewards",
    "terminals",
)


def find_pretrained_por_checkpoint(log_root: str | Path) -> Path:
    """自动选择最近一次 Gaussian + Clamp POR 实验的 checkpoint。"""
    log_root = Path(log_root)
    for run_dir in sorted(log_root.iterdir(), reverse=True):
        if not run_dir.is_dir():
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

    raise FileNotFoundError(f"未找到 Gaussian + Clamp POR checkpoint: {log_root}")


class TD3Agent(nn.Module):
    """基于预训练 POR 策略的 TD3 Agent。

    Actor:
        state -> guide_policy(mean) -> goal
        [state, goal] -> execute_policy(mean) -> tanh action

    Critic:
        TwinQCritic(states, actions) -> (Q1, Q2)

    Batch 契约与 OfflineTransitionDataset / PORResidualAgent 保持一致：
        observations      (B, state_dim)
        actions           (B, action_dim)
        next_observations (B, state_dim)
        rewards           (B,) 或 (B, 1)
        terminals         (B,) 或 (B, 1)
    """
    def __init__(self, por_config: PORConfig, td3_config: TD3Config, device: str | torch.device = "cpu") -> None:
        super().__init__()

        self.por_config = por_config
        self.td3_config = td3_config
        self._online_update_count = 0
        self._env_steps = 0
        target_device = torch.device(device)

        if int(td3_config.policy_delay) < 1:
            raise ValueError("policy_delay 必须为正整数")
        if td3_config.target_policy_noise < 0.0:
            raise ValueError("target_policy_noise 不能小于 0")
        if td3_config.target_noise_clip < 0.0:
            raise ValueError("target_noise_clip 不能小于 0")
        if td3_config.exploration_noise < 0.0:
            raise ValueError("exploration_noise 不能小于 0")

        # ------------------------------------------------------------------
        # 网络
        # ------------------------------------------------------------------
        self.actor = PORActor(
            por_config=por_config,
            td3_config=td3_config,
        )
        self.critic = TwinQCritic(
            state_dim=por_config.state_dim,
            action_dim=por_config.action_dim,
            hidden_dim=td3_config.critic_hidden_dim,
            hidden_layers=td3_config.critic_hidden_layers,
        )
        self.target_actor = copy.deepcopy(self.actor)
        self.target_actor.requires_grad_(False)
        self.target_critic = copy.deepcopy(self.critic)
        self.target_critic.requires_grad_(False)
        
        # ------------------------------------------------------------------
        # 优化器
        # ------------------------------------------------------------------
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=td3_config.actor_lr,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=td3_config.critic_lr,
        )

        self.to(target_device)
        
    
    # ------------------------------------------------------------------
    # 基础属性
    # ------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def env_steps(self) -> int:
        return int(self._env_steps)

    def set_env_steps(self, env_steps: int) -> None:
        """同步当前在线环境步数，用于探索噪声衰减。"""
        self._env_steps = max(0, int(env_steps))

    def current_exploration_noise(
        self,
        env_step: int | None = None,
    ) -> float:
        """按 env_steps 指数衰减当前探索噪声标准差。

        sigma(t) = max(sigma_start * exp(-k * t), sigma_min)
        k = ln(sigma_start / sigma_min) / decay_steps
        """
        start = float(self.td3_config.exploration_noise)
        minimum = float(self.td3_config.exploration_noise_min)
        if start <= minimum:
            return start

        decay_steps = self.td3_config.exploration_noise_decay_steps
        if decay_steps is None or int(decay_steps) <= 0:
            # 未由 Trainer 解析时，退化为不衰减的初始探索噪声。
            return start

        step = self._env_steps if env_step is None else max(0, int(env_step))
        k = math.log(start / minimum) / float(decay_steps)
        sigma = start * math.exp(-k * float(step))
        return float(max(sigma, minimum))
    
    
    # ------------------------------------------------------------------
    # 预训练 POR 加载
    # ------------------------------------------------------------------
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
            self.td3_config.action_limit != 1.0
            or self.td3_config.log_std_min != -5.0
            or self.td3_config.log_std_max != 2.0
        ):
            raise ValueError("迁移 Tanh POR 时，TD3 的 action_limit 和 log_std 范围必须为 1.0、[-5, 2]")
        
        actor_state = self.actor.state_dict()

        compatible = {
            key: value for key, value in por_state.items() 
            if key.startswith("guide_policy.") 
            or key.startswith("execute_policy.")
        }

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
        self.target_actor.load_state_dict(self.actor.state_dict())

        # 新版 POR 的 Execute 已在 tanh 前的空间训练，直接迁移其高斯参数。
        preserve_mean = execute_distribution == "gaussian"
        self.por_config.execute_distribution = execute_distribution
        self.td3_config.preserve_por_action_mean = preserve_mean
        self.actor.execute_policy.preserve_por_action_mean = preserve_mean
        self.target_actor.execute_policy.preserve_por_action_mean = preserve_mean

        step = checkpoint.get("step") if isinstance(checkpoint, Mapping) else None

        return {
            "path": str(path),
            "step": int(step) if step is not None else None,
            "loaded_keys": len(filtered_state),
            "execute_distribution": execute_distribution,
            "preserve_por_action_mean": preserve_mean,
        }
        
    
    # ------------------------------------------------------------------
    # 动作选择
    # ------------------------------------------------------------------
    @torch.no_grad()
    def select_action(self, states: torch.Tensor | np.ndarray | list | tuple, deterministic: bool = False, return_numpy: bool = True,) -> np.ndarray | torch.Tensor:
        """生成冷却动作。

        Args:
            states: 单个状态 (state_dim,) 或 batch (B, state_dim)
            deterministic: True 时输出确定性均值动作；
                False 时在确定性动作上叠加 TD3 探索噪声
            return_numpy: 默认返回 numpy，便于直接传入 Env.step
        """
        if isinstance(states, torch.Tensor):
            states_tensor = states.to(device=self.device, dtype=torch.float32,)
        else:
            states_tensor = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device,)

        single_state = states_tensor.ndim == 1
        if single_state:
            states_tensor = states_tensor.unsqueeze(0)

        actions = self.actor(states_tensor)
        if not deterministic:
            sigma = self.current_exploration_noise()
            if sigma > 0.0:
                noise = torch.randn_like(actions) * sigma
                actions = actions + noise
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
        max_norm = self.td3_config.grad_clip_norm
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
            # TD3 目标策略平滑：目标 Actor 动作叠加截断高斯噪声
            next_actions = self.target_actor(next_states)
            if self.td3_config.target_policy_noise > 0.0:
                noise = torch.randn_like(next_actions) * self.td3_config.target_policy_noise
                noise = noise.clamp(
                    min=-self.td3_config.target_noise_clip,
                    max=self.td3_config.target_noise_clip,
                )
                next_actions = next_actions + noise
            next_actions = next_actions.clamp(
                min=-self.actor.action_limit,
                max=self.actor.action_limit,
            )

            next_q1, next_q2 = self.target_critic(next_states, next_actions,)
            next_q = torch.minimum(next_q1, next_q2)
            target_q = rewards + (1.0 - terminals) * self.td3_config.discount * next_q

        q1, q2 = self.critic(states, actions)
        # 使用 huber loss
        delta = float(self.td3_config.huber_delta)
        if self.td3_config.critic_loss_type == "huber":
            q1_loss = F.huber_loss(q1, target_q, delta=delta)
            q2_loss = F.huber_loss(q2, target_q, delta=delta)
        elif self.td3_config.critic_loss_type == "mse":
            q1_loss = F.mse_loss(q1, target_q)
            q2_loss = F.mse_loss(q2, target_q)
        else:
            raise ValueError(f"未知 critic_loss_type: {self.td3_config.critic_loss_type!r}")
        critic_loss = 0.5 * (q1_loss + q2_loss)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self._clip_gradients(self.critic.parameters())
        self.critic_optimizer.step()
        td_error = (q1.detach() - target_q.detach()).abs()
        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "td_abs_mean": float(td_error.mean().cpu()),
            "q1_mean": float(q1.detach().mean().cpu()),
            "q2_mean": float(q2.detach().mean().cpu()),
            "target_q_mean": float(target_q.detach().mean().cpu()),
        }
        
    # ------------------------------------------------------------------
    # Actor 更新
    # ------------------------------------------------------------------
    def _update_actor_from_states(self, states: torch.Tensor,) -> tuple[dict[str, float], torch.Tensor]:
        actions = self.actor(states)

        q1, q2 = self.critic(states, actions)

        # 标准 TD3 使用第一个 Critic 的 Q1 更新 Actor
        actor_loss = -q1.mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self._clip_gradients(self.actor.parameters())
        self.actor_optimizer.step()

        info = {
            "actor_loss": float(actor_loss.detach().cpu()),
            "actor_q_mean": float(q1.detach().mean().cpu()),
            "actor_q2_mean": float(q2.detach().mean().cpu()),
        }

        return info, actions.detach()

    def update_actor(self, states_or_batch: torch.Tensor | np.ndarray | Mapping[str, torch.Tensor],) -> dict[str, float]:
        states = self._prepare_states(states_or_batch)
        info, _ = self._update_actor_from_states(states)
        return info

    # ------------------------------------------------------------------
    # Target Actor / Critic 软更新
    # ------------------------------------------------------------------
    @staticmethod
    @torch.no_grad()
    def _soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
        for target_parameter, parameter in zip(target.parameters(), source.parameters(),):
            target_parameter.data.mul_(1.0 - tau)
            target_parameter.data.add_(parameter.data, alpha=tau)

    @torch.no_grad()
    def update_target(self, update_actor: bool = True) -> None:
        tau = self.td3_config.tau
        self._soft_update(self.target_critic, self.critic, tau)
        if update_actor:
            self._soft_update(self.target_actor, self.actor, tau)

    # ------------------------------------------------------------------
    # 完整 TD3 更新
    # ------------------------------------------------------------------
    def update(self, batch: Mapping[str, torch.Tensor],) -> dict[str, float]:
        policy_delay = self.td3_config.policy_delay
        if not isinstance(policy_delay, int) or policy_delay < 1:
            raise ValueError("policy_delay 必须为正整数")

        prepared_batch = self._prepare_batch(batch)
        info = self.update_critic(prepared_batch)
        self._online_update_count += 1

        # Critic 每次更新；Actor 每隔 policy_delay 次 Critic 更新一次。
        actor_updated = self._online_update_count % policy_delay == 0
        if actor_updated:
            actor_info, _ = self._update_actor_from_states(prepared_batch["observations"])
            info.update(actor_info)
            info["actor_updated"] = 1.0
            # TD3 在线阶段同时延迟更新两个目标网络。
            self.update_target()
        else:
            info["actor_updated"] = 0.0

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
            "td3_config": asdict(self.td3_config),
            "agent_state_dict": self.state_dict(),
            "actor_optimizer_state_dict": (
                self.actor_optimizer.state_dict()
            ),
            "critic_optimizer_state_dict": (
                self.critic_optimizer.state_dict()
            ),
            "online_update_count": self._online_update_count,
            "extra": extra or {},
        }

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = True,) -> dict[str, Any]:
        path = Path(path).expanduser()

        checkpoint = torch.load(path, map_location=self.device, weights_only=False,)

        if "agent_state_dict" not in checkpoint:
            raise KeyError(
                "checkpoint 中缺少 agent_state_dict，"
                "请确认这是 POR-TD3 的 checkpoint"
            )
        if "td3_config" not in checkpoint:
            raise KeyError(
                "checkpoint 中缺少 td3_config，"
                "请确认这是 POR-TD3 的 checkpoint"
            )

        self.load_state_dict(checkpoint["agent_state_dict"])
        self._online_update_count = int(checkpoint.get("online_update_count", 0))

        # 老版 checkpoint 没有均值转换，恢复其原有动作语义。
        preserve_mean = bool(checkpoint.get("td3_config", {}).get("preserve_por_action_mean", False))
        self.td3_config.preserve_por_action_mean = preserve_mean
        self.actor.execute_policy.preserve_por_action_mean = preserve_mean
        self.target_actor.execute_policy.preserve_por_action_mean = preserve_mean
        self.por_config.execute_distribution = checkpoint.get("por_config", {}).get("execute_distribution", "gaussian")
        self.set_env_steps(checkpoint.get("step", 0))

        if load_optimizers:
            if "actor_optimizer_state_dict" in checkpoint:
                self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])

            if "critic_optimizer_state_dict" in checkpoint:
                self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])

        return checkpoint
