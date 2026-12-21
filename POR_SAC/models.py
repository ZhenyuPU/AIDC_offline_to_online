from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Independent, Normal

from POR_test.config import PORConfig
from POR_test.models import GaussianPolicy, SquashedGaussianDistribution, SquashedGaussianPolicy, build_mlp
from POR_test.por_agent import PORResidualAgent
from .config import SACConfig


class AdaptiveExecutePolicy(SquashedGaussianPolicy):
    """保留 POR 的均值网络和全局 log_std，学习状态相关的探索方差修正。"""

    def __init__(self, input_dim: int, output_dim: int, **kwargs) -> None:
        super().__init__(input_dim=input_dim, output_dim=output_dim, **kwargs)
        # 新增层为零初始化，避免额外消耗随机数影响其余网络的初始权重。
        with torch.random.fork_rng(devices=[]):
            self.log_std_network = nn.Linear(input_dim, output_dim)
        nn.init.zeros_(self.log_std_network.weight)
        nn.init.zeros_(self.log_std_network.bias)

    def forward(self, inputs: torch.Tensor) -> Independent | SquashedGaussianDistribution:
        mean = self._distribution_mean(inputs)
        log_std = self.log_std + self.log_std_network(inputs)
        log_std = log_std.clamp(self.log_std_min, self.log_std_max)
        base = Independent(Normal(mean, log_std.exp()), 1)
        if self.squash_actions:
            return SquashedGaussianDistribution(base, self.action_limit)
        return base


class PORActor(nn.Module):
    """由预训练 POR 的 Guide 和 Execute 组合而成的 SAC Actor。

    结构：
        state -> guide_policy(mean) -> goal
        [state, goal] -> execute_policy -> pre-squash mean -> Gaussian(raw_action)
        action = action_limit * tanh(raw_action)

    Guide 在 SAC 更新中使用确定性均值；Execute 支持状态相关的 log_std。
    Guide 的 log_std 保留用于兼容 POR checkpoint，但不参与 SAC 的 log_prob。
    """
    def __init__(self, por_config: PORConfig, sac_config: SACConfig,) -> None:
        super().__init__()
        
        self.state_dim = int(por_config.state_dim)
        self.goal_dim = int(por_config.goal_dim)
        self.action_dim = int(por_config.action_dim)
        
        self.action_limit = float(sac_config.action_limit)
        
        self.guide_policy = GaussianPolicy(
            input_dim=self.state_dim,
            output_dim=self.goal_dim,
            hidden_dim=por_config.hidden_dim,
            hidden_layers=por_config.hidden_layers,
        )

        execute_policy_cls = (
            AdaptiveExecutePolicy if sac_config.state_dependent_log_std
            else SquashedGaussianPolicy
        )
        self.execute_policy = execute_policy_cls(
            input_dim=self.state_dim + self.goal_dim,
            output_dim=self.action_dim,
            hidden_dim=por_config.hidden_dim,
            hidden_layers=por_config.hidden_layers,
            log_std_min=sac_config.log_std_min,
            log_std_max=sac_config.log_std_max,
            action_limit=self.action_limit,
            preserve_por_action_mean=sac_config.preserve_por_action_mean,
        )
        
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
    
    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _guide_goal(self, states: torch.Tensor) -> torch.Tensor:
        # 使用 Guide 的确定性均值作为 goal，便于把梯度传到 Guide。
        return self.guide_policy.mean_network(states)
    
    def _execute_inputs(self, states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        return torch.cat([states, goals], dim=-1)
    
    def _action_distribution(self, states: torch.Tensor) -> tuple[SquashedGaussianDistribution, torch.Tensor]:
        goals = self._guide_goal(states)
        execute_inputs = self._execute_inputs(states, goals)
        distribution = self.execute_policy(execute_inputs)
        return distribution, goals
    
    # ------------------------------------------------------------------
    # 动作生成与概率计算
    # ------------------------------------------------------------------
    def raw_action_mean(self, states: torch.Tensor) -> torch.Tensor:
        """Execute 网络原始输出，用于迁移一致性检查。"""
        goals = self._guide_goal(states)
        execute_inputs = self._execute_inputs(states, goals)
        return self.execute_policy.mean_network(execute_inputs)
    
    def deterministic_action(self, states: torch.Tensor) -> torch.Tensor:
        """确定性控制动作（已压缩到动作范围）。"""
        distribution, _ = self._action_distribution(states)
        return distribution.mean
    
    
    def sample(self, states: torch.Tensor, reparameterize: bool = True,) -> tuple[torch.Tensor, torch.Tensor]:
        """随机采样有界动作，并返回带 tanh 修正的 log_prob。

        Returns:
            action:   shape = states.shape[:-1] + (action_dim,)
            log_prob: shape = states.shape[:-1]，对 action_dim 求和
        """
        distribution, _ = self._action_distribution(states)
        return distribution.sample_with_log_prob(reparameterize)
    
    
    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """计算给定有界动作的 log_prob。

        主要用于诊断、行为克隆正则或离线评估。
        """
        actions = actions.to(device = states.device, dtype=states.dtype)
        distribution, _ = self._action_distribution(states)
        return distribution.log_prob(actions)
    
    @torch.no_grad()
    def act(self, states: torch.Tensor, deterministic: bool = True,) -> torch.Tensor:
        """推理接口：确定性动作或随机动作。"""
        if deterministic:
            return self.deterministic_action(states)

        action, _ = self.sample(states, reparameterize=False)
        return action
    
    @torch.no_grad()
    def predict_goal(self, states: torch.Tensor) -> torch.Tensor:
        return self._guide_goal(states)

    @torch.no_grad()
    def predict_action(self, states: torch.Tensor, clamp_action: bool = True,) -> tuple[torch.Tensor, torch.Tensor]:
        """兼容 POR 的推理接口，返回 (action, goal)。"""
        actions = self.deterministic_action(states)

        if clamp_action:
            actions = actions.clamp(
                min=-self.action_limit,
                max=self.action_limit,
            )

        goals = self._guide_goal(states)
        return actions, goals
    
    def forward(self, states: torch.Tensor,) -> tuple[torch.Tensor, torch.Tensor]:
        """SAC 训练入口：重参数化采样并返回 (action, log_prob)"""
        return self.sample(states, reparameterize=True)
    




class TwinQCritic(nn.Module):
    """两个独立 Q 网络组成的 Twin Critic。"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, hidden_layers: int = 2,) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        input_dim = self.state_dim + self.action_dim

        self.q_network_1 = build_mlp(
            input_dim=input_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
        )
        self.q_network_2 = build_mlp(
            input_dim=input_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
        )
        
    
    def forward(self, states: torch.Tensor, actions: torch.Tensor,) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.cat([states, actions], dim=-1)
        q1 = self.q_network_1(inputs).squeeze(-1)
        q2 = self.q_network_2(inputs).squeeze(-1)
        return q1, q2

    def min_q(self, states: torch.Tensor, actions: torch.Tensor,) -> torch.Tensor:
        q1, q2 = self(states, actions)
        return torch.minimum(q1, q2)
    

@torch.no_grad()
def verify_pretrained_migration(actor: PORActor, reference_agent: "PORResidualAgent", states: torch.Tensor, atol: float = 1e-5,) -> dict[str, float]:
    """验证迁移后的 Actor 与原始 POR 的初始输出是否一致。

    以下两项在正确加载权重后应完全一致（仅允许浮点误差）：
        1. Guide 预测的 goal
        2. Execute 网络输出的未压缩动作均值

    新版 Tanh POR 或启用旧 POR 均值转换时，有界动作应在容差内一致。
    """
    actor_device = actor.device
    reference_device = torch.device(reference_agent.device)

    states_actor = states.to(device=actor_device, dtype=torch.float32,)
    states_reference = states_actor.to(reference_device)

    por_actions, por_goals = reference_agent.predict_action(states_reference, clamp_action=True,)
    por_actions = por_actions.to(actor_device)
    por_goals = por_goals.to(actor_device)

    por_raw_actions = reference_agent.execute_policy.mean_network(
        torch.cat(
            [states_reference, por_goals.to(reference_device)],
            dim=-1,
        )
    ).to(actor_device)

    actor_goals = actor.predict_goal(states_actor)
    actor_raw_actions = actor.raw_action_mean(states_actor)
    actor_actions = actor.deterministic_action(states_actor)

    def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).abs().max().cpu())

    goal_diff = max_abs_diff(actor_goals, por_goals)
    raw_action_diff = max_abs_diff(actor_raw_actions, por_raw_actions)

    bounded_diff = (actor_actions - por_actions).abs()

    bounded_max_diff = float(bounded_diff.max().cpu())
    check_bounded = actor.action_limit == 1.0 and (
        reference_agent.execute_policy.squash_actions or actor.execute_policy.preserve_por_action_mean
    )
    if goal_diff > atol or raw_action_diff > atol or (check_bounded and bounded_max_diff > atol):
        raise AssertionError(
            "迁移后的 POR 策略与原始模型不一致: "
            f"goal_max_abs_diff={goal_diff:.3e}, "
            f"raw_action_max_abs_diff={raw_action_diff:.3e}, "
            f"bounded_action_max_abs_diff={bounded_max_diff:.3e}, "
            f"atol={atol:.3e}"
        )

    return {
        "goal_max_abs_diff": goal_diff,
        "raw_action_max_abs_diff": raw_action_diff,
        "bounded_action_mae": float(bounded_diff.mean().cpu()),
        "bounded_action_max_abs_diff": bounded_max_diff,
    }
    
    
