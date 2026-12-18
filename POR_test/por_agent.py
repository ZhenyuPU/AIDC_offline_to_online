from __future__ import annotations
import copy
from dataclasses import asdict
from pathlib import Path
import torch
from torch import nn
from .config import PORConfig
from .models import GaussianPolicy, SquashedGaussianPolicy, TwinValue


def expectile_loss(residual: torch.Tensor,expectile: float,) -> torch.Tensor:
    weight = torch.where(residual >= 0.0, expectile, 1.0 - expectile,)
    return (weight * residual.square()).mean()


class GoalProjection(nn.Module):
    """
    从完整113维下一状态中提取113维完整目标状态。
    """
    def __init__(self,indices: tuple[int, ...],):
        super().__init__()
        self.register_buffer("indices",torch.tensor(indices,dtype=torch.long,),)

    def forward(self,full_states: torch.Tensor,) -> torch.Tensor:
        return full_states.index_select(dim=-1,index=self.indices,)


class PORResidualAgent(nn.Module):
    def __init__(self,config: PORConfig,device: torch.device,):
        super().__init__()
        self.config = config
        self.device = device
        self.goal_projection = GoalProjection(config.goal_indices)
        self.value = TwinValue(
            state_dim=config.state_dim,
            hidden_dim=config.hidden_dim,
            hidden_layers=config.hidden_layers,
        )

        self.target_value = copy.deepcopy(self.value)
        self.target_value.requires_grad_(False)
        self.guide_policy = GaussianPolicy(
            input_dim=config.state_dim,
            output_dim=config.goal_dim,
            hidden_dim=config.hidden_dim,
            hidden_layers=config.hidden_layers,
        )

        if config.execute_distribution not in {"gaussian", "tanh_gaussian"}:
            raise ValueError(f"未知 Execute 策略分布: {config.execute_distribution}")
        self.execute_policy = SquashedGaussianPolicy(
            input_dim=(config.state_dim+ config.goal_dim),
            output_dim=config.action_dim,
            hidden_dim=config.hidden_dim,
            hidden_layers=config.hidden_layers,
            squash_actions=config.execute_distribution == "tanh_gaussian",
        )

        self.value_optimizer = torch.optim.Adam(self.value.parameters(),lr=config.value_lr,)
        self.guide_optimizer = torch.optim.Adam(self.guide_policy.parameters(),lr=config.guide_lr,)
        self.execute_optimizer = torch.optim.Adam(self.execute_policy.parameters(),lr=config.execute_lr,)
        self.to(device)

    @torch.no_grad()

    #目标价值网络（Target Value Network）的 EMA 软更新，让目标价值网络的参数缓慢跟随当前价值网络更新
    def update_target_value(self) -> None:
        beta = self.config.target_ema_rate

        for target_parameter, parameter in zip(self.target_value.parameters(),self.value.parameters(),):
            target_parameter.data.mul_(1.0 - beta).add_(parameter.data,alpha=beta,)

    def update(self,batch: dict[str, torch.Tensor],) -> dict[str, float]:
        batch = {key: value.to(self.device)for key, value in batch.items()}

        states = batch["observations"]
        actions = batch["actions"]
        next_states = batch["next_observations"]
        rewards = batch["rewards"].reshape(-1)
        terminals = batch["terminals"].reshape(-1)

        # ====================================
        # 1. 更新完整状态价值函数 V(s)
        # ====================================

        with torch.no_grad():
            next_values = self.target_value(next_states)
            td_target = (rewards + (1.0 - terminals) * self.config.discount * next_values)

        value_1, value_2 = self.value.both(states)
        value_loss = 0.5 * (expectile_loss(td_target - value_1, self.config.expectile,) + 0.5 * expectile_loss(td_target - value_2, self.config.expectile,))  # 0.5
        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        self.value_optimizer.step()
        self.update_target_value()

        # ====================================
        # 2. 更新 guide policy
        # ====================================

        with torch.no_grad():
            current_values = self.value(states)
            advantage = (td_target - current_values) #TD误差
            scaled_advantage = (self.config.advantage_temperature * advantage)
            # 防止exp数值溢出。
            scaled_advantage = (scaled_advantage.clamp(min=-20.0,max=float(torch.log(torch.tensor(self.config.max_advantage_weight))),))
            advantage_weight = torch.exp(scaled_advantage)
            next_goals = (self.goal_projection(next_states))

        guide_distribution = (self.guide_policy(states))
        guide_negative_log_likelihood = (-guide_distribution.log_prob(next_goals))
        guide_loss = (advantage_weight * guide_negative_log_likelihood).mean()  # advantage_weight
        self.guide_optimizer.zero_grad(set_to_none=True)
        guide_loss.backward()
        self.guide_optimizer.step()

        # ====================================
        # 3. 更新 execute policy
        # ====================================
        execute_inputs = torch.cat([states,next_goals,],dim=-1,)
        execute_distribution = (self.execute_policy(execute_inputs))
        # 默认在原始动作空间计算高斯负对数似然。
        execute_loss = (-execute_distribution.log_prob(actions)).mean()
        self.execute_optimizer.zero_grad(set_to_none=True)
        execute_loss.backward()
        self.execute_optimizer.step()

        return {
            "value_loss": float(value_loss.detach().cpu()),
            "guide_loss": float(guide_loss.detach().cpu()),
            "execute_loss": float(execute_loss.detach().cpu()),
            "value_mean": float(current_values.mean().detach().cpu()),
            "advantage_mean": float(advantage.mean().detach().cpu()),
            "advantage_weight_mean": float(advantage_weight.mean().detach().cpu()),
            "advantage_weight_max": float(advantage_weight.max().detach().cpu()),
        }

    @torch.no_grad()
    def predict_goal(self,states: torch.Tensor,) -> torch.Tensor:
        states = states.to(self.device)
        return self.guide_policy.act(states,deterministic=True,)

    @torch.no_grad()
    def predict_action(self,states: torch.Tensor,clamp_action: bool = True,) -> tuple[torch.Tensor, torch.Tensor]:
        single_state = states.ndim == 1
        if single_state:
            states = states.unsqueeze(0)

        states = states.to(self.device)
        goals = self.predict_goal(states)
        execute_inputs = torch.cat([states,goals,],dim=-1,)
        actions = self.execute_policy.act(execute_inputs,deterministic=True,)

        if clamp_action:
            actions = actions.clamp(min=-1.0,max=1.0,)

        if single_state:
            actions = actions.squeeze(0)
            goals = goals.squeeze(0)

        return actions, goals

    def save_checkpoint(
        self,
        path: str | Path,
        step: int,
        extra: dict | None = None,
    ) -> None:
        path = Path(path)

        path.parent.mkdir(parents=True,exist_ok=True,)

        torch.save(
            {
                "step": int(step),
                "config": asdict(self.config),
                "model_state_dict":self.state_dict(),
                "value_optimizer":self.value_optimizer.state_dict(),
                "guide_optimizer":self.guide_optimizer.state_dict(),
                "execute_optimizer":self.execute_optimizer.state_dict(),
                "extra": extra or {},
            },
            path,
        )

    def load_checkpoint(
        self,
        path: str | Path,
        load_optimizers: bool = True,
    ) -> dict:
        checkpoint = torch.load(
            Path(path),
            map_location=self.device,
            weights_only=False,
        )
        self.load_state_dict(checkpoint["model_state_dict"])

        # 旧 POR checkpoint 的 Execute 仍按原高斯分布推理和恢复训练。
        execute_distribution = checkpoint.get("config", {}).get("execute_distribution", "gaussian")
        if execute_distribution not in {"gaussian", "tanh_gaussian"}:
            raise ValueError(f"未知 Execute 策略分布: {execute_distribution}")
        self.config.execute_distribution = execute_distribution
        self.execute_policy.squash_actions = execute_distribution == "tanh_gaussian"

        if load_optimizers:
            self.value_optimizer.load_state_dict(checkpoint["value_optimizer"])
            self.guide_optimizer.load_state_dict(checkpoint["guide_optimizer"])
            self.execute_optimizer.load_state_dict(checkpoint["execute_optimizer"])

        return checkpoint
