from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from .por_agent import PORResidualAgent


@torch.no_grad()
def evaluate_offline_policy(agent: PORResidualAgent,data_loader: DataLoader,) -> dict[str, float]:
    was_training = agent.training
    agent.eval()

    guide_nll_values = []
    execute_nll_values = []
    goal_mse_values = []
    action_mse_values = []
    action_outside_values = []

    for batch in data_loader:
        states = batch["observations"].to(agent.device)
        actions = batch["actions"].to(agent.device)
        next_states = (batch["next_observations"].to(agent.device))
        true_goals = (agent.goal_projection(next_states))
        guide_distribution = (agent.guide_policy(states))
        predicted_goals = (guide_distribution.mean)
        # 真实目标
        guide_nll = (-guide_distribution.log_prob(true_goals))
        execute_inputs = torch.cat(
            [
                states,
                true_goals,
            ],
            dim=-1,
        )

        execute_distribution = (agent.execute_policy(execute_inputs))
        # 默认使用原始高斯均值评估行为克隆，闭环推理再进行 Clamp。
        predicted_actions = (execute_distribution.mean)
        execute_nll = (-execute_distribution.log_prob(actions))
        # 计算差值，真实目标与网络输出目标
        goal_mse = (predicted_goals- true_goals).square().mean(dim=-1)
        # 计算预测action和真实action差别
        action_mse = (predicted_actions - actions).square().mean(dim=-1)
        action_outside = ((predicted_actions < -1.0)|(predicted_actions > 1.0)).float().mean(dim=-1)

        guide_nll_values.append(guide_nll.cpu())
        execute_nll_values.append(execute_nll.cpu())
        goal_mse_values.append(goal_mse.cpu())
        action_mse_values.append(action_mse.cpu())
        action_outside_values.append(action_outside.cpu())

    agent.train(was_training)

    return {
        "guide_nll": float(torch.cat(guide_nll_values).mean()),
        "execute_nll": float(torch.cat(execute_nll_values).mean()),
        "goal_mse": float(torch.cat(goal_mse_values).mean()),
        "action_mse": float(torch.cat(action_mse_values).mean()),
        "action_outside_percent": float(100.0* torch.cat(action_outside_values).mean()),
    }


def print_evaluation_metrics(
    metrics: dict[str, float],
    prefix: str = "evaluation",
) -> None:
    print()
    print("=" * 64)
    print(prefix)
    print("=" * 64)

    for key, value in metrics.items():
        print(
            f"{key:<30}: {value:.6f}"
        )

    print("=" * 64)
