import math

import torch
from torch import nn
from torch.distributions import Independent, Normal
from torch.nn import functional as F


def build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dim: int,
    hidden_layers: int,
) -> nn.Sequential:
    dimensions = [
        input_dim,
        *([hidden_dim] * hidden_layers),
        output_dim,
    ]

    modules = []

    for index in range(len(dimensions) - 1):
        modules.append(
            nn.Linear(
                dimensions[index],
                dimensions[index + 1],
            )
        )

        if index < len(dimensions) - 2:
            modules.append(nn.ReLU())

    return nn.Sequential(*modules)


class GaussianPolicy(nn.Module):
    """
    与原POR类似的对角高斯策略。
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.mean_network = build_mlp(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
        )

        self.log_std = nn.Parameter(
            torch.zeros(
                output_dim,
                dtype=torch.float32,
            )
        )

    def _distribution_mean(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.mean_network(inputs)

    def forward(self,inputs: torch.Tensor,) -> Independent:
        mean = self._distribution_mean(inputs)
        log_std = self.log_std.clamp(min=self.log_std_min,max=self.log_std_max,)
        std = log_std.exp().expand_as(mean)
        return Independent(Normal(mean, std),1,)

    @torch.no_grad()
    def act(
        self,
        inputs: torch.Tensor,
        deterministic: bool = True,
    ) -> torch.Tensor:
        distribution = self(inputs)

        if deterministic:
            return distribution.mean

        return distribution.sample()


class SquashedGaussianDistribution:
    """共享的有界动作分布，采用高斯采样及 Tanh Jacobian 修正。"""

    def __init__(self, base: Independent, action_limit: float):
        self.base = base
        self.action_limit = action_limit

    @property
    def mean(self) -> torch.Tensor:
        # 策略的确定性动作 tanh(mu)，作为现有推理接口的代表值。
        return self.action_limit * torch.tanh(self.base.mean)

    def _squash(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        action = self.action_limit * torch.tanh(raw)
        log_det = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
        log_det = (log_det + math.log(self.action_limit)).sum(dim=-1)
        return action, log_det

    def sample_with_log_prob(self, reparameterize: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.base.rsample() if reparameterize else self.base.sample()
        action, log_det = self._squash(raw)
        return action, self.base.log_prob(raw) - log_det

    def sample(self) -> torch.Tensor:
        return self.action_limit * torch.tanh(self.base.sample())

    def rsample(self) -> torch.Tensor:
        return self.action_limit * torch.tanh(self.base.rsample())

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        scaled = actions / self.action_limit
        eps = max(1e-6, torch.finfo(scaled.dtype).eps)
        # 离线历史动作可能恰好落在 ±1，使用数值安全的开区间计算逆变换。
        if torch.any(scaled.abs() > 1.0 + eps):
            raise ValueError("Execute 动作超出策略范围，请检查动作归一化和裁剪配置")
        raw = torch.atanh(scaled.clamp(-1.0 + eps, 1.0 - eps))
        _, log_det = self._squash(raw)
        return self.base.log_prob(raw) - log_det


class SquashedGaussianPolicy(GaussianPolicy):
    """POR 与 SAC 共享 Execute 策略，保持原有网络参数名称。"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        action_limit: float = 1.0,
        squash_actions: bool = True,
        preserve_por_action_mean: bool = False,
    ):
        super().__init__(input_dim, output_dim, hidden_dim, hidden_layers, log_std_min, log_std_max)
        self.action_limit = action_limit
        self.squash_actions = squash_actions
        self.preserve_por_action_mean = preserve_por_action_mean

    def _distribution_mean(self, inputs: torch.Tensor) -> torch.Tensor:
        mean = super()._distribution_mean(inputs)
        if not self.preserve_por_action_mean:
            return mean
        # 仅用于迁移旧 POR 的未压缩高斯策略。
        normalized = mean / self.action_limit
        eps = max(1e-6, torch.finfo(normalized.dtype).eps)
        bounded = normalized.clamp(-1.0 + eps, 1.0 - eps)
        return torch.atanh(bounded) + (normalized - bounded)

    def forward(self, inputs: torch.Tensor) -> Independent | SquashedGaussianDistribution:
        base = super().forward(inputs)
        if self.squash_actions:
            return SquashedGaussianDistribution(base, self.action_limit)
        return base


class TwinValue(nn.Module):
    def __init__(self,state_dim: int,hidden_dim: int = 256,hidden_layers: int = 2,):
        super().__init__()

        self.value_1 = build_mlp(
            input_dim=state_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
        )

        self.value_2 = build_mlp(
            input_dim=state_dim,
            output_dim=1,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
        )

    def both(self,states: torch.Tensor,) -> tuple[torch.Tensor, torch.Tensor]:
        value_1 = self.value_1(states).squeeze(-1)
        value_2 = self.value_2(states).squeeze(-1)
        return value_1, value_2

    def forward(self,states: torch.Tensor,) -> torch.Tensor:
        value_1, value_2 = self.both(states)
        return torch.minimum(value_1,value_2,)
