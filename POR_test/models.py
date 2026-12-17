import torch
from torch import nn
from torch.distributions import Independent, Normal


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
    ):
        super().__init__()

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

    def forward(self,inputs: torch.Tensor,) -> Independent:
        mean = self.mean_network(inputs)
        log_std = self.log_std.clamp(min=-5.0,max=2.0,)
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
