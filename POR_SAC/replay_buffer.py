from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from POR_test.dataset import OfflineTransitionDataset


_BATCH_KEYS = (
    "observations",
    "actions",
    "next_observations",
    "rewards",
    "terminals",
)


def _as_float_tensor(value: Any) -> torch.Tensor:
    """将标量 / numpy / tensor 转为 CPU float32 tensor，并断开梯度。"""
    if torch.is_tensor(value):
        tensor = value.detach()
    else:
        tensor = torch.as_tensor(np.asarray(value))

    return tensor.to(device="cpu", dtype=torch.float32)


def _as_scalar_bool(value: Any) -> bool:
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(
                f"期望标量 bool，收到 shape={tuple(value.shape)}"
            )
        return bool(value.detach().cpu().item())

    array = np.asarray(value)

    if array.size != 1:
        raise ValueError(
            f"期望标量 bool，收到 shape={array.shape}"
        )

    return bool(array.reshape(-1)[0])

class OnlineReplayBuffer:
    """循环覆盖式在线经验池。

    存储单个环境 transition。所有数据保存在 CPU float32 tensor 中，
    与 OfflineTransitionDataset 的采样结果格式保持一致。

    注意：
        - 只保存 `terminated`，不把 `truncated` 写入 terminals。
        - SAC bootstrap 时只应对真正终止的 transition 置零；
          truncated（时间上限 / 数据段结束）仍可 bootstrap。
    """

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        recent_ratio: float = 0.0,
        recent_window: int = 2048,
    ) -> None:
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)

        if self.capacity <= 0:
            raise ValueError("capacity 必须大于 0")
        if self.state_dim <= 0:
            raise ValueError("state_dim 必须大于 0")
        if self.action_dim <= 0:
            raise ValueError("action_dim 必须大于 0")
        if not 0.0 <= recent_ratio <= 1.0:
            raise ValueError("recent_ratio 必须在 [0, 1] 内")
        if not isinstance(recent_window, int) or recent_window <= 0:
            raise ValueError("recent_window 必须为正整数")
        if recent_ratio > 0 and recent_window > self.capacity:
            raise ValueError("启用近期采样时，recent_window 不能超过 capacity")

        self.recent_ratio = float(recent_ratio)
        self.recent_window = recent_window
        self.last_recent_fraction = float("nan")

        self.observations = torch.empty(
            (self.capacity, self.state_dim),
            dtype=torch.float32,
        )
        self.actions = torch.empty(
            (self.capacity, self.action_dim),
            dtype=torch.float32,
        )
        self.next_observations = torch.empty(
            (self.capacity, self.state_dim),
            dtype=torch.float32,
        )
        self.rewards = torch.empty(
            self.capacity,
            dtype=torch.float32,
        )
        self.terminals = torch.empty(
            self.capacity,
            dtype=torch.float32,
        )

        self._ptr = 0
        self._size = 0

    @property
    def size(self) -> int:
        return self._size

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        observation: torch.Tensor | np.ndarray,
        action: torch.Tensor | np.ndarray,
        reward: float | torch.Tensor,
        next_observation: torch.Tensor | np.ndarray,
        terminated: bool | torch.Tensor,
        truncated: bool | torch.Tensor = False,
    ) -> None:
        """添加一条在线 transition。

        Args:
            observation: shape (state_dim,)
            action: shape (action_dim,)
            reward: 标量，传入前应已按 reward_scale 缩放
            next_observation: shape (state_dim,)
            terminated: 环境真实终止标志
            truncated: 仅接收用于接口完整性，不写入 terminals
        """
        obs = _as_float_tensor(observation).reshape(-1)
        act = _as_float_tensor(action).reshape(-1)
        next_obs = _as_float_tensor(next_observation).reshape(-1)
        rew = _as_float_tensor(reward).reshape(-1)

        if obs.numel() != self.state_dim:
            raise ValueError(
                "observation 维度错误: "
                f"expected {self.state_dim}, got {obs.numel()}"
            )

        if act.numel() != self.action_dim:
            raise ValueError(
                "action 维度错误: "
                f"expected {self.action_dim}, got {act.numel()}"
            )

        if next_obs.numel() != self.state_dim:
            raise ValueError(
                "next_observation 维度错误: "
                f"expected {self.state_dim}, got {next_obs.numel()}"
            )

        if rew.numel() != 1:
            raise ValueError("reward 必须是标量")

        # truncated 不参与 terminals 计算，仅校验格式
        _as_scalar_bool(truncated)

        index = self._ptr

        self.observations[index].copy_(obs)
        self.actions[index].copy_(act)
        self.next_observations[index].copy_(next_obs)
        self.rewards[index] = rew.item()
        self.terminals[index] = float(_as_scalar_bool(terminated))

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
    ) -> dict[str, torch.Tensor]:
        """随机采样一个 batch，可按写入时间分层采样。

        启用 recent_ratio 时，近期组与更早的在线经验组独立有放回采样。
        经验不足一个近期窗口时，从全部已有经验采样。
        """
        batch_size = int(batch_size)

        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")

        if self._size == 0:
            raise RuntimeError("OnlineReplayBuffer 为空，无法采样")

        if self.recent_ratio == 0.0:
            indices = torch.randint(0, self._size, (batch_size,))
            self.last_recent_fraction = float("nan")
        else:
            # 逻辑索引 0 对应最早经验，size-1 对应最近经验。
            # 满池后 _ptr 指向最早经验，未满时最早经验仍在索引 0。
            recent_size = min(self.recent_window, self._size)
            historical_size = self._size - recent_size
            n_recent = round(batch_size * self.recent_ratio) if historical_size else batch_size
            n_historical = batch_size - n_recent
            recent_indices = torch.randint(historical_size, self._size, (n_recent,))
            if n_historical:
                historical_indices = torch.randint(0, historical_size, (n_historical,))
                logical_indices = torch.cat((recent_indices, historical_indices))
                logical_indices = logical_indices[torch.randperm(batch_size)]
            else:
                logical_indices = recent_indices
            indices = (self._ptr - self._size + logical_indices) % self.capacity
            self.last_recent_fraction = n_recent / batch_size

        return {
            "observations": self.observations[indices],
            "actions": self.actions[indices],
            "next_observations": self.next_observations[indices],
            "rewards": self.rewards[indices],
            "terminals": self.terminals[indices],
        }

    def clear(self) -> None:
        self._ptr = 0
        self._size = 0
        self.last_recent_fraction = float("nan")



class MixedReplayBuffer:
    """离线数据集与在线经验池的混合采样器。

    每次返回的 batch 中：
        - offline 样本数约为 round(batch_size * offline_ratio)
        - online 样本数为其余部分

    注意：
        OfflineTransitionDataset 中的 rewards 应该已经与在线奖励使用
        同一个 reward_scale 完成缩放。
    """

    def __init__(
        self,
        offline_dataset: OfflineTransitionDataset | None,
        online_buffer: OnlineReplayBuffer,
        offline_ratio: float,
    ) -> None:
        if not 0.0 <= float(offline_ratio) <= 1.0:
            raise ValueError("offline_ratio 必须在 [0, 1] 内")

        if online_buffer is None:
            raise ValueError("online_buffer 不能为空")

        self.offline_dataset = offline_dataset
        self.online_buffer = online_buffer
        self.offline_ratio = float(offline_ratio)
        self.last_offline_fraction = 0.0
        self.last_recent_online_fraction = float("nan")

        self._offline_data: dict[str, torch.Tensor] | None = None
        self._offline_size = 0

        if offline_dataset is not None:
            self._offline_data, self._offline_size = (
                self._prepare_offline_data(offline_dataset)
            )

        if self.offline_ratio > 0.0:
            if self._offline_data is None or self._offline_size == 0:
                raise ValueError(
                    "offline_ratio > 0，但离线数据集为空"
                )

    @staticmethod
    def _prepare_offline_data(
        dataset: OfflineTransitionDataset,
    ) -> tuple[dict[str, torch.Tensor], int]:
        data = getattr(dataset, "data", None)

        if not isinstance(data, Mapping):
            raise TypeError(
                "offline_dataset 需要提供 .data 字典，"
                "请传入 POR_test.dataset.OfflineTransitionDataset"
            )

        missing = [key for key in _BATCH_KEYS if key not in data]
        if missing:
            raise KeyError(f"离线数据集缺少字段: {missing}")

        prepared: dict[str, torch.Tensor] = {}

        for key in _BATCH_KEYS:
            tensor = _as_float_tensor(data[key])

            if key in ("rewards", "terminals"):
                tensor = tensor.reshape(-1)

            prepared[key] = tensor

        size = prepared["observations"].shape[0]

        for key, tensor in prepared.items():
            if tensor.shape[0] != size:
                raise ValueError(
                    f"离线数据集字段 {key!r} 长度不一致: "
                    f"{tensor.shape[0]} vs {size}"
                )

        return prepared, size

    def _sample_offline(
        self,
        batch_size: int,
    ) -> dict[str, torch.Tensor]:
        if self._offline_data is None or self._offline_size == 0:
            raise RuntimeError("离线数据集为空，无法采样")

        indices = torch.randint(
            low=0,
            high=self._offline_size,
            size=(batch_size,),
        )

        return {
            key: self._offline_data[key][indices]
            for key in _BATCH_KEYS
        }

    def sample(
        self,
        batch_size: int,
    ) -> dict[str, torch.Tensor]:
        batch_size = int(batch_size)

        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")

        n_offline = int(round(batch_size * self.offline_ratio))

        # 避免浮点取整后出现 n_offline > batch_size
        n_offline = max(0, min(batch_size, n_offline))
        n_online = batch_size - n_offline
        self.last_offline_fraction = n_offline / batch_size
        self.last_recent_online_fraction = float("nan")

        parts: list[dict[str, torch.Tensor]] = []

        if n_offline > 0:
            parts.append(self._sample_offline(n_offline))

        if n_online > 0:
            if self.online_buffer.size == 0:
                raise RuntimeError(
                    "需要采样在线经验，但 OnlineReplayBuffer 为空"
                )
            parts.append(self.online_buffer.sample(n_online))
            self.last_recent_online_fraction = self.online_buffer.last_recent_fraction

        if len(parts) == 1:
            batch = {
                key: parts[0][key].clone()
                for key in _BATCH_KEYS
            }
        else:
            batch = {
                key: torch.cat(
                    [part[key] for part in parts],
                    dim=0,
                )
                for key in _BATCH_KEYS
            }

        # 打乱离线 / 在线样本顺序
        permutation = torch.randperm(batch_size)
        batch = {
            key: value[permutation]
            for key, value in batch.items()
        }

        # 统一标量字段形状
        batch["rewards"] = batch["rewards"].reshape(-1)
        batch["terminals"] = batch["terminals"].reshape(-1)

        return batch

    def __len__(self) -> int:
        return self.online_buffer.size
