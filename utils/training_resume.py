"""Preserve per-step history and online replay across checkpoint-based training runs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch


_REPLAY_FIELDS = ("observations", "actions", "next_observations", "rewards", "terminals")
_HISTORY_FIELDS = ("step_history", "loss_history")


def load_resume_config(config, checkpoint_path: str | Path, project_root: Path):
    """Restore the exact experiment settings before constructing its dataset or agent."""
    checkpoint_path = Path(checkpoint_path).resolve()
    saved = json.loads((checkpoint_path.parent / "config.json").read_text())
    for key in ("env", "data", "network", "por", "sac", "td3", "ddpg", "replay", "online"):
        if key not in saved or not hasattr(config, key):
            continue
        current = getattr(config, key)
        if current is not None:
            setattr(config, key, type(current)(**saved[key]))

    config.data.project_root = project_root
    config.data.months = tuple(config.data.months)
    config.data.date_split_path = checkpoint_path.parent / "date_split.csv"
    config.online.resume_from = checkpoint_path
    config.online.critic_warmup_updates = 0
    config.online.device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("extra", {}).get("reward_scale") is not None:
        config.online.reward_scale = checkpoint["extra"]["reward_scale"]
    if hasattr(config, "observation_calibration_steps"):
        config.observation_calibration_steps = 0
    return config


def save_histories(trainer):
    """Write complete history atomically, including the records from earlier runs."""
    for name in _HISTORY_FIELDS:
        history = getattr(trainer, name)
        if not history:
            continue
        # An interrupted append may leave the last row incomplete.
        size = min(map(len, history.values()))
        target = trainer.output_dir / f"{name}.npz"
        temp = target.with_name(f".{target.name}.tmp")
        with temp.open("wb") as file:
            np.savez_compressed(file, **{k: np.asarray(v[:size]) for k, v in history.items()})
        temp.replace(target)


def save_resume_state(trainer, checkpoint_step: int, *, replay_last_step: int | None = None):
    """Save replay entries at or before the checkpoint and all available histories.

    When recovering a live run, the ring may already have overwritten some of
    the oldest transitions that existed at the requested checkpoint.
    """
    save_histories(trainer)
    buffer = trainer.online_buffer
    last_step = trainer.env_steps if replay_last_step is None else replay_last_step
    first_step = last_step - buffer.size + 1
    keep_count = max(0, min(buffer.size, checkpoint_step - first_step + 1))
    indices = (buffer._ptr - buffer.size + torch.arange(keep_count)) % buffer.capacity
    snapshot = {
        "checkpoint_step": int(checkpoint_step),
        "replay_first_step": int(first_step),
        "replay_last_step": int(first_step + keep_count - 1),
        "replay": {key: getattr(buffer, key)[indices].contiguous() for key in _REPLAY_FIELDS},
    }
    target = trainer.output_dir / "resume_state.pt"
    temp = target.with_name(f".{target.name}.tmp")
    torch.save(snapshot, temp)
    temp.replace(target)
    return keep_count


def restore_training_state(trainer):
    """Read the previous run's histories and checkpoint-aligned replay before training."""
    checkpoint_path = trainer.config.online.resume_from
    if checkpoint_path is None:
        return
    checkpoint_path = Path(checkpoint_path)
    previous = checkpoint_path.parent
    cutoff = trainer.env_steps

    for name in _HISTORY_FIELDS:
        path = previous / f"{name}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as history:
            mask = history["env_step"] <= cutoff
            for key in history.files:
                getattr(trainer, name)[key] = history[key][mask].tolist()
    if cutoff and trainer.step_history:
        steps = np.asarray(trainer.step_history["env_step"])
        if steps.size != cutoff or not np.array_equal(steps, np.arange(1, cutoff + 1)):
            raise ValueError("续训前的逐步历史不完整或存在重复步数")
    for name in ("train_history", "validation_history", "critic_warmup_history"):
        path = previous / f"{name}.csv"
        if path.is_file():
            frame = pd.read_csv(path)
            if "step" in frame:
                frame = frame[frame["step"] <= cutoff]
            rows = frame.to_dict("records")
            setattr(trainer, name, rows)
            trainer._write_csv(trainer.output_dir / path.name, rows)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    extra = checkpoint.get("extra", {})
    trainer.episode_count = int(extra.get("episode_count", 0))
    trainer.best_val_reward = float(extra.get("best_val_reward", -float("inf")))
    best = previous / "best.pt"
    if best.is_file():
        best_checkpoint = torch.load(best, map_location="cpu", weights_only=False)
        if int(best_checkpoint["step"]) <= cutoff:
            shutil.copy2(best, trainer.output_dir / "best.pt")
    state_path = previous / "resume_state.pt"
    if state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if int(state["checkpoint_step"]) == cutoff:
            buffer = trainer.online_buffer
            replay = state["replay"]
            count = min(buffer.capacity, replay["rewards"].shape[0])
            for key in _REPLAY_FIELDS:
                if count:
                    getattr(buffer, key)[:count].copy_(replay[key][-count:])
            buffer._size = count
            buffer._ptr = count % buffer.capacity

    # Carry over the unlogged part of the last interval (a checkpoint can fall
    # between two CSV log events). Per-step records retain the exact reward/cost.
    last_logged = int(trainer.train_history[-1]["step"]) if trainer.train_history else 0
    if trainer.step_history and last_logged < cutoff:
        history = trainer.step_history
        selected = np.asarray(history["env_step"]) > last_logged
        trainer._interval_reward_count = int(selected.sum())
        for attr, key in (
            ("_interval_reward_sum", "reward"),
            ("_interval_raw_reward_sum", "raw_reward"),
            ("_interval_cost_sum", "cost"),
            ("_interval_high_count", "high_violation_count"),
            ("_interval_low_count", "low_violation_count"),
        ):
            setattr(trainer, attr, float(np.asarray(history[key])[selected].sum()))
        trainer._interval_rack_count = trainer._interval_reward_count * trainer.config.env.n_rack
        if trainer.loss_history:
            updates = np.asarray(trainer.loss_history["env_step"]) > last_logged
            for key, values in trainer.loss_history.items():
                if key in ("env_step", "update_idx"):
                    continue
                values = np.asarray(values, dtype=float)[updates]
                values = values[np.isfinite(values)]
                if values.size:
                    trainer._update_sums[key] = float(values.sum())
                    trainer._update_counts[key] = int(values.size)

    save_histories(trainer)
    print(
        f"Resumed step {cutoff:,}; recovered {len(trainer.step_history.get('env_step', [])):,} "
        f"step records and {trainer.online_buffer.size:,} online transitions.",
        flush=True,
    )
