from pathlib import Path

import numpy as np
import pandas as pd


def load_date_split(path: str | Path) -> dict:
    """读取已保存的日期划分，并检查重复日期和集合标签。"""
    frame = pd.read_csv(path, dtype={"month": str})
    required = {"month", "date", "split"}
    if not required.issubset(frame.columns):
        raise ValueError(f"日期划分文件缺少字段: {sorted(required - set(frame.columns))}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError(f"日期划分文件为空或包含缺失值: {path}")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.date
    if frame.duplicated(["month", "date"]).any():
        raise ValueError(f"日期划分文件包含重复日期: {path}")
    if not frame["split"].isin(["train", "validation", "test"]).all():
        raise ValueError(f"日期划分文件包含未知 split: {path}")
    return {
        month: dict(zip(group["date"], group["split"]))
        for month, group in frame.groupby("month", sort=False)
    }


def transition_is_eligible(month_split, timestamp, next_timestamp, history_steps, dt,
                           independent_validation=False) -> bool:
    """只评估同集合的状态转移，独立验证时评估历史窗口也须同集合。"""
    split = month_split[timestamp.date()]
    if month_split[next_timestamp.date()] != split:
        return False
    if independent_validation and split != "train":
        return all(
            month_split.get((timestamp - offset * dt).date()) == split
            for offset in range(1, history_steps)
        )
    return True


def evaluation_indices(reference: pd.DataFrame, split: str | None = None) -> np.ndarray:
    """返回对齐完整月度样本的有效评估索引。"""
    eligible = np.ones(len(reference), dtype=bool)
    if "evaluation_eligible" in reference:
        eligible &= reference["evaluation_eligible"].to_numpy(dtype=bool)
    if split is not None:
        eligible &= reference["split"].to_numpy() == split
    return np.flatnonzero(eligible)
