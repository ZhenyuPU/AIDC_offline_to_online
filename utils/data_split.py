"""Shared dataset configuration and date splitting for training and evaluation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class DataConfig:
    project_root: Path = Path(__file__).resolve().parents[1]
    months: tuple[str, ...] = ("04_21", "05_21", "06_21", "02_22", "03_22", "04_22", "09_22")
    split_seed: int = 42
    train_ratio: float = 0.70
    tariff_mode: str = "tou"
    clip_actions: bool = True
    # 优先复用已保存的日期划分；None 时按 split_mode 生成。
    date_split_path: Path | None = None
    split_mode: str = "random_days"
    # monthly 模式可自定义完整月份分组，两个集合需覆盖当前 months。
    train_months: tuple[str, ...] = ("04_21", "05_21", "06_21", "02_22", "03_22")
    test_months: tuple[str, ...] = ("04_22", "09_22")

    @property
    def price_path(self):
        return self.project_root / "Data" / "price_sequence.csv"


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


def save_date_split(date_split: dict, output_path: str | Path) -> None:
    """保存已构建的日期划分，供后续训练和评估直接复用。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"month": month, "date": day, "split": split}
        for month, dates in date_split.items()
        for day, split in dates.items()
    ]).to_csv(output_path, index=False)


def build_date_split(data_config: DataConfig, output_path: str | Path | None = None) -> dict:
    """构建统一的月度日期划分，可直接用于训练、评估和保存实验划分。

    random_days 保持原随机种子、月份顺序和日期四舍五入方式；
    chronological_days 按每月日期先后划分；monthly 按完整月份划分。
    已保存的 date_split_path 优先使用，可按原有规则从其测试日期划出验证集。
    """
    months = tuple(data_config.months)
    if not months or len(set(months)) != len(months):
        raise ValueError("months 必须非空且不重复")

    mode = data_config.split_mode
    if mode not in ("random_days", "chronological_days", "monthly"):
        raise ValueError(f"未知 split_mode: {mode}")
    rng = np.random.default_rng(data_config.split_seed)
    validation_ratio = float(getattr(data_config, "validation_ratio", None) or 0.0)
    source_path = data_config.date_split_path
    source_split = load_date_split(source_path) if source_path is not None else None
    has_saved_validation = source_split is not None and any(
        "validation" in dates.values() for dates in source_split.values()
    )
    if not 0.0 < data_config.train_ratio < 1.0:
        raise ValueError("train_ratio 必须在 (0, 1) 内")
    if not 0.0 <= validation_ratio < 1.0 - data_config.train_ratio:
        raise ValueError("validation_ratio 必须非负，且 train_ratio + validation_ratio < 1")

    train_months = set(data_config.train_months)
    test_months = set(data_config.test_months)
    if mode == "monthly" and source_split is None:
        if not train_months or not test_months:
            raise ValueError("train_months 和 test_months 必须各包含至少一个月份")
        if (len(train_months) != len(data_config.train_months)
                or len(test_months) != len(data_config.test_months)):
            raise ValueError("train_months 和 test_months 内不得包含重复月份")
        if train_months & test_months:
            raise ValueError(f"训练集与测试集月份重叠: {sorted(train_months & test_months)}")
        if train_months | test_months != set(months):
            raise ValueError("train_months 和 test_months 必须覆盖且仅包含 months 中的月份")
        if validation_ratio > 0:
            raise ValueError("monthly 模式按完整训练和测试月份划分，请设置 validation_ratio=0")

    date_split = {}
    for month in months:
        mm, yy = month.split("_")
        rack_csv = Path(data_config.project_root) / "Data" / f"processed_data_{mm}_20{yy}" / "temp_rack.csv"
        if not rack_csv.is_file():
            raise FileNotFoundError(f"找不到历史温度文件: {rack_csv}")
        raw_times = pd.read_csv(rack_csv, usecols=["timestamp"])["timestamp"]
        dates = sorted({pd.Timestamp(t).date() for t in raw_times})
        if not dates:
            raise ValueError(f"{month} 没有可划分日期")

        if source_split is not None:
            saved_month = source_split.get(month, {})
            if set(saved_month) != set(dates):
                raise ValueError(f"{month} 的日期与已保存划分文件不一致")
            if has_saved_validation or validation_ratio == 0:
                date_split[month] = saved_month.copy()
                continue
        elif mode == "monthly":
            date_split[month] = dict.fromkeys(dates, "train" if month in train_months else "test")
            continue

        if len(dates) < 2:
            raise ValueError(f"{month} 不足两个可划分日期")
        ordered_dates = [dates[i] for i in rng.permutation(len(dates))] if mode == "random_days" else dates
        if source_split is not None:
            train_dates = {day for day, split in saved_month.items() if split == "train"}
        else:
            n_train = int(np.floor(len(dates) * data_config.train_ratio + 0.5))
            train_dates = set(ordered_dates[:n_train])

        n_validation = int(np.floor(len(dates) * validation_ratio + 0.5))
        if not train_dates or len(train_dates) + n_validation >= len(dates):
            raise ValueError(f"{month} 划分后训练集或测试集为空，请调整数据比例")
        held_out_dates = [day for day in ordered_dates if day not in train_dates]
        validation_dates = set(held_out_dates[:n_validation])
        month_split = dict.fromkeys(dates, "test")
        month_split.update(dict.fromkeys(train_dates, "train"))
        month_split.update(dict.fromkeys(validation_dates, "validation"))
        date_split[month] = month_split

    labels = {split for dates in date_split.values() for split in dates.values()}
    required_splits = {"train", "test"}
    if has_saved_validation or validation_ratio > 0:
        required_splits.add("validation")
    if not required_splits.issubset(labels):
        raise ValueError(f"划分后缺少集合: {sorted(required_splits - labels)}")

    if output_path is not None:
        save_date_split(date_split, output_path)
    return date_split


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
