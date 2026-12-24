"""Generate and load shared historical and simulated cooling baselines."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Env.cfg import EnvConfig
from POR_SAC.environment import DatasetBundle, build_dataset_bundle
from POR_test.dataset import ActionBuilder, PriceProvider, RewardBuilder, to_numpy
from POR_test.replay import HistoryEnvironment, make_environment, make_row, replay, report
from utils.data_split import DataConfig, load_date_split, save_date_split


def build_baseline_reference(data_config: DataConfig, env_cfg: EnvConfig, bundle: DatasetBundle) -> pd.DataFrame:
    """保留完整月度索引和实测动作，即使某个转移不参与评估。"""
    prices = PriceProvider(data_config.price_path)
    actions = ActionBuilder(env_cfg, data_config.clip_actions)
    rewards = RewardBuilder(env_cfg, prices, data_config.tariff_mode)
    rows = []

    for month, dataset in bundle.monthly_datasets.items():
        month_split = bundle.date_split[month]
        eligible = np.zeros(len(dataset) - 1, dtype=bool)
        for split_segments in bundle.segments.values():
            for start, end in split_segments[month]:
                eligible[start:end + 1] = True

        for i in range(len(dataset) - 1):
            sample = dataset[i]
            timestamp = pd.Timestamp(sample["timestamp"])
            physical = actions.get_physical_action(sample)
            previous = actions.get_previous_physical_action(sample)
            rack_temp = to_numpy(sample["temp_rack_fut"])[0].reshape(-1)
            reward, info = rewards.build(sample, rack_temp, physical, previous)
            row = make_row(env_cfg, month, timestamp, reward, info["energy_cost"], rack_temp)
            row.update(info)
            row.update(
                time_next=pd.Timestamp(dataset[i + 1]["timestamp"]),
                split=month_split[timestamp.date()],
                evaluation_eligible=bool(eligible[i]),
                physical=physical,
                smooth=info["action_smooth_penalty"],
                price=prices.get_price(timestamp, data_config.tariff_mode, env_cfg.flat_price),
                crac_power=rewards.scalar_from_sample(sample, "crac_power"),
                cdu_power=rewards.scalar_from_sample(sample, "cdu_power"),
                chiller_power=rewards.scalar_from_sample(sample, "chiller_power_measured"),
                rack_power=float(to_numpy(sample["power_rack_fut"])[0].sum()),
                T_r_min=float(rack_temp.min()),
                T_r_max=float(rack_temp.max()),
                T_r_mean=float(rack_temp.mean()),
                T_r_avg=float(rack_temp.mean()),
                high_violation_count=row["high_count"],
                low_violation_count=row["low_count"],
            )
            row["total_power"] = row["rack_power"] + row["cooling_power"]
            row.update({f"T_r_{j}": float(value) for j, value in enumerate(rack_temp)})
            row.update({f"physical_action_{j}": float(value) for j, value in enumerate(physical)})
            action = actions.normalize_action(physical)
            row.update({f"action_{j}": float(value) for j, value in enumerate(action)})
            rows.append(row)

    return pd.DataFrame(rows)


def _baseline_env_config(env_cfg: EnvConfig) -> dict:
    # The historical replay and reward depend on physical parameters, not
    # the observation standardization or the configured training episode length.
    config = asdict(env_cfg)
    config.pop("obs_stats")
    config.pop("max_episode_steps")
    return config


def generate_baselines(
    data_config: DataConfig, env_cfg: EnvConfig, output_dir: str | Path,
    bundle: DatasetBundle | None = None,
) -> pd.DataFrame:
    """计算并保存实测、单步仿真、连续仿真三种 Baseline。"""
    if data_config.tariff_mode != env_cfg.tariff_mode:
        raise ValueError("Baseline 的数据电价模式与环境配置不一致")
    if bundle is None:
        bundle = build_dataset_bundle(data_config, env_cfg)
    reference = build_baseline_reference(data_config, env_cfg, bundle)

    frames = {"Baseline-Real": reference}
    env = make_environment(HistoryEnvironment, env_cfg, bundle.monthly_datasets)
    env.max_episode_steps = max(len(dataset) - 1 for dataset in bundle.monthly_datasets.values())
    try:
        for mode in ("Baseline-OneStep", "Baseline-Rollout"):
            print(f"Evaluating {mode}", flush=True)
            frames[mode] = replay(env, bundle.monthly_datasets, reference, mode)
    finally:
        env.close()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_date_split(bundle.date_split, output_dir / "date_split.csv")
    records = []
    for mode, frame in frames.items():
        frame.drop(columns=["physical"], errors="ignore").to_csv(
            output_dir / f"{mode}_trajectory.csv", index=False
        )
        records.extend(report(frame, env_cfg, mode, 0, output_dir, splits=tuple(bundle.segments)))
    summary = pd.DataFrame(records)
    summary.to_csv(output_dir / "baselines.csv", index=False)
    metadata = {"data": asdict(data_config), "env": _baseline_env_config(env_cfg)}
    (output_dir / "baseline_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return summary


def load_baseline_results(
    output_dir: str | Path, bundle: DatasetBundle, env_cfg: EnvConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取实测参考轨迹与 Baseline 汇总，并核对环境配置和公共划分。"""
    output_dir = Path(output_dir)
    config_path = output_dir / "baseline_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Baseline 尚未生成，请先运行 analysis/build_baseline.ipynb: {output_dir}")
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    if metadata["env"] != _baseline_env_config(env_cfg):
        raise ValueError(f"Baseline 环境配置不一致，请重新生成: {output_dir}")
    if load_date_split(output_dir / "date_split.csv") != bundle.date_split:
        raise ValueError(f"Baseline 日期划分与当前实验不一致，请重新生成: {output_dir}")

    reference = pd.read_csv(
        output_dir / "Baseline-Real_trajectory.csv",
        dtype={"month": str, "evaluation_eligible": bool},
        parse_dates=["timestamp", "time_next", "date"],
    ).copy()
    reference["date"] = reference["date"].dt.date
    action_columns = [f"physical_action_{i}" for i in range(env_cfg.action_dim)]
    reference["physical"] = list(reference[action_columns].to_numpy(dtype=np.float32))
    if reference.duplicated(["month", "timestamp"]).any():
        raise ValueError("Baseline 包含重复的时间步")
    if set(reference["month"]) != set(bundle.monthly_datasets):
        raise ValueError("Baseline 月份与当前数据不一致")

    for month, dataset in bundle.monthly_datasets.items():
        month_ref = reference[reference["month"] == month].reset_index(drop=True)
        expected_times = pd.DatetimeIndex([dataset[i]["timestamp"] for i in range(len(dataset) - 1)])
        expected_eligible = np.zeros(len(dataset) - 1, dtype=bool)
        for split_segments in bundle.segments.values():
            for start, end in split_segments[month]:
                expected_eligible[start:end + 1] = True
        expected_splits = [bundle.date_split[month][time.date()] for time in expected_times]
        if (not pd.DatetimeIndex(month_ref["timestamp"]).equals(expected_times)
                or not np.array_equal(month_ref["evaluation_eligible"], expected_eligible)
                or month_ref["split"].tolist() != expected_splits):
            raise ValueError(f"{month} 的 Baseline 轨迹与当前数据不一致，请重新生成")

    summary = pd.read_csv(output_dir / "baselines.csv")
    return reference, summary
