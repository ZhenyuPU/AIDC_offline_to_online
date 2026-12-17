"""Compare an RL full-test trajectory with the cached common-test PID run."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RACK_COLUMNS = [f"rack_{index:02d}" for index in range(1, 50)]


def _prepare_step_frame(frame, strategy, dt_hours):
    result = frame.copy()
    missing = [column for column in RACK_COLUMNS if column not in result.columns]
    required = {"month", "time_t", "price", "cooling_power"}
    missing_required = sorted(required.difference(result.columns))
    if missing or missing_required:
        raise ValueError(
            f"{strategy} missing columns: rack={missing}, required={missing_required}"
        )
    result["strategy"] = strategy
    result["month"] = result["month"].astype(str)
    result["time_t"] = pd.to_datetime(result["time_t"])
    result["date"] = result["time_t"].dt.normalize()
    result["cooling_energy_kwh"] = (
        result["cooling_power"].astype(float) * float(dt_hours)
    )
    result["cooling_energy_cost"] = (
        result["price"].astype(float) * result["cooling_energy_kwh"]
    )
    if result.duplicated(["month", "time_t"]).any():
        raise ValueError(f"{strategy} contains duplicate month + time_t keys")
    return result


def _aligned_complete_days(rl_frame, pid_frame, steps_per_day):
    keys = ["month", "time_t"]
    common = rl_frame[keys].merge(pid_frame[keys], on=keys, how="inner")
    common["date"] = common["time_t"].dt.normalize()
    complete_days = (
        common.groupby(["month", "date"], as_index=False)
        .size()
        .query("size == @steps_per_day")[["month", "date"]]
    )
    if complete_days.empty:
        raise RuntimeError("RL and PID have no common complete 96-step test dates")
    complete_keys = common.merge(
        complete_days, on=["month", "date"], how="inner", validate="many_to_one"
    )[keys]
    rl_aligned = (
        rl_frame.merge(complete_keys, on=keys, how="inner", validate="one_to_one")
        .sort_values(keys)
        .reset_index(drop=True)
    )
    pid_aligned = (
        pid_frame.merge(complete_keys, on=keys, how="inner", validate="one_to_one")
        .sort_values(keys)
        .reset_index(drop=True)
    )
    if not rl_aligned[keys].equals(pid_aligned[keys]):
        raise AssertionError("RL and PID keys are not identical after alignment")
    if not np.allclose(rl_aligned["price"], pid_aligned["price"], atol=1e-6, rtol=0):
        raise AssertionError("RL and PID electricity prices differ on matched steps")
    return rl_aligned, pid_aligned, complete_days


def _metrics(frame, strategy, temp_low, temp_high):
    temperature = frame[RACK_COLUMNS].to_numpy(dtype=float)
    daily_cost = frame.groupby("date")["cooling_energy_cost"].sum()
    return {
        "strategy": strategy,
        "complete_dates": int(frame["date"].nunique()),
        "time_steps": int(len(frame)),
        "rack_temperature_samples": int(temperature.size),
        "mean_rack_temperature_C": float(np.mean(temperature)),
        "rack_temperature_variance_C2": float(np.var(temperature, ddof=0)),
        "mean_spatial_variance_C2": float(
            np.mean(np.var(temperature, axis=1, ddof=0))
        ),
        "high_temperature_violation_rate_percent": float(
            np.mean(temperature > temp_high) * 100.0
        ),
        "low_temperature_violation_rate_percent": float(
            np.mean(temperature < temp_low) * 100.0
        ),
        "total_cooling_energy_kWh": float(frame["cooling_energy_kwh"].sum()),
        "total_cooling_cost_cost_unit": float(frame["cooling_energy_cost"].sum()),
        "mean_daily_cooling_cost_cost_unit_per_day": float(daily_cost.mean()),
    }


def compare_rl_with_pid(
    rl_step_df,
    algorithm_name,
    pid_csv_path,
    csv_dir,
    figure_dir,
    baseline_step_df=None,
    dt_hours=0.25,
    temp_low=18.0,
    temp_high=27.0,
    steps_per_complete_day=96,
    cost_bin_count=16,
):
    """Align RL and PID, calculate metrics, save CSVs, and draw PID plots."""
    algorithm_name = str(algorithm_name).upper()
    pid_csv_path = Path(pid_csv_path)
    csv_dir = Path(csv_dir)
    figure_dir = Path(figure_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    if not pid_csv_path.is_file():
        raise FileNotFoundError(
            f"PID common-test file not found: {pid_csv_path}. "
            "Run analysis/cost_reduction_attribution.ipynb first."
        )

    pid_raw = pd.read_csv(pid_csv_path, dtype={"month": str})
    rl = _prepare_step_frame(rl_step_df, algorithm_name, dt_hours)
    pid = _prepare_step_frame(pid_raw, "PID", dt_hours)
    rl, pid, complete_days = _aligned_complete_days(
        rl, pid, int(steps_per_complete_day)
    )

    baseline = None
    if baseline_step_df is not None:
        baseline = _prepare_step_frame(baseline_step_df, "Baseline", dt_hours)
        keys = ["month", "time_t"]
        final_keys = rl[keys].merge(baseline[keys], on=keys, how="inner")
        final_keys["date"] = final_keys["time_t"].dt.normalize()
        complete_days = (
            final_keys.groupby(["month", "date"], as_index=False)
            .size()
            .query("size == @steps_per_complete_day")[["month", "date"]]
        )
        final_keys = final_keys.merge(
            complete_days,
            on=["month", "date"],
            how="inner",
            validate="many_to_one",
        )[keys]

        def select_final_keys(frame):
            return (
                frame.merge(final_keys, on=keys, how="inner", validate="one_to_one")
                .sort_values(keys)
                .reset_index(drop=True)
            )

        rl = select_final_keys(rl)
        pid = select_final_keys(pid)
        baseline = select_final_keys(baseline)
        if not rl[keys].equals(pid[keys]) or not rl[keys].equals(baseline[keys]):
            raise AssertionError("Baseline, PID, and RL keys differ after alignment")
        if not np.allclose(rl["price"], baseline["price"], atol=1e-6, rtol=0):
            raise AssertionError("RL and Baseline prices differ on matched steps")

    metric_rows = []
    if baseline is not None:
        metric_rows.append(_metrics(baseline, "Baseline", temp_low, temp_high))
    metric_rows.extend(
        [
            _metrics(pid, "PID", temp_low, temp_high),
            _metrics(rl, algorithm_name, temp_low, temp_high),
        ]
    )
    summary = pd.DataFrame(metric_rows)
    pid_cost = float(
        summary.loc[
            summary["strategy"] == "PID",
            "total_cooling_cost_cost_unit",
        ].iloc[0]
    )
    summary["cost_reduction_vs_PID_percent"] = (
        (pid_cost - summary["total_cooling_cost_cost_unit"]) / pid_cost * 100.0
    )
    if baseline is not None:
        baseline_cost = float(
            summary.loc[
                summary["strategy"] == "Baseline",
                "total_cooling_cost_cost_unit",
            ].iloc[0]
        )
        summary["cost_reduction_vs_baseline_percent"] = (
            (baseline_cost - summary["total_cooling_cost_cost_unit"])
            / baseline_cost
            * 100.0
        )
    comparison_path = csv_dir / f"{algorithm_name.lower()}_vs_pid_overall_comparison.csv"
    summary.to_csv(comparison_path, index=False, encoding="utf-8-sig")
    complete_days.to_csv(
        csv_dir / f"{algorithm_name.lower()}_pid_common_complete_dates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pid_temperature = pid[RACK_COLUMNS].to_numpy(dtype=float).reshape(-1)
    lower_edge = np.floor(min(temp_low - 1.0, pid_temperature.min()))
    upper_edge = np.ceil(max(temp_high + 1.0, pid_temperature.max()))
    temperature_bins = np.arange(lower_edge, upper_edge + 1.0, 1.0)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.hist(
        pid_temperature,
        bins=temperature_bins,
        color="tab:orange",
        edgecolor="black",
        linewidth=0.5,
        rwidth=1.0,
        label="PID",
    )
    ax.axvline(temp_low, color="0.35", linestyle="--", label="18°C lower limit")
    ax.axvline(temp_high, color="red", linestyle="--", label="27°C upper limit")
    ax.set(
        title=f"Rack Temperature Distribution: PID\nCommon Dates with {algorithm_name}",
        xlabel="Rack inlet temperature [°C]",
        ylabel="Number of rack temperature samples",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        figure_dir / f"pid_temperature_distribution_common_with_{algorithm_name.lower()}.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.show()

    pid_daily_cost = pid.groupby("date", as_index=False)["cooling_energy_cost"].sum()
    rl_daily_cost = rl.groupby("date", as_index=False)["cooling_energy_cost"].sum()
    all_cost = np.concatenate(
        [pid_daily_cost["cooling_energy_cost"], rl_daily_cost["cooling_energy_cost"]]
    )
    cost_min = float(np.min(all_cost))
    cost_max = float(np.max(all_cost))
    if np.isclose(cost_min, cost_max):
        cost_min -= 0.5
        cost_max += 0.5
    cost_bins = np.linspace(cost_min, cost_max, max(16, int(cost_bin_count)) + 1)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.hist(
        pid_daily_cost["cooling_energy_cost"],
        bins=cost_bins,
        color="tab:orange",
        edgecolor="black",
        linewidth=0.5,
        rwidth=1.0,
        label="PID",
    )
    ax.set(
        title=f"Daily Cooling Cost Distribution: PID\nCommon Dates with {algorithm_name}",
        xlabel="Daily cooling cost [cost unit/day]",
        ylabel="Number of days",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        figure_dir / f"pid_daily_cooling_cost_distribution_common_with_{algorithm_name.lower()}.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.show()

    rl_reduction = float(
        summary.loc[
            summary["strategy"] == algorithm_name,
            "cost_reduction_vs_PID_percent",
        ].iloc[0]
    )
    print(f"Common complete test dates: {len(complete_days)}")
    print(f"Each strategy time steps: {len(rl)}")
    print(f"{algorithm_name} cost reduction vs PID: {rl_reduction:.4f}%")
    print(
        "Temperature variance uses all common dates x 49 rack samples, "
        "ddof=0, unit degC^2."
    )
    print("Saved:", comparison_path)
    return summary, rl, pid
