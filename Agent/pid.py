"""Reusable price-aware PID controller used by analysis notebooks."""

from dataclasses import dataclass

import numpy as np


def physical_to_normalized(value, low, high):
    """Map a physical control value to the environment action range [-1, 1]."""
    value = np.asarray(value, dtype=np.float32)
    normalized = 2.0 * (value - low) / (high - low) - 1.0
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


@dataclass
class DynamicPricePIDConfig:
    """Parameters copied from the existing dynamic price-aware PID notebook."""

    price_low: float = 0.2
    price_high: float = 0.8
    price_filter_alpha: float = 0.7
    future_price_steps: int = 8
    future_rise_scale: float = 0.4

    temp_base: float = 22.5
    delta_temp_precool: float = 0.0
    delta_temp_relax: float = 1.0
    temp_ref_min: float = 24.0
    temp_ref_max: float = 24.0
    temp_ref_rate_limit: float = 0.15

    price_relax_full_below: float = 25.6
    price_relax_off_above: float = 26.2
    precool_full_above: float = 20.0
    precool_off_below: float = 18.5

    t95_guard: float = 25.0
    tmax_guard: float = 26.0
    tmin_guard: float = 18.5
    w_mean: float = 1.0
    w_t95: float = 3.0
    w_tmax: float = 4.0
    w_tmin: float = 5.0

    kp: float = 1.0
    ki: float = 0.002
    kd: float = 0.0
    dt_hours: float = 0.25
    integral_leak: float = 0.99
    integral_limit: float = 10.0
    z_limit: float = 4.0

    safety_start: float = 26.8
    safety_gain: float = 8.0
    emergency_temperature: float = 26.4
    emergency_rate_multiplier: float = 3.0

    fan_base: float = 60.0
    supply_air_temp_base: float = 19.7
    water_flow_base: float = 86.0
    supply_water_temp_base: float = 17.7

    k_fan: float = 4.0
    k_air: float = 0.5
    k_water: float = 4.0
    k_water_temp: float = 0.4

    fan_rate_limit: float = 2.0
    air_temp_rate_limit: float = 0.15
    water_flow_rate_limit: float = 2.0
    water_temp_rate_limit: float = 0.10


class DynamicTargetPriceAwarePID:
    """Dynamic target-temperature price-aware PID controller."""

    def __init__(self, pid_cfg, env_cfg):
        self.p = pid_cfg
        self.env_cfg = env_cfg
        self.n_crac = env_cfg.n_crac
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.previous_error = 0.0
        self.first_step = True
        self.filtered_price = None
        self.previous_temp_ref = self.p.temp_base
        self.previous_fan = np.full(
            self.n_crac, self.p.fan_base, dtype=np.float32
        )
        self.previous_supply_air = np.full(
            self.n_crac, self.p.supply_air_temp_base, dtype=np.float32
        )
        self.previous_water_flow = np.array(
            [self.p.water_flow_base], dtype=np.float32
        )
        self.previous_supply_water = np.array(
            [self.p.supply_water_temp_base], dtype=np.float32
        )

    def _normalize_price(self, price):
        denominator = self.p.price_high - self.p.price_low
        if denominator <= 0:
            raise ValueError("price_high must be greater than price_low")
        return np.clip(
            (np.asarray(price, dtype=np.float32) - self.p.price_low)
            / denominator,
            0.0,
            1.0,
        )

    @staticmethod
    def _rate_limit(target, previous, maximum_change):
        target = np.asarray(target, dtype=np.float32)
        previous = np.asarray(previous, dtype=np.float32)
        return np.clip(
            target,
            previous - maximum_change,
            previous + maximum_change,
        )

    def act(self, rack_temperatures, price, future_prices=None):
        rack_temperatures = np.asarray(
            rack_temperatures, dtype=np.float32
        ).reshape(-1)

        t_mean = float(np.mean(rack_temperatures))
        t_95 = float(np.percentile(rack_temperatures, 95))
        t_max = float(np.max(rack_temperatures))
        t_min = float(np.min(rack_temperatures))

        raw_price = float(self._normalize_price(price))
        if self.filtered_price is None:
            self.filtered_price = raw_price
        else:
            alpha = self.p.price_filter_alpha
            self.filtered_price = (
                alpha * self.filtered_price + (1.0 - alpha) * raw_price
            )
        normalized_price = float(self.filtered_price)

        if future_prices is None or len(future_prices) == 0:
            future_price_mean = normalized_price
            future_price_signal = 0.0
        else:
            future_normalized = self._normalize_price(future_prices)
            future_price_mean = float(np.mean(future_normalized))
            future_price_signal = float(
                np.clip(
                    (future_price_mean - normalized_price)
                    / self.p.future_rise_scale,
                    0.0,
                    1.0,
                )
            )

        hot_gate = float(
            np.clip(
                (self.p.price_relax_off_above - t_max)
                / (
                    self.p.price_relax_off_above
                    - self.p.price_relax_full_below
                ),
                0.0,
                1.0,
            )
        )
        cold_gate = float(
            np.clip(
                (t_min - self.p.precool_off_below)
                / (self.p.precool_full_above - self.p.precool_off_below),
                0.0,
                1.0,
            )
        )

        precool_signal = (
            (1.0 - normalized_price) * future_price_signal * cold_gate
        )
        relaxation_signal = normalized_price * hot_gate
        raw_temp_ref = (
            self.p.temp_base
            - self.p.delta_temp_precool * precool_signal
            + self.p.delta_temp_relax * relaxation_signal
        )
        clipped_temp_ref = float(
            np.clip(
                raw_temp_ref, self.p.temp_ref_min, self.p.temp_ref_max
            )
        )
        temp_ref = float(
            np.clip(
                clipped_temp_ref,
                self.previous_temp_ref - self.p.temp_ref_rate_limit,
                self.previous_temp_ref + self.p.temp_ref_rate_limit,
            )
        )
        self.previous_temp_ref = temp_ref

        error_mean = t_mean - temp_ref
        error_t95 = max(t_95 - self.p.t95_guard, 0.0)
        error_tmax = max(t_max - self.p.tmax_guard, 0.0)
        error_tmin = max(self.p.tmin_guard - t_min, 0.0)
        error = (
            self.p.w_mean * error_mean
            + self.p.w_t95 * error_t95
            + self.p.w_tmax * error_tmax
            - self.p.w_tmin * error_tmin
        )

        candidate_integral = float(
            np.clip(
                self.p.integral_leak * self.integral
                + error * self.p.dt_hours,
                -self.p.integral_limit,
                self.p.integral_limit,
            )
        )
        derivative = (
            0.0
            if self.first_step
            else (error - self.previous_error) / self.p.dt_hours
        )
        z_pid_raw = (
            self.p.kp * error
            + self.p.ki * candidate_integral
            + self.p.kd * derivative
        )
        hotspot_excess = max(t_max - self.p.safety_start, 0.0)
        z_safety = self.p.safety_gain * hotspot_excess
        z_raw = z_pid_raw + z_safety
        z = float(np.clip(z_raw, -self.p.z_limit, self.p.z_limit))

        saturated_high = z_raw > self.p.z_limit and error > 0
        saturated_low = z_raw < -self.p.z_limit and error < 0
        if not (saturated_high or saturated_low):
            self.integral = candidate_integral
        self.previous_error = float(error)
        self.first_step = False

        target_fan = np.full(
            self.n_crac,
            self.p.fan_base + self.p.k_fan * z,
            dtype=np.float32,
        )
        target_supply_air = np.full(
            self.n_crac,
            self.p.supply_air_temp_base - self.p.k_air * z,
            dtype=np.float32,
        )
        target_water_flow = np.array(
            [self.p.water_flow_base + self.p.k_water * z],
            dtype=np.float32,
        )
        target_supply_water = np.array(
            [self.p.supply_water_temp_base - self.p.k_water_temp * z],
            dtype=np.float32,
        )

        multiplier = (
            self.p.emergency_rate_multiplier
            if t_max >= self.p.emergency_temperature
            else 1.0
        )
        fan = self._rate_limit(
            target_fan,
            self.previous_fan,
            self.p.fan_rate_limit * multiplier,
        )
        supply_air = self._rate_limit(
            target_supply_air,
            self.previous_supply_air,
            self.p.air_temp_rate_limit * multiplier,
        )
        water_flow = self._rate_limit(
            target_water_flow,
            self.previous_water_flow,
            self.p.water_flow_rate_limit * multiplier,
        )
        supply_water = self._rate_limit(
            target_supply_water,
            self.previous_supply_water,
            self.p.water_temp_rate_limit * multiplier,
        )

        fan = np.clip(
            fan, self.env_cfg.fan_speed_min, self.env_cfg.fan_speed_max
        )
        supply_air = np.clip(
            supply_air,
            self.env_cfg.sup_air_temp_min,
            self.env_cfg.sup_air_temp_max,
        )
        water_flow = np.clip(
            water_flow,
            self.env_cfg.wat_speed_min,
            self.env_cfg.wat_speed_max,
        )
        supply_water = np.clip(
            supply_water,
            self.env_cfg.sup_wat_temp_min,
            self.env_cfg.sup_wat_temp_max,
        )

        self.previous_fan = fan.copy()
        self.previous_supply_air = supply_air.copy()
        self.previous_water_flow = water_flow.copy()
        self.previous_supply_water = supply_water.copy()

        normalized_action = np.concatenate(
            [
                physical_to_normalized(
                    fan,
                    self.env_cfg.fan_speed_min,
                    self.env_cfg.fan_speed_max,
                ),
                physical_to_normalized(
                    supply_air,
                    self.env_cfg.sup_air_temp_min,
                    self.env_cfg.sup_air_temp_max,
                ),
                physical_to_normalized(
                    water_flow,
                    self.env_cfg.wat_speed_min,
                    self.env_cfg.wat_speed_max,
                ),
                physical_to_normalized(
                    supply_water,
                    self.env_cfg.sup_wat_temp_min,
                    self.env_cfg.sup_wat_temp_max,
                ),
            ]
        ).astype(np.float32)

        diagnostics = {
            "T_mean_before": t_mean,
            "T_95_before": t_95,
            "T_max_before": t_max,
            "T_min_before": t_min,
            "price_normalized": normalized_price,
            "future_price_mean": future_price_mean,
            "future_price_signal": future_price_signal,
            "hot_gate": hot_gate,
            "cold_gate": cold_gate,
            "precool_signal": float(precool_signal),
            "relaxation_signal": float(relaxation_signal),
            "T_ref_raw": float(raw_temp_ref),
            "T_ref": temp_ref,
            "error_mean": float(error_mean),
            "error_t95": float(error_t95),
            "error_tmax": float(error_tmax),
            "error_tmin": float(error_tmin),
            "error": float(error),
            "integral": float(self.integral),
            "derivative": float(derivative),
            "z_pid_raw": float(z_pid_raw),
            "z_safety": float(z_safety),
            "z_raw": float(z_raw),
            "z": z,
            "fan_speed": float(np.mean(fan)),
            "supply_air_temp": float(np.mean(supply_air)),
            "water_flow": float(water_flow[0]),
            "supply_water_temp": float(supply_water[0]),
        }
        return normalized_action, diagnostics


def get_future_prices_from_env(env, current_time, future_steps):
    """Read the known exogenous electricity prices after current_time."""
    current_time = np.datetime64(current_time)
    price_index = env.price.index.values.astype("datetime64[ns]")
    start = int(np.searchsorted(price_index, current_time, side="right"))
    end = min(start + int(future_steps), len(env.price))
    return env.price.iloc[start:end].to_numpy(dtype=np.float32)
