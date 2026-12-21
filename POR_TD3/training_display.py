"""Notebook 与终端共用的训练进度和累积指标表格。"""

from __future__ import annotations

import html
import math
import sys
import time

import pandas as pd


TRAIN_COLUMNS = (
    ("step", "Step", 0),
    ("offline_ratio", "Offline ratio", 4),
    ("mean_daily_reward", "Daily reward", 3),
    ("mean_critic_loss", "Critic loss", 4),
    ("mean_actor_loss", "Actor loss", 4),
    ("mean_actor_q_mean", "Actor Q", 3),
    ("mean_daily_cooling_cost", "Daily cost", 3),
    ("mean_daily_high_violation_count", "High events/day", 2),
    ("mean_daily_low_violation_count", "Low events/day", 2),
    ("high_violation_pct", "High (%)", 2),
    ("low_violation_pct", "Low (%)", 2),
)
WARMUP_COLUMNS = (
    ("warmup_update", "Update", 0),
    ("mean_critic_loss", "Critic loss", 4),
    ("mean_q1_mean", "Q1", 3),
    ("mean_q2_mean", "Q2", 3),
)
VALIDATION_COLUMNS = (
    ("step", "Step", 0),
    ("split", "Split", None),
    ("val_mean_daily_reward", "Daily reward", 3),
    ("val_mean_daily_cooling_cost", "Daily cost", 3),
    ("val_mean_daily_high_violation_count", "High events/day", 2),
    ("val_mean_daily_low_violation_count", "Low events/day", 2),
    ("val_high_violation_pct", "High (%)", 2),
    ("val_low_violation_pct", "Low (%)", 2),
)
TEST_COLUMNS = (
    ("step", "Step", 0),
    ("checkpoint", "Checkpoint", None),
    ("mean_daily_reward", "Daily reward", 3),
    ("mean_daily_cooling_cost", "Daily cost", 3),
    ("mean_daily_cooling_energy_kwh", "Daily energy (kWh)", 3),
    ("mean_daily_high_violation_count", "High events/day", 2),
    ("mean_daily_low_violation_count", "Low events/day", 2),
    ("high_violation_pct", "High (%)", 2),
    ("low_violation_pct", "Low (%)", 2),
)
TABLES = {
    "warmup": ("Critic Warm-up", WARMUP_COLUMNS),
    "training": ("Online Training", TRAIN_COLUMNS),
    "validation": ("Closed-loop Validation", VALIDATION_COLUMNS),
    "test": ("Final Test Results", TEST_COLUMNS),
}


def _format(value, precision):
    if value is None:
        return "—"
    if precision is None:
        return str(value)
    return f"{value:.{precision}f}" if math.isfinite(value) else "—"


class TrainingDisplay:
    """Notebook 原位更新；交互式终端使用 Rich 动态表格。"""

    def __init__(self):
        try:
            from IPython import get_ipython

            self.notebook = getattr(get_ipython(), "kernel", None) is not None
        except ImportError:
            self.notebook = False
        self.handles = {}
        self.histories = {}
        self.live = None
        self.console = None
        self.phase = "Preparing"
        self.total = 1
        self.current = self.initial = 0
        self.started = time.monotonic()
        self.last_refresh = 0.0
        self.metrics = {}
        self.activity = ""

    def __enter__(self):
        if not self.notebook and sys.stdout.isatty():
            try:
                from rich.console import Console
                from rich.live import Live

                self.console = Console()
                self.live = Live(console=self.console, auto_refresh=False, transient=True)
                self.live.start()
            except ImportError:
                pass
        return self

    def __exit__(self, *exc):
        if exc[0] is not None:
            self.activity = "Training interrupted" if issubclass(exc[0], KeyboardInterrupt) else "Training failed"
            self._refresh()
        if self.live is not None:
            self.live.stop()
            self.console.print(self._terminal_view(full=True))

    def start(self, phase: str, total: int, initial: int = 0):
        self.phase = phase
        self.total = max(total, 1)
        self.current = self.initial = initial
        self.started = time.monotonic()
        self.metrics = {}
        self.activity = ""
        self._refresh()
        if not self.notebook and self.live is None:
            print(self._plain_progress(), flush=True)

    def update(self, current: int, metrics: dict, force: bool = False):
        self.current = current
        self.metrics = metrics
        if force or time.monotonic() - self.last_refresh >= 0.5:
            self._refresh()

    def set_activity(self, activity: str, force: bool = True):
        self.activity = activity
        if force or time.monotonic() - self.last_refresh >= 0.5:
            self._refresh()
        if force and activity and not self.notebook and self.live is None:
            print(f"{self._plain_progress()} | {activity}", flush=True)

    def table(self, name: str, history: list[dict]):
        self.histories[name] = history
        if self.notebook:
            title, columns = TABLES[name]
            frame = pd.DataFrame([
                {label: _format(row.get(key), precision) for key, label, precision in columns}
                for row in history
            ])
            self._display(name, f"<h4>{title}</h4>" + frame.style.hide(axis="index").to_html())
        elif self.live is not None:
            self._refresh()
        else:
            title, columns = TABLES[name]
            frame = pd.DataFrame([{
                label: _format(history[-1].get(key), precision)
                for key, label, precision in columns
            }])
            print(f"{title} | {self._plain_progress()}", flush=True)
            print(frame.to_string(index=False), flush=True)

    def _status(self) -> str:
        elapsed = time.monotonic() - self.started
        completed = self.current - self.initial
        speed = completed / max(elapsed, 1e-9)
        remaining = (self.total - self.current) / speed if speed > 0 else None
        eta = f"{remaining / 60:.1f} min" if remaining is not None else "—"
        return (
            f"{self.phase} {100 * self.current / self.total:.1f}% | "
            f"{self.current:,}/{self.total:,} | {elapsed / 60:.1f} min | "
            f"{speed:.2f} step/s | ETA {eta}"
        )

    def _metric_groups(self):
        def value(key, precision):
            return _format(self.metrics.get(key), precision)

        def violation(kind):
            count = self.metrics.get(f"mean_daily_{kind}_violation_count")
            rate = self.metrics.get(f"{kind}_violation_pct")
            if count is None or rate is None or not (math.isfinite(count) and math.isfinite(rate)):
                return "—", ""
            return f"{count:.2f}/day · {rate:.2f}%", "warning" if rate > 0 else "ok"

        high, high_status = violation("high")
        low, low_status = violation("low")
        return (
            ("Operating performance", (
                ("Daily reward", value("mean_daily_reward", 3), ""),
                ("Daily cooling cost", value("mean_daily_cooling_cost", 3), ""),
            )),
            ("Temperature violations", (
                ("High temperature", high, high_status),
                ("Low temperature", low, low_status),
            )),
            ("TD3 optimizer", (
                ("Critic loss", value("mean_critic_loss", 4), ""),
                ("Actor loss", value("mean_actor_loss", 4), ""),
                ("Actor Q", value("mean_actor_q_mean", 3), ""),
                ("Offline ratio", value("offline_ratio", 4), ""),
            )),
        )

    def _notebook_metrics(self) -> str:
        groups = []
        colors = {"ok": "#2a9d73", "warning": "#d97706"}
        for title, metrics in self._metric_groups():
            rows = []
            for label, value, status in metrics:
                color = colors.get(status, "inherit")
                rows.append(
                    '<div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-top:7px">'
                    f'<span style="font-size:12px;opacity:.8">{html.escape(label)}</span>'
                    f'<strong style="font-size:15px;font-variant-numeric:tabular-nums;color:{color};white-space:nowrap">'
                    f'{html.escape(value)}</strong></div>'
                )
            groups.append(
                '<div style="border:1px solid rgba(127,127,127,.28);border-radius:8px;padding:12px;'
                'background:rgba(127,127,127,.06)">'
                f'<div style="font-size:13px;font-weight:600;margin-bottom:8px">{html.escape(title)}</div>'
                + "".join(rows) + "</div>"
            )
        return ('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(235px,1fr));'
                'gap:10px;margin:12px 0">' + "".join(groups) + "</div>")

    def _plain_progress(self) -> str:
        filled = min(20, int(20 * self.current / self.total))
        return f"[{'#' * filled}{'-' * (20 - filled)}] {self._status()}"

    def _display(self, name, content):
        from IPython.display import HTML, display

        if name in self.handles:
            self.handles[name].update(HTML(content))
        else:
            self.handles[name] = display(HTML(content), display_id=True)

    def _refresh(self):
        self.last_refresh = time.monotonic()
        if self.notebook:
            percent = max(0.0, min(100.0, 100 * self.current / self.total))
            self._display("progress", (
                '<div style="line-height:1.5;padding:8px 0">'
                f"<div><strong>{html.escape(self._status())}</strong></div>"
                '<div role="progressbar" style="height:8px;background:rgba(127,127,127,.18);border-radius:5px;margin-top:8px">'
                f'<div style="height:100%;width:{percent:.2f}%;background:#2a9d73;border-radius:5px"></div></div>'
                + self._notebook_metrics() +
                f"<div>{html.escape(self.activity)}</div>"
                "</div>"
            ))
        elif self.live is not None:
            self.live.update(self._terminal_view(), refresh=True)

    def _terminal_view(self, full: bool = False):
        from rich.console import Group
        from rich import box
        from rich.columns import Columns
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        units = max(0, min(32 * 8, int(32 * 8 * self.current / self.total)))
        filled, fraction = divmod(units, 8)
        partial = "▏▎▍▌▋▊▉"[fraction - 1] if fraction else ""
        bar = Text.assemble(("█" * filled + partial, "green"), ("░" * (32 - filled - len(partial)), "dim"))
        panels = []
        styles = {"ok": "green", "warning": "yellow"}
        for title, metrics in self._metric_groups():
            grid = Table.grid(padding=(0, 1), expand=True)
            grid.add_column()
            grid.add_column(justify="right")
            for label, value, status in metrics:
                grid.add_row(Text(label), Text(value, style=styles.get(status, "bold")))
            for _ in range(3 - len(metrics)):
                grid.add_row("", "")
            panels.append(Panel(grid, title=title, border_style="dim", padding=(0, 1)))
        items = [Text(self._status(), style="bold"), bar, Columns(panels, equal=True, expand=True)]
        if self.activity:
            items.append(Text(self.activity))
        # 实时终端视图保留近期行，结束时输出完整表格供回看。
        height = max(1, (self.console.height - 17) // max(1, len(self.histories)) - 4)
        for name, history in self.histories.items():
            title, columns = TABLES[name]
            visible = history if full else history[-height:]
            caption = f"Showing {len(visible)} of {len(history)} rows" if len(visible) < len(history) else None
            table = Table(title=title, caption=caption, box=box.SIMPLE_HEAD)
            for _, label, _ in columns:
                table.add_column(label, justify="right")
            for row in visible:
                table.add_row(*(_format(row.get(key), precision) for key, _, precision in columns))
            items.append(table)
        return Group(*items)
