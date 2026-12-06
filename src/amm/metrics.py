"""Quantitative performance, risk, and latency metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class AgentMetrics:
    """Comprehensive evaluation metrics for a market-making agent."""

    agent_id: str
    scenario: str
    final_equity_ticks: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_ticks: float
    calmar_ratio: float
    fill_count: int
    total_volume: int
    max_abs_inventory: int
    inventory_rms: float
    halted: bool
    latency_p50_us: float
    latency_p95_us: float
    latency_p99_us: float
    throughput_ticks_per_sec: float


def compute_agent_metrics(
    agent_id: str,
    scenario: str,
    equity_curve: list[float],
    inventory_history: list[int],
    latencies_ns: list[int],
    fill_count: int,
    total_volume: int,
    max_drawdown_ticks: float,
    halted: bool,
    total_wall_sec: float,
) -> AgentMetrics:
    """Compute risk-adjusted returns and latency percentiles from an episode trace."""
    eq = np.asarray(equity_curve, dtype=np.float64)
    inv = np.asarray(inventory_history, dtype=np.float64)
    lat_us = np.asarray(latencies_ns, dtype=np.float64) / 1000.0

    final_eq = float(eq[-1]) if len(eq) > 0 else 0.0
    if len(eq) > 2:
        diffs = np.diff(eq)
        mean_d = float(np.mean(diffs))
        std_d = float(np.std(diffs))
        sharpe = (mean_d / std_d) * np.sqrt(len(diffs)) if std_d > 1e-12 else 0.0

        downside = diffs[diffs < 0.0]
        down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
        sortino = (mean_d / down_std) * np.sqrt(len(diffs)) if down_std > 1e-12 else sharpe
    else:
        sharpe = 0.0
        sortino = 0.0

    calmar = final_eq / max_drawdown_ticks if max_drawdown_ticks > 1e-9 else 0.0
    inv_rms = float(np.sqrt(np.mean(inv ** 2))) if len(inv) > 0 else 0.0
    max_abs_inv = int(np.max(np.abs(inv))) if len(inv) > 0 else 0

    if len(lat_us) > 0:
        p50, p95, p99 = (float(x) for x in np.percentile(lat_us, [50, 95, 99]))
    else:
        p50 = p95 = p99 = 0.0

    n_steps = max(1, len(equity_curve))
    throughput = n_steps / max(1e-9, total_wall_sec)

    return AgentMetrics(
        agent_id=agent_id,
        scenario=scenario,
        final_equity_ticks=final_eq,
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        max_drawdown_ticks=float(max_drawdown_ticks),
        calmar_ratio=float(calmar),
        fill_count=fill_count,
        total_volume=total_volume,
        max_abs_inventory=max_abs_inv,
        inventory_rms=inv_rms,
        halted=halted,
        latency_p50_us=p50,
        latency_p95_us=p95,
        latency_p99_us=p99,
        throughput_ticks_per_sec=float(throughput),
    )
