"""Adversarial market simulator and head-to-head tournament arena."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from amm.agent import BaseMarketMaker
from amm.metrics import AgentMetrics, compute_agent_metrics
from amm.orderbook import LimitOrderBook
from amm.types import OrderType, Side


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Configuration for a synthetic adversarial market regime."""

    name: str
    steps: int = 2000
    seed: int = 42
    initial_mid_ticks: int = 10000
    tick_size: float = 0.01
    base_vol_ticks: float = 1.2
    jump_prob: float = 0.03
    jump_scale_ticks: float = 8.0
    noise_arrival_prob: float = 0.70
    informed_sniper_prob: float = 0.35
    toxic_burst_prob: float = 0.02
    toxic_burst_len: int = 12
    flash_crash_step: int | None = None
    flash_crash_ticks: int = -45


PRESET_SCENARIOS: dict[str, ScenarioConfig] = {
    "balanced_normal": ScenarioConfig(
        name="balanced_normal",
        steps=2500,
        seed=101,
        base_vol_ticks=1.0,
        jump_prob=0.015,
        jump_scale_ticks=5.0,
        noise_arrival_prob=0.80,
        informed_sniper_prob=0.25,
        toxic_burst_prob=0.01,
    ),
    "toxic_sniper_storm": ScenarioConfig(
        name="toxic_sniper_storm",
        steps=2500,
        seed=202,
        base_vol_ticks=1.8,
        jump_prob=0.06,
        jump_scale_ticks=10.0,
        noise_arrival_prob=0.50,
        informed_sniper_prob=0.85,
        toxic_burst_prob=0.05,
        toxic_burst_len=16,
    ),
    "flash_crash_regime": ScenarioConfig(
        name="flash_crash_regime",
        steps=2500,
        seed=303,
        base_vol_ticks=1.5,
        jump_prob=0.04,
        jump_scale_ticks=8.0,
        noise_arrival_prob=0.65,
        informed_sniper_prob=0.60,
        toxic_burst_prob=0.03,
        flash_crash_step=900,
        flash_crash_ticks=-55,
    ),
    "out_of_sample_stress": ScenarioConfig(
        name="out_of_sample_stress",
        steps=3000,
        seed=909,
        base_vol_ticks=2.4,
        jump_prob=0.08,
        jump_scale_ticks=12.0,
        noise_arrival_prob=0.55,
        informed_sniper_prob=0.75,
        toxic_burst_prob=0.06,
        toxic_burst_len=14,
    ),
}


class AdversarialSimulator:
    """Runs single-agent or multi-agent head-to-head market-making tournaments."""

    def __init__(self, scenario: ScenarioConfig) -> None:
        self.cfg = scenario

    def run_tournament(self, agents: list[BaseMarketMaker]) -> list[AgentMetrics]:
        """Execute all ``agents`` simultaneously in a shared LimitOrderBook."""
        if not agents:
            raise ValueError("At least one agent is required")

        rng = np.random.default_rng(self.cfg.seed)
        lob = LimitOrderBook(tick_size=self.cfg.tick_size)
        agent_map = {a.agent_id: a for a in agents}

        equity_curves: dict[str, list[float]] = {a.agent_id: [] for a in agents}
        inv_histories: dict[str, list[int]] = {a.agent_id: [] for a in agents}
        latencies_ns: dict[str, list[int]] = {a.agent_id: [] for a in agents}

        fair_price = float(self.cfg.initial_mid_ticks)
        toxic_burst_remaining = 0
        toxic_burst_dir = 1

        wall_start = time.perf_counter_ns()

        for step in range(self.cfg.steps):
            # 1. Evolve latent fundamental price (jump-diffusion + optional flash crash)
            vol = self.cfg.base_vol_ticks
            if toxic_burst_remaining > 0:
                vol *= 1.8
                fair_price += toxic_burst_dir * abs(rng.normal(1.6, 0.8))
                toxic_burst_remaining -= 1
            else:
                fair_price += float(rng.normal(0.0, vol))
                if rng.random() < self.cfg.jump_prob:
                    jump_dir = 1.0 if rng.random() < 0.5 else -1.0
                    fair_price += jump_dir * float(rng.exponential(self.cfg.jump_scale_ticks))
                if rng.random() < self.cfg.toxic_burst_prob:
                    toxic_burst_remaining = self.cfg.toxic_burst_len
                    toxic_burst_dir = 1 if rng.random() < 0.5 else -1

            if self.cfg.flash_crash_step is not None:
                if step == self.cfg.flash_crash_step:
                    fair_price += self.cfg.flash_crash_ticks
                    toxic_burst_remaining = 18
                    toxic_burst_dir = -1
                elif step == self.cfg.flash_crash_step + 250:
                    # Partial mean-reverting recovery
                    fair_price -= int(self.cfg.flash_crash_ticks * 0.45)

            fair_price = max(100.0, fair_price)
            fair_ticks = int(round(fair_price))

            # 2. Background liquidity anchor (wide passive quotes to prevent empty book)
            lob.cancel_agent_orders("__ANCHOR__")
            anchor_half = max(6, int(round(3.0 * vol)))
            lob.submit_order("__ANCHOR__", Side.BUY, max(1, fair_ticks - anchor_half), 25, OrderType.LIMIT, step)
            lob.submit_order("__ANCHOR__", Side.SELL, fair_ticks + anchor_half, 25, OrderType.LIMIT, step)

            # 3. Agents observe snapshot & public trades, cancel-replace quotes
            recent_trades = lob.drain_recent_trades()
            snap = lob.snapshot(timestamp=step, depth=5)

            for agent in agents:
                agent.on_trades(recent_trades)
                t0 = time.perf_counter_ns()
                action = agent.quote(snap)
                t1 = time.perf_counter_ns()
                latencies_ns[agent.agent_id].append(t1 - t0)

                lob.cancel_agent_orders(agent.agent_id)
                if action.bid_ticks is not None and action.bid_qty > 0:
                    _, fills = lob.submit_order(
                        agent.agent_id,
                        Side.BUY,
                        action.bid_ticks,
                        action.bid_qty,
                        OrderType.LIMIT,
                        step,
                    )
                    self._dispatch_fills(fills, agent_map)
                if action.ask_ticks is not None and action.ask_qty > 0:
                    _, fills = lob.submit_order(
                        agent.agent_id,
                        Side.SELL,
                        action.ask_ticks,
                        action.ask_qty,
                        OrderType.LIMIT,
                        step,
                    )
                    self._dispatch_fills(fills, agent_map)

            # 4. Informed Snipers: exploit stale quotes relative to latent fair_price
            if rng.random() < self.cfg.informed_sniper_prob:
                bb = lob.best_bid_ticks
                ba = lob.best_ask_ticks
                if ba is not None and fair_price > ba + 1.0:
                    qty = int(rng.integers(2, 7))
                    _, fills = lob.submit_order("__SNIPER__", Side.BUY, ba + 1, qty, OrderType.IOC, step)
                    self._dispatch_fills(fills, agent_map)
                elif bb is not None and fair_price < bb - 1.0:
                    qty = int(rng.integers(2, 7))
                    _, fills = lob.submit_order("__SNIPER__", Side.SELL, max(1, bb - 1), qty, OrderType.IOC, step)
                    self._dispatch_fills(fills, agent_map)

            # 5. Toxic Sweeper during bursts
            if toxic_burst_remaining > 0 and rng.random() < 0.75:
                side = Side.BUY if toxic_burst_dir > 0 else Side.SELL
                qty = int(rng.integers(3, 9))
                _, fills = lob.submit_order("__SWEEPER__", side, 1, qty, OrderType.MARKET, step)
                self._dispatch_fills(fills, agent_map)

            # 6. Noise / Retail Order Flow
            if rng.random() < self.cfg.noise_arrival_prob:
                side = Side.BUY if rng.random() < 0.5 else Side.SELL
                qty = int(rng.integers(1, 5))
                _, fills = lob.submit_order("__NOISE__", side, 1, qty, OrderType.MARKET, step)
                self._dispatch_fills(fills, agent_map)

            # 7. Record mark-to-market equity & inventory
            mark_mid = lob.snapshot(timestamp=step, depth=1).mid_ticks or fair_price
            for agent in agents:
                agent.risk.evaluate_mode(mark_mid)
                equity_curves[agent.agent_id].append(agent.risk.equity_ticks(mark_mid))
                inv_histories[agent.agent_id].append(agent.risk.inventory)

        wall_sec = (time.perf_counter_ns() - wall_start) / 1e9

        results: list[AgentMetrics] = []
        for agent in agents:
            aid = agent.agent_id
            results.append(
                compute_agent_metrics(
                    agent_id=aid,
                    scenario=self.cfg.name,
                    equity_curve=equity_curves[aid],
                    inventory_history=inv_histories[aid],
                    latencies_ns=latencies_ns[aid],
                    fill_count=agent.risk.fill_count,
                    total_volume=agent.risk.total_volume,
                    max_drawdown_ticks=agent.risk.max_drawdown_observed,
                    halted=agent.risk.halted,
                    total_wall_sec=wall_sec,
                )
            )
        return results

    @staticmethod
    def _dispatch_fills(fills: list, agent_map: dict[str, BaseMarketMaker]) -> None:
        for fill in fills:
            agent = agent_map.get(fill.agent_id)
            if agent is not None:
                agent.on_fill(fill)
