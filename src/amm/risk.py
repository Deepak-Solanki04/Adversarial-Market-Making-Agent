"""Hard risk guardrails, idempotent fill ledger, and quote invariant sanitizer."""

from __future__ import annotations

import math
from dataclasses import dataclass

from amm.types import AgentMode, BookSnapshot, Fill, QuoteAction


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Non-negotiable risk limits and circuit breaker thresholds."""

    max_inventory: int = 80
    max_order_qty: int = 10
    min_spread_ticks: int = 1
    max_drawdown_ticks: float = 6000.0
    max_loss_ticks: float = 10000.0
    soft_inventory_ratio: float = 0.75


class RiskGuard:
    """Enforces exact accounting, zero double-fills, inventory bounds, and quote invariants."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.cfg = config or RiskConfig()
        self.inventory: int = 0
        self.cash_ticks: int = 0
        self.total_volume: int = 0
        self.fill_count: int = 0
        self.seen_fill_ids: set[str] = set()
        self.peak_equity_ticks: float = 0.0
        self.max_drawdown_observed: float = 0.0
        self.halted: bool = False
        self.halt_reason: str | None = None

    def apply_fill(self, fill: Fill) -> bool:
        """Apply fill idempotently. Returns False if duplicate fill_id."""
        if fill.fill_id in self.seen_fill_ids:
            return False
        if fill.qty <= 0 or fill.price_ticks <= 0:
            raise ValueError(f"Invalid fill parameters: {fill}")

        self.seen_fill_ids.add(fill.fill_id)
        signed_qty = fill.side.sign * fill.qty
        self.inventory += signed_qty
        self.cash_ticks -= signed_qty * fill.price_ticks
        self.total_volume += fill.qty
        self.fill_count += 1
        return True

    def equity_ticks(self, mid_ticks: float) -> float:
        """Exact mark-to-market equity in tick-units."""
        if not math.isfinite(mid_ticks):
            return float(self.cash_ticks)
        return float(self.cash_ticks) + float(self.inventory) * mid_ticks

    def evaluate_mode(self, mid_ticks: float) -> AgentMode:
        """Evaluate current risk state and trip circuit breakers if breached."""
        if self.halted:
            return AgentMode.HALTED

        eq = self.equity_ticks(mid_ticks)
        if eq > self.peak_equity_ticks:
            self.peak_equity_ticks = eq
        dd = self.peak_equity_ticks - eq
        if dd > self.max_drawdown_observed:
            self.max_drawdown_observed = dd

        if eq < -self.cfg.max_loss_ticks:
            self.halted = True
            self.halt_reason = f"max_loss breached ({eq:.1f} < -{self.cfg.max_loss_ticks})"
            return AgentMode.HALTED

        if dd > self.cfg.max_drawdown_ticks:
            self.halted = True
            self.halt_reason = f"max_drawdown breached ({dd:.1f} > {self.cfg.max_drawdown_ticks})"
            return AgentMode.HALTED

        if abs(self.inventory) >= int(self.cfg.max_inventory * self.cfg.soft_inventory_ratio):
            return AgentMode.DEFENSIVE_UNWIND

        return AgentMode.NORMAL

    def sanitize_quotes(
        self,
        action: QuoteAction,
        snapshot: BookSnapshot,
    ) -> QuoteAction:
        """Enforce hard invariants on outgoing quotes:
        1. Halted agents emit zero quotes.
        2. Inventory bounds: never quote a side that could breach +/- max_inventory.
        3. Finite, strictly positive prices (>= 1 tick).
        4. No crossed or locked quotes: bid_ticks <= ask_ticks - min_spread_ticks.
        """
        if self.halted or action.mode is AgentMode.HALTED:
            return QuoteAction(
                bid_ticks=None,
                bid_qty=0,
                ask_ticks=None,
                ask_qty=0,
                mode=AgentMode.HALTED,
                reason=self.halt_reason or action.reason,
            )

        max_buy_headroom = max(0, self.cfg.max_inventory - self.inventory)
        max_sell_headroom = max(0, self.cfg.max_inventory + self.inventory)

        bid_qty = min(max(0, action.bid_qty), self.cfg.max_order_qty, max_buy_headroom)
        ask_qty = min(max(0, action.ask_qty), self.cfg.max_order_qty, max_sell_headroom)

        bid_ticks = action.bid_ticks if bid_qty > 0 else None
        ask_ticks = action.ask_ticks if ask_qty > 0 else None

        if bid_ticks is not None and bid_ticks < 1:
            bid_ticks = 1
        if ask_ticks is not None and ask_ticks < 1:
            ask_ticks = 1 + self.cfg.min_spread_ticks

        # Enforce strict non-crossing invariant
        if bid_ticks is not None and ask_ticks is not None:
            min_sep = max(1, self.cfg.min_spread_ticks)
            if bid_ticks > ask_ticks - min_sep:
                mid = snapshot.mid_ticks or float((bid_ticks + ask_ticks) * 0.5)
                center = max(2, int(round(mid)))
                half = max(1, (min_sep + 1) // 2)
                bid_ticks = max(1, center - half)
                ask_ticks = bid_ticks + min_sep

        return QuoteAction(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty if bid_ticks is not None else 0,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty if ask_ticks is not None else 0,
            mode=action.mode,
            reason=action.reason,
        )
