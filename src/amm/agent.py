"""Market-making agents: AdversarialMarketMaker and tournament baselines."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from amm.risk import RiskConfig, RiskGuard
from amm.signals import MarketSignals, SignalConfig, SignalState
from amm.types import AgentMode, BookSnapshot, Fill, QuoteAction, TradeEvent


class BaseMarketMaker(ABC):
    """Abstract interface for tournament-compatible market-making agents."""

    def __init__(self, agent_id: str, risk_config: RiskConfig | None = None) -> None:
        self.agent_id = agent_id
        self.risk = RiskGuard(risk_config)
        self.last_signal: SignalState | None = None

    def on_fill(self, fill: Fill) -> None:
        """Process execution fill idempotently."""
        self.risk.apply_fill(fill)

    def on_trades(self, trades: list[TradeEvent]) -> None:
        """Observe public tape trades."""

    @abstractmethod
    def quote(self, snapshot: BookSnapshot) -> QuoteAction:
        """Compute sanitized quotes for the current book snapshot."""


@dataclass(frozen=True, slots=True)
class AdversarialMMConfig:
    """Hyperparameters for the AdversarialMarketMaker."""

    gamma: float = 0.055  # Avellaneda-Stoikov risk aversion
    kappa: float = 0.55  # Order arrival intensity decay
    horizon_tau: float = 3.2  # Effective inventory holding horizon
    base_qty: int = 4
    min_half_spread_ticks: float = 1.2
    max_half_spread_ticks: float = 20.0
    toxicity_deadzone: float = 0.12  # Ignore benign background noise below this toxicity
    toxicity_spread_mult: float = 4.2  # Spread multiplier above deadzone
    directional_skew_ticks: float = 3.5  # Max directional shift from OBI/signed VPIN
    pull_toxicity_threshold: float = 0.48  # One-sided pull threshold when directional flow is toxic
    cautious_toxicity_threshold: float = 0.35


class AdversarialMarketMaker(BaseMarketMaker):
    """Automated market maker resilient to adverse selection and toxic order flow.

    Combines:
    1. Microprice + OBI fair-value anchor instead of naive mid-price.
    2. Avellaneda-Stoikov reservation price & optimal spread with EWMA volatility.
    3. VPIN + OFI + post-trade adverse-selection markout toxicity shield.
    4. Asymmetric spread widening, directional skew, and one-sided toxic quote pulling.
    5. Hard RiskGuard invariants (inventory bounds, non-crossing, drawdown circuit breaker).
    """

    def __init__(
        self,
        agent_id: str = "AdversarialMM",
        config: AdversarialMMConfig | None = None,
        signal_config: SignalConfig | None = None,
        risk_config: RiskConfig | None = None,
    ) -> None:
        super().__init__(agent_id, risk_config)
        self.cfg = config or AdversarialMMConfig()
        self.signals = MarketSignals(signal_config)

    def on_trades(self, trades: list[TradeEvent]) -> None:
        self.signals.on_trades(trades)

    def on_fill(self, fill: Fill) -> None:
        if self.risk.apply_fill(fill):
            self.signals.on_agent_fill(fill)

    def quote(self, snapshot: BookSnapshot) -> QuoteAction:
        sig = self.signals.update(snapshot)
        self.last_signal = sig

        mode = self.risk.evaluate_mode(sig.mid_ticks)
        if mode is AgentMode.HALTED:
            return self.risk.sanitize_quotes(
                QuoteAction(None, 0, None, 0, AgentMode.HALTED, self.risk.halt_reason or "halted"),
                snapshot,
            )

        q = float(self.risk.inventory)
        sigma2 = sig.sigma_ticks ** 2
        tau = self.cfg.horizon_tau

        # 1. Avellaneda-Stoikov reservation price anchored on Microprice
        reservation = sig.microprice_ticks - q * self.cfg.gamma * sigma2 * tau

        # 2. Optimal base half-spread
        as_spread = 0.5 * self.cfg.gamma * sigma2 * tau + (1.0 / self.cfg.gamma) * math.log1p(
            self.cfg.gamma / self.cfg.kappa
        )
        half_spread = max(self.cfg.min_half_spread_ticks, min(self.cfg.max_half_spread_ticks, as_spread))

        # 3. Toxicity shield: widen spread above deadzone & apply directional skew
        tox = sig.toxicity
        eff_tox = max(0.0, (tox - self.cfg.toxicity_deadzone) / max(1e-6, 1.0 - self.cfg.toxicity_deadzone))
        half_spread *= 1.0 + self.cfg.toxicity_spread_mult * eff_tox
        half_spread = min(self.cfg.max_half_spread_ticks, half_spread)

        # Directional pressure in [-1, 1]: positive => informed buying / upward drift
        dir_pressure = max(-1.0, min(1.0, 0.50 * sig.signed_vpin + 0.30 * sig.obi + 0.20 * sig.ofi_ema))
        skew = dir_pressure * self.cfg.directional_skew_ticks * (0.4 + 0.6 * tox)
        center = reservation + skew

        bid_ticks = int(math.floor(center - half_spread))
        ask_ticks = int(math.ceil(center + half_spread))

        # Dynamic size scaling: shrink size as toxicity or inventory rises
        inv_ratio = abs(q) / max(1, self.risk.cfg.max_inventory)
        size_scale = max(0.25, (1.0 - 0.65 * tox) * (1.0 - 0.4 * inv_ratio))
        base_qty = max(1, int(round(self.cfg.base_qty * size_scale)))
        bid_qty = base_qty
        ask_qty = base_qty
        reason = "normal"

        if tox >= self.cfg.cautious_toxicity_threshold and mode is AgentMode.NORMAL:
            mode = AgentMode.CAUTIOUS
            reason = f"cautious_tox={tox:.2f}"

        # 4. One-sided toxic quote pull when informed flow is strongly directional
        if tox >= self.cfg.pull_toxicity_threshold:
            if dir_pressure > 0.25 and q <= 0:
                # Informed buyers sweeping up: pull ask unless we need to unwind long inventory
                ask_qty = 0
                reason = f"pull_ask_toxic_buy(tox={tox:.2f})"
            elif dir_pressure < -0.25 and q >= 0:
                # Informed sellers dumping: pull bid unless we need to unwind short inventory
                bid_qty = 0
                reason = f"pull_bid_toxic_sell(tox={tox:.2f})"

        # 5. Defensive unwind: aggressively quote only/primarily the flattening side
        if mode is AgentMode.DEFENSIVE_UNWIND:
            if q > 0:
                bid_qty = 0
                ask_qty = min(self.risk.cfg.max_order_qty, max(base_qty, abs(self.risk.inventory) // 4))
                ask_ticks = min(ask_ticks, int(math.ceil(sig.microprice_ticks + 1.0)))
                reason = "defensive_unwind_long"
            elif q < 0:
                ask_qty = 0
                bid_qty = min(self.risk.cfg.max_order_qty, max(base_qty, abs(self.risk.inventory) // 4))
                bid_ticks = max(bid_ticks, int(math.floor(sig.microprice_ticks - 1.0)))
                reason = "defensive_unwind_short"

        raw = QuoteAction(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            mode=mode,
            reason=reason,
        )
        return self.risk.sanitize_quotes(raw, snapshot)


class NaiveMarketMaker(BaseMarketMaker):
    """Baseline symmetric fixed-spread quoter around mid-price (no toxicity defense)."""

    def __init__(
        self,
        agent_id: str = "NaiveMM",
        half_spread_ticks: int = 2,
        qty: int = 4,
        risk_config: RiskConfig | None = None,
    ) -> None:
        super().__init__(agent_id, risk_config)
        self.half_spread_ticks = max(1, half_spread_ticks)
        self.qty = max(1, qty)

    def quote(self, snapshot: BookSnapshot) -> QuoteAction:
        mid = snapshot.mid_ticks or 10000.0
        mode = self.risk.evaluate_mode(mid)
        bid_ticks = int(math.floor(mid)) - self.half_spread_ticks
        ask_ticks = int(math.ceil(mid)) + self.half_spread_ticks
        if bid_ticks >= ask_ticks:
            ask_ticks = bid_ticks + 1
        return self.risk.sanitize_quotes(
            QuoteAction(bid_ticks, self.qty, ask_ticks, self.qty, mode, "naive"),
            snapshot,
        )


class InventorySkewMarketMaker(BaseMarketMaker):
    """Standard Avellaneda-Stoikov quoter without VPIN/OFI/markout toxicity shield."""

    def __init__(
        self,
        agent_id: str = "InventorySkewMM",
        gamma: float = 0.05,
        kappa: float = 0.5,
        tau: float = 3.0,
        qty: int = 4,
        risk_config: RiskConfig | None = None,
    ) -> None:
        super().__init__(agent_id, risk_config)
        self.gamma = gamma
        self.kappa = kappa
        self.tau = tau
        self.qty = qty
        self._last_mid: float | None = None
        self._ewma_var: float = 1.0

    def quote(self, snapshot: BookSnapshot) -> QuoteAction:
        mid = snapshot.mid_ticks or 10000.0
        if self._last_mid is not None:
            d = mid - self._last_mid
            self._ewma_var = 0.92 * self._ewma_var + 0.08 * min(d * d, 400.0)
        self._last_mid = mid

        mode = self.risk.evaluate_mode(mid)
        q = float(self.risk.inventory)
        res = mid - q * self.gamma * self._ewma_var * self.tau
        hs = max(
            1.5,
            0.5 * self.gamma * self._ewma_var * self.tau
            + (1.0 / self.gamma) * math.log1p(self.gamma / self.kappa),
        )
        bid_ticks = int(math.floor(res - hs))
        ask_ticks = int(math.ceil(res + hs))
        return self.risk.sanitize_quotes(
            QuoteAction(bid_ticks, self.qty, ask_ticks, self.qty, mode, "as_baseline"),
            snapshot,
        )
