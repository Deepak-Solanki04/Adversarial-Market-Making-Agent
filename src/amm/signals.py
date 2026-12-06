"""Online quantitative signal engine: Microprice, OBI, EWMA Vol, VPIN, OFI, and Markout."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from amm.types import BookSnapshot, Fill, Side, TradeEvent


@dataclass(frozen=True, slots=True)
class SignalConfig:
    """Parameters for online microstructure and toxicity estimators."""

    vol_alpha: float = 0.08
    min_sigma_ticks: float = 0.5
    max_sigma_ticks: float = 25.0
    vpin_bucket_volume: int = 40
    vpin_window: int = 16
    markout_horizon_steps: int = 5
    markout_alpha: float = 0.18
    ofi_alpha: float = 0.25


@dataclass(frozen=True, slots=True)
class SignalState:
    """Immutable microstructure state emitted at each decision step."""

    mid_ticks: float
    microprice_ticks: float
    obi: float
    ofi_ema: float
    sigma_ticks: float
    vpin: float
    signed_vpin: float
    adverse_markout_ticks: float
    toxicity: float


@dataclass(slots=True)
class _PendingMarkout:
    expiry_step: int
    side_sign: int
    fill_price_ticks: int


class MarketSignals:
    """Stateful O(1)-per-event microstructure and toxic-flow estimator."""

    def __init__(self, config: SignalConfig | None = None) -> None:
        self.cfg = config or SignalConfig()
        self._step: int = 0
        self._last_mid: float | None = None
        self._ewma_var: float = self.cfg.min_sigma_ticks ** 2

        # L1 Order Flow Imbalance state
        self._prev_bid_p: int | None = None
        self._prev_bid_q: int = 0
        self._prev_ask_p: int | None = None
        self._prev_ask_q: int = 0
        self._ofi_ema: float = 0.0

        # VPIN rolling volume buckets: store (buy_vol, sell_vol)
        self._cur_buy_vol: int = 0
        self._cur_sell_vol: int = 0
        self._buckets: deque[tuple[int, int]] = deque(maxlen=self.cfg.vpin_window)

        # Post-trade adverse-selection markout tracker
        self._pending_markouts: deque[_PendingMarkout] = deque()
        self._adverse_markout_ema: float = 0.0

    def on_trades(self, trades: list[TradeEvent]) -> None:
        """Ingest public tape trades into VPIN volume buckets."""
        bucket_cap = self.cfg.vpin_bucket_volume
        for tr in trades:
            if tr.qty <= 0:
                continue
            rem = tr.qty
            while rem > 0:
                cur_total = self._cur_buy_vol + self._cur_sell_vol
                space = bucket_cap - cur_total
                take = rem if rem < space else space
                if tr.aggressor_side is Side.BUY:
                    self._cur_buy_vol += take
                else:
                    self._cur_sell_vol += take
                rem -= take
                if self._cur_buy_vol + self._cur_sell_vol >= bucket_cap:
                    self._buckets.append((self._cur_buy_vol, self._cur_sell_vol))
                    self._cur_buy_vol = 0
                    self._cur_sell_vol = 0

    def on_agent_fill(self, fill: Fill) -> None:
        """Register a maker fill to measure post-trade adverse-selection markout."""
        if not fill.is_maker:
            return
        self._pending_markouts.append(
            _PendingMarkout(
                expiry_step=self._step + self.cfg.markout_horizon_steps,
                side_sign=fill.side.sign,
                fill_price_ticks=fill.price_ticks,
            )
        )

    def update(self, snapshot: BookSnapshot) -> SignalState:
        """Compute updated microstructure & toxicity signals from an L2 snapshot."""
        self._step += 1
        mid = snapshot.mid_ticks
        if mid is None or not math.isfinite(mid) or mid <= 0:
            mid = self._last_mid if self._last_mid is not None else 10000.0

        # 1. EWMA Volatility (in ticks)
        if self._last_mid is not None and math.isfinite(mid):
            diff = mid - self._last_mid
            # Clamp extreme single-tick jump artifacts in variance update while preserving signal
            sq_ret = min(diff * diff, (self.cfg.max_sigma_ticks * 2.0) ** 2)
            a = self.cfg.vol_alpha
            self._ewma_var = (1.0 - a) * self._ewma_var + a * sq_ret
        self._last_mid = mid

        sigma = math.sqrt(max(self._ewma_var, 1e-9))
        sigma = min(max(sigma, self.cfg.min_sigma_ticks), self.cfg.max_sigma_ticks)

        # 2. Microprice & Multi-level OBI
        microprice = mid
        obi = 0.0
        if snapshot.bids and snapshot.asks:
            b0 = snapshot.bids[0]
            a0 = snapshot.asks[0]
            denom = b0.total_qty + a0.total_qty
            if denom > 0:
                microprice = (
                    b0.price_ticks * a0.total_qty + a0.price_ticks * b0.total_qty
                ) / denom

            # Depth-weighted OBI across top levels
            bid_w = 0.0
            ask_w = 0.0
            for idx, lvl in enumerate(snapshot.bids[:5]):
                bid_w += lvl.total_qty / (idx + 1.0)
            for idx, lvl in enumerate(snapshot.asks[:5]):
                ask_w += lvl.total_qty / (idx + 1.0)
            tot_w = bid_w + ask_w
            if tot_w > 0:
                obi = (bid_w - ask_w) / tot_w

        # 3. L1 Order Flow Imbalance (OFI)
        ofi_raw = 0.0
        cur_bp = snapshot.best_bid_ticks
        cur_bq = snapshot.bids[0].total_qty if snapshot.bids else 0
        cur_ap = snapshot.best_ask_ticks
        cur_aq = snapshot.asks[0].total_qty if snapshot.asks else 0

        if self._prev_bid_p is not None and cur_bp is not None:
            if cur_bp > self._prev_bid_p:
                ofi_raw += cur_bq
            elif cur_bp == self._prev_bid_p:
                ofi_raw += cur_bq - self._prev_bid_q
            else:
                ofi_raw -= self._prev_bid_q

        if self._prev_ask_p is not None and cur_ap is not None:
            if cur_ap < self._prev_ask_p:
                ofi_raw -= cur_aq
            elif cur_ap == self._prev_ask_p:
                ofi_raw -= cur_aq - self._prev_ask_q
            else:
                ofi_raw += self._prev_ask_q

        self._prev_bid_p, self._prev_bid_q = cur_bp, cur_bq
        self._prev_ask_p, self._prev_ask_q = cur_ap, cur_aq

        norm_scale = max(10.0, float(cur_bq + cur_aq))
        ofi_norm = max(-1.0, min(1.0, ofi_raw / norm_scale))
        self._ofi_ema = (1.0 - self.cfg.ofi_alpha) * self._ofi_ema + self.cfg.ofi_alpha * ofi_norm

        # 4. VPIN & Signed VPIN
        vpin = 0.0
        signed_vpin = 0.0
        if self._buckets:
            abs_imb = 0
            signed_imb = 0
            total_vol = 0
            for bv, sv in self._buckets:
                abs_imb += abs(bv - sv)
                signed_imb += bv - sv
                total_vol += bv + sv
            if total_vol > 0:
                vpin = min(1.0, abs_imb / total_vol)
                signed_vpin = max(-1.0, min(1.0, signed_imb / total_vol))

        # 5. Post-trade Adverse Selection Markout
        while self._pending_markouts and self._pending_markouts[0].expiry_step <= self._step:
            pm = self._pending_markouts.popleft()
            # Signed markout: (mid_now - fill_price) * side_sign.
            # Negative markout means price moved against our fill (adverse selection).
            signed_pnl = (mid - pm.fill_price_ticks) * pm.side_sign
            adverse = max(0.0, -signed_pnl)
            ma = self.cfg.markout_alpha
            self._adverse_markout_ema = (1.0 - ma) * self._adverse_markout_ema + ma * adverse

        # 6. Composite Toxicity Index in [0, 1]
        as_norm = min(1.0, self._adverse_markout_ema / max(1.0, 2.0 * sigma))
        toxicity = min(
            1.0,
            0.50 * vpin + 0.30 * as_norm + 0.20 * abs(self._ofi_ema),
        )

        return SignalState(
            mid_ticks=mid,
            microprice_ticks=microprice,
            obi=obi,
            ofi_ema=self._ofi_ema,
            sigma_ticks=sigma,
            vpin=vpin,
            signed_vpin=signed_vpin,
            adverse_markout_ticks=self._adverse_markout_ema,
            toxicity=toxicity,
        )
