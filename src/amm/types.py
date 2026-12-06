"""Core domain types using integer-tick pricing to eliminate IEEE-754 drift."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Side(str, Enum):
    """Order book side."""

    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(str, Enum):
    """Supported order execution types."""

    LIMIT = "LIMIT"
    IOC = "IOC"
    MARKET = "MARKET"


class AgentMode(str, Enum):
    """Operational risk state of the market-making agent."""

    NORMAL = "NORMAL"
    CAUTIOUS = "CAUTIOUS"
    DEFENSIVE_UNWIND = "DEFENSIVE_UNWIND"
    HALTED = "HALTED"


@dataclass(slots=True)
class Order:
    """Resting or incoming limit/market order."""

    order_id: str
    agent_id: str
    side: Side
    price_ticks: int
    qty: int
    remaining_qty: int
    timestamp: int
    order_type: OrderType = OrderType.LIMIT


@dataclass(frozen=True, slots=True)
class Fill:
    """Immutable trade execution record."""

    fill_id: str
    order_id: str
    agent_id: str
    counterparty_id: str
    side: Side
    price_ticks: int
    qty: int
    timestamp: int
    is_maker: bool


@dataclass(frozen=True, slots=True)
class TradeEvent:
    """Public tape trade event observed by market participants."""

    timestamp: int
    price_ticks: int
    qty: int
    aggressor_side: Side


@dataclass(frozen=True, slots=True)
class BookLevel:
    """Aggregated price level in the limit order book."""

    price_ticks: int
    total_qty: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Point-in-time L2 snapshot of the limit order book."""

    timestamp: int
    tick_size: float
    best_bid_ticks: int | None
    best_ask_ticks: int | None
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]
    last_trade_ticks: int | None = None
    last_trade_qty: int = 0

    @property
    def mid_ticks(self) -> float | None:
        if self.best_bid_ticks is not None and self.best_ask_ticks is not None:
            return 0.5 * (self.best_bid_ticks + self.best_ask_ticks)
        if self.best_bid_ticks is not None:
            return float(self.best_bid_ticks)
        if self.best_ask_ticks is not None:
            return float(self.best_ask_ticks)
        return float(self.last_trade_ticks) if self.last_trade_ticks is not None else None

    @property
    def spread_ticks(self) -> int | None:
        if self.best_bid_ticks is not None and self.best_ask_ticks is not None:
            return self.best_ask_ticks - self.best_bid_ticks
        return None


@dataclass(frozen=True, slots=True)
class QuoteAction:
    """Desired two-sided (or one-sided) quote output from an agent."""

    bid_ticks: int | None
    bid_qty: int
    ask_ticks: int | None
    ask_qty: int
    mode: AgentMode = AgentMode.NORMAL
    reason: str = "ok"
