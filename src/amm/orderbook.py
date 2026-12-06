"""Deterministic FIFO Limit Order Book (LOB) matching engine."""

from __future__ import annotations

import bisect
from collections import deque

from amm.types import (
    BookLevel,
    BookSnapshot,
    Fill,
    Order,
    OrderType,
    Side,
    TradeEvent,
)


class LimitOrderBook:
    """Price-time priority (FIFO) limit order book with integer tick pricing.

    Invariants maintained on every operation:
    - Best bid < best ask (never rests crossed).
    - All resting orders have ``remaining_qty > 0`` and ``price_ticks > 0``.
    - Order IDs and fill IDs are strictly monotonic and unique.
    """

    def __init__(self, tick_size: float = 0.01) -> None:
        if tick_size <= 0:
            raise ValueError("tick_size must be strictly positive")
        self.tick_size = tick_size
        self._bids: dict[int, deque[Order]] = {}
        self._asks: dict[int, deque[Order]] = {}
        # Sorted ascending: best bid is _bid_prices[-1], best ask is _ask_prices[0].
        self._bid_prices: list[int] = []
        self._ask_prices: list[int] = []
        self._orders: dict[str, Order] = {}
        self._agent_orders: dict[str, set[str]] = {}
        self._order_seq: int = 0
        self._fill_seq: int = 0
        self.last_trade_ticks: int | None = None
        self.last_trade_qty: int = 0
        self.recent_trades: list[TradeEvent] = []

    @property
    def best_bid_ticks(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    @property
    def best_ask_ticks(self) -> int | None:
        return self._ask_prices[0] if self._ask_prices else None

    def submit_order(
        self,
        agent_id: str,
        side: Side,
        price_ticks: int,
        qty: int,
        order_type: OrderType = OrderType.LIMIT,
        timestamp: int = 0,
    ) -> tuple[Order, list[Fill]]:
        """Submit an order, match against resting liquidity, and rest remainder if LIMIT."""
        if qty <= 0:
            raise ValueError(f"Order qty must be positive, got {qty}")
        if order_type is not OrderType.MARKET and price_ticks <= 0:
            raise ValueError(f"Limit/IOC price_ticks must be positive, got {price_ticks}")

        self._order_seq += 1
        order_id = f"ORD-{self._order_seq:09d}"
        incoming = Order(
            order_id=order_id,
            agent_id=agent_id,
            side=side,
            price_ticks=price_ticks,
            qty=qty,
            remaining_qty=qty,
            timestamp=timestamp,
            order_type=order_type,
        )

        fills = self._match(incoming, timestamp)

        if incoming.remaining_qty > 0 and order_type is OrderType.LIMIT:
            self._rest_order(incoming)

        return incoming, fills

    def _match(self, incoming: Order, timestamp: int) -> list[Fill]:
        fills: list[Fill] = []
        is_buy = incoming.side is Side.BUY
        opp_book = self._asks if is_buy else self._bids
        opp_prices = self._ask_prices if is_buy else self._bid_prices

        while incoming.remaining_qty > 0 and opp_prices:
            best_price = opp_prices[0] if is_buy else opp_prices[-1]
            if incoming.order_type is not OrderType.MARKET:
                if is_buy and best_price > incoming.price_ticks:
                    break
                if not is_buy and best_price < incoming.price_ticks:
                    break

            level_queue = opp_book[best_price]
            while incoming.remaining_qty > 0 and level_queue:
                resting = level_queue[0]
                trade_qty = min(incoming.remaining_qty, resting.remaining_qty)
                incoming.remaining_qty -= trade_qty
                resting.remaining_qty -= trade_qty

                self._fill_seq += 1
                taker_fill = Fill(
                    fill_id=f"FIL-{self._fill_seq:09d}-T",
                    order_id=incoming.order_id,
                    agent_id=incoming.agent_id,
                    counterparty_id=resting.agent_id,
                    side=incoming.side,
                    price_ticks=best_price,
                    qty=trade_qty,
                    timestamp=timestamp,
                    is_maker=False,
                )
                maker_fill = Fill(
                    fill_id=f"FIL-{self._fill_seq:09d}-M",
                    order_id=resting.order_id,
                    agent_id=resting.agent_id,
                    counterparty_id=incoming.agent_id,
                    side=resting.side,
                    price_ticks=best_price,
                    qty=trade_qty,
                    timestamp=timestamp,
                    is_maker=True,
                )
                fills.append(taker_fill)
                fills.append(maker_fill)

                self.last_trade_ticks = best_price
                self.last_trade_qty = trade_qty
                self.recent_trades.append(
                    TradeEvent(
                        timestamp=timestamp,
                        price_ticks=best_price,
                        qty=trade_qty,
                        aggressor_side=incoming.side,
                    )
                )

                if resting.remaining_qty == 0:
                    level_queue.popleft()
                    self._orders.pop(resting.order_id, None)
                    agent_set = self._agent_orders.get(resting.agent_id)
                    if agent_set is not None:
                        agent_set.discard(resting.order_id)

            if not level_queue:
                del opp_book[best_price]
                if is_buy:
                    opp_prices.pop(0)
                else:
                    opp_prices.pop()

        return fills

    def _rest_order(self, order: Order) -> None:
        book = self._bids if order.side is Side.BUY else self._asks
        prices = self._bid_prices if order.side is Side.BUY else self._ask_prices

        if order.price_ticks not in book:
            book[order.price_ticks] = deque()
            bisect.insort(prices, order.price_ticks)
        book[order.price_ticks].append(order)
        self._orders[order.order_id] = order
        self._agent_orders.setdefault(order.agent_id, set()).add(order.order_id)

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a resting order by ID. Returns True if found and cancelled."""
        order = self._orders.pop(order_id, None)
        if order is None:
            return False

        book = self._bids if order.side is Side.BUY else self._asks
        prices = self._bid_prices if order.side is Side.BUY else self._ask_prices
        level = book.get(order.price_ticks)
        if level is not None:
            for idx, item in enumerate(level):
                if item.order_id == order_id:
                    del level[idx]
                    break
            if not level:
                del book[order.price_ticks]
                pos = bisect.bisect_left(prices, order.price_ticks)
                if pos < len(prices) and prices[pos] == order.price_ticks:
                    prices.pop(pos)

        agent_set = self._agent_orders.get(order.agent_id)
        if agent_set is not None:
            agent_set.discard(order_id)
        return True

    def cancel_agent_orders(self, agent_id: str) -> int:
        """Cancel all resting orders belonging to ``agent_id``."""
        order_ids = list(self._agent_orders.get(agent_id, ()))
        cancelled = 0
        for oid in order_ids:
            if self.cancel_order(oid):
                cancelled += 1
        return cancelled

    def snapshot(self, timestamp: int = 0, depth: int = 5) -> BookSnapshot:
        """Return an immutable L2 snapshot up to ``depth`` levels per side."""
        bids: list[BookLevel] = []
        for price in reversed(self._bid_prices[-depth:]):
            total_qty = sum(o.remaining_qty for o in self._bids[price])
            if total_qty > 0:
                bids.append(BookLevel(price_ticks=price, total_qty=total_qty))

        asks: list[BookLevel] = []
        for price in self._ask_prices[:depth]:
            total_qty = sum(o.remaining_qty for o in self._asks[price])
            if total_qty > 0:
                asks.append(BookLevel(price_ticks=price, total_qty=total_qty))

        return BookSnapshot(
            timestamp=timestamp,
            tick_size=self.tick_size,
            best_bid_ticks=self.best_bid_ticks,
            best_ask_ticks=self.best_ask_ticks,
            bids=tuple(bids),
            asks=tuple(asks),
            last_trade_ticks=self.last_trade_ticks,
            last_trade_qty=self.last_trade_qty,
        )

    def drain_recent_trades(self) -> list[TradeEvent]:
        """Return and clear trades since the last drain."""
        trades = self.recent_trades
        self.recent_trades = []
        return trades
