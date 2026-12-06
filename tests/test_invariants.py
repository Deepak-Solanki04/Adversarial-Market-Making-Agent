"""Core system invariant tests: zero double-fills, inventory bounds, no crossed quotes, circuit breakers."""

import unittest

from amm.agent import AdversarialMarketMaker
from amm.risk import RiskConfig, RiskGuard
from amm.types import AgentMode, BookLevel, BookSnapshot, Fill, QuoteAction, Side


class TestSystemInvariants(unittest.TestCase):
    def _snap(self, mid: int = 10000) -> BookSnapshot:
        return BookSnapshot(
            timestamp=1,
            tick_size=0.01,
            best_bid_ticks=mid - 1,
            best_ask_ticks=mid + 1,
            bids=(BookLevel(mid - 1, 10),),
            asks=(BookLevel(mid + 1, 10),),
        )

    def test_zero_double_fill_idempotency(self) -> None:
        rg = RiskGuard(RiskConfig(max_inventory=50))
        fill = Fill("FIL-001", "ORD-001", "mm", "taker", Side.BUY, 1000, 5, 1, True)
        self.assertTrue(rg.apply_fill(fill))
        # Replaying the exact same fill_id must be a no-op
        self.assertFalse(rg.apply_fill(fill))
        self.assertEqual(rg.inventory, 5)
        self.assertEqual(rg.cash_ticks, -5000)
        self.assertEqual(rg.fill_count, 1)

    def test_cash_and_inventory_conservation(self) -> None:
        rg = RiskGuard()
        fills = [
            Fill("F1", "O1", "mm", "t1", Side.BUY, 1000, 10, 1, True),
            Fill("F2", "O2", "mm", "t2", Side.SELL, 1004, 6, 2, True),
            Fill("F3", "O3", "mm", "t3", Side.SELL, 1006, 4, 3, True),
        ]
        for f in fills:
            rg.apply_fill(f)
        # Net inventory = 0, cash = -10000 + 6024 + 4024 = +48
        self.assertEqual(rg.inventory, 0)
        self.assertEqual(rg.cash_ticks, 48)
        self.assertEqual(rg.equity_ticks(1005.0), 48.0)

    def test_inventory_hard_cap_blocks_excess_quoting(self) -> None:
        rg = RiskGuard(RiskConfig(max_inventory=20, max_order_qty=10))
        rg.apply_fill(Fill("F1", "O1", "mm", "t1", Side.BUY, 1000, 20, 1, True))
        sanitized = rg.sanitize_quotes(QuoteAction(999, 5, 1001, 5), self._snap(1000))
        self.assertEqual(sanitized.bid_qty, 0)
        self.assertIsNone(sanitized.bid_ticks)
        self.assertEqual(sanitized.ask_qty, 5)

        # Now at -20 short cap
        rg.apply_fill(Fill("F2", "O2", "mm", "t2", Side.SELL, 1000, 40, 2, True))
        sanitized2 = rg.sanitize_quotes(QuoteAction(999, 5, 1001, 5), self._snap(1000))
        self.assertEqual(sanitized2.ask_qty, 0)
        self.assertIsNone(sanitized2.ask_ticks)
        self.assertEqual(sanitized2.bid_qty, 5)

    def test_no_crossed_or_nonpositive_quotes(self) -> None:
        rg = RiskGuard(RiskConfig(min_spread_ticks=1))
        sanitized = rg.sanitize_quotes(QuoteAction(1005, 5, 1000, 5), self._snap(1002))
        self.assertIsNotNone(sanitized.bid_ticks)
        self.assertIsNotNone(sanitized.ask_ticks)
        assert sanitized.bid_ticks is not None and sanitized.ask_ticks is not None
        self.assertLess(sanitized.bid_ticks, sanitized.ask_ticks)
        self.assertGreaterEqual(sanitized.bid_ticks, 1)

    def test_drawdown_circuit_breaker_halts_agent(self) -> None:
        mm = AdversarialMarketMaker(
            risk_config=RiskConfig(max_inventory=50, max_drawdown_ticks=500.0, max_loss_ticks=1000.0)
        )
        mm.on_fill(Fill("F1", "O1", "mm", "t1", Side.BUY, 10000, 20, 1, True))
        # Price crashes 40 ticks -> -800 ticks unrealized loss (> 500 max_drawdown)
        action = mm.quote(self._snap(9960))
        self.assertEqual(action.mode, AgentMode.HALTED)
        self.assertEqual(action.bid_qty, 0)
        self.assertEqual(action.ask_qty, 0)


if __name__ == "__main__":
    unittest.main()
