"""Unit tests for MarketSignals (Microprice, OBI, VPIN, EWMA vol, Markout)."""

import unittest

from amm.signals import MarketSignals, SignalConfig
from amm.types import BookLevel, BookSnapshot, Fill, Side, TradeEvent


class TestMarketSignals(unittest.TestCase):
    def _snap(self, ts: int, bid_p: int, bid_q: int, ask_p: int, ask_q: int) -> BookSnapshot:
        return BookSnapshot(
            timestamp=ts,
            tick_size=0.01,
            best_bid_ticks=bid_p,
            best_ask_ticks=ask_p,
            bids=(BookLevel(bid_p, bid_q),),
            asks=(BookLevel(ask_p, ask_q),),
        )

    def test_microprice_and_obi_direction(self) -> None:
        sig = MarketSignals()
        # Heavy bid size (90) vs thin ask size (10) -> microprice skewed toward ask
        s = sig.update(self._snap(1, 1000, 90, 1002, 10))
        self.assertGreater(s.microprice_ticks, s.mid_ticks)
        self.assertGreater(s.obi, 0.5)

    def test_vpin_detects_one_sided_toxic_flow(self) -> None:
        cfg = SignalConfig(vpin_bucket_volume=10, vpin_window=4)
        sig = MarketSignals(cfg)
        # 4 full buckets of pure BUY aggressor flow
        sig.on_trades([TradeEvent(i, 1000 + i, 10, Side.BUY) for i in range(4)])
        s = sig.update(self._snap(1, 1000, 10, 1002, 10))
        self.assertAlmostEqual(s.vpin, 1.0, places=5)
        self.assertAlmostEqual(s.signed_vpin, 1.0, places=5)

    def test_vpin_low_on_balanced_flow(self) -> None:
        cfg = SignalConfig(vpin_bucket_volume=10, vpin_window=4)
        sig = MarketSignals(cfg)
        trades = []
        for i in range(4):
            trades.append(TradeEvent(i * 2, 1000, 5, Side.BUY))
            trades.append(TradeEvent(i * 2 + 1, 1000, 5, Side.SELL))
        sig.on_trades(trades)
        s = sig.update(self._snap(1, 1000, 10, 1002, 10))
        self.assertAlmostEqual(s.vpin, 0.0, places=5)

    def test_adverse_markout_triggers_on_sniped_fill(self) -> None:
        cfg = SignalConfig(markout_horizon_steps=2, markout_alpha=0.5)
        sig = MarketSignals(cfg)
        sig.update(self._snap(0, 1000, 10, 1002, 10))
        # Maker sold at 1002, then mid jumps up to 1010 -> adverse selection!
        sig.on_agent_fill(
            Fill("F1", "O1", "mm", "sniper", Side.SELL, 1002, 5, timestamp=0, is_maker=True)
        )
        sig.update(self._snap(1, 1005, 10, 1007, 10))
        s2 = sig.update(self._snap(2, 1009, 10, 1011, 10))
        self.assertGreater(s2.adverse_markout_ticks, 0.0)


if __name__ == "__main__":
    unittest.main()
