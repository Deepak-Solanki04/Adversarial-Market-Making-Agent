"""Unit and edge-case tests for the FIFO LimitOrderBook."""

import unittest

from amm.orderbook import LimitOrderBook
from amm.types import OrderType, Side


class TestLimitOrderBook(unittest.TestCase):
    def test_fifo_price_time_priority(self) -> None:
        lob = LimitOrderBook(tick_size=0.01)
        o1, _ = lob.submit_order("maker1", Side.SELL, 1005, 5, OrderType.LIMIT, timestamp=1)
        o2, _ = lob.submit_order("maker2", Side.SELL, 1005, 5, OrderType.LIMIT, timestamp=2)
        lob.submit_order("maker3", Side.SELL, 1006, 5, OrderType.LIMIT, timestamp=3)

        _, fills = lob.submit_order("taker", Side.BUY, 1005, 7, OrderType.IOC, timestamp=4)
        maker_fills = [f for f in fills if f.is_maker]
        self.assertEqual(len(maker_fills), 2)
        self.assertEqual(maker_fills[0].order_id, o1.order_id)
        self.assertEqual(maker_fills[0].qty, 5)
        self.assertEqual(maker_fills[1].order_id, o2.order_id)
        self.assertEqual(maker_fills[1].qty, 2)
        self.assertEqual(lob.best_ask_ticks, 1005)
        snap = lob.snapshot(timestamp=4)
        self.assertEqual(snap.asks[0].total_qty, 3)

    def test_cancel_and_agent_cancel(self) -> None:
        lob = LimitOrderBook()
        o1, _ = lob.submit_order("a1", Side.BUY, 995, 10, OrderType.LIMIT, 1)
        lob.submit_order("a1", Side.SELL, 1005, 10, OrderType.LIMIT, 1)
        lob.submit_order("a2", Side.BUY, 994, 10, OrderType.LIMIT, 1)

        self.assertTrue(lob.cancel_order(o1.order_id))
        self.assertFalse(lob.cancel_order(o1.order_id))
        self.assertEqual(lob.best_bid_ticks, 994)

        cancelled = lob.cancel_agent_orders("a1")
        self.assertEqual(cancelled, 1)
        self.assertIsNone(lob.best_ask_ticks)

    def test_book_never_rests_crossed(self) -> None:
        lob = LimitOrderBook()
        lob.submit_order("m1", Side.SELL, 1000, 5, OrderType.LIMIT, 1)
        lob.submit_order("m2", Side.BUY, 1005, 3, OrderType.LIMIT, 2)
        # 3 units matched at 1000, 2 units remain on ask at 1000
        self.assertEqual(lob.best_ask_ticks, 1000)
        self.assertIsNone(lob.best_bid_ticks)

    def test_invalid_inputs_raise(self) -> None:
        lob = LimitOrderBook()
        with self.assertRaises(ValueError):
            lob.submit_order("a1", Side.BUY, 100, 0, OrderType.LIMIT, 1)
        with self.assertRaises(ValueError):
            lob.submit_order("a1", Side.BUY, 0, 5, OrderType.LIMIT, 1)


if __name__ == "__main__":
    unittest.main()
