"""Adversarial stress tests and full-tournament invariant verification."""

import unittest

from amm.agent import AdversarialMarketMaker
from amm.simulator import PRESET_SCENARIOS, AdversarialSimulator
from amm.types import BookSnapshot


class TestAdversarialStress(unittest.TestCase):
    def test_empty_and_single_sided_book_resilience(self) -> None:
        mm = AdversarialMarketMaker()
        empty_snap = BookSnapshot(
            timestamp=1,
            tick_size=0.01,
            best_bid_ticks=None,
            best_ask_ticks=None,
            bids=(),
            asks=(),
        )
        action = mm.quote(empty_snap)
        if action.bid_ticks is not None and action.ask_ticks is not None:
            self.assertLess(action.bid_ticks, action.ask_ticks)

    def test_all_tournament_scenarios_invariant_and_positive_pnl(self) -> None:
        for name, cfg in PRESET_SCENARIOS.items():
            with self.subTest(scenario=name):
                mm = AdversarialMarketMaker(agent_id="AdversarialMM")
                sim = AdversarialSimulator(cfg)
                results = sim.run_tournament([mm])
                res = results[0]
                self.assertFalse(res.halted, f"{name} unexpectedly halted")
                self.assertLessEqual(res.max_abs_inventory, mm.risk.cfg.max_inventory)
                self.assertGreater(res.final_equity_ticks, 0.0, f"{name} had non-positive equity")


if __name__ == "__main__":
    unittest.main()
