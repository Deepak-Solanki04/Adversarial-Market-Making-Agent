"""One-command CLI entrypoint for running the Adversarial Market-Making tournament & benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amm.agent import AdversarialMarketMaker, InventorySkewMarketMaker, NaiveMarketMaker
from amm.metrics import AgentMetrics
from amm.simulator import PRESET_SCENARIOS, AdversarialSimulator


def _build_agents() -> list:
    return [
        AdversarialMarketMaker(agent_id="AdversarialMM"),
        InventorySkewMarketMaker(agent_id="InventorySkewMM"),
        NaiveMarketMaker(agent_id="NaiveMM"),
    ]


def _print_table(title: str, rows: list[AgentMetrics]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Agent':<18} {'Equity(t)':>11} {'Sharpe':>8} {'MaxDD(t)':>10} "
        f"{'Fills':>7} {'Max|q|':>7} {'p50(us)':>9} {'p99(us)':>9} {'Status':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda x: x.final_equity_ticks, reverse=True):
        status = "HALTED" if r.halted else "ACTIVE"
        print(
            f"{r.agent_id:<18} {r.final_equity_ticks:>11.1f} {r.sharpe_ratio:>8.2f} "
            f"{r.max_drawdown_ticks:>10.1f} {r.fill_count:>7d} {r.max_abs_inventory:>7d} "
            f"{r.latency_p50_us:>9.2f} {r.latency_p99_us:>9.2f} {status:>8}"
        )


def run_all(output_json: Path | None = None) -> list[AgentMetrics]:
    all_results: list[AgentMetrics] = []
    for name, cfg in PRESET_SCENARIOS.items():
        sim = AdversarialSimulator(cfg)
        results = sim.run_tournament(_build_agents())
        _print_table(f"Scenario: {name} ({cfg.steps} steps, seed={cfg.seed})", results)
        all_results.extend(results)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "agent_id": r.agent_id,
                "scenario": r.scenario,
                "final_equity_ticks": round(r.final_equity_ticks, 2),
                "sharpe_ratio": round(r.sharpe_ratio, 3),
                "sortino_ratio": round(r.sortino_ratio, 3),
                "max_drawdown_ticks": round(r.max_drawdown_ticks, 2),
                "calmar_ratio": round(r.calmar_ratio, 3),
                "fill_count": r.fill_count,
                "total_volume": r.total_volume,
                "max_abs_inventory": r.max_abs_inventory,
                "inventory_rms": round(r.inventory_rms, 2),
                "halted": r.halted,
                "latency_p50_us": round(r.latency_p50_us, 2),
                "latency_p95_us": round(r.latency_p95_us, 2),
                "latency_p99_us": round(r.latency_p99_us, 2),
                "throughput_ticks_per_sec": round(r.throughput_ticks_per_sec, 1),
            }
            for r in all_results
        ]
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark report to {output_json}")
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi Adversarial Market-Making Agent CLI")
    parser.add_argument(
        "--mode",
        choices=["all", "bench"],
        default="all",
        help="Execution mode: 'all' runs all tournament scenarios; 'bench' also writes JSON report.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmark_results.json"),
        help="Optional output path for JSON benchmark metrics.",
    )
    args = parser.parse_args()
    out_path = args.out if args.mode == "bench" else None
    run_all(output_json=out_path)


if __name__ == "__main__":
    main()
