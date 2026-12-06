# Adversarial Market-Making Agent (Yubi Engineering Campus Challenge — Problem 3)

An automated, adversarial-resilient market-making agent engineered to quote profitably in competitive limit order books while defending against adverse selection, informed snipers, and toxic order flow.

## Architectural Execution Flow

```text
  Public Trades & L2 BookSnapshot
                 │
                 ▼
  ┌──────────────────────────────┐
  │       MarketSignals          │  Microprice, Multi-Level OBI, L1 OFI,
  │  (O(1) Online Estimators)    │  EWMA Volatility, VPIN, Post-Fill Markout
  └──────────────┬───────────────┘
                 │  SignalState (toxicity ∈ [0, 1], σ, microprice)
                 ▼
  ┌──────────────────────────────┐
  │    AdversarialMarketMaker    │  Avellaneda-Stoikov Reservation & Spread,
  │  (Toxicity Shield + Skew)    │  Deadzone Toxicity Multiplier, One-Sided Pull
  └──────────────┬───────────────┘
                 │  Raw QuoteAction
                 ▼
  ┌──────────────────────────────┐
  │         RiskGuard            │  Integer-Tick Rounding, Non-Crossing (bid < ask),
  │   (Hard Invariant Enforcer)  │  Inventory Caps (±Q_max), Drawdown Circuit Breaker
  └──────────────┬───────────────┘
                 │  Sanitized QuoteAction
                 ▼
  ┌──────────────────────────────┐
  │       LimitOrderBook         │  Deterministic FIFO Price-Time Priority Matching
  └──────────────────────────────┘
```

## One-Command Execution

Run the full multi-scenario adversarial tournament (completes in ~3 seconds):

```bash
# Using Make (Linux/macOS)
make run

# Using Python directly (Windows PowerShell)
$env:PYTHONPATH="src"; python -m amm.cli --mode all

# Using Docker (reproducible pinned container)
docker build -t yubi-amm:latest . && docker run --rm yubi-amm:latest
```

## Running Tests & Benchmarks

```bash
# Run full automated unit, invariant, and adversarial stress test suite
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v

# Run tournament and export JSON metrics to benchmark_results.json
$env:PYTHONPATH="src"; python -m amm.cli --mode bench
```

## Repository Structure

```text
├── README.md
├── SUBMISSION.md          # Concise engineering write-up (< 800 words)
├── Dockerfile             # Reproducible Python 3.11.4 container
├── Makefile               # One-command build, test, and run targets
├── pyproject.toml         # Pinned build & dependency configuration
├── requirements.txt       # Exact pinned dependencies
├── src/amm/
│   ├── types.py           # Integer-tick domain types
│   ├── orderbook.py       # Deterministic FIFO LimitOrderBook
│   ├── signals.py         # Microprice, OBI, OFI, EWMA Vol, VPIN, Markout
│   ├── risk.py            # Hard invariants, idempotent fills, circuit breakers
│   ├── agent.py           # AdversarialMM + NaiveMM & InventorySkewMM baselines
│   ├── simulator.py       # Regime-switching jump-diffusion & sniper simulator
│   ├── metrics.py         # Sharpe, Sortino, MaxDD, Calmar, p50/p99 latency
│   └── cli.py             # Tournament & benchmark CLI entrypoint
└── tests/
    ├── test_orderbook.py
    ├── test_signals.py
    ├── test_invariants.py
    └── test_adversarial.py
```
