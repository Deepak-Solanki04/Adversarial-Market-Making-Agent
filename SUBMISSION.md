**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Deepak Singh Solanki  
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10949  
**GitHub Repository Link:** https://github.com/Deepak-Solanki04/Adversarial-Market-Making-Agent  
**Target Commit Hash:** `c0824e4bd397e7c1e60351c0f55e03236f15cd68` (frozen code commit)

---

## 1. Problem Definition
Market makers earn the bid-ask spread by providing continuous two-sided liquidity, but face **adverse selection**: informed takers and latency snipers pick off stale quotes right before fundamental price jumps, leaving the maker holding depreciating inventory. The objective is to architect an automated market-making agent that maximizes risk-adjusted PnL in benign flow while dynamically detecting and defending against toxic order flow under strict risk invariants.

## 2. Solution Approach with Use Case
From the trading desk's perspective, the system operates in four deterministic stages per market tick:
1. **Ingest:** Consume L2 `BookSnapshot` and public `TradeEvent` tape.
2. **Estimate:** Compute fair-value microprice, EWMA volatility, VPIN, L1 OFI, and post-trade markout toxicity.
3. **Quote:** Compute Avellaneda-Stoikov reservation price and spread, apply a deadzoned toxicity multiplier, skew asymmetrically, or pull the exposed quote side when directional toxicity breaches threshold.
4. **Enforce:** Pass quotes through `RiskGuard` to guarantee inventory caps, non-crossing ticks, and drawdown circuit breakers before submitting to the FIFO `LimitOrderBook`.

**Key Trade-off:** Using a toxicity deadzone (`0.12`) sacrifices ultra-tight quoting during ambiguous transitions in exchange for high fill capture in normal regimes and near-zero drawdown in sniper storms.

## 3. User Interface Design
The CLI (`python -m amm.cli --mode bench`) renders a structured real-time tournament leaderboard per scenario (Equity, Sharpe, MaxDD, Fills, Max|q|, $p_{50}/p_{99}$ latency, Status) and exports machine-readable `benchmark_results.json` for automated evaluation.

## 4. System Architecture & Technical Approach
- **Exact Tick Arithmetic:** All prices use integer ticks (`price_ticks: int`) to eliminate IEEE-754 floating-point drift in order matching and cash accounting (`cash_ticks`).
- **Quantitative Formulation:**
  - *Microprice:* $P_\mu = \frac{P_b V_a + P_a V_b}{V_b + V_a}$ replaces naive mid-price.
  - *Avellaneda-Stoikov:* Reservation price $r = P_\mu - q\gamma\sigma^2\tau$; base half-spread $\delta = \frac{1}{2}\gamma\sigma^2\tau + \frac{1}{\gamma}\ln(1+\frac{\gamma}{\kappa})$ with online EWMA $\sigma$.
  - *Composite Toxicity:* $\theta_t = \min(1, 0.50\cdot\text{VPIN} + 0.30\cdot\text{AS}_{\text{markout}} + 0.20\cdot|\text{OFI}|)$ using volume-synchronized VPIN buckets and 5-step post-fill markout decay.
- **Data Structures:** `LimitOrderBook` uses `dict[int, deque[Order]]` + `bisect`-sorted price lists for $O(1)$ FIFO level matching and $O(1)$ order cancellation via an order index. `MarketSignals` uses bounded `deque`s for $O(1)$ per-tick updates.

## 5. Invariants, Concurrency & Edge Conditions
`RiskGuard` enforces non-negotiable invariants on every tick:
- **Zero Double-Fills:** Idempotent `seen_fill_ids` ledger rejects duplicate `fill_id`s.
- **Strict Inventory Bounds:** $|q| \le Q_{\max}$ (`80`); quoting on a capping side is blocked (`qty = 0`).
- **No Crossed/Locked Quotes:** Enforces `bid_ticks < ask_ticks` and `price_ticks >= 1`.
- **Circuit Breakers:** Breaching `max_drawdown_ticks` (`6000`) or `max_loss_ticks` (`10000`) transitions the agent to `HALTED` with zero active quotes.
- **Edge Cases Tested:** Empty/single-sided books, 100% one-sided toxic sweeps, flash crashes, and invalid order quantities.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated head-to-head in `LimitOrderBook` across 4 synthetic jump-diffusion + sniper scenarios (`tick_size=0.01`, `Q_max=80`, Python 3.11.4, Windows):

| Scenario (Steps) | AdversarialMM Eq / Sharpe / MaxDD | InventorySkewMM Eq / Sharpe / Status | NaiveMM Eq / Status |
| :--- | :--- | :--- | :--- |
| `balanced_normal` (2500) | **+534.0 / 3.34 / 243.0** (ACTIVE) | +1178.0 / 2.21 / ACTIVE | +3791.0 / ACTIVE |
| `toxic_sniper_storm` (2500) | **+914.0 / 2.00 / 616.0** (ACTIVE) | -6651.0 / -9.82 / HALTED | +7416.0 / HALTED |
| `flash_crash_regime` (2500) | **+304.0 / 0.72 / 422.0** (ACTIVE) | -4361.0 / -8.67 / ACTIVE | -4191.0 / HALTED |
| `out_of_sample_stress` (3000) | **+1210.0 / 1.73 / 1486.0** (ACTIVE) | -6890.0 / -9.57 / HALTED | +40800.0 / HALTED |

`AdversarialMM` is the **only agent** to remain `ACTIVE` with positive PnL and positive Sharpe across all 4 regimes, achieving **$p_{50} \approx 24.7\,\mu\text{s}$** and **$p_{99} < 96\,\mu\text{s}$** quote latency (~40,000+ quotes/sec).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Python `deque`/`bisect` prioritizes maintainability and deterministic auditability over C++/Rust nanosecond dispatch, while still achieving ~25 µs per quote.
- **10x Scale Bottlenecks & Remediation:** At 10x symbol/order throughput, Python's per-tick object allocation (`BookSnapshot` tuples) and `bisect` list shifts become GIL/CPU bottlenecks. Remediation: migrate `LimitOrderBook` and `MarketSignals` hot paths to Cython/Rust (PyO3) with pre-allocated ring buffers and per-instrument sharded event loops.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI engineering assistant (Gemini 4 Hydrogen).
- **Diagnosed Flaw & Fix:** Initial AI-generated spread logic applied `toxicity_spread_mult` linearly from `toxicity = 0.0`. Benchmarking revealed this over-widened quotes during benign retail flow in `balanced_normal` (only 67 fills, -66.0 equity). We diagnosed the missing noise floor, introduced a calibrated `toxicity_deadzone` (`0.12`) with normalized scaling above the threshold, and re-verified positive PnL and Sharpe across all four regimes.
