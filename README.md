# RL Market Making vs. Closed-Form Optimal Quoting

A from-scratch reinforcement learning market-making agent, benchmarked against 
the closed-form optimal quoting strategy of Avellaneda & Stoikov (2008) and a 
naive fixed-spread baseline on identical, held-out market simulations, with a 
risk-adjusted evaluation. Includes an Almgren-Chriss optimal execution model as
a bonus extension covering the adjacent "unwind a large position" problem.

## Result

After 3,000 training episodes, the PPO agent despite observing only
`[inventory, time remaining, last price return, an EWMA volatility estimate]`
and **not** the market's true volatility/order-flow parameters that the
Avellaneda-Stoikov (A-S) baseline is given directly, achieves **comparable
raw mean PnL to the model-based optimal benchmark (59.5 vs. 57.9 per
episode)**, but does so by **taking on ~4x more inventory variance** (7.82
vs. 1.92), resulting in a **lower risk-adjusted Sharpe-like ratio (5.9 vs.
8.9)**. Both comfortably beat a naive symmetric fixed-spread strategy on a
risk-adjusted basis (naive: Sharpe-like 5.1, inventory variance 11.8).

## Architecture

```
lob_simulator.py        -> Avellaneda-Stoikov microstructure model:
        |                   arithmetic-BM mid-price + Poisson order flow
        |                   with exponentially-decaying fill intensity
        v
avellaneda_stoikov.py    -> closed-form optimal quotes (the benchmark
        |                    the RL agent must approach, not a strawman)
        v
rl_env.py                 -> Gymnasium environment: PnL-minus-inventory-
        |                      penalty reward, partial observability
        v                      (agent does NOT see true sigma/A/k)
rl_agent.py                 -> PPO from scratch (PyTorch): actor-critic
        |                       with a Beta-distribution policy head for
        |                       naturally bounded [0,1] actions
        v
evaluation.py                 -> risk-adjusted comparison harness: PnL
        |                          Sharpe, inventory variance, fill rate,
        |                          realized spread/fill, adverse selection
        v
almgren_chriss.py (bonus)        -> optimal execution trajectory for a
                                     related but distinct unwind problem
```

## Quickstart

```bash
git clone https://github.com/rohailasim123/market-making-rl.git && cd market-making-rl
pip install -r requirements.txt

# train + evaluate end-to-end (takes ~5 minutes on CPU for 3000 episodes)
python scripts/train_and_evaluate.py --episodes 3000 --eval-episodes 500

# run the test suite
pytest tests/ -v
```

Outputs land in `results/`: `comparison_table.csv` (risk-adjusted metrics
for all three policies), `comparison_summary.png` (training curve, PnL
distributions, risk bar charts), `almgren_chriss_trajectories.png`, and
the saved PPO model weights (`ppo_agent.pt`).

## Interpreting the results

Three groups of plots are generated:

1. **Training curve** — 50-episode moving average reward, showing the PPO
   agent's learning progress from an undertrained, overly-wide-quoting
   policy (early training: ~10 fills/episode, low PnL) to a policy that
   trades more actively while managing inventory (late training: ~66
   fills/episode, PnL comparable to A-S).
2. **PnL distribution histograms** — all three policies' terminal PnL
   distributions on identical held-out episodes.
3. **Risk bar charts** — mean PnL ± 1 std, and mean inventory variance,
   shown side by side so the risk-adjusted trade-off is visually explicit
   rather than buried in a table.

The RL agent learns genuine risk-aware market-making behavior from scratch, 
gets close to the model-based optimum on raw PnL despite an information 
disadvantage, but the model-based approach remains the better risk-adjusted 
choice when its assumptions hold.
