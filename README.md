# Option Pricing — Black-Scholes, Binomial Tree & Monte Carlo

Implements three canonical option pricing models from scratch, computes Greeks, and generates a 4-panel chart. No external data required — all parameters are set at the top of the script.

## Quickstart
```bash
pip install -r requirements.txt
python option_pricing.py
```

## What it does
1. Prices European calls and puts with all three models
2. Computes Black-Scholes Greeks (Delta, Gamma, Vega, Theta, Rho)
3. Benchmarks model accuracy across a range of strikes
4. Plots binomial tree convergence as steps → ∞
5. Generates a volatility surface heatmap
6. Exports a pricing table and Greeks CSV to `results/`

## Outputs
| File | Description |
|------|-------------|
| `option_pricing.png` | 4-panel chart (comparison, convergence, payoff, surface) |
| `pricing_table.csv` | Call/put prices across strikes |
| `greeks.csv` | Delta, Gamma, Vega, Theta, Rho |

## Configuration
```python
S0    = 100    # stock price
K     = 100    # strike
r     = 0.05   # risk-free rate
sigma = 0.20   # volatility
T     = 1.0    # maturity in years
```

## Models
| Model | Type | Notes |
|-------|------|-------|
| Black-Scholes | Closed-form | European only |
| Binomial (CRR) | Lattice | European & American |
| Monte Carlo | Simulation | Antithetic variates |

## Dependencies
`numpy`, `scipy`, `pandas`, `matplotlib`
