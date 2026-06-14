import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore")

# CONFIG 
S0    = 100      # current stock price
K     = 100      # strike price
r     = 0.05     # risk-free rate (annualised)
sigma = 0.20     # annualised volatility
T     = 1.0      # time to expiry (years)

BINOM_STEPS = 200
MC_PATHS    = 100_000
MC_SEED     = 42
RESULTS_DIR = "results"

import os; os.makedirs(RESULTS_DIR, exist_ok=True)


# PRICING MODELS 

def black_scholes(S, K, r, sigma, T, kind="call"):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if kind == "call":
        return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)


def binomial_tree(S, K, r, sigma, T, steps=200, kind="call", american=False):
    dt   = T / steps
    u    = np.exp(sigma*np.sqrt(dt))
    d    = 1 / u
    disc = np.exp(-r*dt)
    p    = (np.exp(r*dt) - d) / (u - d)

    j    = np.arange(steps + 1)
    S_T  = S * u**j * d**(steps - j)
    vals = np.maximum(S_T - K, 0) if kind == "call" else np.maximum(K - S_T, 0)

    for i in range(steps, 0, -1):
        vals = disc * (p*vals[1:i+1] + (1-p)*vals[0:i])
        if american:
            j_i  = np.arange(i)
            S_t  = S * u**j_i * d**(i-1-j_i)
            exval = np.maximum(S_t-K, 0) if kind=="call" else np.maximum(K-S_t, 0)
            vals = np.maximum(vals, exval)
    return vals[0]


def monte_carlo(S, K, r, sigma, T, n_paths=100_000, kind="call", seed=None):
    if seed: np.random.seed(seed)
    Z   = np.random.randn(n_paths // 2)
    Z   = np.concatenate([Z, -Z])                          # antithetic pairs
    S_T = S * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    pv  = np.exp(-r*T) * (np.maximum(S_T-K, 0) if kind=="call" else np.maximum(K-S_T, 0))
    se  = pv.std() / np.sqrt(n_paths)
    return pv.mean(), se


def greeks(S, K, r, sigma, T, kind="call"):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    g  = norm.pdf(d1) / (S*sigma*np.sqrt(T))
    v  = S*norm.pdf(d1)*np.sqrt(T) / 100
    if kind == "call":
        return {"Delta": norm.cdf(d1),   "Gamma": g, "Vega": v,
                "Theta": (-(S*norm.pdf(d1)*sigma)/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d2))/365,
                "Rho":   K*T*np.exp(-r*T)*norm.cdf(d2)/100}
    else:
        return {"Delta": norm.cdf(d1)-1, "Gamma": g, "Vega": v,
                "Theta": (-(S*norm.pdf(d1)*sigma)/(2*np.sqrt(T)) + r*K*np.exp(-r*T)*norm.cdf(-d2))/365,
                "Rho":  -K*T*np.exp(-r*T)*norm.cdf(-d2)/100}


# BENCHMARK 
print(f"\nOption parameters: S={S0}  K={K}  r={r}  σ={sigma}  T={T}yr\n")
print(f"{'Model':<22} {'Call':>10} {'Put':>10}")
print("-" * 44)
for label, fn, kw in [
    ("Black-Scholes",        black_scholes, {}),
    (f"Binomial ({BINOM_STEPS})",  binomial_tree, {"steps": BINOM_STEPS}),
    ("Monte Carlo",          lambda *a,**k: monte_carlo(*a,**k)[0], {"seed": MC_SEED}),
]:
    c = fn(S0, K, r, sigma, T, **kw)
    p = fn(S0, K, r, sigma, T, kind="put", **kw)
    print(f"  {label:<20} ${c:>8.4f}  ${p:>8.4f}")


# GREEKS 
print("\nGreeks (Black-Scholes):")
call_g = greeks(S0, K, r, sigma, T, "call")
put_g  = greeks(S0, K, r, sigma, T, "put")
g_df   = pd.DataFrame({"Call": call_g, "Put": put_g}).round(6)
print(g_df.to_string())
g_df.to_csv(f"{RESULTS_DIR}/greeks.csv")


# PLOTS
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot model comparison across strikes
strikes = np.arange(70, 131, 2)
bs_p  = [black_scholes(S0, k, r, sigma, T) for k in strikes]
bn_p  = [binomial_tree(S0, k, r, sigma, T, BINOM_STEPS) for k in strikes]
mc_p  = [monte_carlo(S0, k, r, sigma, T, 20000, seed=MC_SEED)[0] for k in strikes]

ax = axes[0, 0]
ax.plot(strikes, bs_p, lw=2, color="#1D4ED8", label="Black-Scholes")
ax.plot(strikes, bn_p, lw=2, color="#10B981", linestyle="--", label="Binomial Tree")
ax.plot(strikes, mc_p, lw=1.5, color="#EF4444", linestyle=":", label="Monte Carlo")
ax.axvline(S0, color="grey", linestyle=":", lw=1)
ax.set_title("Call Price vs Strike — Model Comparison", fontweight="bold")
ax.set_xlabel("Strike (K)"); ax.set_ylabel("Option Price ($)")
ax.legend(fontsize=9)

# Plot Binomial convergence
steps_list = [5, 10, 20, 50, 100, 150, 200, 300, 500]
conv = [binomial_tree(S0, K, r, sigma, T, n) for n in steps_list]
bs_ref = black_scholes(S0, K, r, sigma, T)

ax2 = axes[0, 1]
ax2.plot(steps_list, conv, "o-", color="#3B82F6", lw=1.5)
ax2.axhline(bs_ref, color="#EF4444", linestyle="--", lw=1.5,
            label=f"Black-Scholes: ${bs_ref:.4f}")
ax2.set_title("Binomial Tree Convergence to Black-Scholes", fontweight="bold")
ax2.set_xlabel("Number of Steps"); ax2.set_ylabel("Call Price ($)")
ax2.legend()

# Plot payoff profile at expiry
S_range = np.linspace(60, 140, 300)
call_prem = black_scholes(S0, K, r, sigma, T, "call")
put_prem  = black_scholes(S0, K, r, sigma, T, "put")

ax3 = axes[1, 0]
ax3.plot(S_range, np.maximum(S_range-K, 0) - call_prem,
         color="#10B981", lw=2, label="Long Call")
ax3.plot(S_range, np.maximum(K-S_range, 0) - put_prem,
         color="#EF4444", lw=2, label="Long Put")
ax3.axhline(0, color="grey", lw=0.8)
ax3.axvline(K, color="grey", linestyle=":", lw=1)
ax3.set_title("P&L at Expiry (Net of Premium)", fontweight="bold")
ax3.set_xlabel("Stock Price at Expiry ($)"); ax3.set_ylabel("Profit / Loss ($)")
ax3.legend(); ax3.annotate(f"K=${K}", (K+0.5, ax3.get_ylim()[0]*0.8),
                            fontsize=9, color="grey")

# Plot volatility surface
sigmas = np.linspace(0.10, 0.60, 11)
maturities = np.linspace(0.25, 2.0, 8)
surf = np.array([[black_scholes(S0, K, r, s, t) for s in sigmas] for t in maturities])

ax4 = axes[1, 1]
im = ax4.imshow(surf, aspect="auto", cmap="Blues",
                extent=[sigmas[0]*100, sigmas[-1]*100, maturities[-1], maturities[0]])
plt.colorbar(im, ax=ax4, label="Call Price ($)")
ax4.set_title("Volatility Surface — Call Price", fontweight="bold")
ax4.set_xlabel("Volatility σ (%)"); ax4.set_ylabel("Maturity T (years)")

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/option_pricing.png", dpi=150)
plt.close()
print("\n✓ option_pricing.png")

# Export pricing table
rows = []
for k in np.arange(80, 125, 5):
    rows.append({"strike": k,
                 "bs_call":  round(black_scholes(S0,k,r,sigma,T,"call"),4),
                 "bs_put":   round(black_scholes(S0,k,r,sigma,T,"put"),4),
                 "bin_call": round(binomial_tree(S0,k,r,sigma,T,BINOM_STEPS,"call"),4),
                 "bin_put":  round(binomial_tree(S0,k,r,sigma,T,BINOM_STEPS,"put"),4)})
pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/pricing_table.csv", index=False)
print("✓ pricing_table.csv, greeks.csv")
print(f"\nAll results saved to {RESULTS_DIR}/")
