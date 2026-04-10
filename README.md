# 360HF Black-Litterman FF6 Optimizer
### 360 Huntington Fund · Northeastern University

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## What This Is

A Python implementation of the Black-Litterman portfolio optimizer for the
[360 Huntington Fund](https://360hf.org) — Northeastern University's
student-managed equity fund benchmarked against the Russell 3000.

This replaces the Excel Solver (GRG Nonlinear) in the 360HF dashboard with:

| Before (Excel) | After (Python) |
|----------------|----------------|
| Grinold-Kahn alpha fed directly into Solver | **BL prior = FF6 equilibrium** (principled anchor) |
| All GK signals treated equally | **BL Ω matrix** weights views by analyst conviction |
| FF5 factor model | **FF6 (FF5 + Momentum)** throughout |
| Sector-only Brinson | **Sector + FF6 factor attribution** |
| Excel Solver (GRG Nonlinear) | **CVXPY** (CLARABEL solver, identical constraints) |

---

## Black-Litterman Framework

### Step 1 — FF6 Equilibrium Prior

```
Π_i = RF + β_MKT × λ_MKT + β_SMB × λ_SMB + β_HML × λ_HML
         + β_RMW × λ_RMW + β_CMA × λ_CMA + β_MOM × λ_MOM
```

Factor premia sourced from the workbook (Forecast column):

| Factor | Premium |
|--------|---------|
| Mkt-RF | 5.00%   |
| SMB    | 0.25%   |
| HML    | 2.50%   |
| RMW    | 3.50%   |
| CMA    | 0.58%   |
| MOM    | 4.00%   |

### Step 2 — Analyst Views (GK Signals → P, Q, Ω)

For each ticker with a GK signal from the workbook:

```
Q_i = Π_i + α_GK_i           (view return = FF6 prior + GK alpha)
α_GK = IC × σ_idio × z_Composite
z_Composite = 0.6 × z(Upside%) + 0.4 × z(Total Score)
```

View uncertainty modulated by conviction:

| Signal     | Ω scale | Interpretation |
|------------|---------|---------------|
| Strong Buy | 0.50    | High confidence — tight uncertainty |
| Buy        | 0.75    | Moderate confidence |
| Hold       | 1.50    | Low conviction |
| Sell/Exit  | 0.50    | High conviction short signal |
| Review     | —       | No view generated |

### Step 3 — Posterior

```
M       = (τΣ)⁻¹ + Pᵀ Ω⁻¹ P
E[R]_BL = M⁻¹ × [(τΣ)⁻¹ Π + Pᵀ Ω⁻¹ Q]
Σ_BL    = Σ + M⁻¹
```

τ = 0.20 (sourced directly from 360HF Optimizer sheet)

### Step 4 — CVXPY Optimization

```
max  μ_BLᵀ w − λ/2 × wᵀ Σ_BL w
s.t.
    Σ w_i = 1                     (fully invested)
    0 ≤ w_i ≤ 8%                  (max position size)
    0.90 ≤ Σ w_i β_i ≤ 1.10      (beta constraint)
    TE(w, w_bench) ≤ 8%           (tracking error)
    Turnover ≤ 25%                (one-way)
```

Same constraints as the Excel Solver setup.

---

## Brinson Attribution

### Sector Level (Brinson-Fachler)

```
Allocation_s = (w_p,s − w_b,s) × (r_b,s − r_b)
Selection_s  = w_b,s × (r_p,s − r_b,s)
Total_s      = Allocation + Selection
```

### Factor Level (FF6 Decomposition)

```
Factor Contribution_k = Δβ_k × λ_k
where Δβ_k = Σ_i (w_p,i − w_b,i) × β_{i,k}

Specific Return = Active Return − Σ_k Factor Contribution_k
```

**Live result on 360HF (April 2026):**
- MOM factor: −0.086 pp (portfolio is short momentum vs benchmark)
- CMA factor: −0.025 pp (aggressive investment tilt)
- Specific/stock selection: −2.18% (dominant driver of underperformance)

---

## Repository Structure

```
360hf-bl-optimizer/
│
├── run_optimizer.py               ← CLI entry point
│
├── src/hf360/
│   ├── data/
│   │   └── loader.py              ← Reads 360HF workbook (6 sheets)
│   ├── models/
│   │   ├── ff6.py                 ← FF6 covariance (Σ = BΛBᵀ + D)
│   │   ├── black_litterman.py     ← BL prior → views → posterior
│   │   └── optimizer.py           ← CVXPY mean-variance optimizer
│   ├── attribution/
│   │   └── brinson.py             ← Sector BF + FF6 factor attribution
│   └── reports/
│       └── charts.py              ← 8 publication-quality figures
│
├── tests/
│   ├── test_black_litterman.py    ← 7 BL math tests (no workbook needed)
│   ├── test_brinson.py            ← 7 attribution tests
│   └── test_ff6.py                ← 6 covariance / E[R] tests
│
└── outputs/
    ├── figures/
    │   ├── fig1_bl_prior_posterior.png   ← Prior vs posterior vs analyst views
    │   ├── fig2_posterior_shift.png      ← Which tickers BL views moved most
    │   ├── fig3_weight_comparison.png    ← Optimal vs current scatter + delta
    │   ├── fig4_trade_list.png           ← Top 20 trades in $ and pp
    │   ├── fig5_brinson_sector.png       ← Allocation vs selection by sector
    │   ├── fig6_factor_attribution.png   ← FF6 factor waterfall
    │   ├── fig7_risk_decomposition.png   ← Factor vs idiosyncratic risk pie
    │   └── fig8_efficient_frontier.png   ← BL mean-variance frontier
    └── tables/
        ├── optimal_weights.csv
        ├── trade_list.csv
        ├── bl_returns.csv           ← prior, posterior, shift by ticker
        ├── brinson_sector.csv
        ├── factor_attribution.csv
        └── summary.csv
```

---

## Setup & Usage

```bash
git clone https://github.com/YOUR_USERNAME/360hf-bl-optimizer.git
cd 360hf-bl-optimizer
pip install -r requirements.txt

# Run against your workbook
python run_optimizer.py \
    --workbook /path/to/360HF_Evaluation_Dashboard_Apr2026.xlsx \
    --aum 2040446

# Custom risk aversion
python run_optimizer.py --workbook ... --risk-aversion 2.0
```

---

## Test Suite (20 tests, no workbook required)

```bash
pytest tests/ -v
```

Tests cover:
- BL posterior is PSD ✓
- Review tickers excluded from views ✓
- Brinson allocation + selection = total ✓  
- Zero active weight → zero allocation effect ✓
- FF6 covariance is symmetric and PSD ✓
- Factor attribution totals match active return ✓

---

## Requirements

```
numpy>=1.24
pandas>=2.0
scipy>=1.10
cvxpy>=1.4          # primary solver (CLARABEL backend)
matplotlib>=3.7
openpyxl>=3.1       # workbook reading
pytest>=7.4         # test suite
```

---

## Data Sources

All data read directly from the 360HF Excel workbook:

| Sheet | Data Extracted |
|-------|---------------|
| `GK Integration Summary` | Positions, weights, GK signals, scores |
| `Factor Betas` | FF6 β per ticker, factor premia |
| `FF5 Factors` | 74 months of FF6 returns (2020–2026) |
| `Optimizer` | τ, IC, constraints, benchmark stats |
| `Brinson Attribution` | Sector benchmark returns for validation |

Factor return data sourced from Kenneth R. French Data Library.

---

## References

| Reference | Applied In |
|-----------|-----------|
| He & Litterman (1999) — *The Intuition Behind BL Model Portfolios* | Core BL framework |
| Idzorek (2005) — *A Step-by-Step Guide to the BL Model* | View construction |
| Fama & French (1993, 2015) — FF3 / FF5 | Factor model |
| Carhart (1997) — Momentum factor | MOM extension to FF6 |
| Brinson & Fachler (1985) — *Measuring Non-US Equity Performance* | Sector attribution |
| Grinold & Kahn (1999) — *Active Portfolio Management* | IC, GK alpha, MCAR |
