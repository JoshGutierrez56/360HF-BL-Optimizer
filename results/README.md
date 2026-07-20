# Results

This directory is the committed output of:

```bash
python run_optimizer.py --synthetic --seed 42
```

The inputs are deterministic and illustrative. They are not the 360 Huntington Fund’s holdings, performance, forecasts, or analyst recommendations.

Key outputs:

- [`tables/summary.csv`](tables/summary.csv): headline optimizer diagnostics
- [`tables/optimal_weights.csv`](tables/optimal_weights.csv): optimized weights
- [`tables/trade_list.csv`](tables/trade_list.csv): changes from illustrative current weights
- [`tables/bl_returns.csv`](tables/bl_returns.csv): FF6 prior and BL posterior
- [`tables/brinson_sector.csv`](tables/brinson_sector.csv): ex-ante synthetic sector attribution
- [`tables/factor_attribution.csv`](tables/factor_attribution.csv): FF6 contribution decomposition
- [`figures/`](figures/): eight generated charts

Headline result: 9.40% expected return, 0.90% active return, 1.37% tracking error, and 0.653 information ratio with 21.0% turnover. These are model outputs on synthetic inputs, not realized performance.
