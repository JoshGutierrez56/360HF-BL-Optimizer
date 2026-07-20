# 360HF Black-Litterman FF6 Optimizer

A portfolio-research pipeline that combines an FF6 factor covariance model, Black-Litterman analyst views, constrained optimization, Brinson-Fachler sector attribution, and factor attribution.

The repository now works immediately after cloning. The private 360 Huntington Fund workbook remains optional; a deterministic synthetic mode exercises the complete pipeline without proprietary data.

## Verified result

`python run_optimizer.py --synthetic` completed on the committed seed-42 illustrative dataset with:

- 16 assets and 12 Black-Litterman views
- 9.40% ex-ante expected return
- 0.90% ex-ante active return
- 1.37% tracking error
- 0.653 information ratio
- 0.977 portfolio beta
- 21.0% one-way turnover
- successful SLSQP solve

These are **deterministic synthetic demonstration results**, not live fund performance and not a historical backtest. The complete tables and figures are committed under [`results/`](results/README.md).

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest -q
python run_optimizer.py --synthetic
```

To use an authorized workbook:

```bash
python run_optimizer.py --workbook path/to/360HF_Evaluation_Dashboard_Apr2026.xlsx
```

The workbook is not included because it may contain proprietary fund information.

## Model

1. Estimate annualized asset covariance as `B Λ Bᵀ + D` from FF6 exposures.
2. Form an FF6 expected-return prior.
3. Translate analyst signals into absolute Black-Litterman views with conviction-scaled uncertainty.
4. Optimize a long-only portfolio subject to an 8% position cap, beta bounds, tracking-error cap, and turnover cap.
5. Produce sector and factor attribution plus eight report figures.

## Repository layout

```text
src/hf360/       model, optimizer, attribution, and chart code
tests/           20 mathematical unit tests
results/         committed deterministic result bundle
run_optimizer.py command-line pipeline
```

## Real-data upgrade assessment

**Status: authorized-workbook path works and the WRDS covariance adapter is ready; live results are pending login.**

- The existing `--workbook` path already accepts real holdings, benchmark weights, factor betas, factor returns, analyst signals, and optimizer settings in the expected 360HF workbook layout.
- `src/hf360/data/wrds.py` now sources bounded CRSP `RET` plus `DLRET` histories and replaces the covered covariance submatrix while preserving the FF6 fallback for Cash or unresolved securities.
- Licensed news can be converted into Black-Litterman views only under a frozen, lagged signal specification. Options data is not required for the core optimizer, although it could support a separate implied-risk or tail-risk overlay.
- Real evaluation also requires dated benchmark constituents, sector classifications, realistic turnover costs, an untouched holdout period, and reconciliation against the fund's official performance and attribution definitions.

No WRDS credentials, licensed rows, proprietary holdings, or raw news/options records should be committed. Store only code, sanitized schemas, aggregate diagnostics, and reproducible non-restricted result summaries.

### Credentialed setup

Prepare and inspect the plan without connecting:

```bash
pip install -r requirements-live.txt
python scripts/check_wrds_access.py
```

At the PC, run the metadata-only login check first:

```bash
python scripts/check_wrds_access.py --live --dataset legacy
```

After the table profile is confirmed, the authorized workbook can use CRSP covariance inputs:

```bash
python run_optimizer.py --workbook path/to/authorized.xlsx --wrds-returns --wrds-start 2010-01-01 --wrds-end 2024-12-31
```

This does not create a historical performance backtest. It replaces a risk input in the existing optimizer and must be evaluated separately with dated holdings, benchmark constituents, and realized returns.

## Limitations

- Synthetic inputs are designed for reproducibility and software validation, not alpha validation.
- Ex-ante metrics depend on factor premia and analyst-view assumptions.
- Attribution from a private workbook should be reviewed against the workbook’s definitions before investment use.
- This is research software, not investment advice.
