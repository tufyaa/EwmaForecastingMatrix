# EWMA Volatility Forecasting Replication

This project replicates the paper "Asset volatility forecasting: The optimal decay parameter in the EWMA model" (Araneda, 2021).
It downloads daily adjusted close prices for the 22 Dow Jones Industrial Average constituents, computes log returns,
and reproduces the exploratory tests, EWMA MSE curves, and time-varying lambda experiment.

No out-of-sample extension is included.

## Project structure

```
.
|-- paper/                       # source PDF
|-- data/                        # cached CSVs (adj close, aligned, log returns)
|-- plots_tables/                # tables and figures (CSV/PNG)
|-- reports/                     # console log
|-- ewma_forecasting.py          # single-file implementation + CLI
|-- requirements.txt
`-- README.md
```

## Quick start

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the pipeline:

   ```bash
   python ewma_forecasting.py --recompute --plot
   ```

Outputs are written to `plots_tables/` and `reports/console_output.txt`.

## Outputs

- `plots_tables/table2_exploratory.csv` (Shapiro-Wilk, ARCH LM(20), ADF)
- `plots_tables/mse_by_lambda_T5.csv`, `..._T10.csv`, `..._T21.csv`
- `plots_tables/lambda_star_summary.csv`
- `plots_tables/lambda_star_timevarying_T21.csv`
- `plots_tables/table3_timevarying_dm.csv`
- `plots_tables/fig1a_timevarying_T21.png`
- `plots_tables/fig1b_mse_T21.png`
- `plots_tables/fig2_mse_T5_T10.png`

Expected checkpoints from the paper:
- lambda*_5 ~ 0.92
- lambda*_10 ~ 0.95
- lambda*_21 ~ 0.98

## Notes

- Data source: Yahoo Finance adjusted close prices.
- All series are aligned to common trading dates before computing log returns.
- EWMA forecasts use data available up to T days earlier (no look-ahead).
