from __future__ import annotations

import argparse
import datetime as dt
import logging
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from statsmodels.stats import diagnostic
from statsmodels.tsa.stattools import adfuller

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PLOTS_DIR = PROJECT_ROOT / "plots_tables"
REPORTS_DIR = PROJECT_ROOT / "reports"

START_DATE = dt.date(1994, 1, 3)
END_DATE = dt.date(2020, 12, 31)
EXPLORATORY_START = dt.date(1994, 1, 3)
EXPLORATORY_END = dt.date(1999, 12, 31)
EVAL_START = dt.date(2000, 1, 3)
EVAL_END = dt.date(2020, 12, 31)

TICKERS = (
    "MMM",
    "AA",
    "AXP",
    "BA",
    "CAT",
    "DD",
    "XOM",
    "IBM",
    "INTC",
    "JNJ",
    "JPM",
    "MCD",
    "MRK",
    "MSFT",
    "PFE",
    "PG",
    "KO",
    "HD",
    "DIS",
    "RTX",
    "VZ",
    "WMT",
)

LAMBDAS = np.round(np.arange(0.01, 1.0, 0.01), 2)
HORIZONS = (5, 10, 21)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def ensure_dirs() -> None:
    for path in (DATA_DIR, PLOTS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def _console_log_path() -> Path:
    return REPORTS_DIR / "console_output.txt"


def start_run_log() -> int:
    path = _console_log_path()
    run_id = 1
    if path.exists():
        text = path.read_text(encoding="utf-8")
        run_id = text.count("Run #") + 1
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"Run #{run_id} - {dt.datetime.now():%Y-%m-%d %H:%M:%S}\n")
    return run_id


def append_to_log(text: str) -> None:
    path = _console_log_path()
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def download_adj_close(recompute: bool = False) -> pd.DataFrame:
    raw_path = DATA_DIR / "adj_close_raw.csv"
    if raw_path.exists() and not recompute:
        return _read_csv(raw_path)

    end_plus = END_DATE + dt.timedelta(days=1)
    data = yf.download(
        list(TICKERS),
        start=START_DATE,
        end=end_plus,
        auto_adjust=False,
        progress=False,
        group_by="column",
    )
    if data.empty:
        raise RuntimeError("Yahoo Finance download returned no data.")

    if isinstance(data.columns, pd.MultiIndex):
        if "Adj Close" not in data.columns.get_level_values(0):
            raise RuntimeError("Adj Close column missing from Yahoo Finance response.")
        adj = data["Adj Close"]
    else:
        if "Adj Close" not in data.columns:
            raise RuntimeError("Adj Close column missing from Yahoo Finance response.")
        adj = data["Adj Close"].to_frame(name=TICKERS[0])

    missing = [ticker for ticker in TICKERS if ticker not in adj.columns]
    if missing:
        raise RuntimeError(f"Missing tickers in Yahoo Finance response: {missing}")

    adj = adj.loc[:, list(TICKERS)]
    adj.to_csv(raw_path)
    return adj


def align_adj_close(adj_close: pd.DataFrame, recompute: bool = False) -> pd.DataFrame:
    aligned_path = DATA_DIR / "adj_close_aligned.csv"
    if aligned_path.exists() and not recompute:
        return _read_csv(aligned_path)

    aligned = adj_close.dropna(how="any").sort_index()
    aligned.to_csv(aligned_path)
    return aligned


def compute_log_returns(adj_close: pd.DataFrame, recompute: bool = False) -> pd.DataFrame:
    returns_path = DATA_DIR / "log_returns.csv"
    if returns_path.exists() and not recompute:
        return _read_csv(returns_path)

    log_returns = np.log(adj_close).diff().dropna()
    log_returns.to_csv(returns_path)
    return log_returns


def get_log_returns(recompute: bool = False) -> pd.DataFrame:
    raw = download_adj_close(recompute=recompute)
    aligned = align_adj_close(raw, recompute=recompute)
    return compute_log_returns(aligned, recompute=recompute)


def exploratory_analysis(
    returns: pd.DataFrame,
    start_date: dt.date,
    end_date: dt.date,
) -> pd.DataFrame:
    subset = returns.loc[pd.Timestamp(start_date): pd.Timestamp(end_date)]
    rows: list[dict[str, float | str]] = []

    for ticker in returns.columns:
        series = subset[ticker].dropna()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shapiro_stat, shapiro_p = stats.shapiro(series)
        arch_stat, arch_p, _, _ = diagnostic.het_arch(series, nlags=20)
        adf_stat, adf_p, _, _, _, _ = adfuller(series, autolag="AIC")

        rows.append(
            {
                "Ticker": ticker,
                "Shapiro_W": float(shapiro_stat),
                "Shapiro_p": float(shapiro_p),
                "ARCH_LM": float(arch_stat),
                "ARCH_p": float(arch_p),
                "ADF_stat": float(adf_stat),
                "ADF_p": float(adf_p),
            }
        )

    return pd.DataFrame(rows)


def diebold_mariano(differential: np.ndarray, lag: int) -> tuple[float, float]:
    d = np.asarray(differential, dtype=float)
    n = d.size
    if n < 2:
        return float("nan"), float("nan")

    mean_d = d.mean()
    d_centered = d - mean_d
    gamma0 = float(np.dot(d_centered, d_centered) / n)

    lag = max(int(lag), 0)
    var = gamma0
    for k in range(1, lag + 1):
        cov = float(np.dot(d_centered[k:], d_centered[:-k]) / n)
        weight = 1.0 - k / (lag + 1.0)
        var += 2.0 * weight * cov

    var_mean = var / n
    if var_mean <= 0:
        return float("nan"), float("nan")

    dm_stat = mean_d / np.sqrt(var_mean)
    p_value = 2.0 * stats.norm.sf(abs(dm_stat))
    return float(dm_stat), float(p_value)


def compute_ewma_results(
    returns: pd.DataFrame,
    lambdas: np.ndarray,
    horizons: tuple[int, ...],
    eval_start: dt.date,
    eval_end: dt.date,
) -> dict[int, dict[str, object]]:
    returns = returns.sort_index()
    dates = returns.index
    eval_mask = (dates >= pd.Timestamp(eval_start)) & (dates <= pd.Timestamp(eval_end))

    r = returns.to_numpy(dtype=float)
    n_assets = r.shape[1]
    tri_i, tri_j = np.triu_indices(n_assets)

    lambdas = np.asarray(lambdas, dtype=float)
    lam = lambdas.reshape(-1, 1, 1)
    one_minus = (1.0 - lambdas).reshape(-1, 1, 1)

    sigma_queues = {h: deque(maxlen=h + 1) for h in horizons}
    rolling_sums = {h: np.zeros((n_assets, n_assets), dtype=float) for h in horizons}
    x_queues = {h: deque() for h in horizons}
    se_lists = {h: [] for h in horizons}
    date_lists = {h: [] for h in horizons}

    sigma = None
    for t in range(r.shape[0]):
        x_t = np.outer(r[t], r[t])
        if t == 0:
            sigma = np.repeat(x_t[None, :, :], lambdas.size, axis=0)
        else:
            sigma = lam * sigma + one_minus * x_t

        for h in horizons:
            sigma_queues[h].append(sigma)

            if len(x_queues[h]) == h:
                oldest = x_queues[h].popleft()
                rolling_sums[h] -= oldest
            x_queues[h].append(x_t)
            rolling_sums[h] += x_t

            if t >= h and eval_mask[t]:
                sigma_old = sigma_queues[h][0]
                c_real = rolling_sums[h]
                diff = h * sigma_old - c_real[None, :, :]
                se_vec = np.sum(diff[:, tri_i, tri_j] ** 2, axis=1)
                se_lists[h].append(se_vec)
                date_lists[h].append(dates[t])

    results: dict[int, dict[str, object]] = {}
    for h in horizons:
        se_matrix = np.vstack(se_lists[h])
        dates_eval = pd.DatetimeIndex(date_lists[h])
        mse_by_lambda = se_matrix.mean(axis=0)
        lambda_star_idx = int(np.argmin(mse_by_lambda))
        lambda_star = float(lambdas[lambda_star_idx])
        lambda_star_series = lambdas[se_matrix.argmin(axis=1)]
        results[h] = {
            "horizon": h,
            "lambdas": lambdas,
            "dates": dates_eval,
            "se_matrix": se_matrix,
            "mse_by_lambda": mse_by_lambda,
            "lambda_star": lambda_star,
            "lambda_star_idx": lambda_star_idx,
            "lambda_star_series": lambda_star_series,
        }

    return results


def time_varying_comparison(result: dict[str, object]) -> dict[str, float | int]:
    se = np.asarray(result["se_matrix"], dtype=float)
    lambda_star_idx_series = se.argmin(axis=1)

    lambda_star_idx = int(result["lambda_star_idx"])
    se_fixed = se[:, lambda_star_idx]
    row_idx = np.arange(1, se.shape[0])
    se_timevary = se[row_idx, lambda_star_idx_series[:-1]]
    se_fixed_aligned = se_fixed[row_idx]

    mse_fixed = float(se_fixed_aligned.mean())
    mse_timevary = float(se_timevary.mean())

    d_t = se_fixed_aligned - se_timevary
    dm_stat, p_value = diebold_mariano(d_t, lag=int(result["horizon"]) - 1)

    return {
        "N": int(se_timevary.shape[0]),
        "MSE_fixed": mse_fixed,
        "MSE_timevary": mse_timevary,
        "DM_stat": float(dm_stat),
        "p_value": float(p_value),
    }


def plot_mse_curve(
    lambdas: np.ndarray,
    mse: np.ndarray,
    lambda_star: float,
    title: str,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lambdas, mse, color="navy", lw=2)
    ax.axvline(
        lambda_star,
        color="crimson",
        linestyle="--",
        lw=1.5,
        label=f"lambda*={lambda_star:.2f}",
    )
    ax.set_title(title)
    ax.set_xlabel("lambda")
    ax.set_ylabel("MSE")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_mse_curves_two(
    lambdas: np.ndarray,
    mse_t5: np.ndarray,
    mse_t10: np.ndarray,
    lambda_star_5: float,
    lambda_star_10: float,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    axes[0].plot(lambdas, mse_t5, color="navy", lw=2)
    axes[0].axvline(lambda_star_5, color="crimson", linestyle="--", lw=1.5)
    axes[0].set_title("MSE vs lambda (T=5)")
    axes[0].set_xlabel("lambda")
    axes[0].set_ylabel("MSE")

    axes[1].plot(lambdas, mse_t10, color="navy", lw=2)
    axes[1].axvline(lambda_star_10, color="crimson", linestyle="--", lw=1.5)
    axes[1].set_title("MSE vs lambda (T=10)")
    axes[1].set_xlabel("lambda")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_time_varying_lambda(
    dates: pd.DatetimeIndex,
    lambda_series: np.ndarray,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(dates, lambda_series, color="teal", lw=1)
    ax.set_title("Time-varying optimal lambda (T=21)")
    ax.set_xlabel("Date")
    ax.set_ylabel("lambda*")
    ax.set_ylim(0.0, 1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_pipeline(recompute: bool = False, make_plots: bool = False) -> None:
    ensure_dirs()
    run_id = start_run_log()
    append_to_log(f"Run {run_id}: starting EWMA replication pipeline")

    logger.info("Loading data")
    returns = get_log_returns(recompute=recompute)
    append_to_log(
        f"Loaded returns: {returns.index.min().date()} to {returns.index.max().date()}"
    )

    logger.info("Running exploratory analysis (1994-1999)")
    table2 = exploratory_analysis(returns, EXPLORATORY_START, EXPLORATORY_END)
    table2_path = PLOTS_DIR / "table2_exploratory.csv"
    table2.to_csv(table2_path, index=False)
    append_to_log(f"Saved Table 2 to {table2_path}")

    logger.info("Running EWMA experiments")
    results = compute_ewma_results(returns, LAMBDAS, HORIZONS, EVAL_START, EVAL_END)

    summary_rows = []
    for horizon, result in results.items():
        mse_df = pd.DataFrame(
            {"lambda": result["lambdas"], "MSE": result["mse_by_lambda"]}
        )
        mse_path = PLOTS_DIR / f"mse_by_lambda_T{horizon}.csv"
        mse_df.to_csv(mse_path, index=False)
        append_to_log(f"Saved MSE curve to {mse_path}")

        summary_rows.append(
            {
                "Horizon": horizon,
                "lambda_star": result["lambda_star"],
                "MSE_min": float(result["mse_by_lambda"][result["lambda_star_idx"]]),
                "W": int(result["se_matrix"].shape[0]),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("Horizon")
    summary_path = PLOTS_DIR / "lambda_star_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    append_to_log(f"Saved lambda summary to {summary_path}")

    if 21 in results:
        t21 = results[21]
        timevary_df = pd.DataFrame(
            {"Date": t21["dates"], "lambda_star": t21["lambda_star_series"]}
        )
        timevary_path = PLOTS_DIR / "lambda_star_timevarying_T21.csv"
        timevary_df.to_csv(timevary_path, index=False)
        append_to_log(f"Saved time-varying lambda series to {timevary_path}")

    logger.info("Computing time-varying comparison and DM test")
    table3_rows = []
    for horizon, result in results.items():
        comparison = time_varying_comparison(result)
        table3_rows.append(
            {
                "Horizon": horizon,
                "MSE_fixed": comparison["MSE_fixed"],
                "MSE_timevary": comparison["MSE_timevary"],
                "DM_stat": comparison["DM_stat"],
                "p_value": comparison["p_value"],
                "N": comparison["N"],
            }
        )

    table3_df = pd.DataFrame(table3_rows).sort_values("Horizon")
    table3_path = PLOTS_DIR / "table3_timevarying_dm.csv"
    table3_df.to_csv(table3_path, index=False)
    append_to_log(f"Saved Table 3 to {table3_path}")

    if make_plots:
        logger.info("Generating plots")
        if 21 in results:
            t21 = results[21]
            plot_mse_curve(
                t21["lambdas"],
                t21["mse_by_lambda"],
                float(t21["lambda_star"]),
                "MSE vs lambda (T=21)",
                PLOTS_DIR / "fig1b_mse_T21.png",
            )
            plot_time_varying_lambda(
                t21["dates"],
                t21["lambda_star_series"],
                PLOTS_DIR / "fig1a_timevarying_T21.png",
            )
        if 5 in results and 10 in results:
            t5 = results[5]
            t10 = results[10]
            plot_mse_curves_two(
                t5["lambdas"],
                t5["mse_by_lambda"],
                t10["mse_by_lambda"],
                float(t5["lambda_star"]),
                float(t10["lambda_star"]),
                PLOTS_DIR / "fig2_mse_T5_T10.png",
            )
        append_to_log("Saved plots to plots_tables/")

    logger.info("Pipeline completed")
    append_to_log("Pipeline completed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replicate EWMA volatility forecasting experiments"
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Re-download data and recompute outputs",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate and save plots",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(recompute=args.recompute, make_plots=args.plot)


if __name__ == "__main__":
    main()
