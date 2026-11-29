"""Download prices, convert to daily simple returns, and split into train/test.

Assets (all downloaded with yfinance, USD, total return: dividends and coupons included):
  - SP500 : ^SP500TR (S&P 500 total return index; experiments E1-E5 used ^GSPC, without dividends)
  - BONDS : AGG (iShares US Aggregate Bond ETF, adjusted close)
The VIX (^VIX) is loaded separately as a level, not a return: it is a condition, not an asset.

To add an asset, add one line to YF_TICKERS, e.g. "GOLD": "GLD".
OSEBX (Norway) is not on Yahoo before 2013; the CSV loader is kept below, commented out.
"""
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
YF_CACHE = DATA_DIR / "yf_close.csv"  # one column per Yahoo ticker (yf_prices.csv is the old ^GSPC cache)
HOLDOUT_CACHE = DATA_DIR / "yf_close_holdout.csv"  # the holdout download, kept apart from the 2004-2024 data

YF_TICKERS = {"SP500": "^SP500TR", "BONDS": "AGG"}  # name -> Yahoo ticker
VIX_TICKER = "^VIX"
HOLDOUT_START = "2025-01-01"  # 2025 onwards is a final holdout: never downloaded or used
START, END = "2004-01-01", HOLDOUT_START  # END is exclusive in yfinance
SPLIT_DATE = "2018-12-31"  # train: up to and including this date, test: after
VAL_START = "2016-01-01"  # development: fit on data up to 2015, validate on 2016-2018

# --- OSEBX from CSV (disabled for now) ---------------------------------------------
# To re-enable: uncomment, add "OSEBX" to the column list in load_data(), and save the
# index history as data/osebx.csv (date + close columns).
#
# OSEBX_CSV = DATA_DIR / "osebx.csv"
# PRICE_COLUMNS = ["Close", "Adj Close", "Price", "Last", "Lukk"]
#
# def load_osebx(path=OSEBX_CSV):
#     """Read OSEBX closing prices from a CSV with a date column and a close/price column."""
#     path = Path(path)
#     if not path.exists():
#         raise FileNotFoundError(
#             f"{path} not found. Download the OSEBX history (2004-2024) as CSV from "
#             "Euronext Oslo Bors or Investing.com and save it there."
#         )
#     df = pd.read_csv(path, sep=None, engine="python")  # sep=None sniffs ; or ,
#     date_col = next((c for c in df.columns if c.strip().lower() in ("date", "dato")), df.columns[0])
#     price_col = next((c for c in df.columns if c.strip() in PRICE_COLUMNS), None)
#     if price_col is None:
#         raise ValueError(f"No price column found in {path}; columns are {list(df.columns)}")
#     prices = df[price_col]
#     if prices.dtype == object:  # e.g. "1,234.56" or "1 234,56"
#         prices = prices.str.replace(" ", "").str.replace(",", "", regex=False)
#     prices = pd.to_numeric(prices)
#     prices.index = pd.to_datetime(df[date_col])
#     return prices.sort_index().rename("OSEBX")[START:END]
# ------------------------------------------------------------------------------------


def download_close(refresh=False):
    """Adjusted close of every ticker (assets and VIX), one column per Yahoo ticker, cached in
    data/yf_close.csv. Columns are named by ticker, so changing a ticker can never reuse old data."""
    tickers = [*YF_TICKERS.values(), VIX_TICKER]
    if YF_CACHE.exists() and not refresh:
        cached = pd.read_csv(YF_CACHE, index_col=0, parse_dates=True)
        if set(tickers) <= set(cached.columns):
            return check_no_holdout(cached[tickers])
    raw = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)
    close = check_no_holdout(raw["Close"][tickers])
    DATA_DIR.mkdir(exist_ok=True)
    close.to_csv(YF_CACHE)
    return close


def download_prices(refresh=False):
    """Adjusted close prices of the assets, columns named as in YF_TICKERS."""
    close = download_close(refresh)
    return close[list(YF_TICKERS.values())].rename(columns={v: k for k, v in YF_TICKERS.items()})


def load_vix(refresh=False):
    """VIX closing level per day (a Series). The VIX of day t is known at the end of day t."""
    return download_close(refresh)[VIX_TICKER].dropna().rename("VIX")


def check_no_holdout(prices):
    """Stop if any data from the final holdout period (HOLDOUT_START onwards) is present."""
    if prices.index.max() >= pd.Timestamp(HOLDOUT_START):
        raise ValueError(f"Data from {HOLDOUT_START} or later found. That period is the final holdout "
                         "and must not be downloaded or used.")
    return prices


def compute_returns(prices):
    """Daily simple returns (P_t / P_{t-1} - 1) on days where all assets traded (different holidays are dropped)."""
    return prices.dropna().pct_change().dropna()


def split_train_test(returns, split_date=SPLIT_DATE):
    """Train = up to split_date, test = after. Fit models on train only."""
    return returns.loc[:split_date], returns.loc[split_date:].iloc[1:]


def load_holdout(refresh=False):
    """Simple returns of the assets in the final holdout, HOLDOUT_START up to the latest complete day.

    Used once, for the final holdout run (RESULTS.md). Downloaded separately (from December 2024, so
    the first holdout return has the previous close from the same download); the 2004-2024 data and
    its cache are not changed, so every model sees exactly the same history as before. The download
    is cached, so a rerun uses the same days.
    """
    tickers = list(YF_TICKERS.values())
    if HOLDOUT_CACHE.exists() and not refresh:
        close = pd.read_csv(HOLDOUT_CACHE, index_col=0, parse_dates=True)
    else:
        raw = yf.download(tickers, start="2024-12-01", auto_adjust=True, progress=False)
        close = raw["Close"][tickers]
        close = close[close.index < pd.Timestamp.today().normalize()]  # no partial bar for today
        DATA_DIR.mkdir(exist_ok=True)
        close.to_csv(HOLDOUT_CACHE)
    prices = close[tickers].rename(columns={v: k for k, v in YF_TICKERS.items()})
    return compute_returns(prices).loc[HOLDOUT_START:]


def load_data(refresh=False):
    """Download everything and return (train, test) DataFrames of simple returns."""
    return split_train_test(compute_returns(download_prices(refresh)))
