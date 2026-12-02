import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf


CSV_PATH = "bse_stocks.csv"
BATCH_SIZE = 40
BATCH_SLEEP_SECONDS = 2.0
MAX_RETRIES = 2
MIN_PRICE = 15.0
MIN_TURNOVER_RS = 2_500_000.0  # ₹25 lakh daily turnover filter when available
BOTTOM_TOLERANCE = 0.035        # ~3.5% tolerance between first and second bottom
LOOKBACK_DAYS = 140
MIN_BARS_REQUIRED = 65


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss != 0.0, 100.0)


def load_filtered_bse_tickers(csv_path: str) -> Tuple[List[str], int, int]:
    df = pd.read_csv(csv_path, dtype=str, low_memory=False)
    if "FinInstrmId" not in df.columns:
        raise ValueError(f"'FinInstrmId' column not found in {csv_path}. Columns: {list(df.columns)}")

    df["FinInstrmId"] = df["FinInstrmId"].astype(str).str.strip()
    df = df[df["FinInstrmId"].str.len() > 0].copy()
    total_raw = len(df)

    # Filter out obvious non-equity series/instrument types if present in UDiFF
    for col in ("SctySrs", "FinInstrmTp", "InstrmTp", "InstrTp", "Series"):
        if col in df.columns:
            vals = df[col].astype(str).str.strip().str.upper()
            non_empty = vals[vals != ""]
            if not non_empty.empty:
                # Keep standard equity indicators when present
                equity_mask = vals.isin({"EQ", "B", "T", "X", "M", "SM", "ST", "STC", "IT"})
                if equity_mask.any():
                    df = df[equity_mask].copy()
            break

    # Apply price and turnover filters when UDiFF price/turnover columns exist
    close_col = next((c for c in ("ClsPric", "LastPric", "PrvsClsgPric", "Close") if c in df.columns), None)
    turn_col = next((c for c in ("TtlTrfVal", "TtlTradgVal", "Turnover", "Val") if c in df.columns), None)

    if close_col is not None:
        prices = pd.to_numeric(df[close_col], errors="coerce")
        df = df[prices >= MIN_PRICE].copy()

    if turn_col is not None:
        turnover = pd.to_numeric(df.loc[df.index, turn_col], errors="coerce")
        df = df[turnover >= MIN_TURNOVER_RS].copy()

    codes = df["FinInstrmId"].drop_duplicates().tolist()
    tickers = [f"{code}.BO" if not code.endswith(".BO") else code for code in codes]
    return tickers, total_raw, len(tickers)


def extract_ticker_df(raw_data: pd.DataFrame, ticker: str, single_ticker: bool) -> Optional[pd.DataFrame]:
    if raw_data is None or raw_data.empty:
        return None

    try:
        if single_ticker:
            df = raw_data.copy()
        else:
            if isinstance(raw_data.columns, pd.MultiIndex):
                level0 = set(raw_data.columns.get_level_values(0))
                level1 = set(raw_data.columns.get_level_values(1))
                if ticker in level0:
                    df = raw_data[ticker].copy()
                elif ticker in level1:
                    df = raw_data.xs(ticker, level=1, axis=1).copy()
                else:
                    return None
            else:
                return None
    except Exception:
        return None

    required_cols = {"High", "Low", "Close"}
    if not required_cols.issubset(set(df.columns)):
        return None

    df = df.dropna(subset=["High", "Low", "Close"]).copy()
    if len(df) < MIN_BARS_REQUIRED:
        return None

    return df.tail(LOOKBACK_DAYS).copy()


def detect_double_bottom_setup(df: pd.DataFrame) -> Optional[Dict[str, float]]:
    highs = df["High"].astype(float).to_numpy()
    lows = df["Low"].astype(float).to_numpy()
    closes = df["Close"].astype(float).to_numpy()

    sma50_series = pd.Series(closes).rolling(50).mean()
    rsi14_series = compute_rsi(pd.Series(closes), period=14)

    latest_close = float(closes[-1])
    latest_sma50 = float(sma50_series.iloc[-1])
    latest_rsi14 = float(rsi14_series.iloc[-1])

    if any(math.isnan(x) or math.isinf(x) for x in (latest_close, latest_sma50, latest_rsi14)):
        return None

    # Require price above or right around 50 SMA and healthy RSI momentum
    if latest_close < latest_sma50 * 0.98 or latest_rsi14 < 45.0 or latest_rsi14 > 75.0:
        return None

    n = len(lows)
    # Search for two distinct swing lows ("W" bottom) within the recent window
    # Bottom 1 in an earlier window, Bottom 2 in a more recent window, separated by at least 5 bars
    search_start = max(10, n - 90)
    best_setup: Optional[Dict[str, float]] = None

    for i in range(search_start, n - 12):
        # Local trough check for Bottom 1
        if lows[i] > lows[i - 1] or lows[i] > lows[i + 1]:
            continue
        b1 = float(lows[i])
        if b1 <= 0:
            continue

        for j in range(i + 5, n - 2):
            # Local trough check for Bottom 2
            if lows[j] > lows[j - 1] or lows[j] > lows[j + 1]:
                continue
            b2 = float(lows[j])

            diff_pct = abs(b2 - b1) / b1
            if diff_pct > BOTTOM_TOLERANCE:
                continue

            # Neckline is the highest High between Bottom 1 and Bottom 2 (or up to latest bar)
            neckline = float(np.max(highs[i : max(j + 1, n - 1)]))
            trough_low = min(b1, b2)

            if neckline <= trough_low * 1.03:
                continue

            # Price should be approaching (within ~8% below) or breaking out above the neckline
            if latest_close < neckline * 0.92 or latest_close > neckline * 1.12:
                continue

            breakout_price = round(neckline * 1.003, 2)
            stop_loss = round(trough_low * 0.985, 2)
            pattern_height = neckline - trough_low
            target_price = round(neckline + pattern_height, 2)

            if stop_loss >= breakout_price or target_price <= breakout_price:
                continue

            proximity_score = abs(latest_close - neckline) / neckline
            if best_setup is None or proximity_score < best_setup["proximity_score"]:
                best_setup = {
                    "close": round(latest_close, 2),
                    "sma50": round(latest_sma50, 2),
                    "rsi14": round(latest_rsi14, 1),
                    "bottom1": round(b1, 2),
                    "bottom2": round(b2, 2),
                    "diff_pct": round(diff_pct * 100.0, 2),
                    "neckline": round(neckline, 2),
                    "breakout": breakout_price,
                    "stop_loss": stop_loss,
                    "target": target_price,
                    "proximity_score": proximity_score,
                }

    return best_setup


def download_batch_with_retry(batch: List[str]) -> Optional[pd.DataFrame]:
    for attempt in range(MAX_RETRIES + 1):
        try:
            data = yf.download(
                tickers=batch,
                period="7mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if data is not None and not data.empty:
                return data
        except Exception as exc:
            msg = str(exc).lower()
            if "rate limit" in msg or "too many requests" in msg:
                backoff = BATCH_SLEEP_SECONDS * (attempt + 2) * 2
                time.sleep(backoff)
                continue
        if attempt < MAX_RETRIES:
            time.sleep(BATCH_SLEEP_SECONDS)
    return None


def send_telegram_message(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Telegram credentials not set; skipping Telegram notification.")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    # Telegram message limit is 4096 chars; split cleanly if needed
    chunks = [text[i : i + 3900] for i in range(0, len(text), 3900)]
    for chunk in chunks:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": chunk, "parse_mode": "HTML"},
            timeout=20,
        )
        resp.raise_for_status()


def main() -> None:
    tickers, total_raw, filtered_count = load_filtered_bse_tickers(CSV_PATH)
    print(f"Loaded {total_raw} raw rows from {CSV_PATH}; filtered to {filtered_count} liquid BSE tickers.")

    matches: List[Tuple[str, Dict[str, float]]] = []
    scanned_count = 0

    for idx in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[idx : idx + BATCH_SIZE]
        batch_data = download_batch_with_retry(batch)
        if batch_data is not None:
            for ticker in batch:
                scanned_count += 1
                df = extract_ticker_df(batch_data, ticker, single_ticker=(len(batch) == 1))
                if df is None:
                    continue
                setup = detect_double_bottom_setup(df)
                if setup is not None:
                    matches.append((ticker, setup))
        else:
            scanned_count += len(batch)

        if idx + BATCH_SIZE < len(tickers):
            time.sleep(BATCH_SLEEP_SECONDS)

    print(f"Scanned {scanned_count} tickers. Matched {len(matches)} Double Bottom + 50 SMA + RSI setups.")

    if matches:
        lines = [f"<b>BSE Double Bottom Setups ({len(matches)} found)</b>\n"]
        for ticker, s in matches[:15]:
            lines.append(
                f"<b>{ticker}</b> | Close: ₹{s['close']} | RSI(14): {s['rsi14']} | SMA(50): ₹{s['sma50']}\n"
                f"W-Bottoms: ₹{s['bottom1']} / ₹{s['bottom2']} ({s['diff_pct']}% diff) | Neckline: ₹{s['neckline']}\n"
                f"Trigger: <b>₹{s['breakout']}</b> | SL: <b>₹{s['stop_loss']}</b> | Target: <b>₹{s['target']}</b>\n"
            )
        send_telegram_message("\n".join(lines))
    else:
        print("No BSE stocks matched the Double Bottom + 50 SMA + RSI criteria today.")
        send_telegram_message(
            f"<b>BSE Double Bottom Scanner</b>\n"
            f"Filtered & scanned <b>{scanned_count}</b> of {total_raw} Bhavcopy tickers.\n"
            f"No matching Double Bottom + 50 SMA + RSI setups today."
        )


if __name__ == "__main__":
    main()
    
