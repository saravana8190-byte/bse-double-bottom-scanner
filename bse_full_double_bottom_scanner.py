import contextlib
import io
import logging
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
MIN_PRICE = 20.0
MIN_TURNOVER_RS = 5_000_000.0  # ₹50 lakh daily turnover filter for cleaner equity liquidity
BOTTOM_TOLERANCE = 0.035        # ~3.5% tolerance between first and second bottom
LOOKBACK_DAYS = 140
MIN_BARS_REQUIRED = 65

ETF_KEYWORDS = (
    "ETF",
    "BEES",
    "IETF",
    "NIFTY",
    "SENSEX",
    "BANKEX",
    "NEXT50",
    "MID150",
    "SMALL250",
    "GOLD",
    "SILVER",
    "LIQUID",
    "GILT",
    "MON100",
    "MAFANG",
    "HNGSNGBEES",
    "SETF",
)


logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("yfinance").disabled = True


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss != 0.0, 100.0)


def detect_candlestick_signal(opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> str:
    if len(closes) < 2:
        return "Neutral"

    o1, h1, l1, c1 = opens[-2], highs[-2], lows[-2], closes[-2]
    o2, h2, l2, c2 = opens[-1], highs[-1], lows[-1], closes[-1]

    body2 = abs(c2 - o2)
    range2 = max(h2 - l2, 1e-6)
    lower_wick2 = min(o2, c2) - l2
    upper_wick2 = h2 - max(o2, c2)

    # Bullish engulfing after a red/pullback bar
    if c1 < o1 and c2 > o2 and o2 <= c1 * 1.005 and c2 >= o1 * 0.995 and body2 > range2 * 0.5:
        return "Bullish Engulfing"

    # Hammer / bullish rejection wick
    if c2 >= o2 and lower_wick2 >= body2 * 1.8 and upper_wick2 <= body2 * 0.5:
        return "Bullish Hammer"

    # Strong bullish expansion bar
    if c2 > o2 and body2 >= range2 * 0.65:
        return "Strong Bullish Candle"

    return "Constructive Close"


def load_equity_only_tickers(csv_path: str) -> Tuple[List[str], int, int]:
    df = pd.read_csv(csv_path, sep=None, engine="python", dtype=str)
    df.columns = [str(c).strip() for c in df.columns]

    if "FinInstrmId" not in df.columns:
        raise ValueError(f"'FinInstrmId' column not found in {csv_path}. Columns: {list(df.columns)}")

    df["FinInstrmId"] = df["FinInstrmId"].astype(str).str.strip()
    df = df[df["FinInstrmId"].str.len() > 0].copy()
    total_raw = len(df)

    # Keep Cash Market (CM) if Sgmt column is present
    if "Sgmt" in df.columns:
        sgmt_vals = df["Sgmt"].astype(str).str.strip().str.upper()
        if (sgmt_vals == "CM").any():
            df = df[sgmt_vals == "CM"].copy()

    # Keep regular equity instrument types/series when present, excluding debt/ETF/index groups
    for col in ("FinInstrmTp", "InstrmTp", "InstrTp"):
        if col in df.columns:
            tp_vals = df[col].astype(str).str.strip().str.upper()
            non_empty = tp_vals[tp_vals != ""]
            if not non_empty.empty:
                eq_tp = tp_vals.isin({"EQ", "STK", "EQUITY"})
                if eq_tp.any():
                    df = df[eq_tp].copy()
            break

    if "SctySrs" in df.columns:
        srs_vals = df["SctySrs"].astype(str).str.strip().str.upper()
        non_empty_srs = srs_vals[srs_vals != ""]
        if not non_empty_srs.empty:
            allowed_srs = {"EQ", "B", "T", "X", "M", "SM", "ST", "STC", "IT"}
            srs_mask = srs_vals.isin(allowed_srs)
            if srs_mask.any():
                df = df[srs_mask].copy()

    # Exclude non-equity ISINs (Indian operating company equity shares generally start with 'INE' and have '01' at chars 8-9)
    if "ISIN" in df.columns:
        isin_vals = df["ISIN"].astype(str).str.strip().str.upper()
        valid_isin_mask = isin_vals.str.len() == 12
        if valid_isin_mask.any():
            eq_isin_mask = isin_vals.str.startswith("INE") & (isin_vals.str[7:9] == "01")
            if eq_isin_mask.any():
                df = df[eq_isin_mask].copy()

    # Exclude ETFs / index funds by name or symbol keywords
    text_cols = [c for c in ("FinInstrmNm", "TckrSymb", "SctyNm", "Desc") if c in df.columns]
    if text_cols:
        combined_text = pd.Series("", index=df.index, dtype=str)
        for c in text_cols:
            combined_text = combined_text + " " + df[c].astype(str).str.upper()
        etf_mask = pd.Series(False, index=df.index)
        for kw in ETF_KEYWORDS:
            etf_mask = etf_mask | combined_text.str.contains(kw, regex=False)
        df = df[~etf_mask].copy()

    # Apply price and turnover filters when present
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

    required_cols = {"Open", "High", "Low", "Close"}
    if not required_cols.issubset(set(df.columns)):
        return None

    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < MIN_BARS_REQUIRED:
        return None

    return df.tail(LOOKBACK_DAYS).copy()


def detect_swing_setup(df: pd.DataFrame) -> Optional[Dict[str, object]]:
    opens = df["Open"].astype(float).to_numpy()
    highs = df["High"].astype(float).to_numpy()
    lows = df["Low"].astype(float).to_numpy()
    closes = df["Close"].astype(float).to_numpy()

    sma20_series = pd.Series(closes).rolling(20).mean()
    sma50_series = pd.Series(closes).rolling(50).mean()
    rsi14_series = compute_rsi(pd.Series(closes), period=14)

    latest_close = float(closes[-1])
    latest_sma20 = float(sma20_series.iloc[-1])
    latest_sma50 = float(sma50_series.iloc[-1])
    latest_rsi14 = float(rsi14_series.iloc[-1])

    if any(math.isnan(x) or math.isinf(x) for x in (latest_close, latest_sma20, latest_sma50, latest_rsi14)):
        return None

    # Require price aligned with 20 & 50 SMA and constructive 14-period RSI
    if latest_close < latest_sma50 * 0.98 or latest_close < latest_sma20 * 0.97:
        return None
    if latest_rsi14 < 48.0 or latest_rsi14 > 72.0:
        return None

    n = len(lows)
    search_start = max(10, n - 90)
    best_setup: Optional[Dict[str, object]] = None

    for i in range(search_start, n - 12):
        if lows[i] > lows[i - 1] or lows[i] > lows[i + 1]:
            continue
        b1 = float(lows[i])
        if b1 <= 0:
            continue

        for j in range(i + 5, n - 2):
            if lows[j] > lows[j - 1] or lows[j] > lows[j + 1]:
                continue
            b2 = float(lows[j])

            diff_pct = abs(b2 - b1) / b1
            if diff_pct > BOTTOM_TOLERANCE:
                continue

            neckline = float(np.max(highs[i : max(j + 1, n - 1)]))
            trough_low = min(b1, b2)

            if neckline <= trough_low * 1.03:
                continue

            # Price approaching (within ~7% below) or breaking cleanly above neckline
            if latest_close < neckline * 0.93 or latest_close > neckline * 1.08:
                continue

            # Fibonacci retracement & extension levels across the swing leg (trough_low -> neckline)
            swing_range = neckline - trough_low
            fib_382 = round(neckline - 0.382 * swing_range, 2)
            fib_618 = round(neckline - 0.618 * swing_range, 2)
            fib_ext_1272 = round(trough_low + 1.272 * swing_range, 2)
            fib_ext_1618 = round(trough_low + 1.618 * swing_range, 2)

            breakout_price = round(neckline * 1.003, 2)
            stop_loss = round(min(trough_low * 0.985, fib_618 * 0.985), 2)
            measured_target = round(neckline + swing_range, 2)
            target_price = round(min(measured_target, fib_ext_1618), 2)

            if stop_loss >= breakout_price or target_price <= breakout_price:
                continue

            candle_signal = detect_candlestick_signal(opens, highs, lows, closes)
            proximity_score = abs(latest_close - neckline) / neckline

            if best_setup is None or proximity_score < float(best_setup["proximity_score"]):
                best_setup = {
                    "close": round(latest_close, 2),
                    "sma20": round(latest_sma20, 2),
                    "sma50": round(latest_sma50, 2),
                    "rsi14": round(latest_rsi14, 1),
                    "bottom1": round(b1, 2),
                    "bottom2": round(b2, 2),
                    "diff_pct": round(diff_pct * 100.0, 2),
                    "neckline": round(neckline, 2),
                    "fib_382": fib_382,
                    "fib_618": fib_618,
                    "fib_ext_1272": fib_ext_1272,
                    "candle": candle_signal,
                    "breakout": breakout_price,
                    "stop_loss": stop_loss,
                    "target": target_price,
                    "proximity_score": proximity_score,
                }

    return best_setup


def download_batch_with_retry(batch: List[str]) -> Optional[pd.DataFrame]:
    for attempt in range(MAX_RETRIES + 1):
        try:
            sink_out, sink_err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(sink_out), contextlib.redirect_stderr(sink_err):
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
                time.sleep(BATCH_SLEEP_SECONDS * (attempt + 2) * 2)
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
    chunks = [text[i : i + 3900] for i in range(0, len(text), 3900)]
    for chunk in chunks:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": chunk, "parse_mode": "HTML"},
            timeout=20,
        )
        resp.raise_for_status()


def main() -> None:
    tickers, total_raw, filtered_count = load_equity_only_tickers(CSV_PATH)
    print(f"Loaded {total_raw} raw rows from {CSV_PATH}; filtered to {filtered_count} liquid BSE equities (ETFs excluded).")

    matches: List[Tuple[str, Dict[str, object]]] = []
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
                setup = detect_swing_setup(df)
                if setup is not None:
                    matches.append((ticker, setup))
        else:
            scanned_count += len(batch)

        if idx + BATCH_SIZE < len(tickers):
            time.sleep(BATCH_SLEEP_SECONDS)

    print(f"Scanned {scanned_count} equities. Matched {len(matches)} swing setups.")

    if matches:
        lines = [f"<b>BSE Equity Swing Setups ({len(matches)} found)</b>\n"]
        for ticker, s in matches[:15]:
            lines.append(
                f"<b>{ticker}</b> | Close: ₹{s['close']} | RSI(14): {s['rsi14']} | SMA20/50: ₹{s['sma20']}/₹{s['sma50']}\n"
                f"W-Bottoms: ₹{s['bottom1']} / ₹{s['bottom2']} ({s['diff_pct']}% diff) | Neckline: ₹{s['neckline']}\n"
                f"Fib 38.2/61.8: ₹{s['fib_382']}/₹{s['fib_618']} | Fib 1.272: ₹{s['fib_ext_1272']} | Candle: {s['candle']}\n"
                f"Trigger: <b>₹{s['breakout']}</b> | SL: <b>₹{s['stop_loss']}</b> | Target: <b>₹{s['target']}</b>\n"
            )
        send_telegram_message("\n".join(lines))
    else:
        print("No BSE equities matched the swing criteria today.")
        send_telegram_message(
            f"<b>BSE Equity Swing Scanner</b>\n"
            f"Filtered & scanned <b>{scanned_count}</b> equities out of {total_raw} Bhavcopy rows (ETFs excluded).\n"
            f"No matching Double Bottom + SMA(20/50) + RSI(14) setups today."
        )


if __name__ == "__main__":
    main()
                
