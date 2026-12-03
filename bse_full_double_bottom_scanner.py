import os
import time
import requests
import pandas as pd
import yfinance as yf

# ==========================================
# CONFIGURATION
# ==========================================
CSV_FILE = "bse_stocks.csv"
BATCH_SIZE = 150
SLEEP_BETWEEN_BATCHES = 3.0
MIN_AVG_VOLUME = 0          # Set e.g. 20000 if you want to filter out low-volume stocks

RSI_PERIOD = 14
RSI_MIN = 35.0
RSI_MAX = 70.0

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


def load_bse_tickers(csv_path: str) -> list[str]:
    """Load BSE equity symbols from tab-separated or comma-separated Bhavcopy CSV."""
    df = pd.read_csv(csv_path, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]

    if "FinInstrmTp" in df.columns:
        stk_df = df[df["FinInstrmTp"].astype(str).str.strip().isin(["STK", "EQ"])]
        if not stk_df.empty:
            df = stk_df

    col_candidates = ["TckrSymb", "Symbol", "SYMBOL", "FinInstrId", "SC_CODE"]
    chosen_col = next((c for c in col_candidates if c in df.columns), None)

    if not chosen_col:
        raise ValueError(f"No symbol column found in {csv_path}. Available: {list(df.columns)}")

    symbols = (
        df[chosen_col]
        .dropna()
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .unique()
        .tolist()
    )

    return [s if s.endswith(".BO") else f"{s}.BO" for s in symbols]


def compute_wilder_rsi(close: pd.Series, period: int = 14) -> tuple[pd.Series, pd.Series]:
    """Calculate TradingView-compatible Wilder RSI(14) and 14-period SMA signal line."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    signal = rsi.rolling(window=period).mean()
    return rsi, signal


def extract_ticker_df(data: pd.DataFrame, ticker: str, is_single: bool) -> pd.DataFrame:
    """Safely extract single-ticker OHLCV DataFrame from yf.download output."""
    if data is None or data.empty:
        return pd.DataFrame()

    if is_single:
        df = data.copy()
    else:
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = data.columns.get_level_values(0)
            lvl1 = data.columns.get_level_values(-1)
            if ticker in lvl0:
                df = data[ticker].copy()
            elif ticker in lvl1:
                df = data.xs(ticker, axis=1, level=-1).copy()
            else:
                return pd.DataFrame()
        else:
            df = data.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    return df


def scan_bse(tickers: list[str]) -> list[dict]:
    """Scan BSE tickers for RSI in (35, 70), Close > SMA20, and Close > SMA50."""
    matches = []
    valid_history_count = 0
    above_sma20_count = 0
    total = len(tickers)

    for start in range(0, total, BATCH_SIZE):
        batch = tickers[start : start + BATCH_SIZE]
        end = min(start + BATCH_SIZE, total)
        print(f"[{start + 1}-{end} / {total}] Downloading...")

        try:
            data = yf.download(
                tickers=batch,
                period="6mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=False,
                progress=False,
            )
        except Exception as e:
            print(f"Batch {start + 1}-{end} error: {e}")
            time.sleep(SLEEP_BETWEEN_BATCHES * 2)
            continue

        for ticker in batch:
            try:
                df = extract_ticker_df(data, ticker, len(batch) == 1)
                if df.empty or "Close" not in df.columns:
                    continue

                close = df["Close"].dropna()
                if len(close) < 52:
                    continue

                if MIN_AVG_VOLUME > 0 and "Volume" in df.columns:
                    avg_vol = float(df["Volume"].dropna().tail(20).mean())
                    if pd.isna(avg_vol) or avg_vol < MIN_AVG_VOLUME:
                        continue

                valid_history_count += 1

                sma20 = close.rolling(window=20).mean()
                sma50 = close.rolling(window=50).mean()
                rsi, rsi_sig = compute_wilder_rsi(close, period=RSI_PERIOD)

                curr_close = float(close.iloc[-1])
                curr_sma20 = float(sma20.iloc[-1])
                curr_sma50 = float(sma50.iloc[-1])
                curr_rsi = float(rsi.iloc[-1])
                prev_rsi = float(rsi.iloc[-2])
                curr_sig = float(rsi_sig.iloc[-1])
                prev_sig = float(rsi_sig.iloc[-2])

                if any(pd.isna(x) for x in [curr_sma20, curr_sma50, curr_rsi, prev_rsi, curr_sig, prev_sig]):
                    continue

                if curr_close > curr_sma20:
                    above_sma20_count += 1

                if (RSI_MIN < curr_rsi < RSI_MAX) and (curr_close > curr_sma20) and (curr_close > curr_sma50):
                    crossed_up = (prev_rsi <= prev_sig) and (curr_rsi > curr_sig)
                    above_sig = curr_rsi > curr_sig

                    matches.append({
                        "symbol": ticker.replace(".BO", ""),
                        "close": round(curr_close, 2),
                        "sma20": round(curr_sma20, 2),
                        "sma50": round(curr_sma50, 2),
                        "rsi": round(curr_rsi, 2),
                        "sig": round(curr_sig, 2),
                        "crossed_up": crossed_up,
                        "above_sig": above_sig,
                    })
            except Exception:
                continue

        time.sleep(SLEEP_BETWEEN_BATCHES)

    print(
        f"Summary: {total} loaded | {valid_history_count} with history | "
        f"{above_sma20_count} above SMA20 | {len(matches)} matched all filters"
    )

    matches.sort(
        key=lambda x: (x["crossed_up"], x["above_sig"], x["rsi"]),
        reverse=True,
    )
    return matches


def send_telegram(matches: list[dict]):
    """Send matching stocks to Telegram."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing. Top 20 matches:")
        for m in matches[:20]:
            print(m)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"

    if not matches:
        requests.post(url, json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": f"📊 BSE Scan Complete: 0 stocks matched {RSI_MIN} < RSI < {RSI_MAX} & Close > SMA20 & SMA50.",
        })
        return

    header = (
        f"📊 *BSE Swing Scan ({len(matches)} Matches)*\n"
        f"Filter: `{RSI_MIN} < RSI < {RSI_MAX}` | `Close > SMA20 & SMA50`\n"
        f"⚡ = Crossed Up | ✅ = RSI > Signal | ⏳ = Below Signal\n\n"
    )

    msg = header
    for m in matches[:60]:
        badge = "⚡" if m["crossed_up"] else ("✅" if m["above_sig"] else "⏳")
        line = (
            f"{badge} *{m['symbol']}* ₹{m['close']} | RSI `{m['rsi']}` (Sig `{m['sig']}`)\n"
            f"   SMA20:
        
