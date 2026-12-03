import os
import time
import requests
import pandas as pd
import yfinance as yf

# ==========================================
# SETTINGS
# ==========================================
CSV_FILE = "bse_stocks.csv"
BATCH_SIZE = 150
SLEEP_BETWEEN_BATCHES = 3.0
MIN_AVG_VOLUME = 0          # 0 = don't drop low-volume BSE stocks; set e.g. 20000 if you want liquidity

RSI_PERIOD = 14
RSI_MIN = 35.0              # Set to 20.0 if you want wider rebound range
RSI_MAX = 70.0              # Set to 100.0 if you only care about RSI > RSI_MIN

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


def load_bse_tickers(csv_path: str) -> list[str]:
    """Load BSE equity symbols/codes from Bhavcopy CSV."""
    df = pd.read_csv(csv_path)

    # Filter equities if FinInstrmTp column exists
    if "FinInstrmTp" in df.columns:
        stk_df = df[df["FinInstrmTp"].astype(str).str.strip().isin(["STK", "EQ"])]
        if not stk_df.empty:
            df = stk_df

    # Prefer TckrSymb; fallback to FinInstrId / SC_CODE if needed
    col_candidates = ["TckrSymb", "Symbol", "SYMBOL", "FinInstrId", "SC_CODE"]
    chosen_col = next((c for c in col_candidates if c in df.columns), None)

    if not chosen_col:
        raise ValueError(f"No symbol column found in {csv_path}. Available: {list(df.columns)}")

    raw = (
        df[chosen_col]
        .dropna()
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .unique()
        .tolist()
    )

    tickers = [s if s.endswith(".BO") else f"{s}.BO" for s in raw]
    return tickers


def compute_wilder_rsi(close: pd.Series, period: int = 14) -> tuple[pd.Series, pd.Series]:
    """TradingView-style Wilder RSI(14) and 14-period SMA signal line."""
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

    # Flatten column names if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    return df


def scan_bse(tickers: list[str]) -> list[dict]:
    """Scan for Close > SMA(20) and RSI_MIN < RSI(14) < RSI_MAX."""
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
                period="4mo",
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
                if len(close) < 22:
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
                curr_rsi = float(rsi.iloc[-1])

                if pd.isna(curr_sma20) or pd.isna(curr_rsi):
                    continue

                # Core filter 1: Price above 20-day SMA
                if curr_close <= curr_sma20:
                    continue
                above_sma20_count += 1

                # Core filter 2: RSI inside (RSI_MIN, RSI_MAX)
                if not (RSI_MIN < curr_rsi < RSI_MAX):
                    continue

                curr_sma50 = float(sma50.iloc[-1]) if len(close) >= 50 and not pd.isna(sma50.iloc[-1]) else None
                curr_sig = float(rsi_sig.iloc[-1]) if not pd.isna(rsi_sig.iloc[-1]) else None

                above_sma50 = (curr_sma50 is not None) and (curr_close > curr_sma50)
                rsi_above_sig = (curr_sig is not None) and (curr_rsi > curr_sig)

                matches.append({
                    "symbol": ticker.replace(".BO", ""),
                    "close": round(curr_close, 2),
                    "sma20": round(curr_sma20, 2),
                    "above_sma50": above_sma50,
                    "rsi": round(curr_rsi, 2),
                    "rsi_above_sig": rsi_above_sig,
                })
            except Exception:
                continue

        time.sleep(SLEEP_BETWEEN_BATCHES)

    print(
        f"Summary: {total} loaded | {valid_history_count} with history | "
        f"{above_sma20_count} above SMA20 | {len(matches)} matched RSI + SMA20"
    )

    matches.sort(
        key=lambda x: (x["rsi_above_sig"], x["above_sma50"], x["rsi"]),
        reverse=True,
    )
    return matches


def send_telegram(matches: list[dict]):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram env vars missing. Sample matches:", matches[:15])
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"

    if not matches:
        requests.post(url, json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": f"⚠️ BSE Scan: 0 stocks matched Close > SMA20 and {RSI_MIN} < RSI < {RSI_MAX}. Check GitHub Actions logs for download count.",
        })
        return

    header = (
        f"📊 *BSE Scan ({len(matches)} Matches)*\n"
        f"Rule: `Close > SMA20` & `{RSI_MIN} < RSI < {RSI_MAX}`\n"
        f"🟢 = RSI > Signal | 50d = Also > SMA50\n\n"
    )

    msg = header
    for m in matches[:60]:  # Cap Telegram message size cleanly
        dot = "🟢" if m["rsi_above_sig"] else "⚪"
        s50 = " | >SMA50" if m["above_sma50"] else ""
        line = f"{dot} *{m['symbol']}* ₹{m['close']} | SMA20: `{m['sma20']}` | RSI: `{m['rsi']}`{s50}\n"
        if len(msg) + len(line) > 3800:
            requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"})
            msg = line
            time.sleep(0.4)
        else:
            msg += line

    if msg:
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"})


if __name__ == "__main__":
    tickers = load_bse_tickers(CSV_FILE)
    print(f"Loaded {len(tickers)} tickers from {CSV_FILE}")
    results = scan_bse(tickers)
    send_telegram(results)
    
