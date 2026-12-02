
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# 1. CONFIGURATION
# ==========================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

BSE_CSV_SOURCE = os.getenv("BSE_CSV_SOURCE", "bse_stocks.csv").strip()

MAX_WORKERS = 6
LOOKBACK_DAYS = 75
BOTTOM_TOLERANCE = 0.035
BREAKOUT_BUFFER = 0.002
MIN_PRICE = 20.0
MIN_AVG_VOLUME = 100_000
RSI_MIN = 48.0
RSI_MAX = 72.0
MAX_DIST_TO_NECKLINE = 0.03

FALLBACK_BSE_TICKERS = [
    "500325.BO", "532540.BO", "500112.BO", "500209.BO", "507685.BO",
    "532215.BO", "532174.BO", "500510.BO", "500010.BO", "500180.BO",
]


def normalize_bse_ticker(raw_val: str) -> str | None:
    s = str(raw_val).strip().upper()
    if not s or s.endswith(".NS"):
        return None
    if s.endswith(".BO"):
        return s
    if s.endswith(".0"):
        s = s[:-2]
    s = s.strip()
    if not s:
        return None
    return f"{s}.BO"


def load_bse_tickers() -> list[str]:
    if BSE_CSV_SOURCE and (os.path.exists(BSE_CSV_SOURCE) or BSE_CSV_SOURCE.startswith(("http://", "https://"))):
        try:
            df_list = pd.read_csv(BSE_CSV_SOURCE, dtype=str, sep=None, engine="python")

            # Filter to equity stocks (STK) if instrument type column is present
            type_cols = ["FinInstrmTp", "InstrTp", "SctySrs", "Instrument Type"]
            tcol = next((c for c in type_cols if c in df_list.columns), None)
            if tcol:
                stk_df = df_list[df_list[tcol].astype(str).str.strip().str.upper() == "STK"]
                if not stk_df.empty:
                    df_list = stk_df

            candidate_cols = [
                "FinInstrmId", "Security Code", "Scrip Code", "SC_CODE", "Scrip_Code",
                "Symbol", "Ticker", "Code"
            ]
            target_col = next((c for c in candidate_cols if c in df_list.columns), None)
            if target_col is None:
                target_col = df_list.columns[0]

            tickers = []
            seen = set()
            for val in df_list[target_col].dropna():
                t = normalize_bse_ticker(val)
                if t and t not in seen:
                    seen.add(t)
                    tickers.append(t)

            if tickers:
                print(f"Loaded {len(tickers)} BSE tickers from {BSE_CSV_SOURCE} (column: {target_col})")
                return tickers
        except Exception as exc:
            print(f"Could not load {BSE_CSV_SOURCE} ({exc}); using fallback list.")

    print(f"Using fallback list of {len(FALLBACK_BSE_TICKERS)} BSE tickers.")
    return FALLBACK_BSE_TICKERS


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def detect_double_bottom_setup(df: pd.DataFrame) -> dict | None:
    if df is None or len(df) < 85:
        return None

    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
    volume = df["Volume"].squeeze()

    sma50 = close.rolling(50).mean()
    rsi14 = compute_rsi(close, 14)
    vol_avg20 = volume.rolling(20).mean()

    latest_close = float(close.iloc[-1])
    latest_sma50 = float(sma50.iloc[-1])
    prev_sma50 = float(sma50.iloc[-5])
    latest_rsi = float(rsi14.iloc[-1])
    prev_rsi = float(rsi14.iloc[-2])
    latest_vol = float(volume.iloc[-1])
    avg_vol = float(vol_avg20.iloc[-1]) if pd.notna(vol_avg20.iloc[-1]) else 0.0

    if latest_close < MIN_PRICE or avg_vol < MIN_AVG_VOLUME:
        return None

    if latest_close < latest_sma50 * 0.985 or latest_sma50 < prev_sma50 * 0.985:
        return None

    if not (RSI_MIN <= latest_rsi <= RSI_MAX) or latest_rsi < prev_rsi - 1.5:
        return None

    win_low = low.iloc[-LOOKBACK_DAYS:]
    win_high = high.iloc[-LOOKBACK_DAYS:]

    mid_idx = LOOKBACK_DAYS // 2
    b1_slice = win_low.iloc[:mid_idx - 4]
    b2_slice = win_low.iloc[mid_idx + 2:-1]

    if b1_slice.empty or b2_slice.empty:
        return None

    b1_price = float(b1_slice.min())
    b2_price = float(b2_slice.min())
    b1_pos = b1_slice.idxmin()
    b2_pos = b2_slice.idxmin()

    if b1_pos >= b2_pos or b1_price <= 0:
        return None

    if abs(b2_price - b1_price) / b1_price > BOTTOM_TOLERANCE:
        return None

    neck_slice = win_high.loc[b1_pos:b2_pos]
    if neck_slice.empty:
        return None

    neckline_high = float(neck_slice.max())
    if neckline_high <= max(b1_price, b2_price) * 1.03:
        return None

    if latest_close < neckline_high * (1.0 - MAX_DIST_TO_NECKLINE) or latest_close > neckline_high * 1.08:
        return None

    breakout_trigger = round(neckline_high * (1.0 + BREAKOUT_BUFFER), 2)
    pattern_low = min(b1_price, b2_price)
    stop_loss = round(pattern_low * 0.992, 2)
    pattern_height = neckline_high - pattern_low
    target_price = round(neckline_high + pattern_height, 2)

    if breakout_trigger <= stop_loss:
        return None

    status = "BREAKOUT / NEAR TRIGGER" if latest_close >= neckline_high * 0.995 else "APPROACHING NECKLINE"

    return {
        "status": status,
        "close": round(latest_close, 2),
        "breakout_trigger": breakout_trigger,
        "neckline": round(neckline_high, 2),
        "bottom_1": round(b1_price, 2),
        "bottom_2": round(b2_price, 2),
        "sma50": round(latest_sma50, 2),
        "rsi14": round(latest_rsi, 2),
        "vol_ratio": round(latest_vol / avg_vol, 2) if avg_vol > 0 else 0.0,
        "stop_loss": stop_loss,
        "target": target_price,
    }


def scan_single_ticker(ticker: str) -> dict | None:
    try:
        df = yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=True, threads=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        setup = detect_double_bottom_setup(df)
        if setup:
            setup["ticker"] = ticker
            return setup
    except Exception:
        return None
    return None


def send_telegram_chunked(messages: list[str]) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        for msg in messages:
            print(msg)
            print("-" * 40)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    for msg in messages:
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": msg,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
        time.sleep(0.5)


def format_alerts(matches: list[dict]) -> list[str]:
    chunks = []
    current = ["<b>📊 Full BSE Double Bottom + 50 SMA + RSI Scanner</b>\n"]

    for m in matches:
        block = (
            f"<b>{m['ticker']}</b> — <i>{m['status']}</i>\n"
            f"• <b>Breakout Trigger: ₹{m['breakout_trigger']:.2f}</b> (CMP: ₹{m['close']:.2f})\n"
            f"• Neckline: ₹{m['neckline']:.2f} | Lows: ₹{m['bottom_1']:.2f} / ₹{m['bottom_2']:.2f}\n"
            f"• 50 SMA: ₹{m['sma50']:.2f} | RSI(14): {m['rsi14']:.1f} | Vol x{m['vol_ratio']:.2f}\n"
            f"• Stop-Loss: ₹{m['stop_loss']:.2f} | Target: ₹{m['target']:.2f}\n"
        )
        if sum(len(x) for x in current) + len(block) > 3500:
            chunks.append("\n".join(current))
            current = ["<b>📊 Full BSE Scanner (Continued)</b>\n", block]
        else:
            current.append(block)

    if len(current) > 1:
        chunks.append("\n".join(current))
    return chunks


def run_scanner() -> None:
    tickers = load_bse_tickers()
    matches = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(scan_single_ticker, t): t for t in tickers}
        for future in as_completed(futures):
            res = future.result()
            if res:
                matches.append(res)

    if not matches:
        print("No BSE stocks matched the Double Bottom + 50 SMA + RSI criteria today.")
        return

    matches.sort(key=lambda x: x["vol_ratio"], reverse=True)
    chunks = format_alerts(matches)
    send_telegram_chunked(chunks)


if __name__ == "__main__":
    run_scanner()
  
