def load_filtered_bse_tickers(csv_path: str) -> Tuple[List[str], int, int]:
    df = pd.read_csv(csv_path, sep=None, engine="python", dtype=str)
    df.columns = [str(c).strip() for c in df.columns]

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
    
