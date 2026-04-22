"""
Nifty Multi-Indicator Strategy Backtest
========================================
Pine Script → Python conversion of:
  EMA(20/50) + MACD(12,26,9) + RSI(14) + Bollinger Bands(20,2)
  ATR-based SL, fixed Risk/Reward TP

HOW TO USE WITH REAL DATA
--------------------------
Install:  pip install yfinance pandas numpy

Then replace the `get_data()` function body with:
    import yfinance as yf
    from datetime import date, timedelta
    yesterday = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download("^NSEI", start="2024-01-01", end=yesterday, interval="1d")
    df.columns = [c.lower() for c in df.columns]
    df = df[["open","high","low","close","volume"]].dropna()
    return df

For intraday (yesterday only):
    df = yf.download("^NSEI", period="1d", interval="5m")
    ...
"""

import pandas as pd
import numpy as np

# ──────────────────────────────────────────────
# 1.  DATA  (replace this function for live use)
# ──────────────────────────────────────────────

def get_data() -> pd.DataFrame:
    """
    Returns a DataFrame with columns: open, high, low, close, volume
    indexed by date/datetime.

    THIS BLOCK uses ~6 months of synthetic Nifty-like daily data so the
    script runs without internet.  Swap it for yfinance as shown above.
    """
    np.random.seed(42)
    n = 130                              # ~6 months of trading days
    dates = pd.bdate_range("2024-09-01", periods=n, freq="B")

    close_prices = [21000.0]
    for _ in range(n - 1):
        ret = np.random.normal(0.0003, 0.0095)
        close_prices.append(round(close_prices[-1] * (1 + ret), 2))

    close_arr = np.array(close_prices)
    high_arr  = close_arr * (1 + np.abs(np.random.normal(0, 0.005, n)))
    low_arr   = close_arr * (1 - np.abs(np.random.normal(0, 0.005, n)))
    open_arr  = close_arr * (1 + np.random.normal(0, 0.003, n))
    vol_arr   = np.random.randint(5_000_000, 15_000_000, n)

    df = pd.DataFrame({
        "open":   np.round(open_arr, 2),
        "high":   np.round(high_arr, 2),
        "low":    np.round(low_arr,  2),
        "close":  np.round(close_arr, 2),
        "volume": vol_arr,
    }, index=dates)
    return df


# ──────────────────────────────────────────────
# 2.  INDICATOR CALCULATIONS
# ──────────────────────────────────────────────

def compute_indicators(df: pd.DataFrame,
                        len_ema1=20, len_ema2=50,
                        len_rsi=14,
                        macd_fast=12, macd_slow=26, macd_signal=9,
                        len_bb=20, mult_bb=2.0,
                        len_atr=14) -> pd.DataFrame:
    c = df["close"].copy()
    h = df["high"].copy()
    l = df["low"].copy()

    # EMAs
    df["ema1"] = c.ewm(span=len_ema1, adjust=False).mean()
    df["ema2"] = c.ewm(span=len_ema2, adjust=False).mean()

    # RSI
    delta = c.diff()
    gain  = delta.clip(lower=0).ewm(com=len_rsi - 1, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(com=len_rsi - 1, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # MACD
    ema_fast       = c.ewm(span=macd_fast,   adjust=False).mean()
    ema_slow       = c.ewm(span=macd_slow,   adjust=False).mean()
    df["macd"]     = ema_fast - ema_slow
    df["signal"]   = df["macd"].ewm(span=macd_signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["signal"]

    # Bollinger Bands
    df["bb_mid"]   = c.rolling(len_bb).mean()
    bb_std         = c.rolling(len_bb).std(ddof=0)
    df["bb_upper"] = df["bb_mid"] + mult_bb * bb_std
    df["bb_lower"] = df["bb_mid"] - mult_bb * bb_std

    # ATR
    tr1 = h - l
    tr2 = (h - c.shift()).abs()
    tr3 = (l - c.shift()).abs()
    tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["atr"] = tr.ewm(com=len_atr - 1, adjust=False).mean()

    return df


# ──────────────────────────────────────────────
# 3.  BACKTEST ENGINE
# ──────────────────────────────────────────────

def backtest(df: pd.DataFrame,
             sl_atr_mult=2.0,
             rr_ratio=2.0,
             initial_capital=100_000,
             commission_pct=0.02) -> dict:

    capital  = initial_capital
    position = 0          # +1 long, -1 short, 0 flat
    entry_px = 0.0
    sl_px    = 0.0
    tp_px    = 0.0
    qty      = 0.0

    trades = []

    for i in range(1, len(df)):
        row  = df.iloc[i]
        prev = df.iloc[i - 1]

        # Skip rows with NaN indicators
        if any(pd.isna([row.ema1, row.ema2, row.rsi,
                        row["macd_hist"], row.bb_mid, row["atr"]])):
            continue

        date = df.index[i]
        c    = row["close"]
        h    = row["high"]
        l    = row["low"]

        # ── Check exits first (open position) ──
        if position == 1:          # Long
            hit_sl = l <= sl_px
            hit_tp = h >= tp_px
            if hit_sl or hit_tp:
                exit_px   = sl_px if hit_sl else tp_px
                pnl_pct   = (exit_px - entry_px) / entry_px * 100
                gross_pnl = qty * (exit_px - entry_px)
                comm      = qty * exit_px * (commission_pct / 100)
                net_pnl   = gross_pnl - comm
                capital  += net_pnl
                trades.append({
                    "date_exit":  date,
                    "type":       "Long",
                    "entry":      round(entry_px, 2),
                    "exit":       round(exit_px, 2),
                    "sl":         round(sl_px, 2),
                    "tp":         round(tp_px, 2),
                    "qty":        round(qty, 4),
                    "pnl_pct":    round(pnl_pct, 3),
                    "net_pnl":    round(net_pnl, 2),
                    "capital":    round(capital, 2),
                    "result":     "WIN" if net_pnl > 0 else "LOSS",
                    "exit_type":  "TP" if hit_tp else "SL",
                })
                position = 0

        elif position == -1:       # Short
            hit_sl = h >= sl_px
            hit_tp = l <= tp_px
            if hit_sl or hit_tp:
                exit_px   = sl_px if hit_sl else tp_px
                pnl_pct   = (entry_px - exit_px) / entry_px * 100
                gross_pnl = qty * (entry_px - exit_px)
                comm      = qty * exit_px * (commission_pct / 100)
                net_pnl   = gross_pnl - comm
                capital  += net_pnl
                trades.append({
                    "date_exit":  date,
                    "type":       "Short",
                    "entry":      round(entry_px, 2),
                    "exit":       round(exit_px, 2),
                    "sl":         round(sl_px, 2),
                    "tp":         round(tp_px, 2),
                    "qty":        round(qty, 4),
                    "pnl_pct":    round(pnl_pct, 3),
                    "net_pnl":    round(net_pnl, 2),
                    "capital":    round(capital, 2),
                    "result":     "WIN" if net_pnl > 0 else "LOSS",
                    "exit_type":  "TP" if hit_tp else "SL",
                })
                position = 0

        # ── Entry signals (only when flat) ──
        long_cond  = (row.ema1 > row.ema2 and row["macd_hist"] > 0
                      and row.rsi > 50 and c > row.bb_mid)
        short_cond = (row.ema1 < row.ema2 and row["macd_hist"] < 0
                      and row.rsi < 50 and c < row.bb_mid)

        if position == 0 and long_cond:
            entry_px  = c
            sl_px     = c - row.atr * sl_atr_mult
            tp_px     = c + (c - sl_px) * rr_ratio
            qty       = (capital * 1.0) / c           # 100 % of equity
            comm      = qty * c * (commission_pct / 100)
            capital  -= comm                           # entry commission
            position  = 1
            trades.append({
                "date_exit": None,
                "type":      "Long",
                "entry":     round(entry_px, 2),
                "exit":      None,
                "sl":        round(sl_px, 2),
                "tp":        round(tp_px, 2),
                "qty":       round(qty, 4),
                "pnl_pct":   None,
                "net_pnl":   None,
                "capital":   None,
                "result":    "OPEN",
                "exit_type": None,
            })

        elif position == 0 and short_cond:
            entry_px  = c
            sl_px     = c + row.atr * sl_atr_mult
            tp_px     = c - (sl_px - c) * rr_ratio
            qty       = (capital * 1.0) / c
            comm      = qty * c * (commission_pct / 100)
            capital  -= comm
            position  = -1
            trades.append({
                "date_exit": None,
                "type":      "Short",
                "entry":     round(entry_px, 2),
                "exit":      None,
                "sl":        round(sl_px, 2),
                "tp":        round(tp_px, 2),
                "qty":       round(qty, 4),
                "pnl_pct":   None,
                "net_pnl":   None,
                "capital":   None,
                "result":    "OPEN",
                "exit_type": None,
            })

    return {"trades": trades, "final_capital": capital}


# ──────────────────────────────────────────────
# 4.  REPORTING
# ──────────────────────────────────────────────

def print_report(result: dict, initial_capital: float):
    trades  = result["trades"]
    final_c = result["final_capital"]

    # Keep only closed trades for metrics
    closed  = [t for t in trades if t["result"] != "OPEN"]
    wins    = [t for t in closed if t["result"] == "WIN"]
    losses  = [t for t in closed if t["result"] == "LOSS"]
    longs   = [t for t in closed if t["type"]   == "Long"]
    shorts  = [t for t in closed if t["type"]   == "Short"]

    total   = len(closed)
    win_cnt = len(wins)
    los_cnt = len(losses)
    win_rt  = (win_cnt / total * 100) if total else 0

    tp_hits = len([t for t in closed if t["exit_type"] == "TP"])
    sl_hits = len([t for t in closed if t["exit_type"] == "SL"])

    net_pnls      = [t["net_pnl"] for t in closed]
    total_pnl     = sum(net_pnls) if net_pnls else 0
    avg_win       = (sum(t["net_pnl"] for t in wins)   / win_cnt) if wins   else 0
    avg_loss      = (sum(t["net_pnl"] for t in losses) / los_cnt) if losses else 0
    profit_factor = (abs(sum(t["net_pnl"] for t in wins)) /
                     abs(sum(t["net_pnl"] for t in losses))
                    ) if losses and losses[0]["net_pnl"] else float("inf")

    # Max drawdown
    peak = initial_capital
    max_dd = 0
    running = initial_capital
    for t in closed:
        running += t["net_pnl"]
        if running > peak:
            peak = running
        dd = (peak - running) / peak * 100
        if dd > max_dd:
            max_dd = dd

    net_return = (final_c - initial_capital) / initial_capital * 100

    sep = "═" * 60
    print(f"\n{sep}")
    print("  NIFTY MULTI-INDICATOR STRATEGY — BACKTEST REPORT")
    print(sep)
    print(f"  Initial Capital        : ₹{initial_capital:>15,.2f}")
    print(f"  Final Capital          : ₹{final_c:>15,.2f}")
    print(f"  Net P&L                : ₹{total_pnl:>15,.2f}")
    print(f"  Net Return             :  {net_return:>14.2f}%")
    print(f"{sep}")
    print(f"  Total Trades (closed)  : {total:>5}")
    print(f"  Winning Trades         : {win_cnt:>5}  ({win_rt:.1f}%)")
    print(f"  Losing Trades          : {los_cnt:>5}  ({100 - win_rt:.1f}%)")
    print(f"  Long Trades            : {len(longs):>5}")
    print(f"  Short Trades           : {len(shorts):>5}")
    print(f"  TP Hits                : {tp_hits:>5}")
    print(f"  SL Hits                : {sl_hits:>5}")
    print(f"{sep}")
    print(f"  Avg Win                : ₹{avg_win:>14,.2f}")
    print(f"  Avg Loss               : ₹{avg_loss:>14,.2f}")
    print(f"  Profit Factor          :  {profit_factor:>14.2f}")
    print(f"  Max Drawdown           :  {max_dd:>14.2f}%")
    print(f"{sep}")

    # Trade log
    print(f"\n  {'#':<4} {'Type':<6} {'Entry':>9} {'Exit':>9}"
          f" {'SL':>9} {'TP':>9} {'PnL%':>7} {'Net P&L':>11} {'Result':<6} {'Exit'}")
    print("  " + "─" * 82)
    for idx, t in enumerate(closed, 1):
        print(f"  {idx:<4} {t['type']:<6} {t['entry']:>9.2f} {t['exit']:>9.2f}"
              f" {t['sl']:>9.2f} {t['tp']:>9.2f}"
              f" {t['pnl_pct']:>6.2f}% {t['net_pnl']:>11.2f}"
              f"  {t['result']:<5}  {t['exit_type']}")

    open_trades = [t for t in trades if t["result"] == "OPEN"]
    if open_trades:
        print(f"\n  ⚠  {len(open_trades)} trade(s) still OPEN at end of data.")
    print(f"\n{sep}\n")

    return closed


# ──────────────────────────────────────────────
# 5.  MAIN
# ──────────────────────────────────────────────

def main():
    # Strategy parameters (match Pine Script defaults)
    PARAMS = dict(
        len_ema1      = 20,
        len_ema2      = 50,
        len_rsi       = 14,
        macd_fast     = 12,
        macd_slow     = 26,
        macd_signal   = 9,
        len_bb        = 20,
        mult_bb       = 2.0,
        len_atr       = 14,
    )
    SL_ATR_MULT     = 2.0
    RR_RATIO        = 2.0
    INITIAL_CAPITAL = 100_000
    COMMISSION_PCT  = 0.02          # 0.02 % per side (matches Pine Script)

    print("\n⏳  Loading data …")
    df = get_data()
    print(f"   Rows loaded : {len(df)}")
    print(f"   From        : {df.index[0].date()}")
    print(f"   To          : {df.index[-1].date()}  (latest available)")

    print("\n⏳  Computing indicators …")
    df = compute_indicators(df, **PARAMS)

    print("⏳  Running backtest …")
    result = backtest(df,
                      sl_atr_mult     = SL_ATR_MULT,
                      rr_ratio        = RR_RATIO,
                      initial_capital = INITIAL_CAPITAL,
                      commission_pct  = COMMISSION_PCT)

    print_report(result, INITIAL_CAPITAL)

    # Optional: save trade log to CSV
    closed = [t for t in result["trades"] if t["result"] != "OPEN"]
    if closed:
        out = "nifty_trades.csv"
        pd.DataFrame(closed).to_csv(out, index=False)
        print(f"  Trade log saved → {out}\n")


if __name__ == "__main__":
    main()