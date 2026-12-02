#!/usr/bin/env python3
"""
Fetch latest market data for stocks in watchlist.json and global benchmarks,
compute technical indicators, 60D leading correlations, 0-100 risk scores,
and 1-year turning-point backtests, then update index.html in place.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
WATCHLIST_PATH = ROOT / "watchlist.json"
INDEX_HTML = ROOT / "index.html"

GLOBAL_BENCHMARKS = [
    ("^TWII", "台灣加權指數", False),
    ("^SOX", "費城半導體", False),
    ("TSM", "台積電 ADR", False),
    ("^IXIC", "那斯達克", False),
    ("^GSPC", "S&P 500", False),
    ("TWD=X", "美元／台幣", True),
    ("^TNX", "美10年債殖利率", True),
]


def safe_float(val, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def fetch_history(symbol: str, period: str = "15mo") -> pd.DataFrame | None:
    try:
        tk = yf.Ticker(symbol)
        df = tk.history(period=period, auto_adjust=False)
        if df is None or df.empty or "Close" not in df.columns:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        idx = pd.to_datetime(df.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        df.index = idx.normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df.dropna(subset=["Close"])
        if len(df) < 30:
            return None
        return df
    except Exception as exc:
        print(f"[WARN] Failed to fetch {symbol}: {exc}")
        return None


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    close = d["Close"].astype(float)
    high = d["High"].astype(float).fillna(close)
    low = d["Low"].astype(float).fillna(close)

    d["Ret"] = close.pct_change()
    d["MA5"] = close.rolling(5).mean()
    d["MA20"] = close.rolling(20).mean()
    d["MA60"] = close.rolling(60).mean()
    d["Bias20"] = (close / d["MA20"] - 1.0) * 100.0

    # RSI(14) Wilder smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD(12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_Sig"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_Hist"] = d["MACD"] - d["MACD_Sig"]

    # KD(9, 3, 3)
    low9 = low.rolling(9, min_periods=1).min()
    high9 = high.rolling(9, min_periods=1).max()
    denom = (high9 - low9).replace(0, np.nan)
    rsv = ((close - low9) / denom * 100.0).fillna(50.0)
    k_vals = np.empty(len(d), dtype=float)
    d_vals = np.empty(len(d), dtype=float)
    k_prev, d_prev = 50.0, 50.0
    for i, r in enumerate(rsv.values):
        k_prev = (2.0 / 3.0) * k_prev + (1.0 / 3.0) * float(r)
        d_prev = (2.0 / 3.0) * d_prev + (1.0 / 3.0) * k_prev
        k_vals[i] = k_prev
        d_vals[i] = d_prev
    d["K"] = k_vals
    d["D"] = d_vals

    # 20D annualized volatility (%)
    d["Vol20"] = d["Ret"].rolling(20).std() * np.sqrt(252) * 100.0
    return d


def corr_60d(stock_ret: pd.Series, bench_ret: pd.Series, lag_bench: bool = False) -> float:
    b = bench_ret.shift(1) if lag_bench else bench_ret
    joined = pd.concat([stock_ret.rename("s"), b.rename("b")], axis=1, sort=True).dropna().tail(60)
    if len(joined) < 15:
        return 0.0
    c = joined["s"].corr(joined["b"])
    return round(safe_float(c, 0.0), 3)


def compute_score(
    row: pd.Series,
    prev5: pd.Series,
    overheat_bias: float,
    sox_df: pd.DataFrame | None,
    tsm_df: pd.DataFrame | None,
    twd_close: float,
    tnx_close: float,
) -> tuple[int, list[dict]]:
    close = safe_float(row["Close"])
    ma5 = safe_float(row["MA5"], close)
    ma20 = safe_float(row["MA20"], close)
    ma60 = safe_float(row["MA60"], close)
    rsi = safe_float(row["RSI"], 50.0)
    macd_h = safe_float(row["MACD_Hist"], 0.0)
    prev_macd_h = safe_float(prev5["MACD_Hist"], 0.0)
    vol = safe_float(row["Vol20"], 30.0)
    bias20 = safe_float(row["Bias20"], 0.0)

    # 1. Trend (max 30)
    trend_pts = 0
    if close > ma5:
        trend_pts += 8
    if close > ma20:
        trend_pts += 7
    if close > ma60:
        trend_pts += 10
    if ma5 > ma20 or close > safe_float(prev5["MA5"], close):
        trend_pts += 5
    trend_pts = max(0, min(30, trend_pts))

    # 2. Momentum (max 20)
    mom_pts = 0
    if macd_h > 0:
        mom_pts += 10
        mom_pts += 4 if macd_h >= prev_macd_h else 2
    else:
        mom_pts += 4 if macd_h > prev_macd_h else 1

    if 50.0 <= rsi <= 70.0:
        mom_pts += 6
    elif 40.0 <= rsi < 50.0:
        mom_pts += 4
    elif rsi > 70.0:
        mom_pts += 3
    else:
        mom_pts += 1
    mom_pts = max(0, min(20, mom_pts))

    # 3. International tailwind (max 25)
    macro_pts = 12
    if sox_df is not None and len(sox_df) >= 2:
        if safe_float(sox_df["MACD_Hist"].iloc[-1]) > 0:
            macro_pts += 4
        if safe_float(sox_df["Ret"].iloc[-1]) > 0:
            macro_pts += 2
        else:
            macro_pts -= 2
    if tsm_df is not None and len(tsm_df) >= 2:
        if safe_float(tsm_df["MACD_Hist"].iloc[-1]) > 0:
            macro_pts += 3
        else:
            macro_pts -= 2

    if twd_close < 32.0:
        macro_pts += 4
    elif twd_close < 32.5:
        macro_pts += 1
    elif twd_close >= 32.8:
        macro_pts -= 5

    if tnx_close < 4.3:
        macro_pts += 4
    elif tnx_close < 4.7:
        macro_pts += 1
    elif tnx_close >= 5.0:
        macro_pts -= 5

    macro_pts = max(0, min(25, macro_pts))

    # 4. Volatility & overheat control (max 25)
    vol_pts = 25
    if vol > 90:
        vol_pts -= 16
    elif vol > 75:
        vol_pts -= 12
    elif vol > 60:
        vol_pts -= 9
    elif vol > 45:
        vol_pts -= 6
    elif vol > 30:
        vol_pts -= 3

    if bias20 > overheat_bias:
        vol_pts -= 4
    elif bias20 < -overheat_bias:
        vol_pts -= 2
    vol_pts = max(0, min(25, vol_pts))

    total = trend_pts + mom_pts + macro_pts + vol_pts
    parts = [
        {"label": "趨勢位階", "val": trend_pts, "max": 30},
        {"label": "動能強度", "val": mom_pts, "max": 20},
        {"label": "國際順風", "val": macro_pts, "max": 25},
        {"label": "波動控管", "val": vol_pts, "max": 25},
    ]
    return total, parts


def backtest_signals(df: pd.DataFrame, overheat_bias: float) -> list[dict]:
    sub = df.tail(260).copy()
    if len(sub) < 40:
        return []

    close = sub["Close"].values
    ma5 = sub["MA5"].values
    ma20 = sub["MA20"].values
    macd_h = sub["MACD_Hist"].values
    k_arr = sub["K"].values
    d_arr = sub["D"].values
    n = len(sub)

    def eval_rule(indices: list[int], is_sell: bool = False) -> tuple[int, float, float, float]:
        # Cooldown 4 trading days between consecutive triggers
        filtered: list[int] = []
        for idx in indices:
            if not filtered or idx - filtered[-1] >= 4:
                filtered.append(idx)

        r10_list: list[float] = []
        r20_list: list[float] = []
        wins = 0
        valid_cnt = 0
        for idx in filtered:
            if idx + 10 >= n:
                continue
            c0 = close[idx]
            if c0 <= 0 or math.isnan(c0):
                continue
            r10 = (close[idx + 10] / c0 - 1.0) * 100.0
            r10_list.append(r10)
            valid_cnt += 1
            if (r10 < 0) if is_sell else (r10 > 0):
                wins += 1
            if idx + 20 < n:
                r20 = (close[idx + 20] / c0 - 1.0) * 100.0
                r20_list.append(r20)

        if valid_cnt == 0:
            return 0, 0.0, 0.0, 0.0
        win_rate = round(wins / valid_cnt * 100.0, 1)
        avg10 = round(float(np.mean(r10_list)), 2)
        avg20 = round(float(np.mean(r20_list)) if r20_list else avg10, 2)
        return valid_cnt, win_rate, avg10, avg20

    s1_idx, s2_idx, s3_idx, s4_idx = [], [], [], []
    for i in range(1, n - 10):
        if any(math.isnan(x) for x in (close[i], ma5[i], ma20[i], macd_h[i], macd_h[i - 1])):
            continue
        if macd_h[i] > 0 and macd_h[i - 1] <= 0 and close[i] > ma5[i]:
            s1_idx.append(i)
        if close[i] > ma20[i] and close[i - 1] <= ma20[i - 1]:
            s2_idx.append(i)
        if k_arr[i] > d_arr[i] and k_arr[i - 1] <= d_arr[i - 1] and k_arr[i] < 35:
            s3_idx.append(i)
        if close[i] < ma20[i] and (
            close[i - 1] >= ma20[i - 1] or (macd_h[i] < 0 and macd_h[i - 1] >= 0)
        ):
            s4_idx.append(i)

    specs = [
        ("起漲：MACD翻正且站5MA", s1_idx, "buy"),
        ("起漲：站回20MA轉強", s2_idx, "buy"),
        ("起漲：低檔KD黃金交叉(K<35)", s3_idx, "buy"),
        ("警戒：跌破20MA且MACD轉弱", s4_idx, "sell"),
    ]
    results = []
    for label, idxs, typ in specs:
        cnt, win, r10, r20 = eval_rule(idxs, is_sell=(typ == "sell"))
        results.append({
            "sig": label,
            "cnt": cnt,
            "win": win,
            "r10": r10,
            "r20": r20,
            "type": typ,
        })
    return results


def turning_patterns(df: pd.DataFrame) -> tuple[str, str]:
    sub = df.tail(220).copy()
    if len(sub) < 30:
        return "樣本不足", "樣本不足"

    close = sub["Close"].values
    n = len(sub)
    lows = []
    highs = []
    for i in range(5, n - 11):
        win = close[i - 5 : i + 6]
        if close[i] == np.min(win):
            r10 = (close[i + 10] / close[i] - 1.0) * 100.0
            if r10 > 3.0:
                lows.append((i, r10))
        if close[i] == np.max(win):
            r10 = (close[i + 10] / close[i] - 1.0) * 100.0
            if r10 < -3.0:
                highs.append((i, r10))

    if lows:
        lows.sort(key=lambda x: x[0], reverse=True)
        pick = lows[:2]
        rise_pat = "；".join(
            f"{sub.index[idx].strftime('%m-%d')} (K={safe_float(sub['K'].iloc[idx]):.1f}, "
            f"RSI={safe_float(sub['RSI'].iloc[idx]):.1f}, 後10日 +{r10:.2f}%)"
            for idx, r10 in pick
        )
        rise_pat = f"近期低點如 {rise_pat}。"
    else:
        rise_pat = "近一年低檔反彈訊號較分散，留意 K<30 且月線負乖離擴大時機。"

    if highs:
        highs.sort(key=lambda x: x[0], reverse=True)
        pick = highs[:2]
        fall_pat = "；".join(
            f"{sub.index[idx].strftime('%m-%d')} (K={safe_float(sub['K'].iloc[idx]):.1f}, "
            f"RSI={safe_float(sub['RSI'].iloc[idx]):.1f}, 後10日 {r10:.2f}%)"
            for idx, r10 in pick
        )
        fall_pat = f"近期高點如 {fall_pat}。"
    else:
        fall_pat = "高檔 K>85 且 RSI>70、正乖離過熱時須防短線獲利回吐。"

    return rise_pat, fall_pat


def build_stance_and_advice(
    close: float,
    ma5: float,
    ma20: float,
    ma60: float,
    bias20: float,
    macd_h: float,
    vol: float,
    overheat_bias: float,
    twd_close: float,
) -> tuple[str, str, str, list[str]]:
    above5 = close >= ma5
    above20 = close >= ma20
    above60 = close >= ma60

    if above5 and above20 and above60:
        if bias20 > overheat_bias:
            trend = "多頭排列・正乖離過熱"
            stance = "多頭強勢・分批獲利不追高"
            advice = (
                f"站穩季線 ({ma60:.2f}) 與月線 ({ma20:.2f})，但月線乖離達 +{bias20:.2f}% 偏熱；"
                f"建議持倉續抱或逢高調節，新單待拉回 5MA ({ma5:.2f}) 附近再承接。"
            )
        else:
            trend = "多頭排列・趨勢偏強"
            stance = "順勢偏多・沿月線操作"
            advice = (
                f"股價站穩 5/20/60MA 且結構偏多，回測 5MA ({ma5:.2f}) 或月線 ({ma20:.2f}) 不破可分批布局，"
                f"收盤跌破月線再縮減部位。"
            )
    elif above20 and not above60:
        trend = "跌深強彈・高波動" if vol >= 75 else "站上月線・受制季線"
        stance = "短線反彈・小量試單（防假突破）"
        fx_note = "且台幣偏弱" if twd_close >= 32.5 else ""
        advice = (
            f"已站回月線 ({ma20:.2f}) 且 MACD {'正值' if macd_h > 0 else '收斂'}，"
            f"但季線 ({ma60:.2f}) 反壓仍在{fx_note}；守穩 {ma20:.2f} 可小倉位操作，"
            f"見季線前不追高，跌破 5MA ({ma5:.2f}) 先減碼。"
        )
    elif above5 and not above20:
        trend = "月線下整理"
        stance = "弱勢築底・等待站回月線"
        advice = (
            f"僅站回 5MA ({ma5:.2f})、仍在月線 ({ma20:.2f}) 之下，建議觀望為主；"
            f"須待帶量站上 {ma20:.2f} 且 MACD 翻正再進場。"
        )
    else:
        trend = "均線空頭・保守防守"
        stance = "保守觀望・嚴控部位"
        advice = (
            f"股價位於 5MA ({ma5:.2f}) 與月線 ({ma20:.2f}) 之下，短線空方主導；"
            f"切勿急於接刀，靜待止跌站回 5MA 且低檔 KD 黃金交叉再評估。"
        )

    levels = [
        f"短線支撐：月線 {ma20:.2f} ／ 5MA {ma5:.2f}",
        f"中期壓力：季線 {ma60:.2f}",
        f"偏多觸發：帶量站穩 {max(ma20, ma60):.2f} 且 MACD 維持正值",
        f"防守條件：收盤跌破月線 {ma20:.2f}（或 5MA {ma5:.2f}）須控管部位",
    ]
    return trend, stance, advice, levels


def fmt_price(val: float) -> str:
    return f"{val:,.0f}" if val >= 1000 else f"{val:,.2f}"


def main() -> None:
    if not WATCHLIST_PATH.exists():
        raise FileNotFoundError(f"Missing {WATCHLIST_PATH}")
    if not INDEX_HTML.exists():
        raise FileNotFoundError(f"Missing {INDEX_HTML}")

    with open(WATCHLIST_PATH, "r", encoding="utf-8") as f:
        wl = json.load(f)
    stocks_cfg = wl.get("stocks", [])
    if not stocks_cfg:
        raise ValueError("watchlist.json has no stocks")

    tz_tw = timezone(timedelta(hours=8))
    today_str = datetime.now(tz_tw).strftime("%Y-%m-%d")

    # 1. Fetch global benchmarks
    gl_dfs: dict[str, pd.DataFrame] = {}
    for sym, _, _ in GLOBAL_BENCHMARKS:
        raw = fetch_history(sym)
        if raw is not None:
            gl_dfs[sym] = add_indicators(raw)

    tnx_close = safe_float(gl_dfs["^TNX"]["Close"].iloc[-1], 4.5) if "^TNX" in gl_dfs else 4.5
    twd_close = safe_float(gl_dfs["TWD=X"]["Close"].iloc[-1], 32.0) if "TWD=X" in gl_dfs else 32.0
    sox_df = gl_dfs.get("^SOX")
    tsm_df = gl_dfs.get("TSM")
    ixic_df = gl_dfs.get("^IXIC")
    twii_df = gl_dfs.get("^TWII")
    twd_df = gl_dfs.get("TWD=X")

    us_last_date = (
        sox_df.index[-1].strftime("%m/%d")
        if sox_df is not None and len(sox_df)
        else datetime.now(tz_tw).strftime("%m/%d")
    )

    # 2. Fetch watchlist stocks and build TARGETS + close_map
    close_map: dict[str, pd.Series] = {}
    targets_js: list[dict] = []
    latest_dates: list[pd.Timestamp] = []
    below_60ma_cnt = 0

    for item in stocks_cfg:
        sym = str(item.get("symbol", "")).strip().upper()
        name = str(item.get("name", sym)).strip() or sym
        overheat = safe_float(item.get("overheat_bias", 6.0), 6.0)
        if not sym:
            continue

        raw = fetch_history(sym)
        if raw is None:
            print(f"[WARN] Skipping {sym} (no data from Yahoo Finance)")
            continue

        d = add_indicators(raw)
        close_map[sym] = d["Close"]
        last_dt = d.index[-1]
        latest_dates.append(last_dt)

        row = d.iloc[-1]
        prev = d.iloc[-2] if len(d) >= 2 else row
        prev5 = d.iloc[-6] if len(d) >= 6 else d.iloc[0]

        close = round(safe_float(row["Close"]), 2)
        c1d = round(safe_float(row["Ret"]) * 100.0, 2)
        c5d = round((close / safe_float(d["Close"].iloc[-6], close) - 1.0) * 100.0, 2) if len(d) >= 6 else 0.0
        c20d = round((close / safe_float(d["Close"].iloc[-21], close) - 1.0) * 100.0, 2) if len(d) >= 21 else 0.0
        c60d = round((close / safe_float(d["Close"].iloc[-61], close) - 1.0) * 100.0, 2) if len(d) >= 61 else 0.0

        ma5 = round(safe_float(row["MA5"], close), 2)
        ma20 = round(safe_float(row["MA20"], close), 2)
        ma60 = round(safe_float(row["MA60"], close), 2)
        bias20 = round(safe_float(row["Bias20"], 0.0), 2)
        rsi = round(safe_float(row["RSI"], 50.0), 2)
        macd_h = safe_float(row["MACD_Hist"], 0.0)
        macd_str = f"{'正值' if macd_h >= 0 else '負值'} ({macd_h:+.2f})"
        vol = round(safe_float(row["Vol20"], 0.0), 2)
        k_val = safe_float(row["K"], 50.0)
        d_val = safe_float(row["D"], 50.0)

        if close < ma60:
            below_60ma_cnt += 1

        is_tw = sym.endswith(".TW") or sym.endswith(".TWO")
        corr_obj = {
            "tsm": corr_60d(d["Ret"], tsm_df["Ret"], lag_bench=is_tw) if tsm_df is not None else 0.0,
            "sox": corr_60d(d["Ret"], sox_df["Ret"], lag_bench=is_tw) if sox_df is not None else 0.0,
            "ixic": corr_60d(d["Ret"], ixic_df["Ret"], lag_bench=is_tw) if ixic_df is not None else 0.0,
            "twii": corr_60d(d["Ret"], twii_df["Ret"], lag_bench=False) if twii_df is not None else 0.0,
            "twd": corr_60d(d["Ret"], twd_df["Ret"], lag_bench=False) if twd_df is not None else 0.0,
        }

        score, score_parts = compute_score(row, prev5, overheat, sox_df, tsm_df, twd_close, tnx_close)
        trend, stance, advice, levels = build_stance_and_advice(
            close, ma5, ma20, ma60, bias20, macd_h, vol, overheat, twd_close
        )

        # Today's triggered signal
        triggers = []
        if macd_h > 0 and safe_float(prev["MACD_Hist"]) <= 0 and close > ma5:
            triggers.append("MACD翻正+站5MA")
        if close > ma20 and safe_float(prev["Close"]) <= safe_float(prev["MA20"]):
            triggers.append("站回20MA轉強")
        if k_val > d_val and safe_float(prev["K"]) <= safe_float(prev["D"]) and k_val < 35:
            triggers.append("低檔KD黃金交叉")
        if close < ma20 and (
            safe_float(prev["Close"]) >= safe_float(prev["MA20"])
            or (macd_h < 0 and safe_float(prev["MACD_Hist"]) >= 0)
        ):
            triggers.append("跌破20MA+MACD轉弱")
        trig_str = "／".join(triggers) if triggers else "無新交叉訊號（延續前日結構）"

        rise_pat, fall_pat = turning_patterns(d)
        macro_note = (
            f"近 60 日與 TSM ADR ({corr_obj['tsm']:.3f})、費半 ({corr_obj['sox']:.3f})、"
            f"那指 ({corr_obj['ixic']:.3f})、大盤 ({corr_obj['twii']:.3f}) 及美元台幣 ({corr_obj['twd']:.3f}) 連動。"
            f"當前美 10 年債 {tnx_close:.2f}%、美元台幣 {twd_close:.2f}，操作須同步留意國際資金與匯率變化。"
        )

        full_label = name if sym.replace(".TW", "") in name or sym in name else f"{sym} {name}"
        if not full_label.startswith(sym):
            full_label = f"{sym} {name}"

        targets_js.append({
            "symbol": sym,
            "short": name,
            "full": full_label,
            "close": close,
            "dec1": f"最新日線：{last_dt.strftime('%Y-%m-%d')} ({c1d:+.2f}%)",
            "c1d": c1d,
            "c5d": c5d,
            "c20d": c20d,
            "c60d": c60d,
            "ma5": ma5,
            "ma20": ma20,
            "ma60": ma60,
            "bias20": bias20,
            "rsi": rsi,
            "macd": macd_str,
            "vol": vol,
            "trend": trend,
            "score": score,
            "scoreParts": score_parts,
            "corr": corr_obj,
            "levels": levels,
            "macro": macro_note,
            "kd": f"K:{k_val:.1f} / D:{d_val:.1f}",
            "triggered": trig_str,
            "dailyStance": stance,
            "dailyAdvice": advice,
            "risePat": rise_pat,
            "fallPat": fall_pat,
            "backtest": backtest_signals(d, overheat),
        })

    if not targets_js:
        raise RuntimeError("No stocks could be fetched from Yahoo Finance")

    # Add benchmarks to close_map for relative chart
    for sym, _, _ in GLOBAL_BENCHMARKS:
        if sym in gl_dfs and sym not in close_map:
            close_map[sym] = gl_dfs[sym]["Close"]

    tw_last_date = max(latest_dates).strftime("%Y-%m-%d") if latest_dates else today_str

    # Build aligned 60D price table (forward-fill & back-fill to handle US/TW holidays)
    hp = pd.DataFrame(close_map).sort_index().ffill().bfill().tail(60)
    dates_js = [dt.strftime("%m-%d") for dt in hp.index]
    prices_js = {
        col: [round(float(v), 2) if pd.notna(v) else None for v in hp[col]]
        for col in hp.columns
    }

    # Build GLOBALS list
    globals_js = []
    for sym, zh, inv in GLOBAL_BENCHMARKS:
        if sym == "^TWII" or sym not in gl_dfs:
            continue
        gdf = gl_dfs[sym]
        c = safe_float(gdf["Close"].iloc[-1])
        c_fmt = f"{c:.2f}%" if sym == "^TNX" else (f"{c:,.2f}" if c >= 100 else f"{c:.2f}")
        c1 = safe_float(gdf["Ret"].iloc[-1] * 100.0)
        c60 = safe_float((c / safe_float(gdf["Close"].iloc[-61], c) - 1.0) * 100.0) if len(gdf) >= 61 else 0.0
        hist = safe_float(gdf["MACD_Hist"].iloc[-1])
        globals_js.append({
            "sym": sym,
            "name": zh,
            "close": c_fmt,
            "c1d": round(c1, 2),
            "c60d": round(c60, 2),
            "note": "MACD 正值" if hist > 0 else "MACD 負值",
            "invert": inv,
        })

    # Update index.html
    with open(INDEX_HTML, "r", encoding="utf-8") as f:
        html = f.read()

    # Macro banner summary text
    total_cnt = len(targets_js)
    if below_60ma_cnt == total_cnt:
        ma60_summary = f"全數 {total_cnt} 檔均在季線下，須防短線洗盤"
    elif below_60ma_cnt == 0:
        ma60_summary = f"全數 {total_cnt} 檔均站穩季線，順勢偏多留意過熱"
    else:
        ma60_summary = f"追蹤 {total_cnt} 檔中有 {below_60ma_cnt} 檔位於季線下，留意強弱分化"

    html = re.sub(
        r'(<span id="header-date-badge"[^>]*>)[^<]+(</span>)|(<span class="text-xs px-2\.5 py-0\.5 rounded-full bg-\[var\(--secondary\)\] text-\[var\(--secondary-foreground\)\] font-mono">)[^<]+(</span>)',
        lambda m: (f"{m.group(1)}{today_str}{m.group(2)}" if m.group(1) else f"{m.group(3)}{today_str}{m.group(4)}"),
        html,
        count=1,
    )
    html = re.sub(
        r'日線最新：[^<]+',
        lambda _: f'日線最新：{tw_last_date}（自動更新：{today_str}）',
        html,
        count=1,
    )
    html = re.sub(
        r'美10年債 <strong>[^<]+</strong>、美元台幣 <strong>[^<]+</strong>[^<]*',
        lambda _: f'美10年債 <strong>{tnx_close:.2f}%</strong>、美元台幣 <strong>{twd_close:.2f}</strong>，{ma60_summary}',
        html,
        count=1,
    )
    html = re.sub(
        r'國際基準與總經儀表（[^）]+）',
        lambda _: f'國際基準與總經儀表（{us_last_date}）',
        html,
        count=1,
    )

    html = re.sub(
        r'const DATES = \[[^\n]*\];',
        lambda _: f'const DATES = {json.dumps(dates_js, ensure_ascii=False)};',
        html,
        count=1,
    )
    html = re.sub(
        r'const PRICES = \{[^\n]*\};',
        lambda _: f'const PRICES = {json.dumps(prices_js, ensure_ascii=False)};',
        html,
        count=1,
    )
    html = re.sub(
        r'const TARGETS = \[[^\n]*\];',
        lambda _: f'const TARGETS = {json.dumps(targets_js, ensure_ascii=False)};',
        html,
        count=1,
    )
    html = re.sub(
        r'const GLOBALS = \[[^\n]*\];',
        lambda _: f'const GLOBALS = {json.dumps(globals_js, ensure_ascii=False)};',
        html,
        count=1,
    )

    with open(INDEX_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[OK] Updated index.html for {today_str} ({len(targets_js)} stocks, latest={tw_last_date})")


if __name__ == "__main__":
    main()
