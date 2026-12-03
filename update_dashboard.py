#!/usr/bin/env python3
"""
Self-contained daily updater for GitHub Pages (Gefy-stock).
Reads watchlist.json, fetches real 1-year market data via yfinance, computes
technical indicators, 60D international correlations, 1-year turning-point
backtests, daily advice, and 0-100 investment scores, then updates index.html.
"""

import json
import os
import re
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WATCHLIST_PATH = os.path.join(BASE_DIR, "watchlist.json")
INDEX_HTML = os.path.join(BASE_DIR, "index.html")

GLOBAL_TICKERS = {
    "^TWII": "TAIEX",
    "^SOX": "費城半導體",
    "^IXIC": "那斯達克",
    "^GSPC": "S&P 500",
    "TSM": "台積電 ADR",
    "TWD=X": "美元／台幣",
    "^TNX": "美10年債殖利率",
}


def safe_float(val, default=0.0):
    try:
        if pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default


def fetch_df(sym: str, period: str = "1y") -> pd.DataFrame:
    try:
        df = yf.Ticker(sym).history(period=period, auto_adjust=False)
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["Close"]).copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["Close"]
    d["MA5"] = c.rolling(5).mean()
    d["MA20"] = c.rolling(20).mean()
    d["MA60"] = c.rolling(60).mean()
    d["Bias20"] = (c / d["MA20"] - 1) * 100

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    d["RSI14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["DIF"] = ema12 - ema26
    d["DEA"] = d["DIF"].ewm(span=9, adjust=False).mean()
    d["MACD_Hist"] = d["DIF"] - d["DEA"]

    low9 = d["Low"].rolling(9).min()
    high9 = d["High"].rolling(9).max()
    rsv = (c - low9) / (high9 - low9).replace(0, np.nan) * 100
    d["K"] = rsv.ewm(com=2, adjust=False).mean()
    d["D"] = d["K"].ewm(com=2, adjust=False).mean()

    d["Ret"] = c.pct_change()
    d["Vol20"] = d["Ret"].rolling(20).std() * np.sqrt(252) * 100
    d["Fwd_10D"] = (c.shift(-10) / c - 1) * 100
    d["Fwd_20D"] = (c.shift(-20) / c - 1) * 100
    return d


def detect_swings(d: pd.DataFrame, window: int = 8):
    lows, highs = [], []
    closes = d["Close"].values
    dates = d.index
    n = len(d)
    for i in range(window, n - window):
        seg = closes[i - window : i + window + 1]
        fwd10 = d["Fwd_10D"].iloc[i]
        if pd.isna(fwd10):
            continue
        if closes[i] == seg.min() and fwd10 >= 4.0:
            lows.append({
                "date": dates[i].strftime("%m-%d"),
                "k": round(safe_float(d["K"].iloc[i]), 1),
                "rsi": round(safe_float(d["RSI14"].iloc[i]), 1),
                "fwd10d": round(float(fwd10), 1),
            })
        elif closes[i] == seg.max() and fwd10 <= -4.0:
            highs.append({
                "date": dates[i].strftime("%m-%d"),
                "k": round(safe_float(d["K"].iloc[i]), 1),
                "rsi": round(safe_float(d["RSI14"].iloc[i]), 1),
                "fwd10d": round(float(fwd10), 1),
            })
    return lows, highs


def backtest_signals(d: pd.DataFrame, overheat_bias: float):
    prev = d.shift(1)
    defs = [
        ("起漲：MACD翻正且站5MA", (prev["MACD_Hist"] <= 0) & (d["MACD_Hist"] > 0) & (d["Close"] > d["MA5"]), "buy"),
        ("起漲：站回20MA轉強", (prev["Close"] <= prev["MA20"]) & (d["Close"] > d["MA20"]), "buy"),
        ("起漲：低檔KD金叉(K<35)", (prev["K"] <= prev["D"]) & (d["K"] > d["D"]) & (prev["K"] < 35), "buy"),
        ("警戒：跌破20MA＋MACD轉弱", (prev["Close"] >= prev["MA20"]) & (d["Close"] < d["MA20"]) & (d["MACD_Hist"] < prev["MACD_Hist"]), "sell"),
    ]
    out = []
    for label, mask, stype in defs:
        sub = d[mask].dropna(subset=["Fwd_10D"])
        if len(sub) == 0:
            continue
        win = (sub["Fwd_10D"] > 0).mean() * 100 if stype == "buy" else (sub["Fwd_10D"] < 0).mean() * 100
        out.append({
            "sig": label,
            "cnt": int(len(sub)),
            "win": round(float(win), 1),
            "r10": round(float(sub["Fwd_10D"].mean()), 2),
            "r20": round(float(sub["Fwd_20D"].dropna().mean()), 2) if sub["Fwd_20D"].notna().any() else 0.0,
            "type": stype,
        })
    return out


def lead_corr(tw_ret: pd.Series, us_df: pd.DataFrame) -> float:
    if us_df is None or us_df.empty:
        return 0.0
    us_ret = us_df["Close"].pct_change().dropna()
    aligned = []
    for dt in tw_ret.index:
        prev = us_ret[us_ret.index < dt]
        aligned.append(prev.iloc[-1] if len(prev) > 0 else np.nan)
    valid = pd.concat([tw_ret, pd.Series(aligned, index=tw_ret.index)], axis=1).dropna()
    return round(float(valid.iloc[:, 0].corr(valid.iloc[:, 1])), 3) if len(valid) >= 15 else 0.0


def same_corr(tw_ret: pd.Series, other_df: pd.DataFrame) -> float:
    if other_df is None or other_df.empty:
        return 0.0
    o_ret = other_df["Close"].pct_change().dropna()
    valid = pd.concat([tw_ret, o_ret], axis=1, sort=False).dropna()
    return round(float(valid.iloc[:, 0].corr(valid.iloc[:, 1])), 3) if len(valid) >= 15 else 0.0


DEFAULT_SCHEDULE = {
    "open_0900": True,
    "intraday_interval_min": 60,
    "post_market_tw": True,
    "post_market_us": True,
}


def format_schedule_badge(cfg: dict) -> str:
    parts = []
    if cfg.get("open_0900", True):
        parts.append("09:00開盤")
    interval = int(cfg.get("intraday_interval_min", 60) or 0)
    if interval > 0:
        parts.append(f"盤中每{interval}分")
    post = []
    if cfg.get("post_market_tw", True):
        post.append("台14:30")
    if cfg.get("post_market_us", True):
        post.append("美06:00")
    if post:
        parts.append("/".join(post))
    return "⏰ " + ("・".join(parts) if parts else "僅手動更新")


def main():
    with open(WATCHLIST_PATH, "r", encoding="utf-8") as f:
        wl_data = json.load(f)
    stocks = wl_data.get("stocks", [])
    schedule_cfg = dict(DEFAULT_SCHEDULE)
    if isinstance(wl_data.get("schedule"), dict):
        schedule_cfg.update(wl_data["schedule"])

    # Fetch global benchmarks
    gl_dfs = {}
    for sym in GLOBAL_TICKERS:
        df = fetch_df(sym, "6mo")
        if not df.empty:
            gl_dfs[sym] = add_indicators(df)

    sox_1d = safe_float(gl_dfs["^SOX"]["Ret"].iloc[-1] * 100) if "^SOX" in gl_dfs else 0.0
    twd_close = safe_float(gl_dfs["TWD=X"]["Close"].iloc[-1], 32.5) if "TWD=X" in gl_dfs else 32.5
    twd_ma20 = safe_float(gl_dfs["TWD=X"]["MA20"].iloc[-1], 32.5) if "TWD=X" in gl_dfs else 32.5
    twd_above_ma20 = twd_close > twd_ma20
    tnx_close = safe_float(gl_dfs["^TNX"]["Close"].iloc[-1], 4.5) if "^TNX" in gl_dfs else 4.5

    tw_now = datetime.now(timezone(timedelta(hours=8)))
    today_str = tw_now.strftime("%Y-%m-%d")
    now_tw_str = tw_now.strftime("%Y-%m-%d %H:%M")

    close_map = {}
    for gsym in ["^SOX", "^TWII", "TSM"]:
        if gsym in gl_dfs:
            close_map[gsym] = gl_dfs[gsym]["Close"]

    targets_js = []
    tw_last_date = today_str

    for item in stocks:
        sym = item["symbol"]
        name = item.get("name", sym)
        overheat = float(item.get("overheat_bias", 7.0))
        df = fetch_df(sym, "1y")
        if df.empty or len(df) < 30:
            print(f"[WARN] Skipping {sym}: insufficient data")
            continue
        d = add_indicators(df)
        close_map[sym] = d["Close"]
        now = d.iloc[-1]
        prev = d.iloc[-2]
        tw_last_date = d.index[-1].strftime("%Y-%m-%d")

        c = safe_float(now["Close"])
        ma5, ma20, ma60 = safe_float(now["MA5"]), safe_float(now["MA20"]), safe_float(now["MA60"])
        rsi = safe_float(now["RSI14"], 50.0)
        k_val, d_val = safe_float(now["K"], 50.0), safe_float(now["D"], 50.0)
        hist, prev_hist = safe_float(now["MACD_Hist"]), safe_float(prev["MACD_Hist"])
        bias20 = safe_float(now["Bias20"])
        vol = safe_float(now["Vol20"], 50.0)

        c1d = safe_float(now["Ret"] * 100)
        c5d = safe_float((c / d["Close"].iloc[-6] - 1) * 100) if len(d) >= 6 else 0.0
        c20d = safe_float((c / d["Close"].iloc[-21] - 1) * 100) if len(d) >= 21 else 0.0
        c60d = safe_float((c / d["Close"].iloc[-61] - 1) * 100) if len(d) >= 61 else 0.0

        # Score 0-100
        trend_pts = min(30, 8 + (5 if c > ma5 else 0) + (7 if c > ma20 else 0) + (10 if c > ma60 else 0))
        mom_pts = min(20, 8 + (6 if hist > 0 else 0) + (6 if 45 <= rsi <= 68 else (2 if rsi > 68 else (3 if rsi >= 35 else 0))))
        macro_pts = max(5, min(25, 15 + (3 if sox_1d > 1 else (-3 if sox_1d < -1.5 else 0)) - (2 if twd_above_ma20 else 0) - (2 if tnx_close >= 5.0 else 0)))
        vol_pts = 22 if vol < 40 else (19 if vol < 58 else (16 if vol < 75 else (12 if vol < 95 else 9)))
        if abs(bias20) > 8:
            vol_pts = max(5, vol_pts - 3)
        score = trend_pts + mom_pts + macro_pts + vol_pts

        # Signals & stance
        trig = []
        if prev["Close"] <= prev["MA20"] and c > ma20:
            trig.append("站回20MA轉強")
        if prev_hist <= 0 < hist and c > ma5:
            trig.append("MACD翻正+站5MA")
        if prev["K"] <= prev["D"] and k_val > d_val and prev["K"] < 35:
            trig.append("低檔KD金叉")
        if prev["Close"] >= prev["MA20"] and c < ma20:
            trig.append("跌破20MA警戒")
        trig_str = "、".join(trig) if trig else "無新交叉（延續前日結構）"

        if c > ma20 and c > ma60 and hist > 0:
            trend_zh, stance = "多頭排列・站穩季線", "偏多續抱／逢回找買點"
            advice = f"多頭結構完整；拉回不破月線 ({ma20:.2f}) 可分批承接。"
        elif c > ma20 and c < ma60 and hist > 0:
            trend_zh = "站上月線・受制季線" if vol < 85 else "跌深強彈・高波動"
            stance = "短線反彈・小量試單（防假突破）" if twd_above_ma20 else "反彈轉強・分批布局"
            advice = f"守穩月線 ({ma20:.2f}) 可小倉位操作，季線 ({ma60:.2f}) 前不追高，跌破 5MA ({ma5:.2f}) 先減碼。"
        elif c < ma20 and c > ma5:
            trend_zh, stance = "月線下整理", "弱勢築底・等待站回月線"
            advice = f"仍在月線 ({ma20:.2f}) 之下，先觀望，等帶量站上 {ma20:.2f} 再進場。"
        else:
            trend_zh, stance = "偏空整理", "空方警戒・保守觀望"
            advice = f"位於月線 ({ma20:.2f}) 與 5MA ({ma5:.2f}) 之下，不急著接刀，等待低檔止穩訊號。"

        tw_ret = d["Ret"].dropna().tail(60)
        c_tsm = lead_corr(tw_ret, gl_dfs.get("TSM"))
        c_sox = lead_corr(tw_ret, gl_dfs.get("^SOX"))
        c_ixic = lead_corr(tw_ret, gl_dfs.get("^IXIC"))
        c_twii = same_corr(tw_ret, gl_dfs.get("^TWII"))
        c_twd = same_corr(tw_ret, gl_dfs.get("TWD=X"))

        lows, highs = detect_swings(d)
        rise_pat = f"近期低點如 {lows[-1]['date']} (K={lows[-1]['k']}, RSI={lows[-1]['rsi']}, 後10日 +{lows[-1]['fwd10d']}%)" if lows else "關注低檔 KD 金叉或站回 20MA。"
        fall_pat = f"近期高點如 {highs[-1]['date']} (K={highs[-1]['k']}, RSI={highs[-1]['rsi']}, 後10日 {highs[-1]['fwd10d']}%)" if highs else "關注 K>80 高檔過熱破 5MA。"

        targets_js.append({
            "symbol": sym,
            "short": name,
            "full": f"{sym} {name}",
            "close": round(c, 2),
            "dec1": f"最新日線：{tw_last_date} ({c1d:+.2f}%)",
            "c1d": round(c1d, 2),
            "c5d": round(c5d, 2),
            "c20d": round(c20d, 2),
            "c60d": round(c60d, 2),
            "ma5": round(ma5, 2),
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "bias20": round(bias20, 2),
            "rsi": round(rsi, 2),
            "macd": f"{'正值' if hist >= 0 else '負值'} ({hist:+.2f})",
            "vol": round(vol, 2),
            "trend": trend_zh,
            "score": score,
            "scoreParts": [
                {"label": "趨勢位階", "val": trend_pts, "max": 30},
                {"label": "動能強度", "val": mom_pts, "max": 20},
                {"label": "國際順風", "val": macro_pts, "max": 25},
                {"label": "波動控管", "val": vol_pts, "max": 25},
            ],
            "corr": {"tsm": c_tsm, "sox": c_sox, "ixic": c_ixic, "twii": c_twii, "twd": c_twd},
            "levels": [
                f"短線支撐：月線 {ma20:.2f} ／ 5MA {ma5:.2f}",
                f"中期壓力：季線 {ma60:.2f}",
                f"偏多觸發：帶量站穩 {max(ma20, ma60):.2f} 且 MACD 維持正值",
                f"防守條件：收盤跌破月線 {ma20:.2f}（或 5MA {ma5:.2f}）須控管部位",
            ],
            "macro": f"近 60 日與 TSM ADR ({c_tsm:.3f})、費半 ({c_sox:.3f})、大盤 ({c_twii:.3f}) 及美元台幣 ({c_twd:.3f}) 連動。當前美10年債 {tnx_close:.2f}%、美元台幣 {twd_close:.2f}。",
            "kd": f"K:{k_val:.1f} / D:{d_val:.1f}",
            "triggered": trig_str,
            "dailyStance": stance,
            "dailyAdvice": advice,
            "risePat": rise_pat,
            "fallPat": fall_pat,
            "backtest": backtest_signals(d, overheat),
        })

    # Build aligned 60D price table
    hp = pd.DataFrame(close_map).sort_index().ffill().bfill().tail(60)
    dates_js = [dt.strftime("%m-%d") for dt in hp.index]
    prices_js = {col: [round(float(v), 2) if pd.notna(v) else None for v in hp[col]] for col in hp.columns}

    globals_js = []
    for sym, zh, inv in [
        ("^SOX", "費城半導體", False),
        ("TSM", "台積電 ADR", False),
        ("^IXIC", "那斯達克", False),
        ("^GSPC", "S&P 500", False),
        ("TWD=X", "美元／台幣", True),
        ("^TNX", "美10年債殖利率", True),
    ]:
        if sym not in gl_dfs:
            continue
        gdf = gl_dfs[sym]
        c = safe_float(gdf["Close"].iloc[-1])
        c_fmt = f"{c:.2f}%" if sym == "^TNX" else (f"{c:,.2f}" if c >= 100 else f"{c:.2f}")
        c1 = safe_float(gdf["Ret"].iloc[-1] * 100)
        c60 = safe_float((c / gdf["Close"].iloc[-61] - 1) * 100) if len(gdf) >= 61 else 0.0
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

    with open(INDEX_HTML, "r", encoding="utf-8") as f:
        html = f.read()

    sched_badge_text = format_schedule_badge(schedule_cfg)
    below_60ma_cnt = sum(1 for t in targets_js if t["close"] < t["ma60"])
    total_cnt = len(targets_js)
    if below_60ma_cnt == total_cnt:
        ma60_summary = f"全數 {total_cnt} 檔均在季線下，須防短線洗盤"
    elif below_60ma_cnt == 0:
        ma60_summary = f"全數 {total_cnt} 檔均站穩季線，順勢偏多留意過熱"
    else:
        ma60_summary = f"追蹤 {total_cnt} 檔中有 {below_60ma_cnt} 檔位於季線下，留意強弱分化"

    us_last_date = gl_dfs["^SOX"].index[-1].strftime("%m/%d") if "^SOX" in gl_dfs else tw_now.strftime("%m/%d")

    html = re.sub(
        r'(<span id="header-date-badge"[^>]*>)[^<]+(</span>)|(<span class="text-xs px-2\.5 py-0\.5 rounded-full bg-\[var\(--secondary\)\] text-\[var\(--secondary-foreground\)\] font-mono">)[^<]+(</span>)',
        lambda m: (f"{m.group(1)}{today_str}{m.group(2)}" if m.group(1) else f"{m.group(3)}{today_str}{m.group(4)}"),
        html,
        count=1,
    )
    html = re.sub(
        r'(<button id="schedule-badge"[^>]*>)[^<]+(</button>)',
        lambda m: f"{m.group(1)}{sched_badge_text}{m.group(2)}",
        html,
        count=1,
    )
    html = re.sub(r'日線最新：[^<]+', lambda _: f'日線最新：{tw_last_date}（自動更新：{now_tw_str}）', html, count=1)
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
    html = re.sub(r'const DATES = \[[^\n]*\];', lambda _: f'const DATES = {json.dumps(dates_js, ensure_ascii=False)};', html, count=1)
    html = re.sub(r'const PRICES = \{[^\n]*\};', lambda _: f'const PRICES = {json.dumps(prices_js, ensure_ascii=False)};', html, count=1)
    html = re.sub(r'const TARGETS = \[[^\n]*\];', lambda _: f'const TARGETS = {json.dumps(targets_js, ensure_ascii=False)};', html, count=1)
    html = re.sub(r'const GLOBALS = \[[^\n]*\];', lambda _: f'const GLOBALS = {json.dumps(globals_js, ensure_ascii=False)};', html, count=1)
    html = re.sub(r'const LAST_UPDATED_TW = "[^"]*";', lambda _: f'const LAST_UPDATED_TW = "{now_tw_str}";', html, count=1)
    html = re.sub(r'const SCHEDULE_CFG = \{[^\n]*\};', lambda _: f'const SCHEDULE_CFG = {json.dumps(schedule_cfg, ensure_ascii=False)};', html, count=1)

    with open(INDEX_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[OK] Updated index.html for {now_tw_str} ({len(targets_js)} stocks, schedule={sched_badge_text})")


if __name__ == "__main__":
    main()
