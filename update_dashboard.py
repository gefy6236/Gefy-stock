            "kd": f"K:{k_val:.1f} / D:{d_val:.1f}",
            "triggered": trig_str,
            "dailyStance": stance,
            "dailyAdvice": advice,
            "risePat": rise_pat,
            "fallPat": fall_pat,
            "backtest": backtest_signals(d, overheat),
        })

    # Build aligned 60D price table
    hp = pd.DataFrame(close_map).sort_index().ffill().tail(60)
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

    html = re.sub(
        r'(<span class="text-xs px-2\.5 py-0\.5 rounded-full bg-\[var\(--secondary\)\] text-\[var\(--secondary-foreground\)\] font-mono">)[^<]+(</span>)',
        rf'\g<1>{today_str}\g<2>',
        html,
        count=1,
    )
    html = re.sub(r'日線最新：[^<]+', f'日線最新：{tw_last_date}（自動更新：{today_str}）', html, count=1)
    html = re.sub(
        r'美10年債 <strong>[^<]+</strong>、美元台幣 <strong>[^<]+</strong>',
        f'美10年債 <strong>{tnx_close:.2f}%</strong>、美元台幣 <strong>{twd_close:.2f}</strong>',
        html,
        count=1,
    )
    html = re.sub(r'const DATES = \[[^\n]+\];', f'const DATES = {json.dumps(dates_js, ensure_ascii=False)};', html, count=1)
    html = re.sub(r'const PRICES = \{[^\n]+\};', f'const PRICES = {json.dumps(prices_js, ensure_ascii=False)};', html, count=1)
    html = re.sub(r'const TARGETS = \[[^\n]+\];', f'const TARGETS = {json.dumps(targets_js, ensure_ascii=False)};', html, count=1)
    html = re.sub(r'const GLOBALS = \[[^\n]+\];', f'const GLOBALS = {json.dumps(globals_js, ensure_ascii=False)};', html, count=1)

    with open(INDEX_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[OK] Updated index.html for {today_str} ({len(targets_js)} stocks)")


if __name__ == "__main__":
    main()

Antigravity
