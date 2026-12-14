import datetime
import html
import requests
import numpy as np
import pandas as pd
import yfinance as yf

# ====== 參數設定 ======
MIN_PRICE = 15.0                  # 最低股價濾網（避開雞蛋水餃股）
MIN_TODAY_VALUE_MILLION = 5       # 下載門檻：當日成交額 >= 500萬（保留窒息量縮個股）
MIN_AVG50_VALUE_MILLION = 30      # 流動性底線：50日均成交額 >= 3,000萬
TZ_TW = datetime.timezone(datetime.timedelta(hours=8))


def get_active_twse_stocks():
    """從證交所 OpenAPI 取得符合寬鬆底線的上市普通股 (.TW)"""
    url = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"無法取得上市清單: {e}")
        return {}

    stocks = {}
    min_val = MIN_TODAY_VALUE_MILLION * 1_000_000
    for row in data:
        code = str(row.get("Code", "")).strip()
        name = str(row.get("Name", "")).strip()
        if len(code) == 4 and code.isdigit() and not code.startswith("00"):
            try:
                close = float(str(row.get("ClosingPrice", "0")).replace(",", ""))
                trade_val = float(str(row.get("TradeValue", "0")).replace(",", ""))
                if trade_val <= 0:
                    vol = float(str(row.get("TradeVolume", "0")).replace(",", ""))
                    trade_val = close * vol
                if close >= MIN_PRICE and trade_val >= min_val:
                    stocks[f"{code}.TW"] = {"name": name, "market": "TWSE"}
            except ValueError:
                continue
    return stocks


def get_active_tpex_stocks():
    """從櫃買中心 OpenAPI 取得符合寬鬆底線的上櫃普通股 (.TWO)"""
    url = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"無法取得上櫃清單: {e}")
        return {}

    stocks = {}
    min_val = MIN_TODAY_VALUE_MILLION * 1_000_000
    for row in data:
        code = str(row.get("SecuritiesCompanyCode", "")).strip()
        name = str(row.get("CompanyName", "")).strip()
        if len(code) == 4 and code.isdigit() and not code.startswith("00"):
            try:
                close_str = str(row.get("Close", "")).replace(",", "").strip()
                if not close_str or close_str in ("---", "--", "N/A"):
                    continue
                close = float(close_str)
                amt_str = str(row.get("TransactionAmount", "0")).replace(",", "").strip()
                trade_val = float(amt_str) if amt_str and amt_str not in ("---", "--") else 0.0
                if trade_val <= 0:
                    vol_str = str(row.get("TradingShares", "0")).replace(",", "").strip()
                    trade_val = close * float(vol_str or 0)
                if close >= MIN_PRICE and trade_val >= min_val:
                    stocks[f"{code}.TWO"] = {"name": name, "market": "TPEX"}
            except ValueError:
                continue
    return stocks


def calc_linreg_momentum(series, length=20):
    """計算 TTM Squeeze 線性迴歸動能值"""
    x = np.arange(length)
    x_mean = x.mean()
    denom = ((x - x_mean) ** 2).sum()

    def _linreg_last(y):
        slope = ((x - x_mean) * (y - y.mean())).sum() / denom
        intercept = y.mean() - slope * x_mean
        return intercept + slope * (length - 1)

    return series.rolling(length).apply(_linreg_last, raw=True)


def format_twd_value(val_ntd):
    """將台幣成交金額格式化為『億』或『萬』"""
    if val_ntd >= 1e8:
        return f"{val_ntd / 1e8:.2f} 億"
    return f"{int(val_ntd / 1e4):,} 萬"


def analyze_stock(df, ticker, meta):
    """計算技術指標並依定式分流判斷量能（蓄勢量縮 vs. 點火出量）"""
    if df is None or len(df) < 70:
        return None

    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
    if len(df) < 70:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    open_ = df["Open"]
    vol = df["Volume"]

    trade_val = close * vol
    val_ma50 = trade_val.rolling(50).mean()
    if val_ma50.iloc[-1] < MIN_AVG50_VALUE_MILLION * 1_000_000:
        return None

    vol_ma5 = vol.rolling(5).mean()
    vol_ma20 = vol.rolling(20).mean()
    vol_ma50 = vol.rolling(50).mean()

    ema8 = close.ewm(span=8, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    sma20 = close.rolling(20).mean()
    sma60 = close.rolling(60).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()
    atr14 = tr.rolling(14).mean()

    std20 = close.rolling(20).std()
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    kc_upper = sma20 + 1.5 * atr20
    kc_lower = sma20 - 1.5 * atr20

    squeeze_on = (bb_upper < kc_upper) & (bb_lower > kc_lower)

    sq_days = 0
    for val in reversed(squeeze_on.values):
        if val:
            sq_days += 1
        else:
            break

    highest_20 = high.rolling(20).max()
    lowest_20 = low.rolling(20).min()
    midline = ((highest_20 + lowest_20) / 2.0 + sma20) / 2.0
    mom = calc_linreg_momentum(close - midline, 20)

    c_now = float(close.iloc[-1])
    c_prev = float(close.iloc[-2])
    pct_chg = (c_now - c_prev) / c_prev * 100
    e8_now, e8_prev = float(ema8.iloc[-1]), float(ema8.iloc[-2])
    e21_now, e21_prev = float(ema21.iloc[-1]), float(ema21.iloc[-2])
    s60_now, s60_prev = float(sma60.iloc[-1]), float(sma60.iloc[-5])
    a14_now = float(atr14.iloc[-1])
    mom_now, mom_prev = float(mom.iloc[-1]), float(mom.iloc[-2])

    val_now = float(trade_val.iloc[-1])
    vol_ratio_20 = float(vol.iloc[-1] / vol_ma20.iloc[-1]) if vol_ma20.iloc[-1] > 0 else 0
    vol_ratio_50 = float(vol.iloc[-1] / vol_ma50.iloc[-1]) if vol_ma50.iloc[-1] > 0 else 0
    vol5_vs_50 = float(vol_ma5.iloc[-1] / vol_ma50.iloc[-1]) if vol_ma50.iloc[-1] > 0 else 1.0
    atr_dist = (c_now - e21_now) / a14_now if a14_now > 0 else 0

    is_uptrend = (c_now > s60_now) and (s60_now >= s60_prev) and (c_now > e21_now)
    if not is_uptrend:
        return None

    recent_low = float(low.iloc[-5:].min())
    stop_loss = round(max(recent_low * 0.99, c_now - 2.0 * a14_now), 2)

    signals = []

    was_squeezed = bool(squeeze_on.iloc[-4:-1].any())
    if (
        was_squeezed
        and (not bool(squeeze_on.iloc[-1]))
        and mom_now > 0
        and mom_now > mom_prev
        and c_now > float(open_.iloc[-1])
        and vol_ratio_20 >= 1.3
    ):
        signals.append("squeeze_fire")

    is_volume_dry = (vol5_vs_50 < 0.85) or (vol_ratio_50 < 0.70)
    if sq_days >= 5 and e8_now > e21_now and mom_now >= mom_prev and is_volume_dry:
        signals.append("squeeze_on")

    propulsion_trend = (e8_now > e21_now) and (e8_now > e8_prev) and (e21_now > e21_prev)
    pulled_back = (float(low.iloc[-1]) <= e8_now * 1.015) and (c_now >= e21_now * 0.995)
    not_overextended = atr_dist < 2.2
    if propulsion_trend and pulled_back and not_overextended and c_now >= float(open_.iloc[-1]):
        signals.append("propulsion")

    if not signals:
        return None

    code = ticker.split(".")[0]
    return {
        "code": code,
        "name": meta["name"],
        "market": meta["market"],
        "close": round(c_now, 2),
        "pct_chg": round(pct_chg, 2),
        "trade_val": val_now,
        "trade_val_str": format_twd_value(val_now),
        "avg50_val_str": format_twd_value(float(val_ma50.iloc[-1])),
        "vol_ratio_20": round(vol_ratio_20, 2),
        "vol_ratio_50": round(vol_ratio_50, 2),
        "sq_days": sq_days,
        "atr_dist": round(atr_dist, 2),
        "stop_loss": stop_loss,
        "signals": signals,
        "overbought_warn": atr_dist >= 2.5,
    }


def get_market_status():
    """取得台灣加權指數 (^TWII) 趨勢狀態"""
    try:
        twii = yf.download("^TWII", period="6mo", progress=False, auto_adjust=True)
        if isinstance(twii.columns, pd.MultiIndex):
            twii.columns = twii.columns.get_level_values(0)
        close = twii["Close"].dropna()
        c = float(close.iloc[-1])
        prev = float(close.iloc[-2])
        chg = (c - prev) / prev * 100
        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma60 = float(close.rolling(60).mean().iloc[-1])

        if c > ma20 and c > ma60:
            regime, badge = "多頭趨勢（適合積極執行擠牌與推進器）", "bull"
        elif c < ma20 and c < ma60:
            regime, badge = "空頭趨勢（嚴控部位、切勿逢低攤平）", "bear"
        else:
            regime, badge = "區間震盪（縮小部位、嚴守市價停損）", "neutral"

        return {
            "close": f"{c:,.2f}",
            "chg": f"{chg:+.2f}%",
            "ma20": f"{ma20:,.0f}",
            "ma60": f"{ma60:,.0f}",
            "regime": regime,
            "badge": badge,
            "date": close.index[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        print(f"取得大盤資料失敗: {e}")
        return {
            "close": "N/A", "chg": "N/A", "ma20": "N/A", "ma60": "N/A",
            "regime": "資料取得失敗", "badge": "neutral",
            "date": datetime.datetime.now(TZ_TW).strftime("%Y-%m-%d"),
        }


def render_html(results, market, total_scanned):
    """生成靜態響應式 HTML 儀表板"""
    now_str = datetime.datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M (UTC+8)")

    fire_list = sorted([r for r in results if "squeeze_fire" in r["signals"]], key=lambda x: x["vol_ratio_20"], reverse=True)
    sq_list = sorted([r for r in results if "squeeze_on" in r["signals"]], key=lambda x: x["vol_ratio_50"])
    prop_list = sorted([r for r in results if "propulsion" in r["signals"]], key=lambda x: x["trade_val"], reverse=True)

    def build_rows(items):
        if not items:
            return '<tr><td colspan="7" class="empty">今日無符合此定式之標的</td></tr>'
        rows = []
        for r in items:
            chg_cls = "up" if r["pct_chg"] > 0 else ("down" if r["pct_chg"] < 0 else "")
            mkt_label = "上市" if r["market"] == "TWSE" else "上櫃"
            mkt_cls = "twse" if r["market"] == "TWSE" else "tpex"
            warn_tag = ' <span class="tag warn">⚠️ 正乖離大</span>' if r["overbought_warn"] else ""
            sq_tag = f' <span class="tag sq">壓縮 {r["sq_days"]} 天</span>' if r["sq_days"] > 0 else ""
            tv_url = f'https://tw.tradingview.com/chart/?symbol={r["market"]}:{r["code"]}'
            rows.append(f"""
            <tr data-market="{r["market"]}">
                <td>
                  <span class="mkt {mkt_cls}">{mkt_label}</span>
                  <a href="{tv_url}" target="_blank" class="stock-link"><strong>{r["code"]}</strong> {html.escape(r["name"])}</a>{sq_tag}{warn_tag}
                </td>
                <td>{r["close"]}</td>
                <td class="{chg_cls}">{r["pct_chg"]:+.2f}%</td>
                <td>{r["trade_val_str"]} <span class="sub">(50日均 {r["avg50_val_str"]}｜量比 {r["vol_ratio_50"]}x)</span></td>
                <td>{r["atr_dist"]} ATR</td>
                <td class="stop">{r["stop_loss"]}</td>
                <td><a href="{tv_url}" target="_blank" class="btn">看圖</a></td>
            </tr>""")
        return "\n".join(rows)

    page = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>台股上市櫃波段雷達｜駕馭交易 TTM Squeeze & 推進器</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --text: #f1f5f9; --muted: #94a3b8;
    --border: #334155; --up: #ef4444; --down: #22c55e; --accent: #38bdf8;
  }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 20px; line-height: 1.5; }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 20px; }}
  h1 {{ margin: 0; font-size: 1.5rem; }}
  .meta {{ color: var(--muted); font-size: 0.88rem; }}
  .market-bar {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 18px; margin-bottom: 20px; display: flex; flex-wrap: wrap; gap: 16px; align-items: center; justify-content: space-between; }}
  .badge {{ padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.9rem; }}
  .badge.bull {{ background: rgba(239,68,68,0.18); color: #fca5a5; }}
  .badge.bear {{ background: rgba(34,197,94,0.18); color: #86efac; }}
  .badge.neutral {{ background: rgba(234,179,8,0.18); color: #fde047; }}
  .controls {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }}
  .tabs, .filters {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .tab-btn, .flt-btn {{ background: var(--card); color: var(--muted); border: 1px solid var(--border); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 0.92rem; font-weight: 600; }}
  .tab-btn.active {{ background: var(--accent); color: #0f172a; border-color: var(--accent); }}
  .flt-btn.active {{ background: #475569; color: #ffffff; border-color: #64748b; }}
  .panel {{ display: none; background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow-x: auto; }}
  .panel.active {{ display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ padding: 11px 14px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; background: rgba(15,23,42,0.4); }}
  .up {{ color: var(--up); font-weight: 600; }}
  .down {{ color: var(--down); font-weight: 600; }}
  .stop {{ color: #fbbf24; font-weight: 600; }}
  .sub {{ color: var(--muted); font-size: 0.8rem; }}
  .stock-link {{ color: var(--text); text-decoration: none; }}
  .stock-link:hover {{ color: var(--accent); }}
  .btn {{ background: rgba(56,189,248,0.15); color: var(--accent); padding: 4px 10px; border-radius: 6px; text-decoration: none; font-size: 0.82rem; font-weight: 600; }}
  .btn:hover {{ background: var(--accent); color: #0f172a; }}
  .mkt {{ display: inline-block; font-size: 0.72rem; padding: 2px 6px; border-radius: 4px; margin-right: 6px; font-weight: 600; }}
  .mkt.twse {{ background: rgba(56,189,248,0.18); color: #7dd3fc; }}
  .mkt.tpex {{ background: rgba(244,114,182,0.18); color: #f9a8d4; }}
  .tag {{ font-size: 0.75rem; padding: 2px 6px; border-radius: 4px; margin-left: 6px; }}
  .tag.sq {{ background: rgba(168,85,247,0.2); color: #d8b4fe; }}
  .tag.warn {{ background: rgba(245,158,11,0.2); color: #fcd34d; }}
  .empty {{ text-align: center; color: var(--muted); padding: 28px; }}
  footer {{ margin-top: 24px; color: var(--muted); font-size: 0.82rem; text-align: center; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>📊 台股上市櫃波段雷達（駕馭交易定式）</h1>
    <div class="meta">資料日期：{market["date"]} ｜ 掃描 {total_scanned} 檔 ｜ 更新時間：{now_str}</div>
  </header>

  <div class="market-bar">
    <div><strong>加權指數 (^TWII)</strong>：{market["close"]} ({market["chg"]}) ｜ 月線：{market["ma20"]} ｜ 季線：{market["ma60"]}</div>
    <span class="badge {market["badge"]}">{market["regime"]}</span>
  </div>

  <div class="controls">
    <div class="tabs">
      <button class="tab-btn active" onclick="showTab('fire', this)">🔥 擠牌點火・帶量 ({len(fire_list)})</button>
      <button class="tab-btn" onclick="showTab('sq', this)">⏳ 擠牌蓄勢・量縮 ({len(sq_list)})</button>
      <button class="tab-btn" onclick="showTab('prop', this)">🚀 推進器拉回 ({len(prop_list)})</button>
    </div>
    <div class="filters">
      <button class="flt-btn active" onclick="filterMarket('ALL', this)">全部</button>
      <button class="flt-btn" onclick="filterMarket('TWSE', this)">上市</button>
      <button class="flt-btn" onclick="filterMarket('TPEX', this)">上櫃</button>
    </div>
  </div>

  <div id="fire" class="panel active">
    <table>
      <thead><tr><th>個股</th><th>收盤價</th><th>漲跌幅</th><th>當日成交額 (50日均額｜量比)</th><th>距 21EMA</th><th>參考停損</th><th>圖表</th></tr></thead>
      <tbody>{build_rows(fire_list)}</tbody>
    </table>
  </div>

  <div id="sq" class="panel">
    <table>
      <thead><tr><th>個股</th><th>收盤價</th><th>漲跌幅</th><th>當日成交額 (50日均額｜量比)</th><th>距 21EMA</th><th>參考停損</th><th>圖表</th></tr></thead>
      <tbody>{build_rows(sq_list)}</tbody>
    </table>
  </div>

  <div id="prop" class="panel">
    <table>
      <thead><tr><th>個股</th><th>收盤價</th><th>漲跌幅</th><th>當日成交額 (50日均額｜量比)</th><th>距 21EMA</th><th>參考停損</th><th>圖表</th></tr></thead>
      <tbody>{build_rows(prop_list)}</tbody>
    </table>
  </div>

  <footer>
    流動性底線：50日均成交額 ≥ {MIN_AVG50_VALUE_MILLION} 百萬元（下載門檻當日 ≥ {MIN_TODAY_VALUE_MILLION} 百萬元，避免誤殺窒息量）。擠牌蓄勢依量比由小到大排序（越量縮越靠前）。
  </footer>
</div>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}

function filterMarket(mkt, btn) {{
  document.querySelectorAll('.flt-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('tbody tr[data-market]').forEach(tr => {{
    tr.style.display = (mkt === 'ALL' || tr.dataset.market === mkt) ? '' : 'none';
  }});
}}
</script>
</body>
</html>"""

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(page)
    print(f"已產生 index.html：擠牌點火 {len(fire_list)} 檔 / 擠牌蓄勢 {len(sq_list)} 檔 / 推進器 {len(prop_list)} 檔")


def main():
    print("1. 取得大盤狀態...")
    market = get_market_status()

    print("2. 取得上市＋上櫃普通股清單（寬鬆門檻，保留量縮股）...")
    stocks = {}
    stocks.update(get_active_twse_stocks())
    stocks.update(get_active_tpex_stocks())
    tickers = list(stocks.keys())
    print(f"共計準備下載 {len(tickers)} 檔歷史日線資料...")

    results = []
    batch_size = 80
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        try:
            raw = yf.download(batch, period="6mo", group_by="ticker", progress=False, auto_adjust=True, threads=True)
        except Exception as e:
            print(f"批次 {i} 下載失敗: {e}")
            continue

        for t in batch:
            try:
                df_t = raw[t] if len(batch) > 1 else raw
                if isinstance(df_t.columns, pd.MultiIndex):
                    df_t.columns = df_t.columns.get_level_values(0)
                res = analyze_stock(df_t, t, stocks[t])
                if res:
                    results.append(res)
            except Exception:
                continue

    print("3. 輸出網頁...")
    render_html(results, market, len(tickers))


if __name__ == "__main__":
    main()
