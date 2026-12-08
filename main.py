import os
import re
import time
import json
import html
from datetime import datetime
import requests
import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 全域參數設定
# ==========================================
MIN_AVG_TURNOVER = 20_000_000  # 20日平均成交額下限：2,000萬港元
CUSTOM_TICKERS_FILE = "custom_tickers.txt"
UNIVERSE_CACHE_FILE = "hk_ggt_universe.csv"
BREADTH_LOG_FILE = "hk_market_breadth_history.csv"
ALL_SCORES_CSV_FILE = "hk_all_scores.csv"
WATCHLIST_CSV_FILE = "hk_breakout_watchlist.csv"
TV_EXPORT_FILE = "tv_hk_watchlist.txt"
HTML_OUTPUT_FILE = "index.html"

# 保底核心港股通名單（僅當所有線上接口失敗且無本地快取時啟用）
FALLBACK_SEED_STOCKS = [
    ("0700.HK", "騰訊控股"), ("9988.HK", "阿里巴巴-W"), ("1810.HK", "小米集團-W"),
    ("3690.HK", "美團-W"), ("0941.HK", "中國移動"), ("0883.HK", "中國海洋石油"),
    ("0939.HK", "建設銀行"), ("1398.HK", "工商銀行"), ("3988.HK", "中國銀行"),
    ("2318.HK", "中國平安"), ("1299.HK", "友邦保險"), ("0388.HK", "香港交易所"),
    ("1211.HK", "比亞迪股份"), ("9660.HK", "地平線機器人-W"), ("9880.HK", "優必選"),
    ("0981.HK", "中芯國際"), ("1177.HK", "中國生物製藥"), ("2899.HK", "紫金礦業"),
    ("6693.HK", "赤峰黃金"), ("0020.HK", "商湯-W")
]


# ==========================================
# 1. 自動抓取最新完整港股通成分股名單
# ==========================================
def format_yf_hk_ticker(raw_code) -> str:
    digits = re.sub(r"\D", "", str(raw_code))
    if not digits:
        return ""
    num = int(digits)
    if num <= 0:
        return ""
    return f"{str(num).zfill(4)}.HK"


def _fetch_via_sina_api() -> pd.DataFrame:
    """方案 A（主力）：透過新浪財經公開接口抓取滬港通與深港通全部成分股"""
    url = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHKStockData"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://vip.stock.finance.sina.com.cn/"
    }
    all_rows = []
    for node in ["sh_hk_ggt", "sz_hk_ggt"]:
        for page in range(1, 15):
            params = {
                "page": page,
                "num": 100,
                "sort": "symbol",
                "asc": 1,
                "node": node,
                "_s_r_a": "page"
            }
            resp = requests.get(url, params=params, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            if not data or not isinstance(data, list):
                break
            for item in data:
                sym = str(item.get("symbol", "")).strip()
                name = str(item.get("name", "")).strip()
                if sym:
                    all_rows.append({"raw_code": sym, "name": name})
            if len(data) < 100:
                break
            time.sleep(0.25)

    if not all_rows:
        raise ValueError("新浪財經接口回傳空清單")
    return pd.DataFrame(all_rows).drop_duplicates(subset=["raw_code"])


def _fetch_via_akshare() -> pd.DataFrame:
    """方案 B（備用）：透過 akshare 抓取港股通成分股"""
    import akshare as ak
    df = ak.stock_hk_ggt_components_em()
    code_col = next((c for c in df.columns if "代码" in str(c) or "代碼" in str(c)), None)
    name_col = next((c for c in df.columns if "名称" in str(c) or "名稱" in str(c)), None)
    if not code_col:
        raise ValueError("無法在 akshare 回傳結果中找到股票代碼欄位")
    return pd.DataFrame({
        "raw_code": df[code_col].astype(str),
        "name": df[name_col].astype(str) if name_col else ""
    })


def _fetch_via_eastmoney_api() -> pd.DataFrame:
    """方案 C（備用）：東方財富自動翻頁接口"""
    url = "https://push2.eastmoney.com/api/qt/clist/get"
    headers = {"User-Agent": "Mozilla/5.0"}
    all_rows = []
    for page in range(1, 15):
        params = {
            "pn": page, "pz": 100, "po": 1, "np": 1,
            "fltt": 2, "invt": 2, "fid": "f12",
            "fs": "b:MK0144+f:!50,b:MK0146+f:!50",
            "fields": "f12,f14"
        }
        resp = requests.get(url, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        items = resp.json().get("data", {}).get("diff", [])
        if not items:
            break
        for item in items:
            all_rows.append({
                "raw_code": str(item.get("f12", "")),
                "name": str(item.get("f14", ""))
            })
        if len(items) < 100:
            break
        time.sleep(0.3)

    if not all_rows:
        raise ValueError("東方財富接口回傳空清單")
    return pd.DataFrame(all_rows).drop_duplicates(subset=["raw_code"])


def load_custom_tickers(filepath=CUSTOM_TICKERS_FILE) -> list:
    if not os.path.exists(filepath):
        return []
    custom_list = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            clean_line = line.split("#")[0].strip()
            if not clean_line:
                continue
            yf_code = format_yf_hk_ticker(clean_line)
            if yf_code:
                custom_list.append(yf_code)
    return custom_list


def get_hk_ggt_universe(cache_file=UNIVERSE_CACHE_FILE, exclude_rmb_counter=True):
    raw_df = None
    for fetcher_name, fetcher in [
        ("sina_api", _fetch_via_sina_api),
        ("akshare", _fetch_via_akshare),
        ("eastmoney_api", _fetch_via_eastmoney_api),
    ]:
        try:
            raw_df = fetcher()
            if raw_df is not None and not raw_df.empty:
                print(f"✅ 成功透過 {fetcher_name} 取得港股通原始名單（{len(raw_df)} 筆）")
                break
        except Exception as e:
            print(f"⚠️ {fetcher_name} 抓取失敗：{e}")

    records, seen = [], set()
    name_lookup = {}

    if os.path.exists(cache_file):
        try:
            cached = pd.read_csv(cache_file, dtype=str)
            if "Ticker" in cached.columns:
                name_lookup = dict(zip(cached["Ticker"], cached.get("Name", "").fillna("")))
        except Exception:
            pass

    if raw_df is not None and not raw_df.empty:
        for _, row in raw_df.iterrows():
            digits = re.sub(r"\D", "", str(row["raw_code"]))
            if not digits:
                continue
            num = int(digits)
            if exclude_rmb_counter and num >= 80000:
                continue
            yf_ticker = format_yf_hk_ticker(num)
            if yf_ticker and yf_ticker not in seen:
                seen.add(yf_ticker)
                name_val = str(row.get("name", "")).strip() or name_lookup.get(yf_ticker, "")
                records.append({"Ticker": yf_ticker, "Name": name_val})

    # 若線上抓取失敗或數量偏少，自動讀取本地快取保底
    if len(records) < 300 and name_lookup:
        print(f"ℹ️ 合併本地快取名單保底（快取共 {len(name_lookup)} 隻）")
        for ticker, name in name_lookup.items():
            if ticker not in seen:
                seen.add(ticker)
                records.append({"Ticker": ticker, "Name": name})

    # 合併 custom_tickers.txt 中的手動追加股票
    for ticker in load_custom_tickers():
        if ticker not in seen:
            seen.add(ticker)
            records.append({"Ticker": ticker, "Name": name_lookup.get(ticker, "自選追加")})

    # 最終防線：若線上全斷且無任何快取，啟用內建核心名單避免報錯
    if not records:
        print("⚠️ 啟用內建核心港股通保底名單")
        for ticker, name in FALLBACK_SEED_STOCKS:
            records.append({"Ticker": ticker, "Name": name})

    clean_df = pd.DataFrame(records).sort_values("Ticker").reset_index(drop=True)
    clean_df.to_csv(cache_file, index=False, encoding="utf-8-sig")

    tickers = clean_df["Ticker"].tolist()
    name_map = dict(zip(clean_df["Ticker"], clean_df["Name"]))
    print(f"✅ 港股通有效標的整理完成：共 {len(tickers)} 隻")
    return tickers, name_map


# ==========================================
# 2. 市場寬度紅綠燈判定與全市場分批掃描
# ==========================================
def evaluate_traffic_light(pct_50, pct_200, delta_50_5d):
    if pct_50 >= 50.0 and pct_200 >= 50.0:
        light = "🟢 綠燈 (進取)"
        action = "市寬強勢，允許積極執行突破買入訊號（建議倉位 70%-100%）"
    elif pct_50 < 30.0:
        light = "🔴 紅燈 (觀望)"
        action = "市寬薄弱，暫停開立新突破倉位，保留現金（建議倉位 0%-20%）"
    else:
        light = "🟡 黃燈 (防守)"
        if pct_50 >= 50.0 and pct_200 < 50.0:
            action = "屬中線空頭下的短線反彈，嚴控注碼並快進快出（建議倉位 30%-50%）"
        else:
            action = "市況震盪分歧，縮減單筆倉位，只留意評分前段龍頭（建議倉位 30%-50%）"

    trend_note = "擴張中 (↗)" if delta_50_5d > 0 else ("收縮中 (↘)" if delta_50_5d < 0 else "持平 (→)")
    return light, action, trend_note


def run_daily_scan(tickers, name_map, period="1y", chunk_size=150):
    print(f"正在分批下載 {len(tickers)} 隻港股日線數據...")

    breadth_stats = {
        "valid_stocks": 0,
        "above_50ma": 0,
        "above_50ma_5d_ago": 0,
        "above_200ma": 0,
        "advancers": 0,
        "decliners": 0,
        "new_high_52w": 0,
        "new_low_52w": 0,
    }

    records = []
    latest_trade_date = None

    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        print(f"  下載進度：{i + 1} ~ {min(i + chunk_size, len(tickers))} / {len(tickers)}")
        raw_data = yf.download(chunk, period=period, group_by="ticker", auto_adjust=True, threads=True)
        if raw_data is None or raw_data.empty:
            continue

        is_multi = isinstance(raw_data.columns, pd.MultiIndex)

        for ticker in chunk:
            try:
                if is_multi:
                    if ticker not in raw_data.columns.get_level_values(0):
                        continue
                    df = raw_data[ticker].dropna()
                else:
                    df = raw_data.dropna()

                if len(df) < 205:
                    continue

                if latest_trade_date is None:
                    latest_trade_date = df.index[-1].strftime("%Y-%m-%d")

                close = df["Close"]
                high = df["High"]
                low = df["Low"]
                vol = df["Volume"]

                ma50 = close.rolling(50).mean()
                ma150 = close.rolling(150).mean()
                ma200 = close.rolling(200).mean()

                c_now = float(close.iloc[-1])
                c_prev = float(close.iloc[-2])
                m50, m150, m200 = float(ma50.iloc[-1]), float(ma150.iloc[-1]), float(ma200.iloc[-1])

                # 統計全市場寬度
                breadth_stats["valid_stocks"] += 1
                if c_now > m50:
                    breadth_stats["above_50ma"] += 1
                if float(close.iloc[-6]) > float(ma50.iloc[-6]):
                    breadth_stats["above_50ma_5d_ago"] += 1
                if c_now > m200:
                    breadth_stats["above_200ma"] += 1

                if c_now > c_prev:
                    breadth_stats["advancers"] += 1
                elif c_now < c_prev:
                    breadth_stats["decliners"] += 1

                high_52w = float(high.rolling(250, min_periods=200).max().iloc[-1])
                low_52w = float(low.rolling(250, min_periods=200).min().iloc[-1])
                if float(high.iloc[-1]) >= high_52w:
                    breadth_stats["new_high_52w"] += 1
                if float(low.iloc[-1]) <= low_52w:
                    breadth_stats["new_low_52w"] += 1

                # 流動性過濾
                avg_turnover_20 = float((close * vol).rolling(20).mean().iloc[-1])
                if avg_turnover_20 < MIN_AVG_TURNOVER:
                    continue

                m200_prev = float(ma200.iloc[-20])

                # A. 趨勢結構分數 (滿分 30)
                trend_score = 0
                if c_now > m50: trend_score += 8
                if m50 > m150: trend_score += 8
                if m150 > m200: trend_score += 7
                if m200 > m200_prev: trend_score += 7

                # B. 加權動能回報 (後續做跨股百分位排名，滿分 40)
                ret_3m = (c_now / float(close.iloc[-63]) - 1) if len(close) >= 63 else 0.0
                ret_6m = (c_now / float(close.iloc[-126]) - 1) if len(close) >= 126 else 0.0
                ret_12m = (c_now / float(close.iloc[0]) - 1)
                weighted_rs_raw = 0.4 * ret_3m + 0.3 * ret_6m + 0.3 * ret_12m

                # C. 資金吸籌與前高距離 (滿分 30)
                diff = close.diff()
                up_vol = float(vol.where(diff > 0, 0).rolling(20).sum().iloc[-1])
                down_vol = float(vol.where(diff < 0, 0).rolling(20).sum().iloc[-1])
                ud_ratio = up_vol / down_vol if down_vol > 0 else 2.0
                ud_score = min(15.0, (ud_ratio / 1.5) * 15.0)

                dist_from_high = (high_52w - c_now) / high_52w if high_52w > 0 else 1.0
                high_score = max(0.0, (1.0 - dist_from_high / 0.25) * 15.0)

                # D. 波幅收窄與縮量識別
                range_10d = float(high.rolling(10).max().iloc[-1] - low.rolling(10).min().iloc[-1]) / c_now
                range_40d = float(high.rolling(40).max().iloc[-1] - low.rolling(40).min().iloc[-1]) / c_now
                contraction_ratio = range_10d / range_40d if range_40d > 0 else 1.0

                tr = pd.concat([
                    high - low,
                    (high - close.shift()).abs(),
                    (low - close.shift()).abs()
                ], axis=1).max(axis=1)
                atr_tight = float(tr.rolling(10).mean().iloc[-1]) < float(tr.rolling(50).mean().iloc[-1])

                vol_50 = float(vol.rolling(50).mean().iloc[-1])
                vol_ratio = float(vol.rolling(5).mean().iloc[-1]) / vol_50 if vol_50 > 0 else 1.0

                is_tight_setup = (
                    dist_from_high <= 0.15 and
                    range_10d <= 0.12 and
                    contraction_ratio <= 0.65 and
                    atr_tight and
                    vol_ratio <= 0.85
                )

                pivot_price = float(high.rolling(20).max().iloc[-1])

                records.append({
                    "Ticker": ticker,
                    "Name": name_map.get(ticker, ""),
                    "Close": round(c_now, 2),
                    "Trend_Score": trend_score,
                    "RS_Raw": weighted_rs_raw,
                    "Vol_High_Score": round(ud_score + high_score, 1),
                    "Dist_52W_High_%": round(dist_from_high * 100, 1),
                    "Range_10D_%": round(range_10d * 100, 1),
                    "Vol_DryUp_Ratio": round(vol_ratio, 2),
                    "Tight_Setup": is_tight_setup,
                    "Pivot_Price": round(pivot_price, 2),
                    "Max_Buy_5%": round(pivot_price * 1.05, 2),
                    "Stop_Loss_8%": round(pivot_price * 0.92, 2),
                })
            except Exception:
                continue

        time.sleep(0.5)

    n = breadth_stats["valid_stocks"]
    if n > 0:
        pct_50 = round(breadth_stats["above_50ma"] / n * 100, 1)
        pct_50_5d = round(breadth_stats["above_50ma_5d_ago"] / n * 100, 1)
        pct_200 = round(breadth_stats["above_200ma"] / n * 100, 1)
        delta_50 = round(pct_50 - pct_50_5d, 1)
        light, action, trend_note = evaluate_traffic_light(pct_50, pct_200, delta_50)
    else:
        pct_50 = pct_200 = delta_50 = 0.0
        light, action, trend_note = "⚪ 無數據", "無法計算市寬", "-"

    breadth_summary = {
        "Date": latest_trade_date or datetime.now().strftime("%Y-%m-%d"),
        "Valid_Stocks": n,
        "Above_50MA_%": pct_50,
        "Delta_50MA_5D_%": delta_50,
        "Above_200MA_%": pct_200,
        "Advancers": breadth_stats["advancers"],
        "Decliners": breadth_stats["decliners"],
        "NH_52W": breadth_stats["new_high_52w"],
        "NL_52W": breadth_stats["new_low_52w"],
        "Traffic_Light": light,
        "Trend": trend_note,
        "Action": action,
    }

    res_df = pd.DataFrame(records)
    if not res_df.empty:
        res_df["RS_Score"] = (res_df["RS_Raw"].rank(pct=True) * 40).round(1)
        res_df["Composite_Score"] = (
            res_df["Trend_Score"] + res_df["RS_Score"] + res_df["Vol_High_Score"]
        ).round(1)
        res_df = res_df.sort_values(by="Composite_Score", ascending=False).reset_index(drop=True)

    return breadth_summary, res_df


# ==========================================
# 3. 儲存歷史市寬 & 匯出 TradingView 清單
# ==========================================
def log_breadth_history(summary, filepath=BREADTH_LOG_FILE):
    row_df = pd.DataFrame([{
        "Date": summary["Date"],
        "Valid_Stocks": summary["Valid_Stocks"],
        "Above_50MA_%": summary["Above_50MA_%"],
        "Above_200MA_%": summary["Above_200MA_%"],
        "Advancers": summary["Advancers"],
        "Decliners": summary["Decliners"],
        "NH_52W": summary["NH_52W"],
        "NL_52W": summary["NL_52W"],
        "Traffic_Light": summary["Traffic_Light"],
    }])

    if os.path.exists(filepath):
        hist_df = pd.read_csv(filepath)
        hist_df = hist_df[hist_df["Date"] != summary["Date"]]
        hist_df = pd.concat([hist_df, row_df], ignore_index=True)
    else:
        hist_df = row_df

    hist_df = hist_df.sort_values("Date").reset_index(drop=True)
    hist_df.to_csv(filepath, index=False, encoding="utf-8-sig")


def convert_to_tv_ticker(ticker: str) -> str:
    code = str(ticker).upper().replace(".HK", "").strip().lstrip("0")
    return f"HKEX:{code}" if code else ""


def export_tradingview_watchlist(watchlist_df, filepath=TV_EXPORT_FILE, section_title="港股突破觀察清單"):
    tv_tickers = []
    if watchlist_df is not None and not watchlist_df.empty:
        tv_tickers = [convert_to_tv_ticker(t) for t in watchlist_df["Ticker"].tolist()]
        tv_tickers = [t for t in tv_tickers if t]

    content = f"###{section_title}\n" + ",".join(tv_tickers) if tv_tickers else f"###{section_title}\n"
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return tv_tickers


# ==========================================
# 4. 生成含 Chart.js 走勢圖的靜態 HTML 儀表板
# ==========================================
def build_table_rows(df, show_status=False):
    if df is None or df.empty:
        colspan = 10 if show_status else 9
        return f'<tr><td colspan="{colspan}" style="text-align:center; padding:24px; color:#94a3b8;">今日暫無符合條件的標的</td></tr>'

    rows = []
    for _, row in df.iterrows():
        tv_sym = convert_to_tv_ticker(row["Ticker"])
        tv_url = f"https://www.tradingview.com/chart/?symbol={tv_sym}"
        raw_name = str(row["Name"]) if "Name" in df.columns and pd.notna(row["Name"]) else ""
        name_html = f"<span class='stock-name'>{html.escape(raw_name)}</span>" if raw_name else ""
        status_td = ""
        if show_status:
            badge = "<span class='tag-ready'>蓄勢收窄</span>" if row["Tight_Setup"] else "<span class='tag-wait'>觀察中</span>"
            status_td = f"<td>{badge}</td>"

        rows.append(f"""
        <tr>
            <td><a href="{tv_url}" target="_blank" class="ticker-link">{html.escape(str(row['Ticker']))}</a>{name_html}</td>
            {status_td}
            <td>{row['Close']}</td>
            <td><span class="score-pill">{row['Composite_Score']}</span></td>
            <td>{row['Dist_52W_High_%']}%</td>
            <td>{row['Range_10D_%']}%</td>
            <td>{row['Vol_DryUp_Ratio']}x</td>
            <td class="up-text">{row['Pivot_Price']}</td>
            <td>{row['Max_Buy_5%']}</td>
            <td class="down-text">{row['Stop_Loss_8%']}</td>
        </tr>
        """)
    return "\n".join(rows)


def generate_html_dashboard(
    breadth: dict,
    watchlist_df,
    top_df,
    tv_tickers: list,
    history_csv=BREADTH_LOG_FILE,
    output_path=HTML_OUTPUT_FILE,
    max_history_days=120
):
    dates, ma50_series, ma200_series = [], [], []
    if os.path.exists(history_csv):
        try:
            hist_df = pd.read_csv(history_csv)
            if not hist_df.empty and {"Date", "Above_50MA_%", "Above_200MA_%"}.issubset(hist_df.columns):
                hist_df = hist_df.sort_values("Date").tail(max_history_days)
                dates = hist_df["Date"].astype(str).tolist()
                ma50_series = hist_df["Above_50MA_%"].fillna(0).round(1).tolist()
                ma200_series = hist_df["Above_200MA_%"].fillna(0).round(1).tolist()
        except Exception as e:
            print(f"⚠️ 讀取歷史市寬檔案失敗：{e}")

    if not dates:
        dates = [str(breadth.get("Date", "-"))]
        ma50_series = [float(breadth.get("Above_50MA_%", 0))]
        ma200_series = [float(breadth.get("Above_200MA_%", 0))]

    light_text = breadth.get("Traffic_Light", "⚪ 無數據")
    if "綠燈" in light_text:
        badge_bg, badge_border, badge_color = "rgba(34,197,94,0.15)", "#22c55e", "#4ade80"
    elif "紅燈" in light_text:
        badge_bg, badge_border, badge_color = "rgba(239,68,68,0.15)", "#ef4444", "#f87171"
    else:
        badge_bg, badge_border, badge_color = "rgba(234,179,8,0.15)", "#eab308", "#facc15"

    delta_50 = breadth.get("Delta_50MA_5D_%", 0.0)
    delta_color = "#4ade80" if delta_50 > 0 else ("#f87171" if delta_50 < 0 else "#94a3b8")
    delta_str = f"{delta_50:+.1f}% ({breadth.get('Trend', '-')})"

    watchlist_rows = build_table_rows(watchlist_df, show_status=False)
    top_rows = build_table_rows(top_df, show_status=True)
    tv_copy_str = ",".join(tv_tickers)

    html_template = """<!DOCTYPE html>
<html lang="zh-HK">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>港股通盤後市寬與突破觀察儀表板</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f8fafc; --muted: #94a3b8;
    --up: #4ade80; --down: #f87171; --accent: #38bdf8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans TC", sans-serif;
    background: var(--bg); color: var(--text); padding: 24px; line-height: 1.5;
  }
  .container { max-width: 1160px; margin: 0 auto; }
  .header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 16px; margin-bottom: 24px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
  }
  .header h1 { font-size: 1.5rem; font-weight: 700; }
  .date-tag { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
  .traffic-badge {
    padding: 10px 20px; border-radius: 999px; font-weight: 700; font-size: 1.05rem;
    background: __BADGE_BG__; border: 1px solid __BADGE_BORDER__; color: __BADGE_COLOR__;
  }
  .action-box {
    background: var(--card); border-left: 4px solid __BADGE_BORDER__;
    padding: 14px 18px; border-radius: 8px; margin-bottom: 24px; font-size: 0.95rem;
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px; margin-bottom: 24px;
  }
  .kpi-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px;
  }
  .kpi-label { color: var(--muted); font-size: 0.85rem; margin-bottom: 6px; }
  .kpi-value { font-size: 1.6rem; font-weight: 700; }
  .kpi-sub { font-size: 0.85rem; margin-top: 6px; color: var(--muted); }
  .chart-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 20px; margin-bottom: 28px;
  }
  .chart-header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-bottom: 14px;
  }
  .chart-header h2 { font-size: 1.1rem; font-weight: 700; }
  .chart-legend-note { font-size: 0.82rem; color: var(--muted); }
  .chart-box { position: relative; height: 290px; width: 100%; }
  .up-text { color: var(--up); font-weight: 600; }
  .down-text { color: var(--down); font-weight: 600; }
  .section-bar {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin: 26px 0 14px;
  }
  .btn-copy {
    background: var(--accent); color: #0f172a; border: none; border-radius: 6px;
    padding: 8px 14px; font-weight: 600; cursor: pointer; font-size: 0.88rem; text-decoration: none;
  }
  .btn-copy:hover { opacity: 0.9; }
  .table-wrap {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow-x: auto;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
  th, td { padding: 12px 14px; text-align: right; border-bottom: 1px solid var(--border); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; background: rgba(15,23,42,0.5); white-space: nowrap; }
  tr:last-child td { border-bottom: none; }
  tr:hover { background: rgba(255,255,255,0.03); }
  .ticker-link { color: var(--accent); text-decoration: none; font-weight: 700; }
  .ticker-link:hover { text-decoration: underline; }
  .stock-name { color: var(--muted); font-size: 0.82rem; margin-left: 6px; }
  .score-pill {
    background: rgba(56,189,248,0.15); color: var(--accent);
    padding: 3px 10px; border-radius: 999px; font-weight: 700;
  }
  .tag-ready {
    background: rgba(74,222,128,0.15); color: var(--up);
    padding: 2px 8px; border-radius: 6px; font-size: 0.8rem; font-weight: 600;
  }
  .tag-wait {
    background: rgba(148,163,184,0.15); color: var(--muted);
    padding: 2px 8px; border-radius: 6px; font-size: 0.8rem;
  }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1>📊 港股通盤後市場寬度與突破觀察儀表板</h1>
      <div class="date-tag">數據日期：__DATE__ ｜ 有效樣本：__VALID_STOCKS__ 隻</div>
    </div>
    <div class="traffic-badge">__LIGHT_TEXT__</div>
  </div>

  <div class="action-box">
    <strong>操作指引：</strong>__ACTION_TEXT__
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">站上 50MA 比例</div>
      <div class="kpi-value">__PCT_50__%</div>
      <div class="kpi-sub" style="color:__DELTA_COLOR__;">較 5 日前 __DELTA_STR__</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">站上 200MA 比例</div>
      <div class="kpi-value">__PCT_200__%</div>
      <div class="kpi-sub">中長線市場健康度</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">單日升跌家數</div>
      <div class="kpi-value">
        <span class="up-text">__ADV__</span> / <span class="down-text">__DEC__</span>
      </div>
      <div class="kpi-sub">升家數 / 跌家數</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">52 週新高 / 新低</div>
      <div class="kpi-value">
        <span class="up-text">__NH__</span> / <span class="down-text">__NL__</span>
      </div>
      <div class="kpi-sub">創年內新高 / 新低家數</div>
    </div>
  </div>

  <div class="chart-card">
    <div class="chart-header">
      <h2>📈 市場寬度歷史走勢（近 __DAYS_COUNT__ 個交易日）</h2>
      <div class="chart-legend-note">虛線參考：50% 綠燈門檻 ｜ 30% 紅燈警戒線</div>
    </div>
    <div class="chart-box">
      <canvas id="breadthChart"></canvas>
    </div>
  </div>

  <div class="section-bar">
    <h2>🔥 波幅收窄突破觀察清單（共 __WATCH_COUNT__ 隻）</h2>
    <button class="btn-copy" onclick="copyTV()">📋 一鍵複製 TradingView 代號</button>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>代號 (點擊看圖)</th>
          <th>收市價</th>
          <th>綜合評分</th>
          <th>距 52W 高</th>
          <th>10 日波幅</th>
          <th>縮量比</th>
          <th>Pivot 突破價</th>
          <th>5% 追高上限</th>
          <th>8% 止損價</th>
        </tr>
      </thead>
      <tbody>
        __WATCHLIST_ROWS__
      </tbody>
    </table>
  </div>

  <div class="section-bar">
    <h2>🏆 港股通綜合動能評分 Top 15 強勢股</h2>
    <a href="hk_all_scores.csv" download class="btn-copy">📥 下載完整港股通評分總表 (CSV)</a>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>代號 (點擊看圖)</th>
          <th>形態狀態</th>
          <th>收市價</th>
          <th>綜合評分</th>
          <th>距 52W 高</th>
          <th>10 日波幅</th>
          <th>縮量比</th>
          <th>Pivot 突破價</th>
          <th>5% 追高上限</th>
          <th>8% 止損價</th>
        </tr>
      </thead>
      <tbody>
        __TOP_ROWS__
      </tbody>
    </table>
  </div>
</div>

<script>
const chartDates = __CHART_DATES__;
const ma50Data = __CHART_50MA__;
const ma200Data = __CHART_200MA__;

const thresholdLinesPlugin = {
  id: 'thresholdLines',
  afterDatasetsDraw(chart) {
    const { ctx, chartArea: { left, right }, scales: { y } } = chart;
    const levels = [
      { value: 50, color: 'rgba(74, 222, 128, 0.45)', label: '50% 綠燈線' },
      { value: 30, color: 'rgba(248, 113, 113, 0.45)', label: '30% 紅燈線' }
    ];
    ctx.save();
    levels.forEach(lvl => {
      const yPos = y.getPixelForValue(lvl.value);
      ctx.beginPath();
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = lvl.color;
      ctx.moveTo(left, yPos);
      ctx.lineTo(right, yPos);
      ctx.stroke();
      ctx.fillStyle = lvl.color;
      ctx.font = '11px sans-serif';
      ctx.fillText(lvl.label, left + 6, yPos - 5);
    });
    ctx.restore();
  }
};

const pointRadius = chartDates.length <= 3 ? 4 : 1.5;

new Chart(document.getElementById('breadthChart'), {
  type: 'line',
  data: {
    labels: chartDates,
    datasets: [
      {
        label: '站上 50MA 比例 (%)',
        data: ma50Data,
        borderColor: '#4ade80',
        backgroundColor: 'rgba(74, 222, 128, 0.12)',
        borderWidth: 2.2,
        pointRadius: pointRadius,
        pointHoverRadius: 5,
        fill: true,
        tension: 0.25
      },
      {
        label: '站上 200MA 比例 (%)',
        data: ma200Data,
        borderColor: '#38bdf8',
        backgroundColor: 'transparent',
        borderWidth: 2,
        pointRadius: pointRadius,
        pointHoverRadius: 5,
        fill: false,
        tension: 0.25
      }
    ]
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { labels: { color: '#f8fafc', usePointStyle: true, boxWidth: 8 } },
      tooltip: {
        backgroundColor: '#0f172a', borderColor: '#334155', borderWidth: 1,
        callbacks: { label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y}%` }
      }
    },
    scales: {
      x: { ticks: { color: '#94a3b8', maxTicksLimit: 10 }, grid: { color: 'rgba(51, 65, 85, 0.35)' } },
      y: {
        min: 0, max: 100,
        ticks: { color: '#94a3b8', callback: val => val + '%' },
        grid: { color: 'rgba(51, 65, 85, 0.35)' }
      }
    }
  },
  plugins: [thresholdLinesPlugin]
});

function copyTV() {
  const text = "__TV_COPY_STR__";
  if (!text) { alert("今日暫無波幅收窄觀察清單代號可複製"); return; }
  navigator.clipboard.writeText(text).then(() => {
    alert("已複製 TradingView 格式代號：\\n" + text);
  });
}
</script>
</body>
</html>
"""

    replacements = {
        "__BADGE_BG__": badge_bg,
        "__BADGE_BORDER__": badge_border,
        "__BADGE_COLOR__": badge_color,
        "__DATE__": html.escape(str(breadth.get("Date", "-"))),
        "__VALID_STOCKS__": str(breadth.get("Valid_Stocks", 0)),
        "__LIGHT_TEXT__": html.escape(light_text),
        "__ACTION_TEXT__": html.escape(str(breadth.get("Action", "-"))),
        "__PCT_50__": str(breadth.get("Above_50MA_%", 0)),
        "__DELTA_COLOR__": delta_color,
        "__DELTA_STR__": html.escape(delta_str),
        "__PCT_200__": str(breadth.get("Above_200MA_%", 0)),
        "__ADV__": str(breadth.get("Advancers", 0)),
        "__DEC__": str(breadth.get("Decliners", 0)),
        "__NH__": str(breadth.get("NH_52W", 0)),
        "__NL__": str(breadth.get("NL_52W", 0)),
        "__DAYS_COUNT__": str(len(dates)),
        "__WATCH_COUNT__": str(len(watchlist_df) if watchlist_df is not None else 0),
        "__WATCHLIST_ROWS__": watchlist_rows,
        "__TOP_ROWS__": top_rows,
        "__TV_COPY_STR__": tv_copy_str,
        "__CHART_DATES__": json.dumps(dates, ensure_ascii=False),
        "__CHART_50MA__": json.dumps(ma50_series),
        "__CHART_200MA__": json.dumps(ma200_series),
    }

    for key, val in replacements.items():
        html_template = html_template.replace(key, val)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_template)

    print(f"✅ 已生成儀表板：{output_path}")


# ==========================================
# 主程式執行入口
# ==========================================
if __name__ == "__main__":
    tickers, name_map = get_hk_ggt_universe()
    breadth, df_all = run_daily_scan(tickers, name_map)
    log_breadth_history(breadth)

    all_score_cols = [
        "Rank", "Ticker", "Name", "Close",
        "Composite_Score", "Trend_Score", "RS_Score", "Vol_High_Score",
        "Tight_Setup", "Dist_52W_High_%", "Range_10D_%", "Vol_DryUp_Ratio",
        "Pivot_Price", "Max_Buy_5%", "Stop_Loss_8%"
    ]

    export_cols = [
        "Ticker", "Name", "Close", "Composite_Score", "Dist_52W_High_%",
        "Range_10D_%", "Vol_DryUp_Ratio", "Pivot_Price", "Max_Buy_5%", "Stop_Loss_8%"
    ]

    if not df_all.empty:
        df_ranked = df_all.copy()
        df_ranked.insert(0, "Rank", range(1, len(df_ranked) + 1))
        df_ranked[all_score_cols].to_csv(ALL_SCORES_CSV_FILE, index=False, encoding="utf-8-sig")
        print(f"✅ 已匯出完整港股通評分總表：{ALL_SCORES_CSV_FILE}（共 {len(df_ranked)} 隻）")

        score_threshold = 85 if "紅燈" in breadth["Traffic_Light"] else 70
        watchlist = df_all[
            (df_all["Composite_Score"] >= score_threshold) &
            (df_all["Tight_Setup"] == True)
        ].copy()
        watchlist[export_cols].to_csv(WATCHLIST_CSV_FILE, index=False, encoding="utf-8-sig")

        top_15 = df_all.head(15).copy()
    else:
        pd.DataFrame(columns=all_score_cols).to_csv(ALL_SCORES_CSV_FILE, index=False, encoding="utf-8-sig")
        pd.DataFrame(columns=export_cols).to_csv(WATCHLIST_CSV_FILE, index=False, encoding="utf-8-sig")
        watchlist = pd.DataFrame()
        top_15 = pd.DataFrame()

    tv_list = export_tradingview_watchlist(watchlist)
    generate_html_dashboard(breadth, watchlist, top_15, tv_list)
