import json
import os
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf

HKT = timezone(timedelta(hours=8))

THEMES = [
    {"ticker": "SMH",  "name": "半導體",         "group": "AI與科技"},
    {"ticker": "CIBR", "name": "網絡安全",       "group": "AI與科技"},
    {"ticker": "IGV",  "name": "雲端軟件",       "group": "AI與科技"},
    {"ticker": "BOTZ", "name": "AI與機械人",     "group": "AI與科技"},
    {"ticker": "QTUM", "name": "量子計算",       "group": "AI與科技"},
    {"ticker": "ARKG", "name": "AI醫藥與基因組", "group": "醫療與生科"},
    {"ticker": "XBI",  "name": "生物科技",       "group": "醫療與生科"},
    {"ticker": "URA",  "name": "核能與鈾礦",     "group": "能源與基建"},
    {"ticker": "TAN",  "name": "太陽能",         "group": "能源與基建"},
    {"ticker": "GRID", "name": "電網與儲能",     "group": "能源與基建"},
    {"ticker": "PAVE", "name": "美國基建",       "group": "能源與基建"},
    {"ticker": "LIT",  "name": "鋰電池與電車",   "group": "能源與基建"},
    {"ticker": "IBIT", "name": "比特幣現貨",     "group": "數碼與金融"},
    {"ticker": "FINX", "name": "金融科技",       "group": "數碼與金融"},
    {"ticker": "ITA",  "name": "國防與航天",     "group": "週期與防守"},
    {"ticker": "UFO",  "name": "太空經濟",       "group": "週期與防守"},
    {"ticker": "COPX", "name": "銅礦",           "group": "週期與防守"},
    {"ticker": "GDX",  "name": "金礦",           "group": "週期與防守"},
    {"ticker": "ESPO", "name": "電競與遊戲",     "group": "消費與其他"},
    {"ticker": "KWEB", "name": "中概互聯網",     "group": "消費與其他"},
]

BENCHMARK = "SPY"
ALL_TICKERS = [t["ticker"] for t in THEMES] + [BENCHMARK]

def load_flows_csv(path="flows.csv"):
    """可選：如果倉庫內有 flows.csv（欄位: Date,Ticker,NetFlow_M,AUM_M）會自動合併"""
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    df["Ticker"] = df["Ticker"].str.upper().str.strip()
    return df

def main():
    reload_date_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT")
    reload_date_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    raw = yf.download(
        ALL_TICKERS,
        period="7mo",
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )

    closes = {}
    volumes = {}
    for tk in ALL_TICKERS:
        try:
            sub = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
            closes[tk] = sub["Close"].dropna()
            volumes[tk] = sub["Volume"].dropna()
        except Exception:
            continue

    price_df = pd.DataFrame(closes).sort_index().ffill().dropna(subset=[BENCHMARK])
    vol_df = pd.DataFrame(volumes).reindex(price_df.index).fillna(0)
    dates = [d.strftime("%Y-%m-%d") for d in price_df.index]

    flows_df = load_flows_csv()
    spy = price_df[BENCHMARK]

    output_themes = []
    csv_rows = []

    for item in THEMES:
        tk = item["ticker"]
        if tk not in price_df.columns:
            continue
        s = price_df[tk].ffill()
        v = vol_df[tk]

        rs_raw = (s / spy).replace([float("inf"), float("-inf")], pd.NA).ffill()
        rs_norm = (rs_raw / rs_raw.iloc[0]) * 100 if rs_raw.iloc[0] else rs_raw
        dollar_vol_m = (s * v) / 1e6

        def pct_change(series, n):
            if len(series) <= n or series.iloc[-1 - n] == 0:
                return 0.0
            return float((series.iloc[-1] / series.iloc[-1 - n] - 1) * 100)

        rs_5d = pct_change(rs_norm, 5)
        rs_20d = pct_change(rs_norm, 20)
        rs_42d = pct_change(rs_norm, 42)
        rs_accel = rs_5d - (rs_20d / 4.0)

        ret_5d = pct_change(s, 5)
        ret_20d = pct_change(s, 20)
        ret_42d = pct_change(s, 42)

        net_flows = [None] * len(dates)
        flow_pct_aum = [None] * len(dates)
        latest_aum = None
        if flows_df is not None:
            sub_f = flows_df[flows_df["Ticker"] == tk].set_index("Date")
            if not sub_f.empty:
                for i, d in enumerate(dates):
                    if d in sub_f.index:
                        row = sub_f.loc[d]
                        if isinstance(row, pd.DataFrame):
                            row = row.iloc[-1]
                        nf = float(row.get("NetFlow_M", 0)) if pd.notna(row.get("NetFlow_M")) else None
                        aum = float(row.get("AUM_M", 0)) if pd.notna(row.get("AUM_M")) else None
                        net_flows[i] = round(nf, 2) if nf is not None else None
                        if nf is not None and aum and aum > 0:
                            flow_pct_aum[i] = round((nf / aum) * 100, 3)
                            latest_aum = round(aum, 1)

        # 寫入完整 CSV 數據列（含最新 Reload_Date）
        for i, d in enumerate(dates):
            csv_rows.append({
                "Reload_Date": reload_date_hkt,
                "Date": d,
                "Ticker": tk,
                "Theme": item["name"],
                "Group": item["group"],
                "Close": round(float(s.iloc[i]), 2) if pd.notna(s.iloc[i]) else None,
                "RS_vs_SPY": round(float(rs_norm.iloc[i]), 2) if pd.notna(rs_norm.iloc[i]) else None,
                "Dollar_Vol_M": round(float(dollar_vol_m.iloc[i]), 1) if pd.notna(dollar_vol_m.iloc[i]) else 0,
                "NetFlow_M": net_flows[i],
                "Flow_Pct_AUM": flow_pct_aum[i],
            })

        output_themes.append({
            "ticker": tk,
            "name": item["name"],
            "group": item["group"],
            "close": round(float(s.iloc[-1]), 2),
            "ret_5d": round(ret_5d, 2),
            "ret_20d": round(ret_20d, 2),
            "ret_42d": round(ret_42d, 2),
            "rs_latest": round(float(rs_norm.iloc[-1]), 2),
            "rs_5d": round(rs_5d, 2),
            "rs_20d": round(rs_20d, 2),
            "rs_42d": round(rs_42d, 2),
            "rs_accel": round(rs_accel, 2),
            "latest_aum": latest_aum,
            "closes": [round(float(x), 2) if pd.notna(x) else None for x in s],
            "rs_series": [round(float(x), 2) if pd.notna(x) else None for x in rs_norm],
            "dollar_vol_m": [round(float(x), 1) if pd.notna(x) else 0 for x in dollar_vol_m],
            "net_flows_m": net_flows,
            "flow_pct_aum": flow_pct_aum,
        })

    payload = {
        "updated_at": reload_date_hkt,
        "updated_at_utc": reload_date_utc,
        "benchmark": BENCHMARK,
        "dates": dates,
        "themes": output_themes,
    }

    # 直接覆蓋上一次嘅 data.json 同 dashboard_full_data.csv
    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    pd.DataFrame(csv_rows).to_csv("dashboard_full_data.csv", index=False, encoding="utf-8-sig")
    print(f"Replaced data.json & dashboard_full_data.csv ({reload_date_hkt}) - {len(output_themes)} themes, {len(dates)} days.")

if __name__ == "__main__":
    main()
