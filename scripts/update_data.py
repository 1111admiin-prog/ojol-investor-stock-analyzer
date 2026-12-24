import io
import json
import math
import os
import time
import urllib.request
from datetime import datetime, timezone, timedelta

import pandas as pd
import yfinance as yf

# Daftar cadangan prioritas (termasuk IPO baru 2025+ seperti ASPR)
EXTRA_TICKERS = [
    "ECII", "BUVA", "ASPR", "BBCA", "BBRI", "TLKM", "BRIS", "ANTM", "ADRO",
    "MDKA", "PGEO", "CUAN", "PTPP", "INET", "KPIG", "DOOH", "VKTR",
]

IDX_PROFILES_URL = (
    "https://www.idx.co.id/primary/ListedCompany/GetCompanyProfiles"
    "?emitenType=s&start=0&length=9999"
)
GITHUB_SECTORS_API = (
    "https://api.github.com/repos/wildangunawan/Dataset-Saham-IDX/"
    "contents/List%20Emiten/Sectors"
)
CHUNK_SIZE = 50


def clean(val, decimals=2):
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, decimals)
    except Exception:
        return None


def fetch_idx_official():
    tickers = set()
    try:
        req = urllib.request.Request(
            IDX_PROFILES_URL,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "Accept": "application/json, text/plain, */*",
                "Referer": "https://www.idx.co.id/",
            },
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        for row in rows:
            code = str(row.get("KodeEmiten", "")).strip().upper()
            if 3 <= len(code) <= 6 and code.isalnum():
                tickers.add(code)
        print(f"[IDX Resmi] Berhasil dapat {len(tickers)} emiten")
    except Exception as e:
        print(f"[IDX Resmi] Gagal/diblokir ({e}) — lanjut pakai cadangan")
    return tickers


def fetch_github_fallback():
    tickers = set()
    try:
        req = urllib.request.Request(
            GITHUB_SECTORS_API,
            headers={"User-Agent": "ojol-investor-stock-analyzer"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            items = json.loads(resp.read().decode("utf-8"))

        for item in items:
            name = item.get("name", "")
            dl_url = item.get("download_url")
            if not (name.endswith(".csv") and dl_url):
                continue
            try:
                csv_req = urllib.request.Request(
                    dl_url, headers={"User-Agent": "ojol-investor-stock-analyzer"}
                )
                with urllib.request.urlopen(csv_req, timeout=20) as cr:
                    raw = cr.read().decode("utf-8", errors="ignore")
                df_list = pd.read_csv(io.StringIO(raw))
                col = None
                for c in df_list.columns:
                    if str(c).strip().lower() in ("code", "kode", "ticker", "symbol"):
                        col = c
                        break
                if col is None and len(df_list.columns) > 0:
                    col = df_list.columns[0]
                if col is not None:
                    for val in df_list[col].dropna():
                        t = str(val).strip().upper().replace(".JK", "")
                        if 3 <= len(t) <= 6 and t.isalnum():
                            tickers.add(t)
            except Exception as e:
                print(f"[WARN] Gagal baca {name}: {e}")
        print(f"[GitHub Cadangan] Berhasil dapat {len(tickers)} emiten")
    except Exception as e:
        print(f"[GitHub Cadangan] Gagal: {e}")
    return tickers


def fetch_all_tickers():
    tickers = set(EXTRA_TICKERS)
    official = fetch_idx_official()
    tickers.update(official)
    if len(official) < 500:
        tickers.update(fetch_github_fallback())
    sorted_list = sorted(tickers)
    print(f"Total kode emiten terkumpul: {len(sorted_list)}")
    return sorted_list


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def analyze_df(ticker: str, hist: pd.DataFrame):
    if hist is None or hist.empty:
        return None
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in hist.columns for c in needed):
        return None

    df = hist[needed].copy().dropna()
    if len(df) < 25:
        return None

    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["VOL_MA20"] = df["Volume"].rolling(20).mean()
    df["RSI14"] = calc_rsi(df["Close"], 14)
    df["BB_MID"] = df["MA20"]
    df["BB_STD"] = df["Close"].rolling(20).std()
    df["BB_UP"] = df["BB_MID"] + 2 * df["BB_STD"]
    df["BB_LOW"] = df["BB_MID"] - 2 * df["BB_STD"]
    df["ATR14"] = calc_atr(df, 14)

    last = df.iloc[-1]
    prev = df.iloc[-2]

    close_p = float(last["Close"])
    prev_close = float(prev["Close"])
    if close_p <= 0 or prev_close <= 0:
        return None

    change_pct = ((close_p - prev_close) / prev_close) * 100
    ma5 = float(last["MA5"])
    ma20 = float(last["MA20"])
    vol = float(last["Volume"])
    vol_ma20 = float(last["VOL_MA20"]) if not pd.isna(last["VOL_MA20"]) else 0
    rvol = (vol / vol_ma20) if vol_ma20 > 0 else None
    rsi = float(last["RSI14"]) if not pd.isna(last["RSI14"]) else None
    bb_up = float(last["BB_UP"]) if not pd.isna(last["BB_UP"]) else None
    bb_mid = float(last["BB_MID"]) if not pd.isna(last["BB_MID"]) else None
    bb_low = float(last["BB_LOW"]) if not pd.isna(last["BB_LOW"]) else None
    bbw = ((bb_up - bb_low) / bb_mid) if (bb_up and bb_low and bb_mid) else None
    atr = float(last["ATR14"]) if not pd.isna(last["ATR14"]) else None

    recent20 = df.tail(20)
    support_20 = float(recent20["Low"].min())
    resistance_20 = float(recent20["High"].max())

    if close_p > ma5 > ma20:
        trend = "Uptrend Jangka Pendek"
    elif close_p > ma20:
        trend = "Bullish / Rebound"
    elif close_p < ma5 < ma20:
        trend = "Downtrend Jangka Pendek"
    else:
        trend = "Sideways / Konsolidasi"

    notes = []
    if rvol is not None and rvol >= 2.0:
        notes.append(f"Volume tinggi ({rvol:.2f}x MA20) — indikasi minat naik, belum membuktikan akumulasi bandar.")
    elif rvol is not None and rvol < 0.7:
        notes.append(f"Volume relatif sepi ({rvol:.2f}x MA20).")

    if rsi is not None:
        if rsi >= 70:
            notes.append(f"RSI {rsi:.1f} di area panas/jenuh beli — rawan koreksi.")
        elif rsi <= 30:
            notes.append(f"RSI {rsi:.1f} di area jenuh jual — pantau konfirmasi pantulan.")
        else:
            notes.append(f"RSI {rsi:.1f} di area netral.")

    if bb_up is not None and close_p > bb_up:
        notes.append("Penutupan di atas Bollinger Upper — rawan pullback.")

    entry_ideal = round(min(close_p, ma5 if ma5 > ma20 else close_p))
    if atr and atr > 0:
        sl = max(1, round(entry_ideal - 1.5 * atr))
        risk = max(1, entry_ideal - sl)
        tp1 = round(entry_ideal + 1.5 * risk)
        tp2 = round(entry_ideal + 2.5 * risk)
    else:
        sl = max(1, round(entry_ideal * 0.94))
        risk = max(1, entry_ideal - sl)
        tp1 = round(entry_ideal + 1.5 * risk)
        tp2 = round(entry_ideal + 2.5 * risk)

    if rsi is not None and rsi >= 75:
        status = "Menunggu Pullback"
    elif close_p > ma20 and rvol is not None and rvol >= 1.2:
        status = "Layak Dipantau"
    elif close_p < ma20:
        status = "Hindari / Tunggu Reversal"
    else:
        status = "Menunggu Konfirmasi"

    last_date = df.index[-1].strftime("%Y-%m-%d")

    return {
        "ticker": ticker,
        "symbol": f"{ticker}.JK",
        "date": last_date,
        "open": clean(last["Open"], 0),
        "high": clean(last["High"], 0),
        "low": clean(last["Low"], 0),
        "close": clean(close_p, 0),
        "prev_close": clean(prev_close, 0),
        "change_pct": clean(change_pct, 2),
        "volume": int(vol),
        "vol_ma20": int(vol_ma20) if vol_ma20 > 0 else None,
        "rvol": clean(rvol, 2),
        "indicators": {
            "ma5": clean(ma5, 2),
            "ma20": clean(ma20, 2),
            "ema9": clean(last["EMA9"], 2),
            "ema20": clean(last["EMA20"], 2),
            "rsi14": clean(rsi, 2),
            "bb_upper": clean(bb_up, 2),
            "bb_middle": clean(bb_mid, 2),
            "bb_lower": clean(bb_low, 2),
            "bbw": clean(bbw, 3),
            "atr14": clean(atr, 2),
        },
        "structure": {
            "trend": trend,
            "support_20": clean(support_20, 0),
            "resistance_20": clean(resistance_20, 0),
        },
        "plan_swing": {
            "entry": entry_ideal,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "invalidation": f"Skenario batal jika penutupan harian turun di bawah {sl}.",
        },
        "decision": status,
        "notes": notes,
        "broker_flow": {
            "broker_summary": None,
            "running_trade": None,
            "order_book": None,
            "status": "Belum tersedia — tidak ada sumber data broker gratis resmi yang terhubung.",
        },
    }


def main():
    wib = timezone(timedelta(hours=7))
    now_wib = datetime.now(wib).strftime("%Y-%m-%d %H:%M WIB")
    tickers = fetch_all_tickers()
    results = {}

    for start in range(0, len(tickers), CHUNK_SIZE):
        chunk = tickers[start:start + CHUNK_SIZE]
        symbols = [f"{t}.JK" for t in chunk]
        print(f"Batch {start + 1}-{start + len(chunk)} / {len(tickers)}")
        try:
            batch = yf.download(
                symbols,
                period="3mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                threads=True,
            )
            if batch is None or batch.empty:
                continue

            for t, sym in zip(chunk, symbols):
                try:
                    if len(symbols) == 1:
                        sub = batch
                    else:
                        if sym not in batch.columns.get_level_values(0):
                            continue
                        sub = batch[sym]
                    item = analyze_df(t, sub)
                    if item:
                        results[t] = item
                except Exception:
                    continue
        except Exception as e:
            print(f"[ERR] Batch gagal: {e}")
        time.sleep(0.5)

    os.makedirs("data", exist_ok=True)
    payload = {
        "updated_at": now_wib,
        "source": "Yahoo Finance (.JK)",
        "data_status": "End-of-Day / Delayed (Harian)",
        "count": len(results),
        "stocks": results,
    }
    with open("data/stocks.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Saved {len(results)} stocks to data/stocks.json")


if __name__ == "__main__":
    main()
