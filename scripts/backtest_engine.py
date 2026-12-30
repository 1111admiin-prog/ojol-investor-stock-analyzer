```python
#!/usr/bin/env python3
"""
Ojol Investor - Mesin Rekap Uji Kinerja Otomatis (3 Mode, Rp0) — v1.2
Membaca data/stocks.json dan memperbarui data/backtest.json secara otomatis
tanpa mengubah scripts/update_data.py yang sudah ada.

Aturan v1.2 (selaras dengan index.html):
- 3 akun simulasi modal awal Rp 10.000.000 per mode:
  1. Scalping : budget Rp 500.000/emiten, tutup di hari yang sama (maks 1 hari)
  2. Intraday : budget Rp 500.000/emiten, hold maks 2 hari bursa
  3. Swing    : budget Rp 1.000.000/emiten, hold maks 10 hari bursa (maks 10 slot aktif)
- Filter Top 10 screener: NT >= Rp 5 miliar/hr dan harga Rp 60 - Rp 1.000
- Guardrail SL/TP dinamis berbasis ATR (di-snap ke fraksi BEI):
  * Scalping : SL = min(0.6 x ATR, 3%), TP1 = 1.35R, TP2 = min(2.5R, +8%)
  * Intraday : SL = min(1.0 x ATR, 5%), TP1 = 1.5R,  TP2 = min(2.2R, +12%)
  * Swing    : SL = min(1.5 x ATR, 8%), TP1 = 1.5R,  TP2 = min(2.5R, +20%)
- Fee broker estimasi: beli 0,15% & jual 0,25%
- Konservatif: jika dalam 1 candle harian High kena TP dan Low kena SL sekaligus,
  dianggap kena SL duluan.
- Metrik evaluasi tambahan: Max Drawdown, Profit Factor, Avg Win/Loss,
  Expectancy, dan Win Rate.
- Auto-reset bersih dari Rp 10.000.000 jika data/backtest.json lama bukan RULES_VERSION v1.2.
"""

import json
import math
import os
from datetime import datetime, timezone, timedelta

STOCKS_PATH = "data/stocks.json"
OUT_PATH = "data/backtest.json"
RULES_VERSION = "v1.2"

INITIAL_CAPITAL = 10_000_000
FEE_BUY = 0.0015
FEE_SELL = 0.0025
MIN_TX_VAL = 5_000_000_000
MIN_PRICE = 60
MAX_ENTRY_PRICE = 1000
MAX_CLOSED_HISTORY = 200

MODE_CONFIG = {
    "Scalping": {
        "budget": 500_000,
        "max_hold_days": 1,
        "max_open": 10,
        "rule_label": "Rp500rb/emiten • 1 hr",
    },
    "Intraday": {
        "budget": 500_000,
        "max_hold_days": 2,
        "max_open": 20,
        "rule_label": "Rp500rb/emiten • maks 2 hr",
    },
    "Swing": {
        "budget": 1_000_000,
        "max_hold_days": 10,
        "max_open": 10,
        "rule_label": "Rp1jt/emiten • maks 10 hr",
    },
}


def get_tick_size(price: float) -> int:
    if price < 200:
        return 1
    if price < 500:
        return 2
    if price < 2000:
        return 5
    if price < 5000:
        return 10
    return 25


def snap_tick(price: float, direction: str = "nearest") -> int:
    p = max(1.0, float(price))
    t = get_tick_size(p)
    if direction == "down":
        res = math.floor(p / t) * t
    elif direction == "up":
        res = math.ceil(p / t) * t
    else:
        res = round(p / t) * t
    res = max(1, int(res))
    t2 = get_tick_size(res)
    if t2 != t and res % t2 != 0:
        if direction == "down":
            res = math.floor(res / t2) * t2
        elif direction == "up":
            res = math.ceil(res / t2) * t2
        else:
            res = round(res / t2) * t2
    return max(1, int(res))


def snap_plan_levels(entry_raw: float, sl_raw: float, tp1_raw: float, tp2_raw: float):
    entry = snap_tick(entry_raw, "nearest")
    sl = snap_tick(sl_raw, "down")
    if sl >= entry:
        t = get_tick_size(max(1, entry - 1))
        sl = max(1, snap_tick(entry - t, "down"))
    tp1 = snap_tick(tp1_raw, "up")
    if tp1 <= entry:
        tp1 = snap_tick(entry + get_tick_size(entry), "up")
    tp2 = snap_tick(tp2_raw, "up")
    if tp2 <= tp1:
        tp2 = snap_tick(tp1 + get_tick_size(tp1), "up")
    return entry, sl, tp1, tp2


def score_stock(s: dict, mode: str):
    close = float(s.get("close") or 0)
    vol = float(s.get("volume") or 0)
    if close <= 0 or vol <= 0:
        return None
    tx_val = close * vol
    rvol = s.get("rvol")
    rsi = s.get("rsi14")
    ma5 = s.get("ma5")
    ma20 = s.get("ma20")
    bb_mid = s.get("bb_mid")
    bb_up = s.get("bb_upper")
    atr = float(s.get("atr14") or max(1.0, close * 0.03))
    chg = float(s.get("change_pct") or 0)
    atr_pct = (atr / close) * 100.0 if close > 0 else 0

    score = 0
    overext = False
    dist_warn = False

    if mode == "Scalping":
        if tx_val >= 20e9: score += 25
        elif tx_val >= 5e9: score += 20
        elif tx_val >= 1e9: score += 12
        else: score += 3

        if rvol is not None and rvol >= 4: score += 25
        elif rvol is not None and rvol >= 2.5: score += 19
        elif rvol is not None and rvol >= 1.5: score += 13
        elif rvol is not None and rvol >= 1.0: score += 7
        else: score += 2

        if 3 <= atr_pct <= 8: score += 15
        elif 2 <= atr_pct < 3 or 8 < atr_pct <= 12: score += 10
        elif atr_pct > 12: score += 6
        else: score += 3

        if ma5 and close > ma5 and 0.5 <= chg <= 6: score += 20
        elif ma5 and close > ma5 and 6 < chg <= 10: score += 13
        elif chg > 10: score += 4; overext = True
        elif chg >= 0: score += 6
        elif chg <= -2: score -= 12; dist_warn = True
        else: score += 2

        if rsi is not None and 55 <= rsi <= 68: score += 15
        elif rsi is not None and 48 <= rsi < 55: score += 11
        elif rsi is not None and 68 < rsi <= 75: score += 7; overext = True
        elif rsi is not None and rsi > 75: score += 2; overext = True
        else: score += 3

        # Guardrail Scalping v1.2: SL <= 3%, TP1 = 1.35R, TP2 <= +8%
        entry = close
        risk = max(1.0, min(round(atr * 0.6), entry * 0.03))
        sl = max(1.0, entry - risk)
        tp1 = entry + risk * 1.35
        tp2 = entry + min(risk * 2.5, entry * 0.08)

    elif mode == "Intraday":
        if ma5 and ma20 and close > ma5 > ma20: score += 25
        elif ma20 and close > ma20: score += 16
        else: score += 3

        if tx_val >= 15e9: score += 15
        elif tx_val >= 3e9: score += 11
        elif tx_val >= 1e9: score += 6

        if rvol is not None and rvol >= 2.5: score += 20
        elif rvol is not None and rvol >= 1.5: score += 15
        elif rvol is not None and rvol >= 1.1: score += 9
        else: score += 3

        if rsi is not None and 50 <= rsi <= 68: score += 20
        elif rsi is not None and 45 <= rsi < 50: score += 13
        elif rsi is not None and rsi > 68: score += 7; overext = True
        else: score += 5

        if bb_mid and bb_up and bb_mid <= close <= bb_up: score += 20
        elif bb_up and close > bb_up: score += 7; overext = True
        else: score += 6

        if chg <= -3 and rvol is not None and rvol >= 1.5:
            score -= 12; dist_warn = True

        # Guardrail Intraday v1.2: SL <= 5%, TP1 = 1.5R, TP2 <= +12%
        entry = round(min(close, (close + ma5) / 2 if (ma5 and close > ma5) else close))
        risk = max(1.0, min(round(atr * 1.0), entry * 0.05))
        sl = max(1.0, entry - risk)
        tp1 = entry + risk * 1.5
        tp2 = entry + min(risk * 2.2, entry * 0.12)

    else:  # Swing
        if ma5 and ma20 and close > ma5 > ma20: score += 25
        elif ma20 and close > ma20: score += 17
        elif ma5 and ma20 and ma5 > ma20: score += 10
        else: score += 2

        if tx_val >= 10e9: score += 15
        elif tx_val >= 2e9: score += 11
        elif tx_val >= 1e9: score += 6

        if rvol is not None and rvol >= 2.2: score += 20
        elif rvol is not None and rvol >= 1.3: score += 15
        elif rvol is not None and rvol >= 0.9: score += 9
        else: score += 2

        if rsi is not None and 50 <= rsi <= 66: score += 20
        elif rsi is not None and 42 <= rsi < 50: score += 13
        elif rsi is not None and 66 < rsi < 74: score += 10; overext = True
        elif rsi is not None and rsi >= 74: score += 4; overext = True
        else: score += 5

        if bb_mid and bb_up and bb_mid <= close <= bb_up: score += 20
        elif bb_up and close > bb_up: score += 5; overext = True
        else: score += 8

        if chg <= -4 and rvol is not None and rvol >= 1.5:
            score -= 12; dist_warn = True

        # Guardrail Swing v1.2: SL <= 8%, TP1 = 1.5R, TP2 <= +20%
        p = s.get("plan_swing") or {}
        entry = float(p.get("entry") or close)
        raw_sl = float(p["sl"]) if (p.get("sl") and float(p["sl"]) < entry) else (entry - atr * 1.5)
        raw_risk = max(1.0, entry - raw_sl)
        risk = max(1.0, min(raw_risk, entry * 0.08))
        sl = max(1.0, entry - risk)
        tp1 = entry + risk * 1.5
        tp2 = entry + min(risk * 2.5, entry * 0.20)

    score = max(0, min(100, int(score)))
    entry, sl, tp1, tp2 = snap_plan_levels(entry, sl, tp1, tp2)
    return {
        "ticker": s.get("ticker"),
        "close": close,
        "tx_val": tx_val,
        "score": score,
        "dist_warn": dist_warn,
        "overext": overext,
        "entry": entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
    }


def init_state():
    modes = {}
    for m, cfg in MODE_CONFIG.items():
        modes[m] = {
            "rule_label": cfg["rule_label"],
            "cash": INITIAL_CAPITAL,
            "invested": 0,
            "equity": INITIAL_CAPITAL,
            "peak_equity": INITIAL_CAPITAL,
            "max_drawdown_pct": 0.0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "gross_profit": 0,
            "gross_loss": 0,
            "profit_factor": None,
            "avg_win": 0,
            "avg_loss": 0,
            "expectancy": 0,
            "skipped_count": 0,
            "open_positions": [],
            "closed_trades": [],
        }
    return {
        "rules_version": RULES_VERSION,
        "price_range": f"Rp {MIN_PRICE} - Rp {MAX_ENTRY_PRICE}",
        "initial_capital": INITIAL_CAPITAL,
        "updated_at": "",
        "last_candle_date": "",
        "days_tracked": 0,
        "modes": modes,
    }


def refresh_metrics(md: dict):
    wins = int(md.get("wins", 0))
    losses = int(md.get("losses", 0))
    total_trades = wins + losses
    gross_profit = float(md.get("gross_profit", 0))
    gross_loss = float(md.get("gross_loss", 0))
    equity = float(md.get("equity", INITIAL_CAPITAL))

    peak = max(float(md.get("peak_equity", INITIAL_CAPITAL)), equity)
    dd = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
    max_dd = max(float(md.get("max_drawdown_pct", 0.0)), dd)

    md["peak_equity"] = round(peak)
    md["max_drawdown_pct"] = round(max_dd, 2)
    md["win_rate_pct"] = round((wins / total_trades) * 100.0, 1) if total_trades > 0 else 0.0
    md["profit_factor"] = round(gross_profit / gross_loss, 2) if gross_loss > 0 else None
    md["avg_win"] = round(gross_profit / wins) if wins > 0 else 0
    md["avg_loss"] = round(-gross_loss / losses) if losses > 0 else 0
    md["expectancy"] = round((gross_profit - gross_loss) / total_trades) if total_trades > 0 else 0


def close_position(md: dict, pos: dict, exit_price: float, exit_date: str, reason: str):
    shares = pos["lot"] * 100
    sell_value = exit_price * shares
    sell_fee = sell_value * FEE_SELL
    proceeds = sell_value - sell_fee
    total_cost = pos["buy_value"] + pos["buy_fee"]
    net_pnl = round(proceeds - total_cost)
    pnl_pct = ((proceeds - total_cost) / total_cost * 100.0) if total_cost > 0 else 0.0

    md["cash"] = round(md["cash"] + proceeds)
    if net_pnl >= 0:
        md["wins"] = int(md.get("wins", 0)) + 1
        md["gross_profit"] = round(float(md.get("gross_profit", 0)) + net_pnl)
    else:
        md["losses"] = int(md.get("losses", 0)) + 1
        md["gross_loss"] = round(float(md.get("gross_loss", 0)) + abs(net_pnl))

    md["closed_trades"].append({
        "ticker": pos["ticker"],
        "lot": pos["lot"],
        "entry_date": pos["entry_date"],
        "exit_date": exit_date,
        "entry": pos["entry"],
        "exit_price": int(round(exit_price)),
        "reason": reason,
        "net_pnl": int(net_pnl),
        "pnl_pct": round(pnl_pct, 2),
    })
    if len(md["closed_trades"]) > MAX_CLOSED_HISTORY:
        md["closed_trades"] = md["closed_trades"][-MAX_CLOSED_HISTORY:]


def run():
    if not os.path.exists(STOCKS_PATH):
        raise SystemExit(f"File tidak ditemukan: {STOCKS_PATH}")

    with open(STOCKS_PATH, "r", encoding="utf-8") as f:
        stocks_db = json.load(f)
    stocks = stocks_db.get("stocks") or {}

    candle_dates = [s.get("date") for s in stocks.values() if s.get("date")]
    latest_date = max(candle_dates) if candle_dates else datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")

    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("rules_version") == RULES_VERSION:
            state = existing
        else:
            print(
                f"Versi aturan berubah ({existing.get('rules_version', 'legacy')} -> {RULES_VERSION}). "
                f"Reset bersih modal awal Rp {INITIAL_CAPITAL:,}/mode."
            )
            state = init_state()
    else:
        state = init_state()

    if state.get("last_candle_date") == latest_date:
        print(f"Candle {latest_date} sudah diproses sebelumnya. Skip.")
        return

    wib_now = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M WIB")
    state["days_tracked"] = int(state.get("days_tracked", 0)) + 1
    state["last_candle_date"] = latest_date
    state["updated_at"] = wib_now

    for mode, cfg in MODE_CONFIG.items():
        md = state["modes"][mode]
        md["rule_label"] = cfg["rule_label"]

        still_open = []
        for pos in md["open_positions"]:
            s = stocks.get(pos["ticker"])
            pos["days_held"] = int(pos.get("days_held", 0)) + 1
            if not s:
                still_open.append(pos)
                continue

            high = float(s.get("high") or s.get("close") or pos["entry"])
            low = float(s.get("low") or s.get("close") or pos["entry"])
            close = float(s.get("close") or pos["entry"])

            if low <= pos["sl"]:
                close_position(md, pos, pos["sl"], latest_date, "SL")
            elif mode == "Swing" and high >= pos.get("tp2", pos["tp1"]):
                close_position(md, pos, pos["tp2"], latest_date, "TP2")
            elif high >= pos["tp1"]:
                close_position(md, pos, pos["tp1"], latest_date, "TP1")
            elif pos["days_held"] >= cfg["max_hold_days"]:
                close_position(md, pos, close, latest_date, f"Close H{pos['days_held']}")
            else:
                still_open.append(pos)

        md["open_positions"] = still_open

        candidates = []
        for s in stocks.values():
            c = float(s.get("close") or 0)
            v = float(s.get("volume") or 0)
            if c < MIN_PRICE or c > MAX_ENTRY_PRICE or v <= 0 or (c * v) < MIN_TX_VAL:
                continue
            ev = score_stock(s, mode)
            if ev:
                candidates.append(ev)

        candidates.sort(
            key=lambda x: (-x["score"], x["dist_warn"], x["overext"], -x["tx_val"])
        )
        top10 = candidates[:10]

        open_tickers = {p["ticker"] for p in md["open_positions"]}
        for ev in top10:
            if len(md["open_positions"]) >= cfg["max_open"]:
                md["skipped_count"] = int(md.get("skipped_count", 0)) + 1
                continue
            if ev["ticker"] in open_tickers:
                continue

            entry_price = ev["entry"]
            max_lot = int(cfg["budget"] // (entry_price * 100 * (1.0 + FEE_BUY)))
            if max_lot < 1:
                md["skipped_count"] = int(md.get("skipped_count", 0)) + 1
                continue

            buy_value = max_lot * 100 * entry_price
            buy_fee = buy_value * FEE_BUY
            if md["cash"] < (buy_value + buy_fee):
                md["skipped_count"] = int(md.get("skipped_count", 0)) + 1
                continue

            md["cash"] = round(md["cash"] - buy_value - buy_fee)
            pos = {
                "ticker": ev["ticker"],
                "entry_date": latest_date,
                "days_held": 0,
                "lot": max_lot,
                "entry": entry_price,
                "sl": ev["sl"],
                "tp1": ev["tp1"],
                "tp2": ev["tp2"],
                "buy_value": round(buy_value),
                "buy_fee": round(buy_fee),
            }

            if mode == "Scalping":
                s_now = stocks.get(ev["ticker"]) or {}
                high = float(s_now.get("high") or ev["close"])
                low = float(s_now.get("low") or ev["close"])
                close = float(s_now.get("close") or ev["close"])
                if low <= pos["sl"]:
                    close_position(md, pos, pos["sl"], latest_date, "SL")
                elif high >= pos["tp1"]:
                    close_position(md, pos, pos["tp1"], latest_date, "TP1")
                else:
                    close_position(md, pos, close, latest_date, "Close H0")
            else:
                md["open_positions"].append(pos)
                open_tickers.add(ev["ticker"])

        invested = sum(p["buy_value"] + p["buy_fee"] for p in md["open_positions"])
        md["invested"] = round(invested)
        md["equity"] = round(md["cash"] + invested)
        refresh_metrics(md)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    print(f"Backtest {RULES_VERSION} diperbarui untuk candle {latest_date} -> {OUT_PATH}")


if __name__ == "__main__":
    run()
```
