#!/usr/bin/env python3
"""
cupid_analysis.py  -  signal history and next-day / 5-day / next-month verdicts for one NSE stock.

Reads whatever daily CSVs are under data/equity (one file per symbol OR one
bhavcopy-style file per day), builds candle features, searches 1-3 condition
rules, and judges each signal on later data it never saw. Writes an interactive HTML report.

Usage:  python scripts/cupid_analysis.py            (defaults to CUPID)
        SYMBOL=RELIANCE python scripts/cupid_analysis.py
Output: pattern_signals/cupid_analysis.json, cupid_report.md and cupid_report.html
"""
import glob, json, math, os, re, sys
from itertools import combinations
import numpy as np
import pandas as pd

SYMBOL   = os.environ.get("SYMBOL", "CUPID").upper()
DATA_DIR = os.environ.get("DATA_DIR", "data/equity")
OUT_DIR  = "pattern_signals"
MIN_OCC  = int(os.environ.get("MIN_OCC", "8"))       # min occurrences in discovery
SPLIT    = float(os.environ.get("TRAIN_FRAC", "0.7"))  # chronological split
SHUFFLES = int(os.environ.get("SHUFFLES", "10"))     # luck check
DIAG = {"files_used": [], "column_map": {}, "files_skipped": 0}

ALIASES = {
    "symbol": ["tckrsymb", "symbol", "sym", "ticker", "scrip", "name"],
    "date":   ["traddt", "bizdt", "date", "date1", "timestamp", "datetime", "trade_date", "tradingdate", "ts"],
    "open":   ["opnpric", "open", "open_price", "openprice"],
    "high":   ["hghpric", "high", "high_price", "highprice"],
    "low":    ["lwpric", "low", "low_price", "lowprice"],
    "close":  ["clspric", "close", "close_price", "closeprice", "last", "ltp"],
    "volume": ["ttltradgvol", "volume", "tottrdqty", "ttl_trd_qnty", "total_traded_quantity", "qty", "vol"],
    "series": ["sctysrs", "series"],
}

def norm_cols(df):
    low = {c: re.sub(r"[^a-z0-9_]", "", c.strip().lower().replace(" ", "_")) for c in df.columns}
    df = df.rename(columns=low)
    out = {}
    for key, names in ALIASES.items():
        for n in names:
            if n in df.columns:
                out[key] = n
                break
    return df, out

def read_one(path):
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception:
        return None
    df, m = norm_cols(df)
    if not all(k in m for k in ("open", "high", "low", "close")):
        return None
    DIAG["column_map"] = m
    if "symbol" in m:
        df = df[df[m["symbol"]].astype(str).str.upper().str.strip() == SYMBOL]
        if "series" in m:
            df = df[df[m["series"]].astype(str).str.strip().isin(["EQ", "BE", "BZ", "SM", "ST", "nan"]) | df[m["series"]].isna()]
    elif SYMBOL not in os.path.basename(path).upper():
        return None
    if df.empty:
        return None
    if "date" in m:
        raw = df[m["date"]].astype(str).str.strip()
        dt = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")
        if dt.isna().mean() > 0.5:
            dt = pd.to_datetime(raw, errors="coerce", dayfirst=True)
    else:
        mt = re.search(r"(\d{4}-\d{2}-\d{2}|\d{8})", os.path.basename(path))
        if not mt:
            return None
        dt = pd.Series(pd.to_datetime(mt.group(1), errors="coerce"), index=df.index)
    out = pd.DataFrame({
        "date": dt,
        "O": pd.to_numeric(df[m["open"]], errors="coerce"),
        "H": pd.to_numeric(df[m["high"]], errors="coerce"),
        "L": pd.to_numeric(df[m["low"]], errors="coerce"),
        "C": pd.to_numeric(df[m["close"]], errors="coerce"),
        "V": pd.to_numeric(df[m["volume"]], errors="coerce") if "volume" in m else np.nan,
    })
    DIAG["files_used"].append(path)
    return out

def load():
    files = glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True)
    if not files:
        sys.exit(f"No CSV files under {DATA_DIR}")
    # fast path: files named after the symbol
    named = [f for f in files if SYMBOL in os.path.basename(f).upper()]
    parts = [p for p in (read_one(f) for f in (named or files)) if p is not None]
    if not parts and named:
        parts = [p for p in (read_one(f) for f in files) if p is not None]
    if not parts:
        sys.exit(f"No rows found for {SYMBOL}. Check column names / DATA_DIR.")
    d = pd.concat(parts).dropna(subset=["date", "O", "H", "L", "C"])
    d = d.drop_duplicates("date").sort_values("date").set_index("date")
    return d

def fix_splits(d):
    """Back-adjust one-day drops that look like a split/bonus (ratio ~ 1/2 ... 1/10)."""
    notes = []
    d = d.copy()
    for i in range(1, len(d)):
        r = d["C"].iloc[i] / d["C"].iloc[i - 1]
        if r <= 0.6:
            k = 1 / r
            if abs(k - round(k)) / round(k) < 0.04 and 2 <= round(k) <= 10:
                f = 1 / round(k)
                cols = ["O", "H", "L", "C"]
                d.loc[d.index[:i], cols] = d.loc[d.index[:i], cols] * f
                if "V" in d:
                    d.loc[d.index[:i], "V"] = d.loc[d.index[:i], "V"] / f
                notes.append(f"{d.index[i].date()}: 1:{round(k)} adjustment applied")
    return d, notes

def wilson_low(h, n, z=1.96):
    if n == 0:
        return 0.0
    p = h / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (c - a) / den

def features(d):
    O, H, L, C, V = d.O, d.H, d.L, d.C, d.V
    rg = (H - L).replace(0, np.nan)
    pc = C.shift()
    body = (C - O).abs() / rg * 100
    up = (H - np.maximum(O, C)) / rg * 100
    lo = (np.minimum(O, C) - L) / rg * 100
    cl = (C - L) / rg * 100
    F = {}
    F["green"] = C > O
    F["red"] = C < O
    for t in (20, 40, 60):
        F[f"body>={t}%"] = body >= t
        F[f"body<{t}%"] = body < t
    for t in (10, 30, 50):
        F[f"upper_wick>={t}%"] = up >= t
        F[f"upper_wick<{t}%"] = up < t
        F[f"lower_wick>={t}%"] = lo >= t
        F[f"lower_wick<{t}%"] = lo < t
    F["close_top30%"] = cl >= 70
    F["close_bottom30%"] = cl <= 30
    F["gap_up>0.5%"] = O > pc * 1.005
    F["gap_down<-0.5%"] = O < pc * 0.995
    F["prev_green"] = (C.shift() > O.shift())
    F["prev_red"] = (C.shift() < O.shift())
    F["higher_high"] = H > H.shift()
    F["higher_low"] = L > L.shift()
    F["range_expanding"] = (H - L) > (H - L).shift()
    F["sweep_low"] = (L < L.shift()) & (C > L.shift())
    F["sweep_high"] = (H > H.shift()) & (C < H.shift())
    F["above_5dma"] = C > C.rolling(5).mean()
    F["above_20dma"] = C > C.rolling(20).mean()
    F["up_5d"] = C > C.shift(5)
    F["up_20d"] = C > C.shift(20)
    F["near_20d_high"] = C >= C.rolling(20).max() * 0.98
    if V.notna().sum() > 30:
        va = V.shift().rolling(10).mean()
        F["vol>1.5x_avg"] = V > 1.5 * va
        F["vol<0.7x_avg"] = V < 0.7 * va
        F["vol_up"] = V > V.shift()
    F = pd.DataFrame(F).fillna(False).astype(bool)
    stats = {"body%": body.iloc[-1], "upper_wick%": up.iloc[-1], "lower_wick%": lo.iloc[-1]}
    return F, stats

# ════════════════════════════════════════════════════════════════
#  Signals, history and verdicts
# ════════════════════════════════════════════════════════════════
WARM = 21                                   # first rows have no moving averages
MIN_ACC = float(os.environ.get("MIN_ACC", "0.8"))
MIN_IND = int(os.environ.get("MIN_IND", "5"))    # min independent episodes in discovery
MAX_RULES = 40
HORIZONS = [
    ("1d", 1, "Next day", "the next day"),
    ("5d", 5, "Next 5 days", "5 trading days later"),
    ("20d", 20, "Next month", "20 trading days (about a month) later"),
]

FEATURE_TEXT = {
    "green": ("the day closed green (close above open)", "the day did not close green"),
    "red": ("the day closed red (close below open)", "the day did not close red"),
    "close_top30%": ("close was in the top 30% of the day's range", "close was not in the top 30% of the range"),
    "close_bottom30%": ("close was in the bottom 30% of the day's range", "close was not in the bottom 30% of the range"),
    "gap_up>0.5%": ("opened more than 0.5% above the previous close", "did not open more than 0.5% above the previous close"),
    "gap_down<-0.5%": ("opened more than 0.5% below the previous close", "did not open more than 0.5% below the previous close"),
    "prev_green": ("the previous day was green", "the previous day was not green"),
    "prev_red": ("the previous day was red", "the previous day was not red"),
    "higher_high": ("made a higher high than yesterday", "did not make a higher high than yesterday"),
    "higher_low": ("made a higher low than yesterday", "did not make a higher low than yesterday"),
    "range_expanding": ("range was wider than yesterday", "range was not wider than yesterday"),
    "sweep_low": ("dipped below yesterday's low but closed back above it (liquidity sweep)", "no low sweep"),
    "sweep_high": ("pushed above yesterday's high but closed back below it", "no high sweep"),
    "above_5dma": ("close above its 5-day average", "close at or below its 5-day average"),
    "above_20dma": ("close above its 20-day average", "close at or below its 20-day average"),
    "up_5d": ("close higher than 5 sessions ago", "close not higher than 5 sessions ago"),
    "up_20d": ("close higher than 20 sessions ago", "close not higher than 20 sessions ago"),
    "near_20d_high": ("close within 2% of the 20-day high", "close more than 2% below the 20-day high"),
    "vol>1.5x_avg": ("volume above 1.5x its 10-day average", "volume not above 1.5x its 10-day average"),
    "vol<0.7x_avg": ("volume below 0.7x its 10-day average", "volume not below 0.7x its 10-day average"),
    "vol_up": ("volume higher than yesterday", "volume not higher than yesterday"),
}

def feat_text(name):
    neg = name.startswith("NOT ")
    b = name[4:] if neg else name
    if b in FEATURE_TEXT:
        return FEATURE_TEXT[b][1 if neg else 0]
    m = re.match(r"(body|upper_wick|lower_wick)(>=|<)(\d+)%", b)
    if m:
        nm = {"body": "candle body", "upper_wick": "upper wick", "lower_wick": "lower wick"}[m.group(1)]
        ge = (m.group(2) == ">=") != neg
        return f"{nm} is {'at least' if ge else 'under'} {m.group(3)}% of the day's range"
    return ("NOT " if neg else "") + b

def plain_rule(names):
    s = " AND ".join(feat_text(n) for n in names)
    return s[0].upper() + s[1:]

def indep(idx, h):
    keep, last = [], -10 ** 9
    for i in idx:
        if i - last >= h:
            keep.append(int(i))
            last = i
    return np.array(keep, dtype=int)

def binom_tail(n, k, p):
    if n <= 0:
        return 1.0
    p = min(max(p, 1e-9), 1 - 1e-9)
    s = 0.0
    for j in range(int(k), int(n) + 1):
        s += math.comb(int(n), j) * p ** j * (1 - p) ** (n - j)
    return float(min(1.0, s))

def find_rules(F, up_a, dn_a, valid, tr_idx, h, collect=True):
    """Rules (1-3 conditions) that were right >= MIN_ACC of the time on the learning period."""
    names = list(F.columns)
    lits = [(n, F[n].values) for n in names] + [("NOT " + n, ~F[n].values) for n in names]
    vtr = valid[tr_idx]
    seen, out, count = set(), [], 0
    for k in (1, 2, 3):
        for combo in combinations(lits, k):
            if len({n.replace("NOT ", "") for n, _ in combo}) < k:
                continue
            m = np.logical_and.reduce([v for _, v in combo])
            m[:WARM] = False
            sel = tr_idx[m[tr_idx] & vtr]
            if len(sel) < MIN_OCC:
                continue
            for side, arr in (("UP", up_a), ("DOWN", dn_a)):
                if arr[sel].mean() < MIN_ACC:
                    continue
                ind = indep(sel, h)
                if len(ind) < MIN_IND or arr[ind].mean() < MIN_ACC:
                    continue
                key = (side, m.tobytes())
                if key in seen:
                    continue
                seen.add(key)
                count += 1
                if collect:
                    out.append({"side": side, "feats": [n for n, _ in combo], "m": m,
                                "score": wilson_low(int(arr[ind].sum()), len(ind)), "n_tr": len(ind)})
    return out, count

def side_stats(idx, side, up_a, dn_a, valid, h, lo=0, hi=10 ** 9):
    arr = up_a if side == "UP" else dn_a
    v = [int(i) for i in idx if lo <= i < hi and valid[i] and i >= WARM]
    ind = indep(v, h)
    return {"n": len(v), "w": int(sum(arr[i] for i in v)),
            "ind_n": int(len(ind)), "ind_w": int(sum(arr[i] for i in ind))}

def verdict_for(label, h, hp, side, a, b, comb, base, chance_flag, rules_active, cut, up_a, dn_a, valid, need=(0, 0)):
    v = {"label": label, "h": h, "n_up_rules": a, "n_down_rules": b, "side": side,
         "active_rules": rules_active[:6]}
    if side == "NONE":
        v["headline"] = f"{label}: no clear signal"
        if a and b:
            v["sub"] = "Some rules point up and others point down, so there is no clear call."
        elif a or b:
            v["sub"] = (f"Only {a or b} rule(s) fire on the latest candle, and at least "
                        f"{need[0] if a else need[1]} must agree before it counts as a signal.")
        else:
            v["sub"] = "No rule that worked well in the past matches the latest candle."
        v["unseen_line"] = ""
        v["evidence"] = "None"
        v["evidence_note"] = ""
        return v
    idx = comb["up" if side == "UP" else "down"]
    s_all = side_stats(idx, side, up_a, dn_a, valid, h)
    s_un = side_stats(idx, side, up_a, dn_a, valid, h, lo=cut)
    base_side = base["full_up"] if side == "UP" else base["full_down"]
    base_un = base["test_up"] if side == "UP" else base["test_down"]
    word = "higher" if side == "UP" else "lower"
    if s_all["n"]:
        v["sub"] = (f"When this signal appeared before, the price was {word} {hp} on {s_all['w']} of "
                    f"{s_all['n']} occasions ({100 * s_all['w'] / s_all['n']:.0f}%). "
                    f"On an ordinary day that happens {100 * base_side:.0f}% of the time.")
    else:
        v["sub"] = "This signal has not been seen with a known outcome yet."
    if s_un["n"]:
        v["unseen_line"] = (f"On the later part of the history, which was not used to find the rules: "
                            f"{s_un['w']} of {s_un['n']} ({100 * s_un['w'] / s_un['n']:.0f}%).")
    else:
        v["unseen_line"] = "There is too little later history to check this signal."
    win_un = s_un["ind_w"] / s_un["ind_n"] if s_un["ind_n"] else 0
    edge = win_un - base_un
    if s_un["ind_n"] >= 5 and win_un >= 0.8 and edge >= 0.10:
        ev, note = "Moderate", "It held up on later data and beat the ordinary-day rate by a clear margin."
    elif s_un["ind_n"] >= 3 and win_un >= 0.7:
        ev, note = "Weak", "It held up on later data, but there are few cases."
    else:
        ev, note = "Very weak", "Too few or too mixed results on later data to rely on."
    if base_side >= 0.9 and ev == "Moderate":
        ev, note = "Weak", f"The price moves this way on {100 * base_side:.0f}% of ordinary days, so the signal adds little."
    elif base_side >= 0.9:
        note += f" The price moves this way on {100 * base_side:.0f}% of ordinary days anyway."
    if chance_flag:
        ev = "Very weak"
        note = "Scrambled data produces about as many 'good' rules as the real data, so this may be coincidence."
    head = (f"{label}: history leans {side}" if ev != "Very weak"
            else f"{label}: weak hint of {side} (not reliable)")
    v.update({"headline": head, "evidence": ev, "evidence_note": note,
              "stats_all": s_all, "stats_unseen": s_un, "base_side": round(base_side, 3)})
    return v

def build_horizon(F, d, key, h, label, hp, cut, rng):
    n = len(d)
    C = d.C.values
    fwd = np.full(n, np.nan)
    fwd[:n - h] = (C[h:] / C[:n - h] - 1) * 100
    valid = ~np.isnan(fwd)
    up_a, dn_a = fwd > 0, fwd < 0
    tr_idx = np.arange(WARM, cut)
    allv = np.arange(WARM, n)
    allv = allv[valid[allv]]
    te = allv[allv >= cut]
    base = {"full_up": float(up_a[allv].mean()), "full_down": float(dn_a[allv].mean()),
            "test_up": float(up_a[te].mean()) if len(te) else float(up_a[allv].mean()),
            "test_down": float(dn_a[te].mean()) if len(te) else float(dn_a[allv].mean())}
    cands, real_count = find_rules(F, up_a, dn_a, valid, tr_idx, h)
    sh = []
    last_ok = n - h
    for _ in range(SHUFFLES):
        k = int(rng.integers(h + 20, max(h + 21, last_ok - 20)))
        u2, d2 = np.zeros(n, bool), np.zeros(n, bool)
        u2[:last_ok] = np.roll(up_a[:last_ok], k)
        d2[:last_ok] = np.roll(dn_a[:last_ok], k)
        sh.append(find_rules(F, u2, d2, valid, tr_idx, h, collect=False)[1])
    shuf = float(np.mean(sh)) if sh else 0.0
    chance_flag = real_count <= max(shuf * 1.5, shuf + 2)
    cands.sort(key=lambda c: (c["score"], c["n_tr"]), reverse=True)
    rules = []
    for k, c in enumerate(cands[:MAX_RULES]):
        m, side = c["m"], c["side"]
        occ = np.where(m)[0]
        vo = occ[valid[occ]]
        arr = up_a if side == "UP" else dn_a
        ind = indep(vo, h)
        base_side = base["full_up"] if side == "UP" else base["full_down"]
        learn, unseen = vo[vo < cut], vo[vo >= cut]
        ind_un = indep(unseen, h)
        rules.append({
            "id": f"r{k}", "side": side, "plain": plain_rule(c["feats"]), "feats": c["feats"],
            "idx": [int(i) for i in occ], "active": bool(m[-1]),
            "all": {"fired": int(len(occ)), "n": int(len(vo)), "w": int(arr[vo].sum()),
                    "ind_n": int(len(ind)), "ind_w": int(arr[ind].sum()),
                    "p": float(f"{binom_tail(len(ind), arr[ind].sum(), base_side):.3g}")},
            "learn": {"n": int(len(learn)), "w": int(arr[learn].sum())},
            "unseen": {"n": int(len(unseen)), "w": int(arr[unseen].sum()),
                       "ind_n": int(len(ind_un)), "ind_w": int(arr[ind_un].sum())},
            "perfect_all": bool(len(vo) and arr[vo].all()),
            "perfect_unseen": bool(len(unseen) and arr[unseen].all()),
        })
    vu = np.zeros(n, int)
    vd = np.zeros(n, int)
    for r in rules:
        (vu if r["side"] == "UP" else vd)[r["idx"]] += 1
    nu = sum(1 for r in rules if r["side"] == "UP")
    nd = len(rules) - nu
    need_u, need_d = min(3, nu), min(3, nd)
    ar = np.arange(n)
    comb = {"up": [int(i) for i in ar[(ar >= WARM) & (vu >= max(need_u, 1)) & (vd == 0)]] if nu else [],
            "down": [int(i) for i in ar[(ar >= WARM) & (vd >= max(need_d, 1)) & (vu == 0)]] if nd else []}
    a, b = int(vu[-1]), int(vd[-1])
    side = "UP" if nu and a >= need_u and b == 0 else "DOWN" if nd and b >= need_d and a == 0 else "NONE"
    act = [f"{r['side']}: {r['plain']}" for r in rules if r["active"]]
    ver = verdict_for(label, h, hp, side, a, b, comb, base, chance_flag, act, cut, up_a, dn_a, valid, (need_u, need_d))
    return {"key": key, "h": h, "label": label, "phrase": hp,
            "fwd": [None if np.isnan(x) else round(float(x), 2) for x in fwd],
            "base": {k2: round(v2, 3) for k2, v2 in base.items()},
            "rules": rules, "combo_up": comb["up"], "combo_down": comb["down"], "need_up": need_u, "need_down": need_d,
            "luck": {"real": int(real_count), "scrambled": round(shuf, 1), "chance_like": bool(chance_flag)},
            "verdict": ver}

HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Signal history</title><style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1a1a1a;--mute:#5f6670;--line:#e2e4e8;--soft:#f1f3f6;--up:#0f7b5f;--dn:#b3261e;--warn:#fff3cd;--warnl:#f0d78c;--acc:#1f5fbf;--hi:#fff6d6}
@media (prefers-color-scheme:dark){:root{--bg:#14161a;--card:#1d2026;--ink:#ececec;--mute:#a0a7b2;--line:#2c313a;--soft:#262a31;--up:#38c79c;--dn:#ff7b72;--warn:#3a3217;--warnl:#6b5a1f;--acc:#7fb0ff;--hi:#3a3517}}
*{box-sizing:border-box}body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;padding:12px 12px 40px;background:var(--bg);color:var(--ink);max-width:1000px;margin:auto;line-height:1.45}
h1{font-size:21px;margin:6px 0 2px}h2{font-size:17px;margin:0 0 8px}h3{font-size:15px;margin:12px 0 6px}
.sub{color:var(--mute);font-size:13px;margin-bottom:10px}.small{font-size:12px;color:var(--mute);overflow-wrap:anywhere}
.tabs{display:flex;gap:6px;overflow-x:auto;margin:10px 0 14px;position:sticky;top:0;background:var(--bg);padding:6px 0;z-index:5}
.tabs button{flex:0 0 auto;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:999px;padding:8px 16px;font-size:14px;cursor:pointer}
.tabs button[aria-selected=true]{background:var(--acc);color:#fff;border-color:var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:12px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px;margin-bottom:12px}
.cards .card{margin:0}.vh{font-size:19px;font-weight:600;margin:4px 0 6px}.up{color:var(--up)}.dn{color:var(--dn)}.none{color:var(--mute)}
.chip{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;background:var(--soft);border:1px solid var(--line)}
.chip.ok{background:rgba(15,123,95,.15);color:var(--up);border-color:transparent}.chip.bad{background:rgba(179,38,30,.14);color:var(--dn);border-color:transparent}.chip.pend{color:var(--mute)}
.btn{border:1px solid var(--acc);background:transparent;color:var(--acc);border-radius:8px;padding:7px 12px;font-size:13px;cursor:pointer;margin-top:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin:8px 0}
.m{background:var(--soft);border-radius:8px;padding:8px 10px}.m b{display:block;font-size:18px}.m span{font-size:12px;color:var(--mute)}
.warn{background:var(--warn);border:1px solid var(--warnl);padding:10px;border-radius:8px;font-size:13px;margin:8px 0}
.ctl{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px}.ctl label{font-size:12px;color:var(--mute);display:flex;flex-direction:column;gap:3px;flex:1 1 200px}
select{font-size:14px;padding:7px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);width:100%}
.tw{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:7px 6px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--mute);font-weight:500;cursor:pointer;user-select:none}td.w{white-space:normal;min-width:220px}tr.sel td{background:var(--hi)}tr.link{cursor:pointer}tr.link:hover td{background:var(--soft)}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}.seg button{border:0;background:var(--card);color:var(--ink);padding:5px 10px;font-size:12px;cursor:pointer}.seg button[aria-pressed=true]{background:var(--acc);color:#fff}
svg{width:100%;height:auto;display:block}ul{margin:6px 0;padding-left:20px;font-size:13px}li{margin:3px 0}
</style></head><body>
<div id="top"></div><div class="tabs" role="tablist" id="tabs"></div><div id="main"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const M=D.meta,N=D.dates.length,WARM=M.warm,CUT=M.cut;
function el(t,c,x){const e=document.createElement(t);if(c)e.className=c;if(x!==undefined&&x!==null)e.textContent=x;return e}
const sg=v=>v===null||v===undefined?'-':(v>0?'+':'')+v.toFixed(2)+'%';
const pc=(a,b)=>b?Math.round(100*a/b)+'%':'-';
const pf=v=>v===null||v===undefined?'-':Math.round(v*100)+'%';
const luck=p=>p<0.0001?'under 0.01%':(p*100).toFixed(p<0.01?2:1)+'%';
const S={tab:'today',hz:0,sig:'combo_up',period:'all',res:'all',sort:'date',dir:-1,all:false,sel:null,range:'all',rhz:0,rf:'all',rs:'luck',rd:1};
const TABS=[['today','Today'],['history','History'],['rules','Rules'],['about','About']];

function render(){
 const tb=document.getElementById('tabs');tb.replaceChildren();
 TABS.forEach(([k,t])=>{const b=el('button','',t);b.setAttribute('role','tab');b.setAttribute('aria-selected',S.tab===k);b.onclick=()=>{S.tab=k;render();window.scrollTo(0,0)};tb.append(b)});
 const m=document.getElementById('main');m.replaceChildren();
 ({today:rToday,history:rHistory,rules:rRules,about:rAbout})[S.tab](m);
}
function openHist(hz,sig){S.tab='history';S.hz=hz;S.sig=sig;S.period='all';S.res='all';S.sel=null;S.all=false;render();window.scrollTo(0,0)}

/* ---------- TODAY ---------- */
function rToday(m){
 m.append(el('h1','',D.symbol+': what the history says after the '+M.signal_date+' close'));
 m.append(el('div','sub','Looking ahead from the '+M.signal_date+' close. Buying at that close is assumed. Latest data: '+M.to+'.'));
 const cards=el('div','cards');
 D.horizons.forEach((H,i)=>{
  const v=H.verdict,c=el('div','card');
  c.append(el('div','small',H.h+(H.h===1?' TRADING DAY AHEAD':' TRADING DAYS AHEAD')));
  const cls=v.side==='NONE'||v.evidence==='Very weak'?'none':v.side==='UP'?'up':'dn';
  c.append(el('div','vh '+cls,(v.side==='UP'?'↑ ':v.side==='DOWN'?'↓ ':'– ')+v.headline));
  c.append(el('div','',v.sub));
  if(v.unseen_line)c.append(el('div','small',v.unseen_line));
  if(v.side!=='NONE'){
   const e=el('div','');e.style.marginTop='6px';e.append(el('span','chip','Evidence: '+v.evidence));e.append(document.createTextNode(' '+v.evidence_note));c.append(e);
   const b=el('button','btn','See every past date →');b.onclick=()=>openHist(i,v.side==='UP'?'combo_up':'combo_down');c.append(b);
  }else{const b=el('button','btn','See the rules and past results →');b.onclick=()=>{S.tab='rules';S.rhz=i;render();window.scrollTo(0,0)};c.append(b)}
  if(v.active_rules.length){const dt=el('details','');dt.style.marginTop='8px';dt.append(el('summary','small','Rules firing today ('+v.active_rules.length+')'));const u=el('ul','');v.active_rules.forEach(r=>u.append(el('li','',r)));dt.append(u);c.append(dt)}
  cards.append(c)});
 m.append(cards);
 m.append(el('div','warn','This is a summary of what happened in the past after similar candles. It is not a promise and not investment advice. Rules were found by searching thousands of combinations, so some will look good by luck. The Evidence label shows how each signal did on later data it was not built from.'));
 const lc=D.last_candle,c0=el('div','card');c0.append(el('h2','','Latest candle ('+M.signal_date+')'));
 const g=el('div','grid');[['Body',lc['body%']],['Upper wick',lc['upper_wick%']],['Lower wick',lc['lower_wick%']]].forEach(([k,v])=>{const x=el('div','m');x.append(el('b','',v+'%'),el('span','',k+' of the range'));g.append(x)});
 c0.append(g);m.append(c0);
 m.append(candleCard());
}
function candleCard(){
 const cs=D.candles,c=el('div','card');c.append(el('h2','','Last '+cs.length+' candles'));
 const mx=Math.max(...cs.map(r=>r[2])),mn=Math.min(...cs.map(r=>r[3])),W=900,Hh=240,w=W/cs.length,y=p=>10+(mx-p)/(mx-mn||1)*(Hh-20);
 let s='<svg viewBox="0 0 '+W+' '+Hh+'" role="img" aria-label="Candlestick chart of the last sessions">';
 cs.forEach((r,i)=>{const x=i*w+w/2,g=r[4]>=r[1],col=g?'#0f7b5f':'#b3261e';
  s+="<line x1='"+x+"' x2='"+x+"' y1='"+y(r[2])+"' y2='"+y(r[3])+"' stroke='"+col+"'/>";
  s+="<rect x='"+(x-w*.35)+"' width='"+w*.7+"' y='"+y(Math.max(r[1],r[4]))+"' height='"+Math.max(1,y(Math.min(r[1],r[4]))-y(Math.max(r[1],r[4])))+"' fill='"+(g?'none':col)+"' stroke='"+col+"'/>"});
 const d=el('div');d.innerHTML=s+'</svg>';c.append(d);return c}

/* ---------- HISTORY ---------- */
function sigList(hz){
 const H=D.horizons[hz],L=[];
 L.push({key:'combo_up',label:H.need_up?'Combined UP signal ('+H.need_up+' or more UP rules agree, no DOWN rule fires)':'Combined UP signal (no UP rules found)',side:'UP',idx:H.combo_up});
 L.push({key:'combo_down',label:H.need_down?'Combined DOWN signal ('+H.need_down+' or more DOWN rules agree, no UP rule fires)':'Combined DOWN signal (no DOWN rules found)',side:'DOWN',idx:H.combo_down});
 H.rules.forEach(r=>L.push({key:r.id,label:r.side+': '+(r.plain.length>80?r.plain.slice(0,78)+'...':r.plain),side:r.side,idx:r.idx,rule:r}));
 const all=[];for(let i=WARM;i<N;i++)all.push(i);
 L.push({key:'any_up',label:'Every day (baseline, price higher)',side:'UP',idx:all});
 return L}
function indepRows(rs,h){let last=-1e9,o=[];rs.forEach(r=>{if(r.i-last>=h){o.push(r);last=r.i}});return o}
function calc(hz,sig,period){
 const H=D.horizons[hz],f=H.fwd,h=H.h;
 const idx=sig.idx.filter(i=>i>=WARM&&(period==='all'||(period==='learned'?i<CUT:i>=CUT)));
 const rows=idx.map(i=>{const c=f[i];const ok=c===null?null:(sig.side==='UP'?c>0:c<0);
  return {i,date:D.dates[i],close:D.c[i],exit:i+h<N?D.dates[i+h]:null,exitClose:i+h<N?D.c[i+h]:null,chg:c,ok,per:i<CUT?'Learned':'Unseen'}});
 const res=rows.filter(r=>r.ok!==null),wins=res.filter(r=>r.ok).length,ind=indepRows(res,h);
 let sum=0,best=null,worst=null,st=0,cur=0,lastWrong=null;
 res.forEach(r=>{sum+=r.chg;if(best===null||r.chg>best)best=r.chg;if(worst===null||r.chg<worst)worst=r.chg;if(r.ok){cur++;if(cur>st)st=cur}else{cur=0;lastWrong=r.date}});
 let bn=0,bw=0;for(let i=WARM;i<N;i++){if(f[i]===null)continue;if(period==='learned'&&i>=CUT)continue;if(period==='unseen'&&i<CUT)continue;bn++;if(sig.side==='UP'?f[i]>0:f[i]<0)bw++}
 return {rows,res,wins,n:res.length,pending:rows.length-res.length,ind:ind.length,indW:ind.filter(r=>r.ok).length,avg:res.length?sum/res.length:null,best,worst,streak:st,cur,lastWrong,base:bn?bw/bn:null,perfect:res.length>0&&wins===res.length}}
function rHistory(m){
 const H=D.horizons[S.hz],L=sigList(S.hz);
 if(!L.some(x=>x.key===S.sig))S.sig='combo_up';
 const sig=L.find(x=>x.key===S.sig);
 m.append(el('h1','','History of a signal'));
 m.append(el('div','sub','Pick a signal and a time frame to see every past date it appeared and what the price did afterwards. Entry = close of the signal day.'));
 const ctl=el('div','ctl');
 function sel(label,opts,val,fn){const l=el('label','',label);const s=document.createElement('select');opts.forEach(([k,t])=>{const o=document.createElement('option');o.value=k;o.textContent=t;if(String(k)===String(val))o.selected=true;s.append(o)});s.onchange=()=>fn(s.value);l.append(s);ctl.append(l)}
 sel('Look ahead',D.horizons.map((x,i)=>[i,x.label+' ('+x.h+(x.h===1?' session':' sessions')+')']),S.hz,v=>{S.hz=+v;S.sel=null;S.all=false;render()});
 sel('Signal',L.map(x=>[x.key,x.label]),S.sig,v=>{S.sig=v;S.sel=null;S.all=false;render()});
 sel('Period',[['all','All history'],['learned','Learning period (rules were found here)'],['unseen','Later period (rules never saw this)']],S.period,v=>{S.period=v;S.sel=null;S.all=false;render()});
 sel('Show',[['all','All results'],['ok','Right only'],['bad','Wrong only']],S.res,v=>{S.res=v;S.all=false;render()});
 m.append(ctl);
 const R=calc(S.hz,sig,S.period),up=sig.side==='UP',word=up?'higher':'lower';
 const sum=el('div','card');
 sum.append(el('h2','',up?'When this signal appeared, was the price higher '+H.phrase+'?':'When this signal appeared, was the price lower '+H.phrase+'?'));
 if(!R.n){sum.append(el('p','','No past occurrence with a known result in this period.'));
  if(R.pending)sum.append(el('p','small',R.pending+' occurrence(s) have no result yet.'))}
 else{
  const big=el('div','vh '+(R.wins/R.n>=0.5?'up':'dn'),'Price was '+word+' after '+R.wins+' of '+R.n+' signals ('+pc(R.wins,R.n)+')');sum.append(big);
  const bits=[];bits.push(R.perfect?'Right every time.':'Not perfect: '+(R.n-R.wins)+' miss'+(R.n-R.wins===1?'':'es')+(R.lastWrong?', last on '+R.lastWrong:'')+'.');
  bits.push('On an ordinary day in this period the price was '+word+' '+pf(R.base)+' of the time.');
  sum.append(el('div','',bits.join(' ')));
  const g=el('div','grid');
  [['Times it appeared',R.rows.length+(R.pending?' ('+R.pending+' pending)':'')],['Independent episodes',R.indW+' of '+R.ind+' right'],['Average price change',sg(R.avg)],['Biggest rise',sg(R.best)],['Biggest fall',sg(R.worst)],['Longest right streak',R.streak]].forEach(([k,v])=>{const x=el('div','m');x.append(el('b','',v),el('span','',k));g.append(x)});
  sum.append(g);
  if(R.n<10)sum.append(el('div','warn','Only '+R.n+' case'+(R.n===1?'':'s')+' with a known result. That is too few to judge, even if the record looks perfect.'));
  sum.append(el('div','small','Independent episodes skip signals that fall inside the look-ahead window of an earlier one, so overlapping days are not counted twice.'));
  if(S.period==='all')sum.append(el('div','small','The Learning period is where the rules were chosen, so it looks better than it should. The Later period is the fair test.'));
 }
 m.append(sum);
 m.append(chartCard(H,R,sig));
 m.append(tableCard(R,H));
}
function chartCard(H,R,sig){
 const c=el('div','card');c.append(el('h2','','Price and signal dates'));
 const seg=el('div','seg');[['6m','6M'],['1y','1Y'],['all','All']].forEach(([k,t])=>{const b=el('button','',t);b.setAttribute('aria-pressed',S.range===k);b.onclick=()=>{S.range=k;render()};seg.append(b)});c.append(seg);
 const start=S.range==='all'?0:Math.max(0,N-(S.range==='1y'?252:126));
 const W=900,Hh=260,pl=8,pr=8,pt=10,pb=22,cl=D.c.slice(start);
 const mx=Math.max(...cl),mn=Math.min(...cl),x=i=>pl+(i-start)/Math.max(1,N-1-start)*(W-pl-pr),y=p=>pt+(mx-p)/(mx-mn||1)*(Hh-pt-pb);
 let p='';for(let i=start;i<N;i++)p+=(i===start?'M':'L')+x(i).toFixed(1)+' '+y(D.c[i]).toFixed(1);
 let s="<svg viewBox='0 0 "+W+' '+Hh+"' role='img' aria-label='Close price with signal dates marked'>";
 s+="<path d='"+p+"' fill='none' stroke='#8892a0' stroke-width='1.5'/>";
 if(CUT>start){s+="<line x1='"+x(CUT)+"' x2='"+x(CUT)+"' y1='"+pt+"' y2='"+(Hh-pb)+"' stroke='#c9a227' stroke-dasharray='5 4'/><text x='"+(x(CUT)+4)+"' y='"+(pt+11)+"' font-size='11' fill='#c9a227'>later period →</text>"}
 s+="<text x='"+pl+"' y='"+(Hh-6)+"' font-size='11' fill='#8892a0'>"+D.dates[start]+"</text><text x='"+(W-pr)+"' y='"+(Hh-6)+"' font-size='11' text-anchor='end' fill='#8892a0'>"+D.dates[N-1]+"</text>";
 R.rows.filter(r=>r.i>=start).forEach(r=>{const col=r.ok===null?'none':r.ok?'#0f7b5f':'#b3261e',st=r.ok===null?'#8892a0':col;
  s+="<circle data-i='"+r.i+"' cx='"+x(r.i).toFixed(1)+"' cy='"+y(r.close).toFixed(1)+"' r='"+(S.sel===r.i?7:4)+"' fill='"+col+"' stroke='"+st+"' stroke-width='1.5'><title>"+r.date+': '+(r.ok===null?'result pending':r.ok?'right':'wrong')+"</title></circle>"});
 s+='</svg>';const d=el('div');d.innerHTML=s;
 d.querySelectorAll('circle').forEach(n=>n.onclick=()=>{S.sel=+n.getAttribute('data-i');const r=R.rows.find(q=>q.i===S.sel);S.all=S.all||R.rows.length>60;render();const tr=document.getElementById('row'+S.sel);if(tr)tr.scrollIntoView({block:'center'})});
 c.append(d);c.append(el('div','small','Green dot = the signal was right, red = wrong, hollow = result not in yet. Tap a dot to jump to its row.'));return c}
function tableCard(R,H){
 const c=el('div','card');c.append(el('h2','','Every date this signal appeared'));
 let rows=R.rows.slice();
 if(S.res==='ok')rows=rows.filter(r=>r.ok===true);if(S.res==='bad')rows=rows.filter(r=>r.ok===false);
 rows.sort((a,b)=>{const k=S.sort;let va=k==='date'?a.i:(a.chg===null?-1e9:a.chg),vb=k==='date'?b.i:(b.chg===null?-1e9:b.chg);return (va-vb)*S.dir});
 if(!rows.length){c.append(el('p','small','Nothing to show for this selection.'));return c}
 const lim=S.all?rows.length:60,tw=el('div','tw'),tb=el('table'),hd=el('tr');
 [['date','Signal date'],['chg','Change'],[null,'Outcome'],[null,'Close'],[null,'Result on'],[null,'Close then'],[null,'Period']].forEach(([k,t])=>{const th=el('th','',t+(k&&S.sort===k?(S.dir>0?' ▲':' ▼'):''));if(k)th.onclick=()=>{if(S.sort===k)S.dir=-S.dir;else{S.sort=k;S.dir=-1}render()};hd.append(th)});tb.append(hd);
 rows.slice(0,lim).forEach(r=>{const tr=el('tr',S.sel===r.i?'sel':'');tr.id='row'+r.i;
  tr.append(el('td','',r.date),el('td','',sg(r.chg)));
  const td=el('td'),ch=el('span','chip '+(r.ok===null?'pend':r.ok?'ok':'bad'),r.ok===null?'Pending':r.ok?'Right':'Wrong');td.append(ch);tr.append(td,el('td','',r.close.toFixed(2)),el('td','',r.exit||'-'),el('td','',r.exitClose===null?'-':r.exitClose.toFixed(2)),el('td','',r.per));tb.append(tr)});
 tw.append(tb);c.append(tw);
 if(rows.length>lim){const b=el('button','btn','Show all '+rows.length+' rows');b.onclick=()=>{S.all=true;render()};c.append(b)}
 return c}

/* ---------- RULES ---------- */
function rRules(m){
 const H=D.horizons[S.rhz];
 m.append(el('h1','','Rules behind the signals'));
 m.append(el('div','sub','Each rule is a plain-English candle condition that was right at least 80% of the time on the learning period. Tap a row to see its dates.'));
 const ctl=el('div','ctl');
 function sel(label,opts,val,fn){const l=el('label','',label);const s=document.createElement('select');opts.forEach(([k,t])=>{const o=document.createElement('option');o.value=k;o.textContent=t;if(String(k)===String(val))o.selected=true;s.append(o)});s.onchange=()=>fn(s.value);l.append(s);ctl.append(l)}
 sel('Look ahead',D.horizons.map((x,i)=>[i,x.label]),S.rhz,v=>{S.rhz=+v;render()});
 sel('Filter',[['all','All rules'],['pa','Right every time (all history)'],['pu','Right every time (later period)'],['act','Firing today']],S.rf,v=>{S.rf=v;render()});
 m.append(ctl);
 let rs=H.rules.slice();
 if(S.rf==='pa')rs=rs.filter(r=>r.perfect_all);if(S.rf==='pu')rs=rs.filter(r=>r.perfect_unseen);if(S.rf==='act')rs=rs.filter(r=>r.active);
 const val={luck:r=>r.all.p,win:r=>r.all.n?r.all.w/r.all.n:0,n:r=>r.all.n,un:r=>r.unseen.n?r.unseen.w/r.unseen.n:-1};
 rs.sort((a,b)=>(val[S.rs](a)-val[S.rs](b))*S.rd);
 const c=el('div','card');
 if(H.luck.chance_like)c.append(el('div','warn','Warning: scrambling the outcomes finds about as many "good" rules ('+H.luck.scrambled+' on average) as the real data ('+H.luck.real+'). These rules may be coincidence.'));
 else c.append(el('div','small','Real data gave '+H.luck.real+' qualifying rules; scrambled outcomes give about '+H.luck.scrambled+'. The bigger the gap, the more likely the rules are real.'));
 if(!rs.length){c.append(el('p','small','No rules in this view.'));m.append(c);return}
 const tw=el('div','tw'),tb=el('table'),hd=el('tr');
 [[null,'Rule'],[null,'Side'],['n','Times'],['win','Right'],['un','Later period'],['luck','Luck chance'],[null,'Today']].forEach(([k,t])=>{const th=el('th','',t+(k&&S.rs===k?(S.rd>0?' ▲':' ▼'):''));if(k)th.onclick=()=>{if(S.rs===k)S.rd=-S.rd;else{S.rs=k;S.rd=k==='luck'?1:-1}render()};hd.append(th)});tb.append(hd);
 rs.forEach(r=>{const tr=el('tr','link');tr.onclick=()=>openHist(S.rhz,r.id);
  tr.append(el('td','w',r.plain));const sd=el('td',r.side==='UP'?'up':'dn',r.side);tr.append(sd);
  tr.append(el('td','',r.all.n),el('td','',r.all.w+'/'+r.all.n+' ('+pc(r.all.w,r.all.n)+')'+(r.perfect_all?' ★':'')),el('td','',r.unseen.n?r.unseen.w+'/'+r.unseen.n:'-'),el('td','',luck(r.all.p)),el('td','',r.active?'Firing':'-'));tb.append(tr)});
 tw.append(tb);c.append(tw);c.append(el('div','small','★ = right every time. Luck chance = how likely this record would be if the signal had no real edge, comparing with the ordinary-day rate. With thousands of rules tried, a few small numbers are expected by chance.'));m.append(c)}

/* ---------- ABOUT ---------- */
function rAbout(m){
 m.append(el('h1','','How to read this page'));
 const c=el('div','card');
 const items=['Data: '+N+' sessions of '+D.symbol+', '+M.from+' to '+M.to+'. Prices are the daily close.','A signal is a candle condition (for example "closed in the top 30% of its range and volume above 1.5x average"). Rules with 1 to 3 conditions are tried.','The history is split in time. Rules are found on the earlier '+Math.round(M.split*100)+'% (up to '+M.split_date+'), then checked on the later part, which they never saw. The later part is the fair test.','"Next day", "Next 5 days" and "Next month" mean the close 1, 5 and 20 trading sessions after the signal day, compared with the signal-day close.','Evidence label: Moderate = held up on later data with a clear margin over the ordinary-day rate. Weak = held up but with few cases. Very weak = not enough or mixed.','Luck check: the same search is run on outcomes shifted in time. If that finds about as many rules as the real data, the rules are probably coincidence.','Not investment advice. Past patterns can fail, and costs and taxes are not included.'];
 const u=el('ul','');items.forEach(t=>u.append(el('li','',t)));c.append(u);m.append(c);
 const c2=el('div','card');c2.append(el('h2','','Luck check by look-ahead'));
 const tb=el('table'),hd=el('tr');['Look ahead','Rules found','Found on scrambled data','Verdict'].forEach(t=>hd.append(el('th','',t)));tb.append(hd);
 D.horizons.forEach(H=>{const tr=el('tr');tr.append(el('td','',H.label),el('td','',H.luck.real),el('td','',H.luck.scrambled),el('td','',H.luck.chance_like?'Looks like chance':'More than chance'));tb.append(tr)});
 const tw=el('div','tw');tw.append(tb);c2.append(tw);m.append(c2);
 const c3=el('div','card');c3.append(el('h2','','Data check'));
 c3.append(el('div','small','Files used: '+D.diagnostics.files_used+'. Example: '+D.diagnostics.sample_file));
 c3.append(el('div','small','Columns recognised: '+JSON.stringify(D.diagnostics.column_map)));
 c3.append(el('div','small','Split/bonus adjustments: '+(D.adjustments.length?D.adjustments.join('; '):'none detected')));m.append(c3)}
render();
</script></body></html>"""

def write_html(report):
    blob = json.dumps(report, default=str, separators=(",", ":")).replace("</", "<\\/")
    with open(os.path.join(OUT_DIR, "cupid_report.html"), "w", encoding="utf-8") as fh:
        fh.write(HTML.replace("__DATA__", blob))

def main():
    d = load()
    d, notes = fix_splits(d)
    n = len(d)
    print(f"{SYMBOL}: {n} sessions {d.index[0].date()} -> {d.index[-1].date()}")
    if n < 60:
        sys.exit("Too little history for a meaningful test.")
    F, last = features(d)
    cut = int(n * SPLIT)
    rng = np.random.default_rng(1)
    horizons = []
    for key, h, label, hp in HORIZONS:
        horizons.append(build_horizon(F, d, key, h, label, hp, cut, rng))
        v = horizons[-1]["verdict"]
        print(f"  {v['headline']} | evidence {v['evidence']} | rules {len(horizons[-1]['rules'])}", flush=True)
    sig_date = d.index[-1]
    nxt = pd.bdate_range(start=sig_date + pd.Timedelta(days=1), periods=1)[0]
    report = {
        "symbol": SYMBOL,
        "meta": {"from": str(d.index[0].date()), "to": str(d.index[-1].date()), "sessions": n,
                 "cut": cut, "warm": WARM, "split": SPLIT, "split_date": str(d.index[cut].date()),
                 "signal_date": str(sig_date.date()), "next_session": str(nxt.date())},
        "dates": [str(i.date()) for i in d.index],
        "c": [round(float(x), 2) for x in d.C.values],
        "candles": [[str(i.date()), round(r.O, 2), round(r.H, 2), round(r.L, 2), round(r.C, 2)]
                    for i, r in d.tail(40).iterrows()],
        "last_candle": {k: round(float(v), 1) for k, v in last.items()},
        "adjustments": notes,
        "diagnostics": {"files_used": len(DIAG["files_used"]),
                        "sample_file": (DIAG["files_used"] or [""])[0], "column_map": DIAG["column_map"]},
        "horizons": horizons,
    }
    md = [f"# {SYMBOL}: what the history says after the {sig_date.date()} close", ""]
    for H in horizons:
        v = H["verdict"]
        md.append(f"## {v['headline']}")
        md.append(v["sub"])
        if v.get("unseen_line"):
            md.append(v["unseen_line"])
        if v["side"] != "NONE":
            md.append(f"Evidence: {v['evidence']}. {v['evidence_note']}")
        for r in v["active_rules"]:
            md.append(f"- {r}")
        md.append("")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "cupid_analysis.json"), "w") as fh:
        json.dump(report, fh, separators=(",", ":"), default=str)
    write_html(report)
    with open(os.path.join(OUT_DIR, "cupid_report.md"), "w") as fh:
        fh.write("\n".join(md) + "\nNot investment advice. Past patterns can fail.\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
