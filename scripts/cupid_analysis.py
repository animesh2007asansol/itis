#!/usr/bin/env python3
"""
cupid_analysis.py  -  "always up / always down" pattern finder for one NSE stock.

Reads whatever daily CSVs are under data/equity (one file per symbol OR one
bhavcopy-style file per day), builds candle features, searches 1-3 condition
rules, and only trusts a rule if it ALSO works on later data it never saw.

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
SHUFFLES = int(os.environ.get("SHUFFLES", "20"))     # luck check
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
    F["near_20d_high"] = C >= C.rolling(20).max() * 0.98
    if V.notna().sum() > 30:
        va = V.shift().rolling(10).mean()
        F["vol>1.5x_avg"] = V > 1.5 * va
        F["vol<0.7x_avg"] = V < 0.7 * va
        F["vol_up"] = V > V.shift()
    F = pd.DataFrame(F).fillna(False).astype(bool)
    stats = {"body%": body.iloc[-1], "upper_wick%": up.iloc[-1], "lower_wick%": lo.iloc[-1]}
    return F, stats

def targets(d):
    O, C = d.O, d.C
    T = {
        "next_day_green (close>open)": (C.shift(-1) > O.shift(-1)),
        "next_day_close_up": (C.shift(-1) > C),
        "close_up_in_5d": (C.shift(-5) > C),
        "close_up_in_20d": (C.shift(-20) > C),
    }
    R = {
        "next_day_green (close>open)": (C.shift(-1) / O.shift(-1) - 1) * 100,
        "next_day_close_up": (C.shift(-1) / C - 1) * 100,
        "close_up_in_5d": (C.shift(-5) / C - 1) * 100,
        "close_up_in_20d": (C.shift(-20) / C - 1) * 100,
    }
    valid = {k: ~(C.shift(-int(k.split("_")[-1].rstrip("d"))).isna() if k.endswith("d") else C.shift(-1).isna())
             for k in T}
    return T, R, valid

def search(F, y, ret, valid, tr_idx, te_idx, label):
    names = list(F.columns)
    lits = [(n, F[n].values) for n in names] + [("NOT " + n, ~F[n].values) for n in names]
    yv, rv, vv = y.values, ret.values, valid.values
    found = []
    for k in (1, 2, 3):
        for combo in combinations(lits, k):
            base = {n.replace("NOT ", "") for n, _ in combo}
            if len(base) < k:
                continue
            m = np.logical_and.reduce([v for _, v in combo]) & vv
            a = tr_idx[m[tr_idx]]
            if len(a) < MIN_OCC:
                continue
            hit = yv[a].mean()
            for side in ("UP", "DOWN"):
                acc = hit if side == "UP" else 1 - hit
                if acc < 0.8:
                    continue
                b = te_idx[m[te_idx]]
                tacc = (yv[b].mean() if side == "UP" else 1 - yv[b].mean()) if len(b) else None
                sign = 1 if side == "UP" else -1
                found.append({
                    "target": label, "side": side,
                    "rule": " & ".join(n for n, _ in combo),
                    "n_train": int(len(a)), "train_hit": round(float(acc), 3),
                    "train_wilson_low": round(wilson_low(round(acc * len(a)), len(a)), 3),
                    "avg_ret_train": round(float(np.nanmean(rv[a]) * sign), 2),
                    "worst_ret_train": round(float(np.nanmin(rv[a] * sign)), 2),
                    "n_test": int(len(b)),
                    "test_hit": None if tacc is None else round(float(tacc), 3),
                    "active_today": bool(m_today(combo)),
                })
    return found

def m_today(combo):
    return np.logical_and.reduce([v[-1] for _, v in combo])

HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pattern scan</title><style>
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;padding:16px;background:#f6f7f9;color:#1a1a1a;max-width:980px;margin:auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:0 0 8px}.sub{color:#666;font-size:13px;margin-bottom:14px}
.card{background:#fff;border:1px solid #e2e4e8;border-radius:10px;padding:14px;margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
.m{background:#f1f3f6;border-radius:8px;padding:8px 10px}.m b{display:block;font-size:19px}.m span{font-size:12px;color:#666}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:6px;border-bottom:1px solid #eee}
th{color:#666;font-weight:500}.up{color:#0f7b5f}.down{color:#b3261e}.on{background:#fff6d6}
.warn{background:#fff3cd;border:1px solid #f0d78c;padding:10px;border-radius:8px;font-size:13px;margin-bottom:14px}
.small{font-size:12px;color:#666;overflow-wrap:anywhere}svg{width:100%;height:auto}
</style></head><body><div id="app"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const app=document.getElementById('app');
function el(t,c,x){const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e}
const pc=v=>v===null||v===undefined?'-':Math.round(v*100)+'%';
app.append(el('h1','',D.symbol+' - always up / always down scan'));
app.append(el('div','sub',D.sessions+' sessions, '+D.from+' to '+D.to+'. Rules found before '+D.split_date+', then checked on later data.'));
app.append(el('div','warn','Past patterns can fail, and a rule found by searching thousands of combinations is often luck. Trust only rules that also worked on the later data. Not investment advice.'));
const lc=D.last_candle;
const c0=el('div','card');c0.append(el('h2','','Latest candle'));
const g0=el('div','grid');
[['Body',lc['body%']],['Upper wick',lc['upper_wick%']],['Lower wick',lc['lower_wick%']]].forEach(([k,v])=>{const m=el('div','m');m.append(el('b','',v+'%'),el('span','',k+' of range'));g0.append(m)});
c0.append(g0);app.append(c0);
if(D.candles&&D.candles.length){
 const c=el('div','card');c.append(el('h2','','Last '+D.candles.length+' candles'));
 const hs=D.candles.map(r=>r[2]),ls=D.candles.map(r=>r[3]),mx=Math.max(...hs),mn=Math.min(...ls),W=900,H=260,w=W/D.candles.length;
 const y=p=>10+(mx-p)/(mx-mn||1)*(H-20);
 let s='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Candlestick chart">';
 D.candles.forEach((r,i)=>{const x=i*w+w/2,g=r[4]>=r[1],col=g?'#0f7b5f':'#b3261e';
  s+='<line x1="'+x+'" x2="'+x+'" y1="'+y(r[2])+'" y2="'+y(r[3])+'" stroke="'+col+'"/>';
  s+='<rect x="'+(x-w*.35)+'" width="'+w*.7+'" y="'+y(Math.max(r[1],r[4]))+'" height="'+Math.max(1,y(Math.min(r[1],r[4]))-y(Math.max(r[1],r[4])))+'" fill="'+(g?'#fff':col)+'" stroke="'+col+'"/>'});
 s+='</svg>';const w2=el('div');w2.innerHTML=s;c.append(w2);app.append(c);
}
Object.entries(D.targets).forEach(([name,t])=>{
 const c=el('div','card');c.append(el('h2','',name));
 const g=el('div','grid');
 [['Base rate (earlier)',pc(t.base_rate_train)],['Base rate (later)',pc(t.base_rate_test)],
  ['100% rules found',t.perfect_train_rules],['Expected by luck','~'+t.perfect_rules_by_pure_luck_avg],
  ['Still perfect later',t.perfect_rules_still_perfect+' / '+t['perfect_rules_tested_>=3']],
  ['Active on last candle',t.survivors_active_today.length]].forEach(([k,v])=>{const m=el('div','m');m.append(el('b','',v),el('span','',k));g.append(m)});
 c.append(g);
 const rows=t.survivors_top20;
 if(!rows.length){c.append(el('p','small','No rule passed both the earlier and later periods.'))}
 else{
  const tb=el('table');const hd=el('tr');['Side','Rule','Earlier','n','Later','n','Worst'].forEach(h=>hd.append(el('th','',h)));tb.append(hd);
  rows.forEach(r=>{const tr=el('tr',r.active_today?'on':'');
   const sd=el('td',r.side==='UP'?'up':'down',r.side);tr.append(sd,el('td','',r.rule),el('td','',pc(r.train_hit)),el('td','',r.n_train),el('td','',pc(r.test_hit)),el('td','',r.n_test),el('td','',r.worst_ret_train+'%'));tb.append(tr)});
  c.append(tb);c.append(el('p','small','Highlighted rows are active on the latest candle. "Worst" is the worst earlier result, in the rule\\'s direction.'))}
 app.append(c)});
const dg=el('div','card');dg.append(el('h2','','Data check'));
dg.append(el('p','small','Files used: '+D.diagnostics.files_used+'. Example: '+D.diagnostics.sample_file));
dg.append(el('p','small','Columns recognised: '+JSON.stringify(D.diagnostics.column_map)));
dg.append(el('p','small','Split/bonus adjustments: '+(D.adjustments.length?D.adjustments.join('; '):'none detected')));
app.append(dg);
</script></body></html>"""

def write_html(report):
    blob = json.dumps(report, default=str).replace("</", "<\\\\/")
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
    T, R, V = targets(d)
    cut = int(n * SPLIT)
    idx = np.arange(n)
    tr_idx, te_idx = idx[30:cut], idx[cut:]
    report = {"symbol": SYMBOL, "sessions": n, "from": str(d.index[0].date()),
              "to": str(d.index[-1].date()), "split_date": str(d.index[cut].date()),
              "adjustments": notes, "diagnostics": {"files_used": len(DIAG["files_used"]), "sample_file": (DIAG["files_used"] or [""])[0], "column_map": DIAG["column_map"]},
              "candles": [[str(i.date()), round(r.O,2), round(r.H,2), round(r.L,2), round(r.C,2)] for i, r in d.tail(40).iterrows()], "last_candle": {k: round(float(v), 1) for k, v in last.items()},
              "targets": {}}
    md = [f"# {SYMBOL} always-up / always-down scan",
          f"{n} sessions, {d.index[0].date()} to {d.index[-1].date()}. "
          f"Rules found on data before {d.index[cut].date()}, then checked on later data.\n"]
    rng = np.random.default_rng(1)
    for label in T:
        y, ret, valid = T[label], R[label], V[label]
        base_tr = float(y.values[tr_idx][valid.values[tr_idx]].mean())
        base_te = float(y.values[te_idx][valid.values[te_idx]].mean())
        found = search(F, y, ret, valid, tr_idx, te_idx, label)
        perfect = [f for f in found if f["train_hit"] == 1.0]
        # luck check: how many 100% rules appear when outcomes are shuffled?
        luck = []
        for _ in range(SHUFFLES):
            ys = pd.Series(rng.permutation(y.values), index=y.index)
            luck.append(sum(1 for f in search(F, ys, ret, valid, tr_idx, te_idx, label)
                            if f["train_hit"] == 1.0))
        survivors = [f for f in found if f["n_test"] >= 3 and f["test_hit"] is not None
                     and f["test_hit"] >= 0.8 and f["train_wilson_low"] >= 0.6]
        survivors.sort(key=lambda f: (f["test_hit"], f["n_test"], f["train_wilson_low"]), reverse=True)
        t_now = [f for f in survivors if f["active_today"]]
        held = [f for f in perfect if f["n_test"] >= 3]
        held_ok = sum(1 for f in held if f["test_hit"] == 1.0)
        report["targets"][label] = {
            "base_rate_train": round(base_tr, 3), "base_rate_test": round(base_te, 3),
            "rules_80pct_plus_train": len(found), "perfect_train_rules": len(perfect),
            "perfect_rules_by_pure_luck_avg": round(float(np.mean(luck)), 1),
            "perfect_rules_tested_>=3": len(held), "perfect_rules_still_perfect": held_ok,
            "survivors_top20": survivors[:20], "survivors_active_today": t_now[:10],
        }
        md.append(f"## {label}")
        md.append(f"- Base rate: {base_tr:.0%} (before split) / {base_te:.0%} (after)")
        md.append(f"- 100% rules found: {len(perfect)}  |  expected from pure luck: ~{np.mean(luck):.0f}")
        md.append(f"- Of the 100% rules with 3+ later cases: {held_ok}/{len(held)} stayed perfect")
        md.append(f"- Rules passing both periods: {len(survivors)}  |  active on last candle: {len(t_now)}")
        for f in (t_now or survivors)[:5]:
            md.append(f"  - {f['side']}: {f['rule']}  train {f['train_hit']:.0%} (n={f['n_train']}), "
                      f"later {f['test_hit']:.0%} (n={f['n_test']}), worst {f['worst_ret_train']:+.1f}%")
        md.append("")
        print(md[-5] if len(md) > 5 else "", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "cupid_analysis.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    write_html(report)
    with open(os.path.join(OUT_DIR, "cupid_report.md"), "w") as fh:
        fh.write("\n".join(md) + "\nNot investment advice. Past patterns can fail.\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
