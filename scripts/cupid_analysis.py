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

def search(F, y, ret, valid, tr_idx, te_idx, label, all_idx=None):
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
                rec = {
                    "target": label, "side": side,
                    "rule": " & ".join(n for n, _ in combo),
                    "n_train": int(len(a)), "train_hit": round(float(acc), 3),
                    "train_wilson_low": round(wilson_low(round(acc * len(a)), len(a)), 3),
                    "avg_ret_train": round(float(np.nanmean(rv[a]) * sign), 2),
                    "worst_ret_train": round(float(np.nanmin(rv[a] * sign)), 2),
                    "n_test": int(len(b)),
                    "test_hit": None if tacc is None else round(float(tacc), 3),
                    "active_today": bool(m_today(combo)),
                }
                if all_idx is not None:
                    fa = all_idx[m[all_idx]]
                    fh = yv[fa].mean() if len(fa) else 0.0
                    facc = fh if side == "UP" else 1 - fh
                    rec["full_n"] = int(len(fa))
                    rec["full_acc"] = round(float(facc), 4)
                    if facc == 1.0 and len(fa) >= MIN_OCC:
                        rec["_idx"] = fa.tolist()
                found.append(rec)
    return found

def m_today(combo):
    return np.logical_and.reduce([v[-1] for _, v in combo])

HORIZON = {
    "next_day_green (close>open)": "next session",
    "next_day_close_up": "next session",
    "close_up_in_5d": "within 5 sessions",
    "close_up_in_20d": "within 20 sessions",
}
MEASURE = {
    "next_day_green (close>open)": "Move = next day open to next day close",
    "next_day_close_up": "Move = next day close vs signal day close",
    "close_up_in_5d": "Move = close 5 sessions later vs signal day close",
    "close_up_in_20d": "Move = close 20 sessions later vs signal day close",
}

HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pattern scan</title><style>
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;padding:16px;background:#f6f7f9;color:#1a1a1a;max-width:980px;margin:auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:0 0 8px}.sub{color:#666;font-size:13px;margin-bottom:14px}
.card{background:#fff;border:1px solid #e2e4e8;border-radius:10px;padding:14px;margin-bottom:14px}
.alert{border:2px solid #0f7b5f}.alert.none{border:2px solid #c9ccd2}
.al{padding:8px 0;border-bottom:1px solid #eee}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin-bottom:10px}
.m{background:#f1f3f6;border-radius:8px;padding:8px 10px}.m b{display:block;font-size:19px}.m span{font-size:12px;color:#666}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:6px;border-bottom:1px solid #eee}
th{color:#666;font-weight:500}.up{color:#0f7b5f}.down{color:#b3261e}
details.blk{border:1px solid #e2e4e8;border-radius:8px;padding:8px 10px;margin-bottom:8px}
details.blk.on{background:#fff6d6;border-color:#f0d78c}
summary{cursor:pointer;font-size:13px}
.warn{background:#fff3cd;border:1px solid #f0d78c;padding:10px;border-radius:8px;font-size:13px;margin-bottom:14px}
.small{font-size:12px;color:#666;overflow-wrap:anywhere;margin:4px 0}svg{width:100%;height:auto}
</style></head><body><div id="app"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const app=document.getElementById('app');
function el(t,c,x){const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e}
const pc=v=>v===null||v===undefined?'-':Math.round(v*100)+'%';
const fl=v=>v<0.0001?'under 0.01%':(v*100).toFixed(v<0.01?2:1)+'%';
app.append(el('h1','',D.symbol+' - rules with a perfect record'));
app.append(el('div','sub',D.sessions+' sessions, '+D.from+' to '+D.to+'. Latest candle: '+D.signal_date+'.'));
app.append(el('div','warn','A rule that was right every time in the past can still be luck, because thousands of rules were tried. Always read the luck column. Not investment advice.'));
const al=el('div','card alert');
al.append(el('h2','','Alert for '+D.next_session+' (based on the '+D.signal_date+' candle)'));
let any=0;
Object.entries(D.targets).forEach(([name,t])=>{t.alerts.forEach(r=>{any++;
 const b=el('div','al');
 b.append(el('b',r.side==='UP'?'up':'down',(r.side==='UP'?'EXPECT UP':'EXPECT DOWN')+' - '+name+' ('+D.horizons[name]+')'));
 b.append(el('div','small','Rule: '+r.rule));
 b.append(el('div','small','Past record: right '+r.full_n+' of '+r.full_n+' times. Average move '+r.avg_move+'%, worst '+r.worst_move+'%. Chance of this by luck alone: '+fl(r.luck_chance)+'.'));
 al.append(b)})});
if(!any){al.className='card alert none';al.append(el('p','','No alert. No rule with a perfect record fires on the latest candle.'))}
al.append(el('p','small','Weekends are skipped, market holidays are not.'));
app.append(al);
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
 const c=el('div','card');c.append(el('h2','',name+' ('+D.horizons[name]+')'));
 const g=el('div','grid');
 [['Happened on any day',pc(t.base_full)],['Perfect rules found',t.n_perfect],['Expected by luck','~'+t.perfect_rules_by_pure_luck_avg],
  ['Active today',t.alerts.length]].forEach(([k,v])=>{const m=el('div','m');m.append(el('b','',v),el('span','',k));g.append(m)});
 c.append(g);
 if(t.base_full>=0.85||t.base_full<=0.15)c.append(el('div','warn','On a typical day this outcome already happened '+pc(t.base_full)+' of the time, so almost any rule looks perfect. Weigh the luck column heavily.'));
 c.append(el('div','small',D.measures[name]+'. Tap a rule to see every past date.'));
 if(!t.solid_top.length)c.append(el('p','small','No rule had a perfect record with enough cases.'));
 t.solid_top.forEach(r=>{
  const blk=el('details','blk'+(r.active_today?' on':''));
  blk.append(el('summary','',r.side+' | '+r.rule+' | right '+r.full_n+'/'+r.full_n+' | luck '+fl(r.luck_chance)+(r.active_today?' | ACTIVE TODAY':'')));
  blk.append(el('div','small','Average move '+r.avg_move+'%, worst '+r.worst_move+'%. Check on the later period: '+(r.n_test?Math.round(r.test_hit*r.n_test)+' of '+r.n_test+' right':'no cases')+'.'));
  const tb=el('table');const hd=el('tr');['Signal date','Result','Move'].forEach(h=>hd.append(el('th','',h)));tb.append(hd);
  r.events.slice().reverse().forEach(e=>{const tr=el('tr');tr.append(el('td','',e.d),el('td',e.ok?'up':'down',e.ok?'Correct':'Wrong'),el('td','',e.r+'%'));tb.append(tr)});
  blk.append(tb);
  if(r.full_n>r.events.length)blk.append(el('div','small','Showing the latest '+r.events.length+' of '+r.full_n+' dates.'));
  c.append(blk)});
 app.append(c)});
const dg=el('div','card');dg.append(el('h2','','Data check'));
dg.append(el('p','small','Files used: '+D.diagnostics.files_used+'. Example: '+D.diagnostics.sample_file));
dg.append(el('p','small','Columns recognised: '+JSON.stringify(D.diagnostics.column_map)));
dg.append(el('p','small','Split/bonus adjustments: '+(D.adjustments.length?D.adjustments.join('; '):'none detected')));
app.append(dg);
</script></body></html>"""

def write_html(report):
    blob = json.dumps(report, default=str).replace("</", "<\\/")
    with open(os.path.join(OUT_DIR, "cupid_report.html"), "w", encoding="utf-8") as fh:
        fh.write(HTML.replace("__DATA__", blob))

def build_solid(found, d, y, ret, valid, all_idx):
    yv, rv = y.values, ret.values
    base_full = float(yv[all_idx][valid.values[all_idx]].mean())
    raw = [f for f in found if "_idx" in f]
    seen = {}
    for f in sorted(raw, key=lambda f: (f["rule"].count(" & "), len(f["rule"]))):
        key = (f["side"], tuple(f["_idx"]))
        if key not in seen:
            seen[key] = f
    solid = []
    for f in seen.values():
        sign = 1 if f["side"] == "UP" else -1
        ids = f.pop("_idx")
        p = base_full if f["side"] == "UP" else 1 - base_full
        f["luck_chance"] = float(f"{p ** f['full_n']:.3g}")
        moves = [float(rv[i]) * sign for i in ids]
        f["avg_move"] = round(float(np.mean(moves)), 2)
        f["worst_move"] = round(float(np.min(moves)), 2)
        f["events"] = [{"d": str(d.index[i].date()), "r": round(float(rv[i]) * sign, 2),
                        "ok": bool(yv[i] == (f["side"] == "UP"))} for i in ids[-60:]]
        solid.append(f)
    solid.sort(key=lambda f: (f["luck_chance"], -f["full_n"]))
    return base_full, solid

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
    tr_idx, te_idx, all_idx = idx[30:cut], idx[cut:], idx[30:]
    sig_date = d.index[-1]
    nxt = pd.bdate_range(start=sig_date + pd.Timedelta(days=1), periods=1)[0]
    report = {"symbol": SYMBOL, "sessions": n, "from": str(d.index[0].date()),
              "to": str(d.index[-1].date()), "split_date": str(d.index[cut].date()),
              "signal_date": str(sig_date.date()), "next_session": str(nxt.date()),
              "horizons": HORIZON, "measures": MEASURE,
              "adjustments": notes,
              "diagnostics": {"files_used": len(DIAG["files_used"]), "sample_file": (DIAG["files_used"] or [""])[0],
                              "column_map": DIAG["column_map"]},
              "candles": [[str(i.date()), round(r.O, 2), round(r.H, 2), round(r.L, 2), round(r.C, 2)]
                          for i, r in d.tail(40).iterrows()],
              "last_candle": {k: round(float(v), 1) for k, v in last.items()},
              "targets": {}}
    md = [f"# {SYMBOL} rules with a perfect record",
          f"{n} sessions, {d.index[0].date()} to {d.index[-1].date()}. Latest candle {sig_date.date()}.\n"]
    alert_lines = []
    rng = np.random.default_rng(1)
    for label in T:
        y, ret, valid = T[label], R[label], V[label]
        found = search(F, y, ret, valid, tr_idx, te_idx, label, all_idx=all_idx)
        perfect = [f for f in found if f.get("full_acc") == 1.0 and f["full_n"] >= MIN_OCC]
        luck = []
        for _ in range(SHUFFLES):
            ys = pd.Series(rng.permutation(y.values), index=y.index)
            luck.append(sum(1 for f in search(F, ys, ret, valid, tr_idx, te_idx, label)
                            if f["train_hit"] == 1.0))
        base_full, solid = build_solid(found, d, y, ret, valid, all_idx)
        alerts = [f for f in solid if f["active_today"]][:8]
        report["targets"][label] = {
            "base_full": round(base_full, 3), "n_perfect": len(solid),
            "perfect_rules_by_pure_luck_avg": round(float(np.mean(luck)), 1),
            "solid_top": solid[:12], "alerts": alerts,
        }
        md.append(f"## {label} ({HORIZON[label]})")
        md.append(f"- Outcome on a typical day: {base_full:.0%}")
        md.append(f"- Rules right every time: {len(solid)}  |  expected by luck in earlier data: ~{np.mean(luck):.0f}")
        for f in solid[:5]:
            md.append(f"  - {f['side']}: {f['rule']}  right {f['full_n']}/{f['full_n']}, luck {f['luck_chance']:.2%}, "
                      f"avg {f['avg_move']:+.1f}%, worst {f['worst_move']:+.1f}%")
        for f in alerts:
            alert_lines.append(f"{label} ({HORIZON[label]}): {f['side']} | {f['rule']} | right {f['full_n']}/{f['full_n']} | "
                               f"luck {f['luck_chance']:.2%}")
        md.append("")
    head = [f"## ALERT for {nxt.date()} (from the {sig_date.date()} candle)"]
    head += [f"- {a}" for a in alert_lines] or ["- No alert: no perfect-record rule fires on the latest candle."]
    md[2:2] = head + [""]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "cupid_analysis.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    write_html(report)
    with open(os.path.join(OUT_DIR, "cupid_report.md"), "w") as fh:
        fh.write("\n".join(md) + "\nNot investment advice. Past patterns can fail.\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
