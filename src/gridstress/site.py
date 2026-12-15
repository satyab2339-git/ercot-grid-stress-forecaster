"""Static dashboard: one self-contained HTML page for a free Hugging Face static Space.

Hugging Face now charges for Docker and Gradio Spaces, while static Spaces stay free. So the
public demo is a plain page that the live job rebuilds every 15 minutes from the same files the
API serves. All data is embedded as JSON and drawn in the browser with Plotly.js.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from .config import EEA_THRESHOLDS_MW

PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"
TZ = "US/Central"
NAMES = {
    "lightgbm": "LightGBM quantile",
    "nbeats": "N-BEATSx (PyTorch)",
    "ensemble": "Average of both",
}

SPACE_README = """---
title: ERCOT grid stress forecaster
emoji: ⚡
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
short_description: Live Texas grid stress forecast with calibrated uncertainty
---
"""


def _clean(v):
    """JSON-safe scalar: NaN and inf become null, numpy types become Python ones."""
    if v is None:
        return None
    if isinstance(v, (float, int)) and not isinstance(v, bool):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else round(f, 4)
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def collect(curated: Path, reports: Path, artifacts: Path, repo_url: str = "", dataset_url: str = "") -> dict:
    """Gather everything the page shows. Missing pieces are left out, never invented."""
    data: dict = {"repo_url": repo_url, "dataset_url": dataset_url, "thresholds": EEA_THRESHOLDS_MW}
    fc_path = curated / "forecast_latest.parquet"
    if fc_path.exists():
        fc = pd.read_parquet(fc_path).sort_values("time")
        keep = [
            "time",
            "h",
            "q50",
            "conf_lo",
            "conf_hi",
            "capacity_mw",
            "ercot_load_forecast_mw",
            "reserves_p50",
            "p_tight",
            "p_eea1",
            "p_eea2",
            "p_eea3",
            "level",
        ]
        fc = fc[[c for c in keep if c in fc]].copy()
        fc["time"] = pd.to_datetime(fc["time"], utc=True).dt.tz_convert(TZ).dt.strftime("%Y-%m-%dT%H:%M")
        data["forecast"] = _records(fc)
        issued = pd.read_parquet(fc_path, columns=["issued_at"])["issued_at"].iloc[0]
        data["issued_at_utc"] = pd.Timestamp(issued).tz_convert("UTC").isoformat()
    for name in ("status_latest", "drivers_latest"):
        p = curated / f"{name}.json"
        if p.exists():
            data[name.replace("_latest", "")] = json.loads(p.read_text())
    summary = reports / "backtest_summary.csv"
    if summary.exists():
        s = pd.read_csv(summary)
        allrow = s[s["fold"] == "ALL"]
        data["overall"] = _records(
            allrow.assign(name=allrow["model"].map(lambda m: NAMES.get(m, m)))[
                ["name", "model_mae", "model_mape", "ercot_mae", "naive24_mae", "aci_cov80"]
            ]
        )
        folds = s[(s["fold"] != "ALL") & (s["model"] == "lightgbm")]
        data["folds"] = _records(folds[["fold", "model_mae", "ercot_mae"]])
    meta = artifacts / "champion" / "metadata.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        data["model"] = {
            "trained_at": m.get("trained_at", "")[:10],
            "train_end": str(m.get("train_end", ""))[:10],
            "holdout_mae": _clean(m.get("holdout", {}).get("holdout_mae")),
            "holdout_ercot_mae": _clean(m.get("holdout", {}).get("holdout_ercot_mae")),
        }
    return data


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Texas Grid Stress Forecaster</title>
<script src="__PLOTLY__"></script>
<style>
 :root{--fg:#1f2328;--muted:#59636e;--bg:#fff;--card:#f6f8fa;--line:#d1d9e0}
 @media (prefers-color-scheme:dark){:root{--fg:#e6edf3;--muted:#9198a1;--bg:#0d1117;--card:#161b22;--line:#30363d}}
 body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--fg);background:var(--bg);margin:0}
 main{max-width:1100px;margin:auto;padding:24px 16px 48px}
 h1{margin:0 0 4px;font-size:28px} h2{font-size:19px;margin:32px 0 8px}
 p,.muted{color:var(--muted);line-height:1.5}
 .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:18px 0}
 .card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
 .card .k{color:var(--muted);font-size:13px} .card .v{font-size:24px;font-weight:650;margin-top:4px}
 .badge{color:#fff;padding:3px 10px;border-radius:6px;font-weight:650}
 .warn{background:#fff3cd;color:#664d03;border-radius:8px;padding:10px 14px;margin:12px 0}
 table{border-collapse:collapse;width:100%;font-size:14px} th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right}
 th:first-child,td:first-child{text-align:left} .scroll{max-height:420px;overflow:auto}
 .grid2{display:grid;grid-template-columns:3fr 2fr;gap:20px} @media (max-width:800px){.grid2{grid-template-columns:1fr}}
 a{color:#0969da}
</style></head><body><main>
<h1>⚡ Texas Grid Stress Forecaster</h1>
<p>Forecasts ERCOT electricity demand for the next 24 hours with calibrated 80% ranges, and the chance that
operating reserves fall under ERCOT's own emergency thresholds (EEA1 under 2,500 MW, EEA2 under 2,000 MW,
EEA3 under 1,500 MW). A portfolio project, not an official ERCOT product.</p>
<div id="stale"></div>
<div class="cards" id="cards"></div>
<div id="fc"></div>
<div class="grid2"><div><h2>Hour by hour</h2><div class="scroll"><table id="hours"></table></div></div>
<div><h2>Why: drivers of the peak-hour forecast</h2><div id="drivers"></div>
<p class="muted">SHAP values from the LightGBM median model, in MW added or removed.</p></div></div>
<h2>How well does it work?</h2>
<p>Rolling backtest over 13 windows from 2021 to 2026, each trained only on earlier data, 1 to 24 hours ahead.</p>
<table id="overall"></table><div id="folds"></div>
<p class="muted" id="foot"></p>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const C = {Normal:'#2e7d32',Tight:'#f9a825',EEA1:'#ef6c00',EEA2:'#d84315',EEA3:'#b71c1c'};
const ORDER = ['Unknown','Normal','Tight','EEA1','EEA2','EEA3'];
const mw = v => v==null ? '' : Math.round(v).toLocaleString('en-US');
const pct = v => v==null ? '' : (100*v).toFixed(1)+'%';
const el = (tag, txt, cls) => { const e=document.createElement(tag); if(txt!=null) e.textContent=txt; if(cls) e.className=cls; return e; };
const dark = matchMedia('(prefers-color-scheme: dark)').matches;
const layout = (extra) => Object.assign({margin:{l:60,r:10,t:10,b:40},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',
  font:{color:dark?'#e6edf3':'#1f2328'},legend:{orientation:'h',y:-0.2},hovermode:'x unified'}, extra);
function card(k, v, color){ const c=el('div',null,'card'); c.append(el('div',k,'k')); const x=el('div',null,'v');
  if(color){ const b=el('span',v,'badge'); b.style.background=color; x.append(b);} else x.textContent=v; c.append(x); return c; }
function row(cells, th){ const r=el('tr'); cells.forEach(c=>r.append(el(th?'th':'td', c))); return r; }

const cards = document.getElementById('cards');
if (D.forecast && D.forecast.length) {
  const f = D.forecast;
  const ageH = (Date.now() - Date.parse(D.issued_at_utc)) / 36e5;
  if (ageH > 2) document.getElementById('stale').append(el('div',
    'This forecast was issued '+Math.round(ageH)+' hours ago; the 15-minute refresh may be paused.','warn'));
  const worst = f.map(r=>r.level||'Unknown').reduce((a,b)=>ORDER.indexOf(b)>ORDER.indexOf(a)?b:a,'Unknown');
  cards.append(card('Next 24 hours', worst, C[worst]||'#757575'));
  cards.append(card('Forecast peak demand', mw(Math.max(...f.map(r=>r.q50)))+' MW'));
  const pe = f.map(r=>r.p_eea1).filter(v=>v!=null);
  if (pe.length) cards.append(card('Highest chance of EEA1', pct(Math.max(...pe))));
  if (D.status && D.status.prc_mw!=null) cards.append(card('ERCOT reserves now (PRC)', mw(D.status.prc_mw)+' MW'));
  const t = f.map(r=>r.time);
  const tr = [
    {x:t,y:f.map(r=>r.conf_hi),line:{width:0},showlegend:false,hoverinfo:'skip'},
    {x:t,y:f.map(r=>r.conf_lo),fill:'tonexty',fillcolor:'rgba(25,118,210,0.18)',line:{width:0},name:'80% range (conformal)'},
    {x:t,y:f.map(r=>r.q50),line:{color:'#1976d2',width:3},name:'Demand forecast'}];
  if (f.some(r=>r.ercot_load_forecast_mw!=null)) tr.push({x:t,y:f.map(r=>r.ercot_load_forecast_mw),line:{color:'#8b949e',dash:'dot'},name:"ERCOT's forecast"});
  if (f.some(r=>r.capacity_mw!=null)) {
    tr.push({x:t,y:f.map(r=>r.capacity_mw),line:{color:'#2e7d32'},name:'ERCOT available capacity'});
    tr.push({x:t,y:f.map(r=>r.capacity_mw==null?null:r.capacity_mw-D.thresholds.EEA1),line:{color:'#ef6c00',dash:'dash'},name:'EEA1 line (capacity minus 2,500 MW)'});
  }
  Plotly.newPlot('fc', tr, layout({height:430,yaxis:{title:'MW (Central time on the x-axis)'}}), {displayModeBar:false,responsive:true});
  const h = document.getElementById('hours');
  h.append(row(['Time (Central)','Demand','Low','High','Reserves','Level','P(EEA1)'], true));
  f.forEach(r=>h.append(row([r.time.replace('T',' '),mw(r.q50),mw(r.conf_lo),mw(r.conf_hi),mw(r.reserves_p50),r.level||'',pct(r.p_eea1)])));
} else {
  document.getElementById('stale').append(el('div','The live forecast is not available yet. Backtest results are below.','warn'));
}
if (D.drivers && D.drivers.length) {
  const d = [...D.drivers].sort((a,b)=>a.effect_mw-b.effect_mw);
  Plotly.newPlot('drivers', [{type:'bar',orientation:'h',x:d.map(r=>r.effect_mw),y:d.map(r=>r.label),
    marker:{color:d.map(r=>r.effect_mw>0?'#c62828':'#1565c0')}}],
    layout({height:300,margin:{l:200,r:10,t:10,b:40},hovermode:'closest'}), {displayModeBar:false,responsive:true});
}
if (D.overall) {
  const o = document.getElementById('overall');
  o.append(row(['Forecaster','Error (MAE)','MAPE','80% range coverage',"ERCOT's forecast",'Naive: same hour yesterday'], true));
  D.overall.forEach(r=>o.append(row([r.name, mw(r.model_mae)+' MW', (r.model_mape??0).toFixed(2)+'%', pct(r.aci_cov80), mw(r.ercot_mae)+' MW', mw(r.naive24_mae)+' MW'])));
}
if (D.folds) {
  Plotly.newPlot('folds', [
    {type:'bar',name:'LightGBM',x:D.folds.map(r=>r.fold),y:D.folds.map(r=>r.model_mae),marker:{color:'#1976d2'}},
    {type:'bar',name:"ERCOT's forecast",x:D.folds.map(r=>r.fold),y:D.folds.map(r=>r.ercot_mae),marker:{color:'#8b949e'}}],
    layout({height:360,barmode:'group',yaxis:{title:'MAE (MW)'},margin:{l:60,r:10,t:20,b:120}}), {displayModeBar:false,responsive:true});
}
const foot = document.getElementById('foot');
const parts = [];
if (D.issued_at_utc) parts.push('Forecast issued '+new Date(D.issued_at_utc).toLocaleString('en-US',{timeZone:'America/Chicago'})+' Central.');
if (D.model) parts.push('Model trained '+D.model.trained_at+' on data to '+D.model.train_end+'.');
parts.push('Data: ERCOT (via gridstatus), EIA Form 930, Open-Meteo (CC BY 4.0).');
foot.textContent = parts.join(' ');
if (D.repo_url) { foot.append(' '); const a=el('a','Code and method'); a.href=D.repo_url; foot.append(a); }
if (D.dataset_url) { foot.append(' · '); const a=el('a','Data'); a.href=D.dataset_url; foot.append(a); }
</script></body></html>
"""


def render(data: dict) -> str:
    # Escape "<" so no text in the data (for example ERCOT's notes) can close the script tag.
    blob = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    return PAGE.replace("__PLOTLY__", PLOTLY_JS).replace("__DATA__", blob)


def build(
    out_dir: Path, curated: Path, reports: Path, artifacts: Path, repo_url: str = "", dataset_url: str = ""
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(render(collect(curated, reports, artifacts, repo_url, dataset_url)), "utf-8")
    (out_dir / "README.md").write_text(SPACE_README, "utf-8")
    return out_dir
