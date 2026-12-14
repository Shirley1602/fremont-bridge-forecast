"""Build docs/index.html: a self-contained interactive dashboard (served by GitHub Pages).

Run after run_all.py:  python src/dashboard.py
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
O = lambda *p: os.path.join(ROOT, *p)


def build():
    d = pd.read_csv(O("outputs", "daily_clean.csv"), parse_dates=["Date"], index_col="Date")
    h = pd.read_csv(O("outputs", "hourly_clean.csv.gz"), parse_dates=["Date"], index_col="Date")
    fc = pd.read_csv(O("outputs", "forecast_daily_2026-12-01_to_07.csv"))
    hf = pd.read_csv(O("outputs", "forecast_hourly_2026-12-01_to_07.csv"))
    bt = pd.read_csv(O("outputs", "backtest_daily.csv"), parse_dates=["origin"])
    s = json.load(open(O("outputs", "eda_stats.json")))
    r = json.load(open(O("outputs", "forecast_results.json")))

    wk = (bt.assign(ae=(bt.pred - bt.actual).abs())
            .groupby(["origin", "model"]).ae.mean().unstack())
    ww = h[["East", "West"]].resample("W").sum()
    my = d.Total.groupby([d.index.year, d.index.month]).mean().unstack(0)
    hh = h.assign(hour=h.index.hour, off=h.index.dayofweek >= 5)
    prof = hh.groupby(["off", "hour"]).Total.mean().unstack(0)

    payload = {
        "daily": {"x": d.index.strftime("%Y-%m-%d").tolist(), "y": d.Total.astype(int).tolist(),
                  "imp": d.imputed_hours.tolist(),
                  "ma": d.Total.rolling(28, center=True).mean().round().fillna(-1).astype(int).tolist()},
        "fc": {"x": fc.date.tolist(), "y": fc.final_forecast.tolist(), "lo": fc.p10.tolist(), "hi": fc.p90.tolist(),
               "naive": fc["Seasonal naive (t-7)"].tolist(), "src": fc.baseline_source_date.tolist()},
        "hourly": {"x": hf.datetime.tolist(), "y": hf.final_forecast.tolist(),
                   "naive": hf["Seasonal naive (t-168h)"].tolist()},
        "bt": {"x": [str(x.date()) for x in wk.index], "ens": wk["Ensemble (Ridge + GB)"].round().tolist(),
               "naive": wk["Seasonal naive (t-7)"].round().tolist()},
        "my": {str(y): [None if np.isnan(v) else round(v) for v in my[y].values] for y in my.columns},
        "prof": {"wd": prof[False].round().tolist(), "we": prof[True].round().tolist()},
        "side": {"x": ww.index.strftime("%Y-%m-%d").tolist(),
                 "y": (100 * ww.East / (ww.East + ww.West)).round(1).tolist()},
        "summary": r["daily_summary"],
        "kpi": {"mae_ratio": round(1 - [m for m in r["daily_summary"] if m["model"].startswith("Ensemble")][0]["MAE vs naive"], 3),
                "coverage": r["interval_80_coverage_out_of_sample"],
                "yoy": s["yoy_change_pct"]["2026"], "imputed": s["quality"]["hours_missing_before_imputation"]},
    }
    html = TEMPLATE.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    os.makedirs(O("docs"), exist_ok=True)
    with open(O("docs", "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote docs/index.html", len(html) // 1024, "KB")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fremont Bridge forecast dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<style>
:root{--bg:#fafafa;--card:#fff;--ink:#1f1f1f;--ink2:#5c5c5c;--line:#e6e6e6;--blue:#257de0;--orange:#f47230;--aqua:#00b894;--yellow:#f2a600;--grey:#9c9c9c}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--card:#1d1d1d;--ink:#efefef;--ink2:#a5a5a5;--line:#2e2e2e;--blue:#338ced;--orange:#e76624;--aqua:#00a888;--yellow:#d28e05;--grey:#7d7d7d}}
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
.wrap{max-width:1180px;margin:0 auto;padding:28px 20px 48px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--ink2);font-size:13.5px;margin:0 0 20px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.kpi .v{font-size:26px;font-weight:700}.kpi .l{font-size:12.5px;color:var(--ink2);margin-top:2px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 14px 6px}
.card.wide{grid-column:1/-1}.card h2{font-size:14px;margin:0 0 2px}.card p{font-size:12.5px;color:var(--ink2);margin:0 0 6px}
.chart{height:300px}.chart.tall{height:360px}
table{width:100%;border-collapse:collapse;font-size:13px;margin:4px 0 10px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:600}tr.best td{font-weight:700}
.tabs{display:flex;gap:6px;margin:4px 0 6px}.tabs button{border:1px solid var(--line);background:transparent;color:var(--ink);border-radius:999px;padding:4px 12px;font-size:12.5px;cursor:pointer}
.tabs button.on{background:var(--blue);border-color:var(--blue);color:#fff}
footer{color:var(--ink2);font-size:12px;margin-top:18px}a{color:var(--blue)}
@media(max-width:820px){.grid{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,1fr)}}
</style></head><body><div class="wrap">
<h1>Fremont Bridge bicycle counter: insights and 7-day forecast</h1>
<p class="sub">Hourly counts, 1 Jan 2023 – 30 Nov 2026 · forecast for 1–7 Dec 2026 · all figures computed by <code>run_all.py</code>. Hover any chart for exact values.</p>
<div class="kpis" id="kpis"></div>
<div class="grid">
 <div class="card wide"><h2>Forecast, 1–7 December 2026</h2>
  <p>Ensemble forecast with an 80% interval, against the seasonal-naive baseline, which copies Thanksgiving week.</p>
  <div class="tabs"><button class="on" data-v="daily">Daily</button><button data-v="hourly">Hourly (stretch)</button></div>
  <div id="fc" class="chart tall"></div></div>
 <div class="card wide"><h2>Daily crossings, 2023 – 2026</h2><p>Drag the slider below the chart to zoom. Orange dots are days with 6+ imputed hours.</p><div id="daily" class="chart tall"></div></div>
 <div class="card"><h2>Backtest: error per test week</h2><p>Mean absolute error for each of 52 rolling origins (Dec 2025 – Nov 2026).</p><div id="bt" class="chart"></div></div>
 <div class="card"><h2>Model comparison (364 forecast days)</h2><p>Lower is better. "vs naive" = MAE relative to the baseline.</p><div id="tbl"></div></div>
 <div class="card"><h2>Average daily crossings by month</h2><p>One line per year: same season, growing level.</p><div id="my" class="chart"></div></div>
 <div class="card"><h2>Average crossings by hour</h2><p>Two commute peaks on weekdays, one afternoon hump at weekends.</p><div id="prof" class="chart"></div></div>
 <div class="card wide"><h2>East sidewalk share of weekly crossings</h2><p>The split jumps overnight on 1 Jul 2025 while the total doesn't, which suggests a counter change. That's why only the Total is used for forecasting.</p><div id="side" class="chart"></div></div>
</div>
<footer>Source: City of Seattle open data (Fremont Bridge bicycle counter). Code and reports: <a href="https://github.com/Shirley1602/fremont-bridge-forecast">github.com/Shirley1602/fremont-bridge-forecast</a></footer>
</div>
<script>
const D=__DATA__;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const C={blue:css('--blue'),orange:css('--orange'),aqua:css('--aqua'),yellow:css('--yellow'),grey:css('--grey'),ink:css('--ink'),ink2:css('--ink2'),line:css('--line')};
const base=(extra={})=>Object.assign({margin:{l:52,r:14,t:8,b:36},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',
 font:{family:'Inter,system-ui,sans-serif',size:11.5,color:C.ink2},hovermode:'x unified',
 xaxis:{gridcolor:C.line,linecolor:C.line,zeroline:false},yaxis:{gridcolor:C.line,linecolor:C.line,zeroline:false,rangemode:'tozero'},
 legend:{orientation:'h',y:1.12,x:0,font:{size:11}}},extra);
const cfg={displayModeBar:false,responsive:true};
const fmt=v=>v.toLocaleString('en-US');
// KPIs
const k=D.kpi;document.getElementById('kpis').innerHTML=[
 [Math.round(k.mae_ratio*100)+'%','lower error than the seasonal-naive baseline'],
 [Math.round(k.coverage*100)+'%','of actual values inside the 80% interval (held-out weeks)'],
 ['+'+k.yoy+'%','ridership growth in 2026 vs 2025 (Jan–Nov)'],
 [k.imputed,'hours repaired (outage, copied day, blanks), 0.5% of the data']].map(([v,l])=>`<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join('');
// Forecast
function drawFc(view){
 if(view==='daily'){
  const ctxN=42,x0=D.daily.x.slice(-ctxN),y0=D.daily.y.slice(-ctxN);
  Plotly.react('fc',[
   {x:x0,y:y0,name:'Actual',mode:'lines+markers',line:{color:C.grey,width:1.6},marker:{size:4},hovertemplate:'%{y:,}'},
   {x:D.fc.x.concat([...D.fc.x].reverse()),y:D.fc.hi.concat([...D.fc.lo].reverse()),fill:'toself',mode:'lines',fillcolor:C.blue+'26',line:{width:0},name:'80% interval',hoverinfo:'skip'},
   {x:D.fc.x,y:D.fc.y,name:'Forecast (ensemble)',mode:'lines+markers',line:{color:C.blue,width:2.4},marker:{size:7},customdata:D.fc.lo.map((l,i)=>[l,D.fc.hi[i]]),hovertemplate:'%{y:,} (80%%: %{customdata[0]:,}–%{customdata[1]:,})'},
   {x:D.fc.x,y:D.fc.naive,name:'Seasonal naive (same weekday last week)',mode:'lines+markers',line:{color:C.orange,width:1.6,dash:'dash'},marker:{size:7,symbol:'square'},customdata:D.fc.src,hovertemplate:'%{y:,} (copies %{customdata})'}
  ],base({yaxis:{title:'Crossings per day',gridcolor:C.line,rangemode:'tozero'},
   annotations:[{x:'2026-11-26',y:765,text:'Thanksgiving',showarrow:true,arrowhead:0,ay:30,font:{size:11,color:C.ink2}}]}),cfg);
 } else {
  Plotly.react('fc',[
   {x:D.hourly.x,y:D.hourly.y,name:'Forecast (reconciled to daily total)',line:{color:C.blue,width:1.8},hovertemplate:'%{y:,}'},
   {x:D.hourly.x,y:D.hourly.naive,name:'Seasonal naive (t−168 h)',line:{color:C.orange,width:1.2,dash:'dot'},hovertemplate:'%{y:,}'}
  ],base({yaxis:{title:'Crossings per hour',gridcolor:C.line,rangemode:'tozero'}}),cfg);
 }
}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tabs button').forEach(x=>x.classList.remove('on'));b.classList.add('on');drawFc(b.dataset.v)});
drawFc('daily');
// Daily series
const impX=[],impY=[];D.daily.imp.forEach((v,i)=>{if(v>=6){impX.push(D.daily.x[i]);impY.push(D.daily.y[i])}});
Plotly.newPlot('daily',[
 {x:D.daily.x,y:D.daily.y,name:'Daily total',line:{color:C.grey,width:0.8},hovertemplate:'%{y:,}'},
 {x:D.daily.x,y:D.daily.ma.map(v=>v<0?null:v),name:'28-day average',line:{color:C.blue,width:2.2},hovertemplate:'%{y:,}'},
 {x:impX,y:impY,name:'6+ imputed hours',mode:'markers',marker:{color:C.orange,size:7},hovertemplate:'%{y:,} (imputed)'}
],base({xaxis:{gridcolor:C.line,rangeslider:{visible:true,thickness:0.08}},yaxis:{title:'Crossings per day',gridcolor:C.line,rangemode:'tozero'}}),cfg);
// Backtest
Plotly.newPlot('bt',[
 {x:D.bt.x,y:D.bt.naive,name:'Seasonal naive',line:{color:C.orange,width:1.6},hovertemplate:'%{y:,}'},
 {x:D.bt.x,y:D.bt.ens,name:'Ensemble',line:{color:C.blue,width:2},hovertemplate:'%{y:,}'}
],base({yaxis:{title:'MAE (crossings/day)',gridcolor:C.line,rangemode:'tozero'}}),cfg);
// Table
const rows=D.summary.map((m,i)=>`<tr class="${m.model.startsWith('Ensemble')?'best':''}"><td>${m.model.replace('Seasonal naive (t-7)','Seasonal naive (baseline)')}${m.model.startsWith('Ensemble')?' ★':''}</td><td>${fmt(Math.round(m.MAE))}</td><td>${fmt(Math.round(m.RMSE))}</td><td>${m['MAPE_%'].toFixed(1)}%</td><td>${m['MAE vs naive'].toFixed(2)}</td></tr>`).join('');
document.getElementById('tbl').innerHTML=`<table><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>vs naive</th></tr>${rows}</table><p>★ submitted model (ties Ridge on MAE; best RMSE and MAPE, and more robust).</p>`;
// Month by year
const months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yc=[C.blue,C.orange,C.aqua,C.yellow];
Plotly.newPlot('my',Object.keys(D.my).map((y,i)=>({x:months,y:D.my[y],name:y,mode:'lines+markers',line:{color:yc[i%4],width:2},marker:{size:5},hovertemplate:'%{y:,}'})),
 base({yaxis:{title:'Crossings per day',gridcolor:C.line,rangemode:'tozero'}}),cfg);
// Hour profile
const hrs=[...Array(24).keys()];
Plotly.newPlot('prof',[
 {x:hrs,y:D.prof.wd,name:'Weekday',line:{color:C.blue,width:2},hovertemplate:'%{y:,}'},
 {x:hrs,y:D.prof.we,name:'Weekend',line:{color:C.orange,width:2},hovertemplate:'%{y:,}'}
],base({xaxis:{title:'Hour of day',gridcolor:C.line,dtick:3},yaxis:{title:'Crossings per hour',gridcolor:C.line,rangemode:'tozero'}}),cfg);
// Sidewalk share
Plotly.newPlot('side',[{x:D.side.x,y:D.side.y,name:'East share',line:{color:C.aqua,width:1.8},hovertemplate:'%{y:.1f}%'}],
 base({showlegend:false,yaxis:{title:'% of total',range:[0,100],gridcolor:C.line},
  shapes:[{type:'line',x0:'2025-07-01',x1:'2025-07-01',y0:0,y1:100,line:{color:C.grey,dash:'dash',width:1}}],
  annotations:[{x:'2025-07-01',y:20,text:'1 Jul 2025: ~37% → ~72% overnight',showarrow:false,xanchor:'left',xshift:6,font:{size:11,color:C.ink2}}]}),cfg);
</script></body></html>
"""

if __name__ == "__main__":
    build()
