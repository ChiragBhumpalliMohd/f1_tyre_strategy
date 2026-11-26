import React, { useState, useEffect, useRef } from 'react'
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine, CartesianGrid } from 'recharts'
import { Activity, AlertTriangle, ChevronDown, ChevronRight, Clock, Cpu, Flag, Gauge, Layers, MessageSquare, Send, TrendingUp, X, Target, Timer, Info, BarChart3, GitBranch } from 'lucide-react'

const API = '/api'
async function apiFetch(p){const r=await fetch(`${API}${p}`);if(!r.ok){const e=await r.json().catch(()=>({detail:r.statusText}));throw new Error(e.detail||`API ${r.status}`)}return r.json()}
async function apiPost(p,b){const r=await fetch(`${API}${p}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});if(!r.ok){const e=await r.json().catch(()=>({detail:r.statusText}));throw new Error(e.detail||`API ${r.status}`)}return r.json()}

const CC={'SOFT':'#FF3333','MEDIUM':'#FFD700','HARD':'#FFFFFF','INTERMEDIATE':'#39B54A','WET':'#0072DB','UNKNOWN':'#888'}
const RC={'LOW':'#22c55e','MEDIUM':'#f59e0b','HIGH':'#ef4444','VARIABLE':'#8b5cf6'}

const css=`
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{--bg0:#0a0e17;--bg2:#151d2e;--bg3:#1a2438;--bgi:#0d1321;--bdr:#1e2d45;--tx1:#f0f4f8;--tx2:#8898aa;--tx3:#556677;--red:#e10600;--rg:rgba(225,6,0,.15);--grn:#22c55e;--yel:#f59e0b;--blu:#3b82f6;--pur:#8b5cf6;--f1:'Plus Jakarta Sans',-apple-system,sans-serif;--fm:'JetBrains Mono','Fira Code',monospace}
body{background:var(--bg0);color:var(--tx1);font-family:var(--f1);line-height:1.5;-webkit-font-smoothing:antialiased}
.dash{max-width:1440px;margin:0 auto;padding:24px 32px}
.hdr{display:flex;align-items:center;justify-content:space-between;margin-bottom:32px;padding-bottom:20px;border-bottom:1px solid var(--bdr)}
.hdr-l{display:flex;align-items:center;gap:16px}
.logo{width:40px;height:40px;background:var(--red);border-radius:8px;display:flex;align-items:center;justify-content:center;font-family:var(--fm);font-weight:700;font-size:16px;color:#fff}
.hdr h1{font-size:22px;font-weight:700;letter-spacing:-.5px}
.badge{font-size:11px;font-family:var(--fm);background:var(--rg);color:var(--red);padding:4px 10px;border-radius:20px;font-weight:600;letter-spacing:.5px}
.mst{font-size:12px;font-family:var(--fm);color:var(--tx3);display:flex;align-items:center;gap:6px}
.mst .d{width:7px;height:7px;border-radius:50%}.mst .d.on{background:var(--grn)}.mst .d.off{background:var(--yel)}
.sels{display:flex;gap:16px;margin-bottom:28px;flex-wrap:wrap}
.sg{display:flex;flex-direction:column;gap:6px}
.sg label{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:1px;color:var(--tx3)}
.sw{position:relative}
.sw select{appearance:none;background:var(--bgi);border:1px solid var(--bdr);color:var(--tx1);font-family:var(--fm);font-size:13px;font-weight:500;padding:10px 36px 10px 14px;border-radius:8px;cursor:pointer;min-width:200px;transition:border-color .2s}
.sw select:focus{outline:none;border-color:var(--red);box-shadow:0 0 0 3px var(--rg)}
.sw::after{content:'▾';position:absolute;right:12px;top:50%;transform:translateY(-50%);color:var(--tx3);pointer-events:none;font-size:12px}
.dgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;margin-bottom:32px}
.dc{display:flex;align-items:center;gap:10px;background:var(--bg2);border:1px solid var(--bdr);border-radius:10px;padding:12px 14px;cursor:pointer;transition:all .2s;font-size:13px}
.dc:hover{background:var(--bg3);border-color:#2a3a55}.dc.act{border-color:var(--red);background:var(--rg)}
.dc .p{font-family:var(--fm);font-size:11px;font-weight:700;color:var(--tx3);min-width:22px}
.dc .n{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dc .t{font-size:11px;color:var(--tx3);margin-left:auto;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:70px}
.agrid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:28px}
@media(max-width:1024px){.agrid{grid-template-columns:1fr}}
.card{background:var(--bg2);border:1px solid var(--bdr);border-radius:12px;overflow:hidden}
.ch{display:flex;align-items:center;justify-content:space-between;padding:18px 22px;border-bottom:1px solid var(--bdr)}
.ch-l{display:flex;align-items:center;gap:10px}
.ch-l .ic{width:32px;height:32px;border-radius:8px;display:flex;align-items:center;justify-content:center}
.ch h2{font-size:15px;font-weight:700}.ch .sub{font-size:11px;color:var(--tx3);font-family:var(--fm)}
.cb{padding:22px}
.pr{display:flex;align-items:center;gap:12px;margin-bottom:14px}
.pr .lbl{font-family:var(--fm);font-size:13px;font-weight:600;min-width:60px}
.pr .bg{flex:1;height:28px;background:var(--bgi);border-radius:6px;overflow:hidden}
.pr .fill{height:100%;border-radius:6px;transition:width .6s ease;display:flex;align-items:center;padding-left:10px}
.pr .fill span{font-family:var(--fm);font-size:12px;font-weight:700;color:#fff;text-shadow:0 1px 2px rgba(0,0,0,.5)}
.pr .val{font-family:var(--fm);font-size:13px;font-weight:600;min-width:50px;text-align:right}
.pbadge{font-size:10px;font-family:var(--fm);background:var(--grn);color:#000;padding:2px 8px;border-radius:10px;font-weight:700;margin-left:8px}
.fr{display:flex;align-items:center;gap:8px;margin-bottom:8px}
.fr .fnm{font-size:11px;font-family:var(--fm);color:var(--tx2);min-width:140px}
.fr .fbg{flex:1;height:8px;background:var(--bgi);border-radius:4px;overflow:hidden}
.fr .ffill{height:100%;border-radius:4px;transition:width .4s ease}
.fr .fv{font-size:11px;font-family:var(--fm);color:var(--tx3);min-width:40px;text-align:right}
.utbl{width:100%;border-collapse:collapse;font-size:13px}
.utbl th{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.5px;color:var(--tx3);padding:8px 10px;text-align:left;border-bottom:1px solid var(--bdr)}
.utbl td{padding:10px;border-bottom:1px solid rgba(30,45,69,.4);font-family:var(--fm);font-size:12px}
.utbl tr:last-child td{border-bottom:none}
.via{color:var(--grn);font-weight:600}.nvia{color:var(--red);font-weight:600}
.dahd{color:var(--yel)}.dbhd{color:var(--blu)}
.slist{display:flex;flex-direction:column;gap:14px}
.si{background:var(--bgi);border:1px solid var(--bdr);border-radius:10px;overflow:hidden;transition:border-color .2s}
.si:hover{border-color:#2a3a55}.si.r1{border-left:3px solid var(--grn)}.si.r2{border-left:3px solid var(--blu)}.si.r3{border-left:3px solid var(--yel)}
.sh{display:flex;align-items:center;justify-content:space-between;padding:14px 18px;cursor:pointer}
.sh-l{display:flex;align-items:center;gap:12px}
.srk{font-family:var(--fm);font-size:12px;font-weight:700;color:var(--tx3);min-width:20px}
.snm{font-weight:600;font-size:14px}
.sst{font-family:var(--fm);font-size:11px;font-weight:600;padding:3px 8px;border-radius:6px;background:rgba(255,255,255,.06)}
.rb{font-size:10px;font-family:var(--fm);font-weight:700;padding:3px 10px;border-radius:10px;text-transform:uppercase;letter-spacing:.5px}
.sd{padding:0 18px 16px;font-size:13px;display:flex;flex-direction:column;gap:10px}
.sstrat{font-family:var(--fm);font-size:13px;font-weight:600;padding:10px 14px;background:rgba(255,255,255,.03);border-radius:6px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.cdot{width:10px;height:10px;border-radius:50%;display:inline-block;flex-shrink:0}
.smeta{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.mi{font-size:12px;color:var(--tx2);display:flex;align-items:center;gap:6px}
.mi .v{font-family:var(--fm);font-weight:600;color:var(--tx1)}
.snote{font-size:12px;color:var(--tx2);line-height:1.6;padding:10px 14px;background:rgba(255,255,255,.02);border-radius:6px;border-left:2px solid var(--bdr)}
.cbar{display:flex;gap:20px;flex-wrap:wrap;margin-bottom:20px;padding:14px 20px;background:var(--bg2);border:1px solid var(--bdr);border-radius:10px}
.cs{display:flex;flex-direction:column;gap:2px}
.cs .l{font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.8px;color:var(--tx3)}
.cs .v{font-size:14px;font-family:var(--fm);font-weight:600}
.stitle{font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:1.5px;color:var(--tx3);margin-bottom:16px;display:flex;align-items:center;gap:8px}
.stitle::after{content:'';flex:1;height:1px;background:var(--bdr)}
.mstats{display:flex;gap:16px;flex-wrap:wrap;margin-top:16px;padding-top:14px;border-top:1px solid var(--bdr)}
.sc{font-size:11px;font-family:var(--fm);color:var(--tx2);display:flex;align-items:center;gap:4px}
.sc .v{color:var(--tx1);font-weight:600}
.stint-bar{display:flex;width:100%;height:40px;border-radius:6px;overflow:hidden;margin-bottom:12px}
.stint-seg{display:flex;align-items:center;justify-content:center;font-family:var(--fm);font-size:11px;font-weight:700;transition:all .3s;position:relative;min-width:20px}
.stint-seg:hover{opacity:.85}
.lt-row{display:flex;align-items:center;gap:12px;margin-bottom:10px}
.lt-label{font-family:var(--fm);font-size:12px;min-width:80px;display:flex;align-items:center;gap:6px}
.lt-range{flex:1;height:24px;position:relative;background:var(--bgi);border-radius:4px;overflow:visible}
.lt-iqr{position:absolute;height:100%;border-radius:3px;opacity:.7}
.lt-median{position:absolute;width:2px;height:100%;background:#fff;top:0}
.lt-whisker{position:absolute;height:2px;top:50%;transform:translateY(-50%)}
.cpanel{position:fixed;bottom:20px;right:20px;width:400px;max-height:520px;background:var(--bg2);border:1px solid var(--bdr);border-radius:14px;box-shadow:0 12px 40px rgba(0,0,0,.5);display:flex;flex-direction:column;z-index:100;overflow:hidden}
.ctog{position:fixed;bottom:20px;right:20px;width:52px;height:52px;border-radius:50%;background:var(--red);border:none;cursor:pointer;display:flex;align-items:center;justify-content:center;color:#fff;z-index:100;box-shadow:0 4px 20px rgba(225,6,0,.4);transition:transform .2s}
.ctog:hover{transform:scale(1.08)}
.chdr{display:flex;align-items:center;justify-content:space-between;padding:14px 18px;border-bottom:1px solid var(--bdr)}
.chdr h3{font-size:14px;font-weight:700;display:flex;align-items:center;gap:8px}
.ccls{background:none;border:none;cursor:pointer;color:var(--tx3);display:flex;align-items:center}
.cmsgs{flex:1;overflow-y:auto;padding:14px 18px;display:flex;flex-direction:column;gap:12px;min-height:200px;max-height:340px}
.cmsg{max-width:85%;padding:10px 14px;border-radius:10px;font-size:13px;line-height:1.5}
.cmsg.u{align-self:flex-end;background:var(--red);color:#fff;border-bottom-right-radius:4px}
.cmsg.a{align-self:flex-start;background:var(--bgi);border:1px solid var(--bdr);border-bottom-left-radius:4px}
.cirow{display:flex;gap:8px;padding:12px 18px;border-top:1px solid var(--bdr)}
.cirow input{flex:1;background:var(--bgi);border:1px solid var(--bdr);color:var(--tx1);font-family:var(--f1);font-size:13px;padding:10px 14px;border-radius:8px;outline:none}
.cirow input:focus{border-color:var(--red)}
.csend{background:var(--red);border:none;border-radius:8px;width:40px;display:flex;align-items:center;justify-content:center;cursor:pointer;color:#fff;transition:opacity .2s}
.csend:disabled{opacity:.4;cursor:not-allowed}
.ld{display:flex;align-items:center;gap:10px;padding:24px;color:var(--tx3);font-size:13px;font-family:var(--fm)}
.sp{width:18px;height:18px;border:2px solid var(--bdr);border-top-color:var(--red);border-radius:50%;animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.errmsg{background:rgba(225,6,0,.08);border:1px solid rgba(225,6,0,.25);border-radius:8px;padding:14px 18px;margin:16px 0;font-size:13px;color:#ff6b6b;display:flex;align-items:center;gap:10px}
.empty{padding:48px 24px;text-align:center;color:var(--tx3);font-size:14px}
.empty .iw{width:56px;height:56px;border-radius:50%;background:rgba(225,6,0,.08);display:flex;align-items:center;justify-content:center;margin:0 auto 16px}
.expl-panel{margin-top:16px;padding:16px;background:var(--bgi);border:1px solid var(--bdr);border-radius:10px}
.expl-item{margin-bottom:14px;padding-bottom:14px;border-bottom:1px solid rgba(30,45,69,.4)}
.expl-item:last-child{border-bottom:none;margin-bottom:0;padding-bottom:0}
.expl-name{font-family:var(--fm);font-size:13px;font-weight:700;color:var(--tx1);margin-bottom:4px}
.expl-desc{font-size:12px;color:var(--tx2);margin-bottom:4px}
.expl-val{font-size:12px;font-family:var(--fm);color:var(--red);font-weight:600}
.expl-impl{font-size:12px;color:var(--grn);font-style:italic;margin-top:2px}
::-webkit-scrollbar{width:6px}::-webkit-scrollbar-track{background:transparent}::-webkit-scrollbar-thumb{background:var(--bdr);border-radius:3px}::-webkit-scrollbar-thumb:hover{background:#2a3a55}
`

function CDot({compound}){return <span className="cdot" style={{background:CC[compound]||'#888'}} title={compound}/>}
function Ld({text='Loading...'}){return <div className="ld"><div className="sp"/>{text}</div>}
function Er({message}){return <div className="errmsg"><AlertTriangle size={16}/>{message}</div>}

const FL={pit_loss:'Pit Loss',overtaking_index:'Overtaking Index',grid_position:'Grid Position',tyre_management:'Tyre Management',track_temp_mean:'Track Temp',total_laps:'Total Laps',soft_deg:'Soft Degradation',rainfall:'Rainfall',sc_probability:'SC Probability',pit_loss_ratio:'Pit Loss / Race Length',sc_count:'SC Deployments',qualifying_delta:'Qualifying Gap',avg_stint_length:'Avg Stint Length',median_race_pace:'Median Race Pace',deg_per_stop_cost:'Deg / Stop Cost',position_x_otx:'Position × OTX',deg_x_temp:'Deg × Temperature',circuit_type:'Circuit Type'}
const FD={pit_loss_time:'Average time lost per pit stop at this circuit (seconds). Computed as pit lap time minus clean lap median.',overtaking_index:'Average position changes per driver per race. Higher = easier to overtake on this track.',grid_position:"Driver's starting position on the grid (1 = pole).",tyre_mgmt_rating:'How well this driver preserves tyres vs the field (0 = worst, 1 = best).',track_temp:'Track surface temperature in Celsius. Affects tyre degradation rates.',race_laps:'Total number of laps in this race.',deg_rate_soft:'Soft tyre performance drop-off per lap (seconds). Higher = degrades faster.',deg_rate_medium:'Medium tyre degradation rate (seconds per lap).',deg_rate_hard:'Hard tyre degradation rate (seconds per lap).'}

function getImplication(name,val){
  if(name==='pit_loss_time') return val>22?'High pit loss favours fewer stops — each additional stop is expensive.':val<18?'Low pit loss makes multi-stop strategies viable.':'Moderate pit loss — both 1 and 2-stop strategies competitive.'
  if(name==='overtaking_index') return val>5?'Easy to overtake — track position less critical, aggressive strategies viable.':val<2?'Difficult to overtake — track position is king. Fewer stops preserve position.':'Moderate overtaking — strategy flexibility with position trade-offs.'
  if(name==='tyre_mgmt_rating') return val>0.7?'Strong tyre management allows longer stints and fewer stops.':val<0.3?'Poor tyre management may force additional pit stops.':'Average tyre management — standard stint lengths expected.'
  if(name==='deg_rate_soft') return val>0.1?'High soft degradation — short soft stints, consider starting on mediums.':val<0.05?'Low soft degradation — extended soft stints viable.':'Normal soft degradation.'
  if(name==='deg_rate_medium') return val>0.07?'High medium degradation — 2-stop strategies more likely.':'Medium compound performing well — good 1-stop candidate.'
  if(name==='deg_rate_hard') return val>0.05?'Hard compound degrading faster than usual — may not last a long stint.':'Hard compound stable — strong candidate for long final stint.'
  if(name==='grid_position') return val<=3?'Front row start — clean air advantage, 1-stop strategies favoured.':val<=10?'Midfield start — offset strategies can gain positions.':'Back of grid — aggressive strategies and alternate timings offer most to gain.'
  if(name==='track_temp') return val>40?'High track temp accelerates degradation across all compounds.':val<25?'Cool track — lower degradation, longer stints possible.':'Normal temperature range.'
  if(name==='race_laps') return val>60?'Long race — degradation accumulates, multi-stop strategies more competitive.':val<50?'Short race — 1-stop strongly favoured.':'Standard race length.'
  return ''
}

// ── Strategy Card ──
function StrategyCard({data,loading,error}){
  const[showExpl,setShowExpl]=useState(false)
  if(loading)return<div className="card"><Ld text="Running strategy classifier..."/></div>
  if(error)return<div className="card"><div className="cb"><Er message={error}/></div></div>
  if(!data)return null
  const{predicted_stops:ps,probabilities:pb,confidence:cf,confidence_label:cl,model:mdl,feature_importances:fi}=data
  const bars=[{l:'1-Stop',k:'1',c:'#22c55e'},{l:'2-Stop',k:'2',c:'#3b82f6'}]
  const mx=Math.max(...Object.values(fi||{}),0.01)
  return(
    <div className="card">
      <div className="ch"><div className="ch-l"><div className="ic" style={{background:'rgba(225,6,0,.12)',color:'var(--red)'}}><Cpu size={16}/></div><div><h2>Strategy Prediction</h2><div className="sub">{mdl||'XGBoost'} · Binary (1-Stop vs 2-Stop)</div></div></div>
        <div style={{textAlign:'right'}}><div style={{fontFamily:'var(--fm)',fontSize:24,fontWeight:700}}>{ps}-Stop</div><div style={{fontFamily:'var(--fm)',fontSize:11,color:'var(--tx3)'}}>{cl} — {(cf*100).toFixed(1)}%</div></div></div>
      <div className="cb">
        {bars.map(({l,k,c})=>{const p=pb?.[k]||0;const pred=String(ps)===k;return(
          <div className="pr" key={k}><div className="lbl">{l}{pred&&<span className="pbadge">PREDICTED</span>}</div><div className="bg"><div className="fill" style={{width:`${p*100}%`,background:c}}>{p>.08&&<span>{(p*100).toFixed(1)}%</span>}</div></div><div className="val">{(p*100).toFixed(1)}%</div></div>)})}
        <div style={{marginTop:20}}><div className="stitle">Feature Importance (XGBoost)</div>
          {Object.entries(fi||{}).sort(([,a],[,b])=>b-a).map(([n,i])=>(
            <div className="fr" key={n}><div className="fnm">{FL[n]||n}</div><div className="fbg"><div className="ffill" style={{width:`${(i/mx)*100}%`,background:'linear-gradient(90deg,var(--red),#ff4444)'}}/></div><div className="fv">{(i*100).toFixed(1)}%</div></div>))}
        </div>
      </div>
    </div>)
}


// ── Stint Visualiser ──
function StintCard({data,loading,error}){
  if(loading)return<div className="card"><Ld text="Loading stint data..."/></div>
  if(error)return<div className="card"><div className="cb"><Er message={error}/></div></div>
  if(!data||!data.stints?.length)return null
  const total=data.stints.reduce((s,st)=>s+st.length,0)
  return(
    <div className="card">
      <div className="ch"><div className="ch-l"><div className="ic" style={{background:'rgba(34,197,94,.12)',color:'var(--grn)'}}><BarChart3 size={16}/></div><div><h2>Tyre Stints</h2><div className="sub">Actual Race Stint Breakdown</div></div></div></div>
      <div className="cb">
        <div className="stint-bar">{data.stints.map((st,i)=>{const w=Math.max((st.length/total)*100,3);const bg=CC[st.compound]||'#888';const dark=st.compound==='HARD'||st.compound==='MEDIUM'
          return(<div key={i} className="stint-seg" style={{width:`${w}%`,background:bg,color:dark?'#111':'#fff'}} title={`${st.compound}: Laps ${st.start_lap}–${st.end_lap} (${st.length} laps)`}>
            {st.length>3?`${st.length}`:''}</div>)})}</div>
        <div style={{display:'flex',gap:16,flexWrap:'wrap',fontSize:11,fontFamily:'var(--fm)'}}>
          {data.stints.map((st,i)=>(<div key={i} style={{display:'flex',alignItems:'center',gap:6}}>
            <CDot compound={st.compound}/><span style={{color:'var(--tx2)'}}>{st.compound}: L{st.start_lap}–{st.end_lap} ({st.length} laps)</span></div>))}</div>
      </div>
    </div>)
}

// ── Lap Time Distribution ──
function LapTimeCard({data,loading,error}){
  if(loading)return<div className="card"><Ld text="Loading lap times..."/></div>
  if(error)return<div className="card"><div className="cb"><Er message={error}/></div></div>
  if(!data||!data.compounds?.length)return null
  const allMin=Math.min(...data.compounds.map(c=>c.min_seconds))
  const allMax=Math.max(...data.compounds.map(c=>c.max_seconds))
  const range=allMax-allMin||1
  const pct=v=>((v-allMin)/range)*100
  return(
    <div className="card">
      <div className="ch"><div className="ch-l"><div className="ic" style={{background:'rgba(245,158,11,.12)',color:'var(--yel)'}}><Clock size={16}/></div><div><h2>Lap Time Distribution</h2><div className="sub">Per-Compound Statistics</div></div></div></div>
      <div className="cb">
        {data.compounds.map(c=>(<div className="lt-row" key={c.compound}>
          <div className="lt-label"><CDot compound={c.compound}/><span>{c.compound}<br/><span style={{fontSize:10,color:'var(--tx3)'}}>{c.lap_count} laps</span></span></div>
          <div className="lt-range">
            <div className="lt-whisker" style={{left:`${pct(c.min_seconds)}%`,width:`${pct(c.max_seconds)-pct(c.min_seconds)}%`,background:CC[c.compound]||'#888',opacity:.25}}/>
            <div className="lt-iqr" style={{left:`${pct(c.q1_seconds)}%`,width:`${pct(c.q3_seconds)-pct(c.q1_seconds)}%`,background:CC[c.compound]||'#888'}}/>
            <div className="lt-median" style={{left:`${pct(c.median_seconds)}%`}}/>
          </div>
          <div style={{fontFamily:'var(--fm)',fontSize:11,minWidth:60,textAlign:'right',color:'var(--tx2)'}}>{c.median_seconds.toFixed(1)}s</div>
        </div>))}
        <div style={{display:'flex',justifyContent:'space-between',fontSize:10,fontFamily:'var(--fm)',color:'var(--tx3)',marginTop:8}}>
          <span>{allMin.toFixed(1)}s</span><span>Whisker=min/max · Box=IQR · Line=median</span><span>{allMax.toFixed(1)}s</span></div>
      </div>
    </div>)
}

// ── Position Tracker ──
function PositionCard({data,loading,error}){
  if(loading)return<div className="card"><Ld text="Loading position data..."/></div>
  if(error)return<div className="card"><div className="cb"><Er message={error}/></div></div>
  if(!data||!data.laps?.length)return null
  const pitLaps=data.laps.filter(l=>l.is_pit_lap).map(l=>l.lap)
  return(
    <div className="card">
      <div className="ch"><div className="ch-l"><div className="ic" style={{background:'rgba(139,92,246,.12)',color:'var(--pur)'}}><Activity size={16}/></div><div><h2>Position Tracker</h2><div className="sub">Race Position Over Laps</div></div></div></div>
      <div className="cb">
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={data.laps} margin={{top:5,right:20,bottom:5,left:10}}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(30,45,69,.6)"/>
            <XAxis dataKey="lap" tick={{fontSize:10,fill:'#556677',fontFamily:'JetBrains Mono'}} label={{value:'Lap',position:'insideBottom',offset:-2,fontSize:10,fill:'#556677'}}/>
            <YAxis domain={[1,20]} reversed tick={{fontSize:10,fill:'#556677',fontFamily:'JetBrains Mono'}} tickFormatter={v=>`P${v}`} label={{value:'Position',angle:-90,position:'insideLeft',fontSize:10,fill:'#556677'}}/>
            <Tooltip contentStyle={{background:'#151d2e',border:'1px solid #1e2d45',borderRadius:8,fontFamily:'JetBrains Mono',fontSize:12}} formatter={(v)=>[`P${v}`,'Position']} labelFormatter={l=>`Lap ${l}`}/>
            <Line type="monotone" dataKey="position" stroke="#e10600" strokeWidth={2} dot={false} activeDot={{r:4,fill:'#e10600'}}/>
            {pitLaps.map(l=>(<ReferenceLine key={l} x={l} stroke="#f59e0b" strokeDasharray="4 4" strokeWidth={1}/>))}
          </LineChart>
        </ResponsiveContainer>
        {pitLaps.length>0&&<div style={{fontSize:11,fontFamily:'var(--fm)',color:'var(--tx3)',marginTop:8}}>
          <span style={{color:'var(--yel)'}}>▪</span> Pit stops: {pitLaps.map(l=>`Lap ${l}`).join(', ')}</div>}
      </div>
    </div>)
}

// ── Strategy Briefing Card ──
function StrategyBriefingCard({data,loading,error}){
  if(loading)return<div className="card"><Ld text="Generating strategy briefing via Claude API..."/></div>
  if(error)return<div className="card"><div className="cb"><Er message={error}/></div></div>
  if(!data)return null
  const{driver:drv,driver_name:dn,team:tm,grid_position:gp,finish_position:fp,position_change:pc,race_laps:rl,
    circuit_dna:cd,driver_dna:dd,track_temp:tt,sc_laps:scl,actual_stints:ast,ml_prediction:mlp,briefing:brf}=data

  // Parse briefing sections from [HEADER] format and strip markdown
  const stripMd = (t) => t.replace(/\*\*(.+?)\*\*/g, '$1').replace(/^#{1,3}\s*/gm, '').replace(/^---+$/gm, '').replace(/^\*\s/gm, '- ').trim()
  const sections = []
  if(brf){
    const parts = brf.split(/\[([A-Z\s\/]+)\]\n?/)
    for(let i=1;i<parts.length;i+=2){
      if(parts[i]&&parts[i+1]) sections.push({title:parts[i].trim(),content:stripMd(parts[i+1])})
    }
    if(!sections.length && brf.trim()) sections.push({title:'STRATEGY BRIEFING',content:stripMd(brf)})
  }

  const sectionColors={'SUGGESTED OPTIMAL STRATEGY':'var(--grn)','ALTERNATIVE STRATEGIES':'var(--blu)',
    'ACTUAL STRATEGY USED':'var(--tx1)','STRATEGY DELTA':'var(--red)','SCENARIO ADAPTATIONS':'var(--yel)'}
  const sectionIcons={'SUGGESTED OPTIMAL STRATEGY':'🎯','ALTERNATIVE STRATEGIES':'🔀',
    'ACTUAL STRATEGY USED':'📊','STRATEGY DELTA':'⚡','SCENARIO ADAPTATIONS':'⚠️'}

  const totalStints=ast?.length||0
  const actualStops=Math.max(0,totalStints-1)

  return(
    <div className="card">
      <div className="ch"><div className="ch-l"><div className="ic" style={{background:'rgba(139,92,246,.12)',color:'var(--pur)'}}><Layers size={16}/></div><div><h2>Strategy Intelligence Briefing</h2>
        <div className="sub">{dn||drv} — {tm} — P{gp} → P{fp||'?'} {pc?`(${pc})`:''} — {rl} Laps</div></div></div>
        <div style={{fontFamily:'var(--fm)',fontSize:11,color:'var(--tx3)',textAlign:'right'}}>{actualStops} stop{actualStops!==1?'s':''} actual</div></div>
      <div className="cb">
        {/* Circuit DNA bar */}
        {cd&&<div className="cbar">
          <div className="cs"><span className="l">Pit Loss</span><span className="v">{cd.pitLoss}s</span></div>
          <div className="cs"><span className="l">Overtaking</span><span className="v">{cd.otIndex}/10</span></div>
          <div className="cs"><span className="l">SC Prob</span><span className="v">{(cd.scProb*100).toFixed(0)}%</span></div>
          <div className="cs"><span className="l">Soft Deg</span><span className="v">{cd.softDeg}/5</span></div>
          <div className="cs"><span className="l">Soft Stint</span><span className="v">~{cd.softStint}L</span></div>
          <div className="cs"><span className="l">Med Stint</span><span className="v">~{cd.medStint}L</span></div>
          <div className="cs"><span className="l">Hard Stint</span><span className="v">~{cd.hardStint}L</span></div>
          {tt&&<div className="cs"><span className="l">Track Temp</span><span className="v">{tt.min}–{tt.max}°C</span></div>}
        </div>}

        {/* Driver DNA */}
        {dd&&<div style={{display:'flex',gap:16,marginBottom:16,fontSize:11,fontFamily:'var(--fm)'}}>
          <span style={{color:'var(--tx3)'}}>DRIVER DNA:</span>
          <span>Tyre Mgmt <strong style={{color:'var(--tx1)'}}>{dd.tyreMgmt}</strong>/10</span>
          <span>Race Pace <strong style={{color:'var(--tx1)'}}>{dd.racePace}</strong>/10</span>
          <span>Consistency <strong style={{color:'var(--tx1)'}}>{dd.consistency}</strong>/10</span>
          <span>Wet <strong style={{color:'var(--tx1)'}}>{dd.wetPerf}</strong>/10</span>
        </div>}

        {/* Actual stints bar */}
        {ast&&ast.length>0&&<div style={{marginBottom:16}}>
          <div style={{fontSize:11,fontFamily:'var(--fm)',color:'var(--tx3)',marginBottom:6}}>ACTUAL STINTS</div>
          <div className="stint-bar">{ast.map((st,i)=>{
            const total=ast.reduce((s,x)=>s+x.length,0)
            const w=Math.max((st.length/total)*100,3)
            const bg=CC[st.compound]||'#888'
            const dark=st.compound==='HARD'||st.compound==='MEDIUM'
            return(<div key={i} className="stint-seg" style={{width:`${w}%`,background:bg,color:dark?'#111':'#fff'}}
              title={`${st.compound}: L${st.start_lap}-${st.end_lap} (${st.length}L)${st.median_pace?', pace '+st.median_pace+'s':''}`}>
              {st.length>3?st.length:''}</div>)})}</div>
          <div style={{display:'flex',gap:12,fontSize:10,fontFamily:'var(--fm)',color:'var(--tx3)',marginTop:4}}>
            {ast.map((st,i)=>(<span key={i}><CDot compound={st.compound}/> {st.compound} L{st.start_lap}-{st.end_lap} ({st.length}L){st.median_pace?` ${st.median_pace}s`:''}</span>))}
          </div>
        </div>}

        {/* SC laps */}
        {scl&&scl.length>0&&<div style={{fontSize:11,fontFamily:'var(--fm)',color:'var(--yel)',marginBottom:16}}>
          ⚠ Safety Car laps: {scl.join(', ')}</div>}

        {/* ML prediction */}
        {mlp&&<div style={{fontSize:12,fontFamily:'var(--fm)',color:'var(--tx2)',marginBottom:20,padding:'10px 14px',background:'rgba(225,6,0,.04)',borderRadius:6,border:'1px solid rgba(225,6,0,.1)'}}>
          <Cpu size={12} style={{verticalAlign:'middle',marginRight:6,color:'var(--red)'}}/> ML model predicts <strong>{mlp.predicted_stops}-stop</strong> ({mlp.confidence_label}, {(mlp.confidence*100).toFixed(1)}%)</div>}

        {/* Strategy briefing sections */}
        {sections.map((sec,i)=>{
          const color=sectionColors[sec.title]||'var(--tx2)'
          const icon=sectionIcons[sec.title]||'📋'
          return(<div key={i} style={{marginBottom:24}}>
            <div className="stitle" style={{color}}>{icon} {sec.title}</div>
            <div style={{fontSize:13,color:'var(--tx2)',lineHeight:1.8,whiteSpace:'pre-wrap'}}>{sec.content}</div>
          </div>)
        })}

        {/* Circuit strategist note */}
        {cd?.notes&&<div style={{fontSize:11,color:'var(--tx3)',padding:'10px 14px',background:'rgba(255,255,255,.02)',borderRadius:6,borderLeft:'2px solid var(--bdr)',marginTop:8}}>
          <strong>Circuit note:</strong> {cd.notes}</div>}
      </div>
    </div>)
}

// ── Chat Panel ──
function Chat({ctx}){
  const[open,setOpen]=useState(false)
  const[msgs,setMsgs]=useState([{role:'a',content:"I'm your F1 strategy analyst. Ask anything about the current analysis."}])
  const[input,setInput]=useState('')
  const[busy,setBusy]=useState(false)
  const end=useRef(null)
  useEffect(()=>{end.current?.scrollIntoView({behavior:'smooth'})},[msgs])
  const send=async()=>{if(!input.trim()||busy)return;const t=input.trim();setInput('');setMsgs(p=>[...p,{role:'u',content:t}]);setBusy(true)
    try{const d=await apiPost('/chat',{message:t,context:ctx});setMsgs(p=>[...p,{role:'a',content:d.reply}])}catch(e){console.error('Chat:',e);setMsgs(p=>[...p,{role:'a',content:`Error: ${e.message}`}])}finally{setBusy(false)}}
  if(!open)return<button className="ctog" onClick={()=>setOpen(true)} title="Strategy Chat"><MessageSquare size={22}/></button>
  return(<div className="cpanel"><div className="chdr"><h3><MessageSquare size={16}/> Strategy Analyst</h3><button className="ccls" onClick={()=>setOpen(false)}><X size={18}/></button></div>
    <div className="cmsgs">{msgs.map((m,i)=><div key={i} className={`cmsg ${m.role}`}>{m.content}</div>)}{busy&&<div className="ld"><div className="sp"/>Analysing...</div>}<div ref={end}/></div>
    <div className="cirow"><input value={input} onChange={e=>setInput(e.target.value)} onKeyDown={e=>e.key==='Enter'&&send()} placeholder="Ask about the strategy..."/>
      <button className="csend" onClick={send} disabled={!input.trim()||busy}><Send size={16}/></button></div></div>)
}

// ══════════════════════════════════════════════════════════════════════════════
// MAIN APP
// ══════════════════════════════════════════════════════════════════════════════

export default function App(){
  const[year,setYear]=useState(2024)
  const[round,setRound]=useState(null)
  const[driver,setDriver]=useState(null)
  const[races,setRaces]=useState([])
  const[drivers,setDrivers]=useState([])
  const[modelSt,setModelSt]=useState(null)

  // Per-driver caches
  const[stC,setStC]=useState({})
  const[scC,setScC]=useState({})
  const[stintC,setStintC]=useState({})
  const[lapC,setLapC]=useState({})
  const[posC,setPosC]=useState({})

  // Loading/error states
  const[ldR,setLdR]=useState(false)
  const[ldD,setLdD]=useState(false)
  const[ldSt,setLdSt]=useState(false)
  const[ldSc,setLdSc]=useState(false)
  const[ldStint,setLdStint]=useState(false)
  const[ldLap,setLdLap]=useState(false)
  const[ldPos,setLdPos]=useState(false)
  const[erR,setErR]=useState(null)
  const[erD,setErD]=useState(null)
  const[erSt,setErSt]=useState(null)
  const[erSc,setErSc]=useState(null)
  const[erStint,setErStint]=useState(null)
  const[erLap,setErLap]=useState(null)
  const[erPos,setErPos]=useState(null)

  const seasons=[2025,2024,2023,2022,2021,2020,2019,2018]
  const resetCaches=()=>{setStC({});setScC({});setStintC({});setLapC({});setPosC({})}

  useEffect(()=>{if(!year)return;setLdR(true);setErR(null);setRaces([]);setRound(null);setDriver(null);setDrivers([]);resetCaches()
    apiFetch(`/races/${year}`).then(d=>{setRaces(d.races||[]);setLdR(false)}).catch(e=>{console.error('Races:',e);setErR(e.message);setLdR(false)})},[year])

  useEffect(()=>{if(!year||!round)return;setLdD(true);setErD(null);setDrivers([]);setDriver(null);resetCaches()
    apiFetch(`/drivers/${year}/${round}`).then(d=>{setDrivers(d.drivers||[]);setLdD(false)}).catch(e=>{console.error('Drivers:',e);setErD(e.message);setLdD(false)})},[year,round])

  useEffect(()=>{if(!year||!round||!driver)return;const c=driver
    if(!stC[c]){setLdSt(true);setErSt(null);apiFetch(`/strategy/predict/${year}/${round}/${c}`).then(d=>{setStC(p=>({...p,[c]:d}));setLdSt(false)}).catch(e=>{console.error(`Strat[${c}]:`,e);setErSt(e.message);setLdSt(false)})}
    if(!scC[c]){setLdSc(true);setErSc(null);apiFetch(`/scenario/plan/${year}/${round}/${c}`).then(d=>{setScC(p=>({...p,[c]:d}));setLdSc(false)}).catch(e=>{console.error(`Sc[${c}]:`,e);setErSc(e.message);setLdSc(false)})}
    if(!stintC[c]){setLdStint(true);setErStint(null);apiFetch(`/stints/${year}/${round}/${c}`).then(d=>{setStintC(p=>({...p,[c]:d}));setLdStint(false)}).catch(e=>{console.error(`Stint[${c}]:`,e);setErStint(e.message);setLdStint(false)})}
    if(!lapC[c]){setLdLap(true);setErLap(null);apiFetch(`/laptimes/${year}/${round}/${c}`).then(d=>{setLapC(p=>({...p,[c]:d}));setLdLap(false)}).catch(e=>{console.error(`Lap[${c}]:`,e);setErLap(e.message);setLdLap(false)})}
    if(!posC[c]){setLdPos(true);setErPos(null);apiFetch(`/positions/${year}/${round}/${c}`).then(d=>{setPosC(p=>({...p,[c]:d}));setLdPos(false)}).catch(e=>{console.error(`Pos[${c}]:`,e);setErPos(e.message);setLdPos(false)})}
  },[year,round,driver])

  useEffect(()=>{apiFetch('/model/status').then(setModelSt).catch(e=>console.error('Model:',e))},[])

  const stD=driver?stC[driver]:null, scD=driver?scC[driver]:null
  const stintD=driver?stintC[driver]:null, lapD=driver?lapC[driver]:null, posD=driver?posC[driver]:null

  const ctx={year,round,driver,race:races.find(r=>r.round===round)?.name,strategy:stD}
  const rObj=races.find(r=>r.round===round)

  return(<>
    <style>{css}</style>
    <div className="dash">
      <div className="hdr"><div className="hdr-l"><div className="logo">F1</div><div><h1>Strategy Analysis Dashboard</h1><span className="badge">DISSERTATION v3.0</span></div></div>
        <div className="mst"><span className={`d ${modelSt?.is_trained?'on':'off'}`}/>XGBoost: {modelSt?.is_trained?'Trained':'Not Trained'}{modelSt?.training_stats?.cv_accuracy_mean&&<span> · {(modelSt.training_stats.cv_accuracy_mean*100).toFixed(1)}% CV</span>}</div></div>

      <div className="sels">
        <div className="sg"><label>Season</label><div className="sw"><select value={year} onChange={e=>setYear(Number(e.target.value))}>{seasons.map(y=><option key={y} value={y}>{y}</option>)}</select></div></div>
        <div className="sg"><label>Race</label><div className="sw"><select value={round||''} onChange={e=>setRound(Number(e.target.value))} disabled={!races.length}><option value="">{ldR?'Loading races...':'Select race'}</option>{races.map(r=><option key={r.round} value={r.round}>R{r.round} — {r.name}</option>)}</select></div></div>
      </div>

      {erR&&<Er message={erR}/>}

      {round&&<><div className="stitle"><Flag size={14}/>{rObj?`${rObj.name} — ${rObj.country}`:'Select Driver'}</div>
        {ldD&&<Ld text="Loading drivers..."/>}{erD&&<Er message={erD}/>}
        <div className="dgrid">{drivers.map(d=>(<div key={d.code} className={`dc ${driver===d.code?'act':''}`} onClick={()=>setDriver(d.code)}>
          <span className="p">P{d.grid_position||'–'}</span><span className="n">{d.code}</span><span className="t">{d.team}</span></div>))}</div></>}

      {driver&&<>
        <div className="stitle"><Activity size={14}/>Analysis — {driver}</div>
        <div className="agrid">
          <StrategyCard data={stD} loading={ldSt&&!stD} error={!stD?erSt:null}/>
        </div>
        <div className="agrid">
          <StintCard data={stintD} loading={ldStint&&!stintD} error={!stintD?erStint:null}/>
          <LapTimeCard data={lapD} loading={ldLap&&!lapD} error={!lapD?erLap:null}/>
        </div>
        <div style={{marginBottom:28}}>
          <PositionCard data={posD} loading={ldPos&&!posD} error={!posD?erPos:null}/>
        </div>
        <div style={{marginBottom:28}}>
          <div className="stitle"><Layers size={14}/>Strategy Intelligence — {driver}</div>
          <StrategyBriefingCard data={scD} loading={ldSc&&!scD} error={!scD?erSc:null}/>
        </div>
      </>}

      {!driver&&round&&!ldD&&drivers.length>0&&<div className="empty"><div className="iw"><Gauge size={24} color="var(--red)"/></div><p>Select a driver to begin analysis</p><p style={{fontSize:12,color:'var(--tx3)',marginTop:6}}>Strategy prediction, stint breakdown, lap times, position tracker, and strategy briefing will load.</p></div>}
      {!round&&!ldR&&<div className="empty"><div className="iw"><Flag size={24} color="var(--red)"/></div><p>Select a season and race to begin</p><p style={{fontSize:12,color:'var(--tx3)',marginTop:6}}>Data sourced from FastF1 — 2018 to 2024 seasons available.</p></div>}
    </div>
    <Chat ctx={ctx}/>
  </>)
}
