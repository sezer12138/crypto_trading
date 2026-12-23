#!/usr/bin/env python3
"""Serve the read-only local dashboard for the 13-factor OKX demo executor."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env", override=False)

from factor_live.okx_demo_client import client_from_env  # noqa: E402
from factor_live.okx_demo_dashboard import (  # noqa: E402
    SHADOW_DIR,
    STATE_DIR,
    build_snapshot,
    load_equity_history,
)

HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>13-Factor OKX Demo Monitor</title>
<style>
:root{--bg:#0b1220;--card:#111c2e;--line:#233149;--muted:#8fa3bd;--text:#e6eef9;--green:#38d39f;--red:#ff6b7a;--amber:#ffc857;--blue:#66b3ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,BlinkMacSystemFont,"PingFang SC","Segoe UI",sans-serif}
header{padding:18px 26px;border-bottom:1px solid var(--line);display:flex;gap:18px;align-items:center;justify-content:space-between}.wrap{max-width:1600px;margin:auto;padding:20px 26px 60px}
h1{font-size:22px;margin:0}.muted{color:var(--muted);font-size:12px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}.label{color:var(--muted);font-size:12px}.value{font-size:22px;font-weight:650;margin-top:4px}.good{color:var(--green)}.bad{color:var(--red)}.warn{color:var(--amber)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;margin-top:14px;overflow:hidden}.panel h2{font-size:15px;margin:0;padding:12px 16px;border-bottom:1px solid var(--line)}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{padding:8px 10px;border-bottom:1px solid rgba(255,255,255,.06);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:500;background:#0e192b}
.scroll{max-height:430px;overflow:auto}
.pill{display:inline-block;padding:3px 9px;border-radius:999px;background:#15283f;margin-left:8px;color:var(--muted)}.right{display:flex;align-items:center;gap:14px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}.dot.green{background:var(--green)}.dot.red{background:var(--red)}
button{background:#193653;color:white;border:1px solid #2a5277;border-radius:7px;padding:7px 12px;cursor:pointer}button:hover{background:#21486c}
.alert{padding:9px 14px;border:1px solid #80552a;background:#332411;border-radius:8px;margin-top:12px;color:#ffd89a}.hidden{display:none}
.footer{color:var(--muted);font-size:12px;margin-top:18px}
@media(max-width:800px){.cards{grid-template-columns:repeat(2,1fr)}}
</style></head><body>
<header><div><h1>13-Factor OKX Demo Monitor</h1><div class="muted">OKX Demo Trading · Spot + USDT SWAP · read-only · auto refresh <span id="countdown"></span></div></div>
<div class="right"><span id="livepill" class="pill">connecting…</span><button onclick="refresh()">Refresh</button></div></header>
<div class="wrap">
<div id="alert" class="alert hidden"></div>
<div class="cards" id="cards"></div>
<div class="panel"><h2>PnL since launch (USD) <span class="muted" id="pnlmeta"></span></h2><div style="padding:10px 16px 0"><svg id="pnlChart" viewBox="0 0 800 190" style="width:100%;height:210px;display:block"></svg></div></div>
<div class="panel"><h2>USDT SWAP Positions vs Target</h2><div class="scroll"><table id="positions"></table></div></div>
<div class="panel"><h2>Spot Carry Leg <span class="muted" id="spoteq"></span></h2><div class="scroll"><table id="spot"></table></div></div>
<div class="panel"><h2>Last Plan <span class="muted" id="planmeta"></span></h2><div class="scroll"><table id="plan"></table></div></div>
<div class="panel"><h2>Skipped Targets</h2><div class="scroll"><table id="skipped"></table></div></div>
<div class="panel"><h2>Symbol Substitutions <span class="muted" id="submeta"></span></h2><div class="scroll"><table id="substitutions"></table></div></div>
<div class="panel"><h2>Recent Orders</h2><div class="scroll"><table id="orders"></table></div></div>
<div class="footer">This dashboard is local and read-only. It never displays API keys and never submits orders.<span id="generated"></span></div>
</div>
<script>
const REFRESH_MS = __REFRESH_MS__;
let left = REFRESH_MS/1000, busy=false;
const $ = id => document.getElementById(id);
const n = (x,d=2) => (x===null||x===undefined||Number.isNaN(Number(x))) ? '—' : Number(x).toLocaleString(undefined,{maximumFractionDigits:d,minimumFractionDigits:d});
const pct = (x,d=2) => (x===null||x===undefined||Number.isNaN(Number(x))) ? '—' : (Number(x)*100).toLocaleString(undefined,{maximumFractionDigits:d,minimumFractionDigits:d})+'%';
const esc = s => String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const cls = v => v>0?'good':(v<0?'bad':'');
function table(id, head, rows){
 const body = Array.isArray(rows) ? rows.join('') : String(rows || '');
 $(id).innerHTML='<thead><tr>'+head.map(h=>`<th>${h}</th>`).join('')+'</tr></thead><tbody>'+body+'</tbody>';
}
function cards(d){
 const a=d.account||{}, t=d.targets||{}, p=d.pnl||{}, lp=d.last_plan||{}, sh=d.shadow||{};
 const pnlStr = (p.since_launch_pnl_usd===null||p.since_launch_pnl_usd===undefined) ? '—' : (p.since_launch_pnl_usd>=0?'+':'')+'$'+n(p.since_launch_pnl_usd)+' ('+pct(p.since_launch_pnl_pct)+')';
 const vals=[
  ['Total equity (USD)', '$'+n(a.equity), ''],
  ['PnL since baseline', pnlStr, cls(p.since_launch_pnl_usd)],
  ['Unrealized PnL', (a.unrealized_pnl>=0?'+':'')+'$'+n(a.unrealized_pnl), cls(a.unrealized_pnl)],
  ['USDT available', '$'+n(a.usdt_available), ''],
  ['SWAP gross weight (actual / target)', n(a.swap_gross_weight,3)+' / '+n(t.futures_gross_weight,3), ''],
  ['SWAP net weight (actual / target)', n(a.swap_net_weight,3)+' / '+n(t.futures_net_weight,3), ''],
  ['Spot carry value', '$'+n(a.spot_leg_value), ''],
  ['Initial margin / equity', pct(a.margin_utilization), (a.margin_utilization||0)>.6?'warn':''],
  ['Open orders (swap / spot)', (a.open_swap_orders??'—')+' / '+(a.open_spot_orders??'—'), (a.open_orders||0)>0?'warn':''],
  ['Last plan orders (swap / spot)', (lp.n_orders??'—')+' / '+(lp.n_spot_orders??'—'), ''],
  ['Skipped (demo unavailable)', t.n_unavailable??'—', (t.n_unavailable||0)>0?'warn':''],
  ['Account / position mode', (a.account_mode||'—')+' / '+(a.position_mode||'—'), a.position_mode!=='net_mode'?'warn':''],
  ['Next target date', sh.next_target_date||'—', ''],
  ['Last plan generated', (lp.generated_at||'—').slice(0,19).replace('T',' '), '']
 ];
 $('cards').innerHTML=vals.map(v=>`<div class="card"><div class="label">${esc(v[0])}</div><div class="value ${v[2]}">${esc(v[1])}</div></div>`).join('');
}
function drawPnl(rows){
 const svg=$('pnlChart'); if(!rows || rows.length<2){svg.innerHTML='<text x="20" y="100" fill="#8fa3bd">Collecting baseline + equity points…</text>';return;}
 const vals=rows.map(r=>Number(r.pnl_usd)); let mn=Math.min(0,...vals), mx=Math.max(0,...vals); const pad=Math.max((mx-mn)*0.12,0.5); mn-=pad; mx+=pad;
 const W=800,H=190,L=56,R=12,T=12,B=26; const yy=v=>T+(mx-v)/(mx-mn)*(H-T-B); const pts=rows.map((r,i)=>`${(L+(W-L-R)*i/Math.max(1,rows.length-1)).toFixed(1)},${yy(Number(r.pnl_usd)).toFixed(1)}`).join(' ');
 const zero=yy(0); const first=esc(String(rows[0].timestamp||'').slice(0,16)), last=esc(String(rows[rows.length-1].timestamp||'').slice(0,16));
 svg.innerHTML=`<line x1="${L}" y1="${zero}" x2="${W-R}" y2="${zero}" stroke="#3a4d66" stroke-dasharray="4 4"/><polyline points="${pts}" fill="none" stroke="#66b3ff" stroke-width="2.2" vector-effect="non-scaling-stroke"/><text x="4" y="${yy(mx)+4}" fill="#8fa3bd" font-size="10">${mx.toFixed(2)}</text><text x="4" y="${yy(mn)}" fill="#8fa3bd" font-size="10">${mn.toFixed(2)}</text><text x="${L}" y="${H-6}" fill="#8fa3bd" font-size="10">${first}</text><text x="${W-R}" y="${H-6}" fill="#8fa3bd" font-size="10" text-anchor="end">${last}</text>`;
}
function render(d){
 cards(d);
 const pos=d.positions||[];
 table('positions',['Symbol','Contracts','Mark','Notional','Actual W','Target W','Gap (bp)','uPnL','Lev','Status'],pos.map(p=>`<tr><td>${esc(p.symbol)}</td><td>${n(p.contracts,2)}</td><td>${n(p.mark_price,4)}</td><td>${n(p.notional)}</td><td>${pct(p.actual_weight)}</td><td>${pct(p.target_weight)}</td><td class="${cls(p.weight_gap)}">${n(p.weight_gap*10000,1)}</td><td class="${cls(p.unrealized_pnl)}">${n(p.unrealized_pnl)}</td><td>${n(p.leverage,0)}</td><td>${p.status==='ok'?'':esc(p.status)}</td></tr>`).join(''));
 const sp=d.spot||{};
 if($('spoteq')) $('spoteq').textContent=' · spot leg value $' + n(sp.gross_value) + ' · USDT free $' + n(sp.usdt_free);
 table('spot',['Symbol','Qty','Available','Price','Value','Target W','Target Qty','Qty gap'],(sp.rows||[]).map(r=>`<tr><td>${esc(r.symbol)}</td><td>${n(r.qty,6)}</td><td>${n(r.available,6)}</td><td>${n(r.price,2)}</td><td>${n(r.value)}</td><td>${pct(r.target_weight)}</td><td>${n(r.target_qty,6)}</td><td>${n(r.qty_gap,6)}</td></tr>`).join(''));
 const lp=d.last_plan||{};
 if($('planmeta')) $('planmeta').textContent=' · generated ' + (lp.generated_at||'—') + ' · target ' + (lp.shadow_target_date||'—') + ' · skipped ' + ((lp.skipped||[]).length);
 table('plan',['Venue','Symbol','Side','Qty','Unit','Notional'],(lp.orders||[]).map(o=>`<tr><td>${esc(o.venue)}</td><td>${esc(o.symbol)}</td><td>${esc(o.side)}</td><td>${n(o.quantity,6)}</td><td>${esc(o.unit)}</td><td>${n(o.order_notional)}</td></tr>`).join(''));
 table('skipped',['Symbol','Target W','Reason'],(lp.skipped||[]).map(s=>`<tr><td>${esc(s.symbol)}</td><td>${pct(s.target_weight)}</td><td>${esc(s.reason)}</td></tr>`).join(''));
 const subs=lp.substitutions||[];
 if($('submeta')) $('submeta').textContent=subs.length?' · '+subs.length+' missing p_top30 slots filled from same-side next-ranked candidates':'';
 table('substitutions',['Missing','Substitute','Side','Weight','Rank','Ranking date'],subs.map(s=>`<tr><td>${esc(s.missing_symbol)}</td><td>${esc(s.substitute_symbol)}</td><td>${esc(s.side)}</td><td>${pct(s.weight)}</td><td>${n(s.rank,0)}</td><td>${esc(s.ranking_date)}</td></tr>`).join(''));
 table('orders',['Time','Venue','Symbol','Side','Qty','Unit','Status','Order ID'],(d.recent_orders||[]).slice().reverse().map(o=>`<tr><td>${esc(o.ts)}</td><td>${esc(o.venue||'')}</td><td>${esc(o.symbol)}</td><td>${esc(o.side)}</td><td>${n(o.quantity,6)}</td><td>${esc(o.unit||'')}</td><td>${esc(o.status)}</td><td>${esc(o.order_id)}</td></tr>`).join(''));
 if(d.pnl) $('pnlmeta').textContent=' · baseline ' + n(d.pnl.baseline_total_equity) + ' USD · ' + (d.pnl.baseline_launched_at||'');
 const a=d.account||{}, t=d.targets||{};
 let al=[];
 if(!lp.generated_at) al.push('No OKX demo plan found yet — run scripts/run_factor_okx_demo.py --check.');
 if((t.n_unavailable||0)>0) al.push('Targets unavailable in OKX demo (left as cash): ' + (t.unavailable||[]).join(', '));
 if((a.open_orders||0)>0) al.push('Open orders exist on the OKX demo account.');
 if((d.recent_orders||[]).length===0) al.push('No OKX demo orders recorded yet. Run --once --execute after reviewing the plan.');
 if(a.position_mode && a.position_mode!=='net_mode') al.push('Position mode is not net_mode; the executor will refuse to trade.');
 $('alert').classList.toggle('hidden',!al.length); $('alert').textContent=al.join(' ');
 $('livepill').innerHTML='<span class="dot green"></span>live';
 if($('generated')) $('generated').textContent=' · snapshot '+ (d.generated_at||'');
}
async function refresh(){ if(busy)return; busy=true; try { const r=await fetch('/api/snapshot?ts='+Date.now(),{cache:'no-store'}); const d=await r.json(); if(d.error) throw new Error(d.error); const er=await fetch('/api/equity?ts='+Date.now(),{cache:'no-store'}); const e=await er.json(); render(d); drawPnl(e.rows||[]); left=REFRESH_MS/1000; } catch(e){ $('alert').classList.remove('hidden'); $('alert').textContent='Dashboard fetch error: '+e; $('livepill').textContent='data error'; } finally{busy=false;} }
setInterval(()=>{left--; $('countdown').textContent='in '+Math.max(0,left)+'s'; if(left<=0) refresh();},1000);
refresh();
</script></body></html>"""


class SnapshotCache:
    """Cache one live OKX demo snapshot for the configured refresh interval."""

    def __init__(
        self,
        client,
        refresh_seconds: int,
        state_dir: Path,
        shadow_dir: Path,
    ):
        self.client = client
        self.refresh_seconds = max(1, refresh_seconds)
        self.state_dir = state_dir
        self.shadow_dir = shadow_dir
        self._lock = threading.Lock()
        self._at = 0.0
        self._value = None

    def get(self) -> dict:
        with self._lock:
            if self._value is not None and time.time() - self._at < self.refresh_seconds:
                return self._value
            try:
                self._value = build_snapshot(
                    self.client, state_dir=self.state_dir, shadow_dir=self.shadow_dir
                )
            except Exception as exc:
                self._value = {"error": f"{type(exc).__name__}: {exc}"}
            self._at = time.time()
            return self._value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--refresh", type=int, default=10)
    parser.add_argument("--state-dir", type=Path, default=STATE_DIR)
    parser.add_argument("--shadow-dir", type=Path, default=SHADOW_DIR)
    args = parser.parse_args()

    try:
        client = client_from_env()
    except ValueError as exc:
        raise SystemExit(f"{exc}; put OKX_DEMO_* credentials in the project .env") from exc

    cache = SnapshotCache(client, args.refresh, args.state_dir, args.shadow_dir)
    html = HTML.replace("__REFRESH_MS__", str(max(1, args.refresh) * 1000))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.startswith("/api/snapshot"):
                payload = json.dumps(cache.get(), default=str).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
            elif self.path.startswith("/api/equity"):
                payload = json.dumps(
                    {"rows": load_equity_history(args.state_dir)}, default=str
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
            elif self.path in ("/", "/index.html"):
                payload = html.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
            elif self.path == "/api/health":
                payload = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
            else:
                self.send_error(404, "Not found")
                return
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"OKX demo dashboard: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
