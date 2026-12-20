#!/usr/bin/env python3
"""Serve the read-only local dashboard for the 13-factor Binance testnet runner."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
load_dotenv(PROJECT_ROOT / ".env", override=False)

from factor_live.dashboard import build_snapshot, load_equity_history, load_managed_equity_history  # noqa: E402
from hf.live.binance_futures import BinanceFuturesClient  # noqa: E402
from live.exchange.binance import BinanceClient  # noqa: E402

HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>13-Factor Testnet Monitor</title>
<style>
:root{--bg:#0b1220;--card:#111c2e;--line:#233149;--muted:#8fa3bd;--text:#e6eef9;--green:#38d39f;--red:#ff6b7a;--amber:#ffc857;--blue:#66b3ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,BlinkMacSystemFont,"PingFang SC","Segoe UI",sans-serif}
header{padding:18px 26px;border-bottom:1px solid var(--line);display:flex;gap:18px;align-items:center;justify-content:space-between}.wrap{max-width:1600px;margin:auto;padding:20px 26px 60px}
h1{font-size:22px;margin:0}.muted{color:var(--muted);font-size:12px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}.label{color:var(--muted);font-size:12px}.value{font-size:24px;font-weight:650;margin-top:4px}.good{color:var(--green)}.bad{color:var(--red)}.warn{color:var(--amber)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;margin-top:14px;overflow:hidden}.panel h2{font-size:15px;margin:0;padding:12px 16px;border-bottom:1px solid var(--line)}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{padding:8px 10px;border-bottom:1px solid rgba(255,255,255,.06);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:500;background:#0e192b}
.scroll{max-height:430px;overflow:auto}pre{margin:0;padding:12px 16px;color:#a9bdda;font:11.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre-wrap;max-height:240px;overflow:auto}
.pill{display:inline-block;padding:3px 9px;border-radius:999px;background:#15283f;margin-left:8px;color:var(--muted)}.right{display:flex;align-items:center;gap:14px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}.dot.green{background:var(--green)}.dot.red{background:var(--red)}
button{background:#193653;color:white;border:1px solid #2a5277;border-radius:7px;padding:7px 12px;cursor:pointer}button:hover{background:#21486c}
.alert{padding:9px 14px;border:1px solid #80552a;background:#332411;border-radius:8px;margin-top:12px;color:#ffd89a}.hidden{display:none}
.footer{color:var(--muted);font-size:12px;margin-top:18px}
@media(max-width:800px){.cards{grid-template-columns:repeat(2,1fr)}}
</style></head><body>
<header><div><h1>13-Factor Testnet Monitor</h1><div class="muted">Binance Spot + USD-M Testnet · read-only · auto refresh <span id="countdown"></span></div></div>
<div class="right"><span id="livepill" class="pill">connecting…</span><button onclick="refresh()">Refresh</button></div></header>
<div class="wrap">
<div id="alert" class="alert hidden"></div>
<div class="cards" id="cards"></div>
<div class="panel"><h2>Total Account PnL since launch — all Spot Testnet assets + USD-M Futures <span class="muted" id="pnlmeta"></span></h2><div style="padding:10px 16px 0"><svg id="equityChart" viewBox="0 0 800 190" style="width:100%;height:210px;display:block"></svg></div></div>
<div class="panel"><h2>Managed Strategy PnL — futures + BTC/ETH spot carry only <span class="muted" id="managedmeta"></span></h2><div style="padding:10px 16px 0"><svg id="managedChart" viewBox="0 0 800 190" style="width:100%;height:210px;display:block"></svg></div></div>
<div class="panel"><h2>USD-M Positions vs Target</h2><div class="scroll"><table id="positions"></table></div></div>
<div class="panel"><h2>Spot Carry Leg <span class="muted" id="spoteq"></span></h2><div class="scroll"><table id="spot"></table></div></div>
<div class="panel"><h2>Recent Orders</h2><div class="scroll"><table id="orders"></table></div></div>
<div class="panel"><h2>Scheduler log</h2><pre id="logs"></pre></div>
<div class="footer">This dashboard is local and read-only. It never displays API keys and never submits orders.</div>
</div>
<script>
const REFRESH_MS = __REFRESH_MS__;
let left = REFRESH_MS/1000, busy=false;
const $ = id => document.getElementById(id);
const n = (x,d=2) => (x===null||x===undefined||Number.isNaN(Number(x))) ? '—' : Number(x).toLocaleString(undefined,{maximumFractionDigits:d,minimumFractionDigits:d});
const pct = (x,d=2) => (x===null||x===undefined||Number.isNaN(Number(x))) ? '—' : (Number(x)*100).toLocaleString(undefined,{maximumFractionDigits:d,minimumFractionDigits:d})+'%';
const esc = s => String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function cls(v){return v>0?'good':v<0?'bad':''}
function cards(d){
 const a=d.account||{}, t=d.targets||{}, sc=d.scheduler||{}, sh=d.shadow||{};
 const vals=[
  ['Total equity (Spot + Futures)', '$'+n(a.total_equity), ''],
  ['USD-M Futures equity', '$'+n(a.equity), ''],
  ['Spot Testnet equity (all assets)', '$'+n(a.spot_equity), ''],
  ['Total Account PnL (est. launch)', (d.pnl && d.pnl.since_launch_pnl_usd!==null ? (d.pnl.since_launch_pnl_usd>=0?'+':'') + '$'+n(d.pnl.since_launch_pnl_usd) + ' ('+pct(d.pnl.since_launch_pnl_pct)+')':'—'), d.pnl?cls(d.pnl.since_launch_pnl_usd):''],
  ['Managed Strategy PnL (futures + carry)', (d.managed_pnl && d.managed_pnl.since_launch_pnl_usd!==null ? (d.managed_pnl.since_launch_pnl_usd>=0?'+':'') + '$'+n(d.managed_pnl.since_launch_pnl_usd) + ' ('+pct(d.managed_pnl.since_launch_pnl_pct)+')':'—'), d.managed_pnl?cls(d.managed_pnl.since_launch_pnl_usd):''],
  ['Futures uPnL (component)', (a.unrealized_pnl>=0?'+':'') + '$'+n(a.unrealized_pnl), cls(a.unrealized_pnl)],
  ['Margin use', pct(a.margin_utilization), (a.margin_utilization||0)>.6?'warn':''],
  ['Futures gross weight', n(a.futures_gross_weight,3), ''],
  ['Target futures gross', n(t.futures_gross_weight,3), ''],
  ['24h funding (futures)', '$'+n(a.funding_24h,4), cls(a.funding_24h)],
  ['Open orders', a.open_orders??'—', (a.open_orders||0)>0?'warn':''],
  ['Scheduler', sc.alive?'RUNNING':'STOPPED', sc.alive?'good':'bad'],
  ['Shadow vol scale', n(sh.vol_scale,3), ''],
  ['Next target date', sh.next_target_date||'—', '']
 ];
 $('cards').innerHTML=vals.map(v=>`<div class="card"><div class="label">${esc(v[0])}</div><div class="value ${v[2]}">${esc(v[1])}</div></div>`).join('');
}
function table(id, head, rows){
 const body = Array.isArray(rows) ? rows.join('') : String(rows || '');
 $(id).innerHTML='<thead><tr>'+head.map(h=>`<th>${h}</th>`).join('')+'</tr></thead><tbody>'+body+'</tbody>';
}
function drawEquity(id,rows){
 const svg=$(id); if(!rows || rows.length<2){svg.innerHTML='<text x="20" y="100" fill="#8fa3bd">Collecting launch equity points…</text>';return;}
 const vals=rows.map(r=>Number(r.pnl_usd)); let mn=Math.min(0,...vals), mx=Math.max(0,...vals); const pad=Math.max((mx-mn)*0.12,0.5); mn-=pad; mx+=pad;
 const W=800,H=190,L=56,R=12,T=12,B=26; const yy=v=>T+(mx-v)/(mx-mn)*(H-T-B); const pts=rows.map((r,i)=>`${(L+(W-L-R)*i/Math.max(1,rows.length-1)).toFixed(1)},${yy(Number(r.pnl_usd)).toFixed(1)}`).join(' ');
 const zero=yy(0); const first=esc(rows[0].timestamp.slice(0,16)), last=esc(rows[rows.length-1].timestamp.slice(0,16));
 svg.innerHTML=`<line x1="${L}" y1="${zero}" x2="${W-R}" y2="${zero}" stroke="#3a4d66" stroke-dasharray="4 4"/><polyline points="${pts}" fill="none" stroke="#66b3ff" stroke-width="2.2" vector-effect="non-scaling-stroke"/><text x="4" y="${yy(mx)+4}" fill="#8fa3bd" font-size="10">${mx.toFixed(2)}</text><text x="4" y="${yy(mn)}" fill="#8fa3bd" font-size="10">${mn.toFixed(2)}</text><text x="${L}" y="${H-6}" fill="#8fa3bd" font-size="10">${first}</text><text x="${W-R}" y="${H-6}" fill="#8fa3bd" font-size="10" text-anchor="end">${last}</text>`;
}
function render(d){
 cards(d);
 const pos=d.positions||[];
 table('positions',['Symbol','Qty','Mark','Notional','Actual W','Target W','Gap (bp)','uPnL','Lev'],pos.map(p=>`<tr><td>${esc(p.symbol)}</td><td>${n(p.qty,4)}</td><td>${n(p.mark_price,4)}</td><td>${n(p.notional)}</td><td>${pct(p.actual_weight)}</td><td>${pct(p.target_weight)}</td><td class="${cls(p.weight_gap)}">${n(p.weight_gap*10000,1)}</td><td class="${cls(p.unrealized_pnl)}">${n(p.unrealized_pnl)}</td><td>${n(p.lev,0)}</td></tr>`).join(''));
 const sp=d.spot||{};
 if($('spoteq')) $('spoteq').textContent=' · all spot equity $' + n(sp.equity) + ' · ' + (sp.unvalued_asset_count||0) + ' assets without USDT ticker';
 table('spot',['Symbol','Balance','Price','Value','Target W','Target Qty','Qty gap','USDT free'],(sp.rows||[]).map(p=>`<tr><td>${esc(p.symbol)}</td><td>${n(p.qty,6)}</td><td>${n(p.price,2)}</td><td>${n(p.value)}</td><td>${pct(p.target_weight)}</td><td>${n(p.target_qty,6)}</td><td>${n(p.qty_gap,6)}</td><td>${n(sp.usdt_free)}</td></tr>`).join(''));
 const ord=d.recent_orders||[];
 table('orders',['Time','Venue','Symbol','Side','Qty','Status','Order ID'],ord.slice().reverse().map(o=>`<tr><td>${esc(o.ts)}</td><td>${esc(o.venue||'futures')}</td><td>${esc(o.symbol)}</td><td>${esc(o.side)}</td><td>${n(o.quantity,6)}</td><td>${esc(o.status)}</td><td>${esc(o.order_id)}</td></tr>`).join(''));
 $('logs').textContent=(d.scheduler.recent_log||[]).join('\n')||'(no log yet)';
 if(d.pnl){$('pnlmeta').textContent=' · all Spot Testnet assets + USD-M Futures · estimated launch baseline ' + n(d.pnl.baseline_total_equity) + ' USDT';}
 if(d.managed_pnl && $('managedmeta')){$('managedmeta').textContent=' · futures equity + BTC/ETH spot carry · launch baseline ' + n(d.managed_pnl.baseline_combined_equity) + ' USDT';}
 const sc=d.scheduler||{}, sh=d.shadow||{}; let al=[];
 if(!sc.alive) al.push('Scheduler is not running.'); if(sh.needs_refit) al.push('Shadow state needs a new-fold refit.');
 if((d.account||{}).open_orders) al.push('There are open orders; execution is currently paused.');
 $('alert').classList.toggle('hidden',!al.length); $('alert').textContent=al.join(' ');
 $('livepill').innerHTML=`<span class="dot ${sc.alive?'green':'red'}"></span>${sc.alive?'scheduler running':'scheduler stopped'}`;
 if($('generated')) $('generated').textContent=d.generated_at||'';
}
async function refresh(){ if(busy)return; busy=true; try { const [r,er]=await Promise.all([fetch('/api/snapshot?ts='+Date.now(),{cache:'no-store'}),fetch('/api/equity?ts='+Date.now(),{cache:'no-store'})]); const d=await r.json(); if(d.error) throw new Error(d.error); const e=await er.json(); render(d); drawEquity('equityChart',e.rows||[]); drawEquity('managedChart',e.managed_rows||[]); left=REFRESH_MS/1000; } catch(e){ $('alert').classList.remove('hidden'); $('alert').textContent='Dashboard fetch error: '+e; $('livepill').textContent='data error'; } finally{busy=false;} }
setInterval(()=>{left--; $('countdown').textContent='in '+Math.max(0,left)+'s'; if(left<=0) refresh();},1000);
refresh();
</script></body></html>"""


class SnapshotCache:
    def __init__(self, client: BinanceFuturesClient, spot: BinanceClient, refresh_seconds: int):
        self.client = client
        self.spot = spot
        self.refresh_seconds = max(1, refresh_seconds)
        self._lock = threading.Lock()
        self._at = 0.0
        self._value = None

    def get(self) -> dict:
        with self._lock:
            if self._value is not None and time.time() - self._at < self.refresh_seconds:
                return self._value
            try:
                self._value = build_snapshot(self.client, self.spot)
            except Exception as exc:
                self._value = {"error": f"{type(exc).__name__}: {exc}"}
            self._at = time.time()
            return self._value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--refresh", type=int, default=10)
    args = parser.parse_args()
    futures = BinanceFuturesClient(
        api_key=os.environ.get("BINANCE_FUTURES_API_KEY"),
        api_secret=os.environ.get("BINANCE_FUTURES_API_SECRET"),
        testnet=True,
    )
    spot = BinanceClient(
        api_key=os.environ.get("BINANCE_SPOT_API_KEY"),
        api_secret=os.environ.get("BINANCE_SPOT_API_SECRET"),
        testnet=True,
    )
    cache = SnapshotCache(futures, spot, args.refresh)
    html = HTML.replace("__REFRESH_MS__", str(args.refresh * 1000))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.startswith("/api/snapshot"):
                payload = json.dumps(cache.get(), default=str).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
            elif self.path in ("/", "/index.html"):
                payload = html.encode()
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            elif self.path.startswith("/api/equity"):
                payload = json.dumps({"rows": load_equity_history(), "managed_rows": load_managed_equity_history()}, default=str).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
            elif self.path == "/api/health":
                payload = b'{"ok":true}'
                self.send_response(200); self.send_header("Content-Type", "application/json")
            else:
                self.send_error(404, "Not found"); return
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers(); self.wfile.write(payload)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Factor dashboard: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
