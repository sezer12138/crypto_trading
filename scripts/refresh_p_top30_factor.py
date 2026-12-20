import sys,time
from pathlib import Path
sys.path.insert(0,'src')
import pandas as pd,numpy as np
from quandora.data import CANDIDATE_SYMBOLS,load_hourly_panel
from quandora.factor import compute_factor_panels,FactorConfig
from quandora.backtest import select_universe,target_weights,portfolio_returns,apply_holding_period,rolling_adv
from quandora.aux_data import load_funding_panel
from hf.portfolio import series_metrics
out=Path('results/binance_refresh_20261220'); out.mkdir(parents=True,exist_ok=True)
t=time.time(); frames=load_hourly_panel(CANDIDATE_SYMBOLS,cache_dir='data/quandora'); print('loaded',len(frames),time.time()-t,flush=True)
panels=compute_factor_panels(frames,FactorConfig()); print('panels',panels.close.shape,panels.close.index.max(),time.time()-t,flush=True)
for name,d in [('p_participation_139',panels.participation),('close_139',panels.close),('quote_volume_139',panels.quote_volume)]: d.to_csv(out/f'{name}.csv')
fund=load_funding_panel(list(panels.close.columns),cache_dir='data/quandora'); print('funding',fund.shape,fund.index.max(),fund.isna().sum().sum(),flush=True)
ret=panels.close.pct_change(fill_method=None); adv=rolling_adv(panels.quote_volume,30,20)
for n in [30,50]:
 mem=select_universe(adv,panels.close,size=n,refresh_days=30,min_names=10)
 w=target_weights(panels.participation.rank(axis=1,pct=True),mem,panels.close,quantile=.20,gross_exposure=1.0,min_names=10)
 for hd in [1,3]:
  p=portfolio_returns(apply_holding_period(w,hd),ret,cost_per_side=.0007,funding=fund.reindex_like(ret).fillna(0.0))
  p.to_csv(out/f'p_top{n}_hold{hd}_daily.csv')
  if hd==1: w.to_csv(out/f'p_top{n}_weights.csv')
  m=series_metrics(p.loc['2022-07-01':'2026-12-19','net']); print('P',n,hd,round(m['sharpe'],3),round(m['cagr_pct'],1),round(m['max_drawdown_pct'],1),time.time()-t,flush=True)
  for a,b in [('2022-07-01','2023-12-31'),('2024-01-01','2024-12-31'),('2025-01-01','2026-12-19')]: print('  ',a[:4],round(series_metrics(p.loc[a:b,'net'])['sharpe'],3),flush=True)
