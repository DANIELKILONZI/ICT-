"""Research-only XAUUSD expansion estimates. No order execution or EA publication."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
from quant_expansion.context import higher_features, macro_features, validate_macro

TARGETS = (30, 50, 100)
SIDES = (1, -1)
VERSION = '0.2.0'


@dataclass(frozen=True)
class Config:
    minutes: int = 15
    horizon_hours: int = 24
    target: int = 50
    cost: float = 1.25  # USD/oz round trip; explicitly confirm for real data
    stop_atr: float = 2.0
    gap_atr: float = 0.5
    hurdle: float = 0.15
    min_trades: int = 100
    model: str = 'lightgbm'
    symbol: str = 'XAUUSD'
    macro_enabled: bool = False
    macro_max_age_hours: float = 6.0

    def __post_init__(self):
        if (self.minutes not in (5, 15) or self.target not in TARGETS or
                self.horizon_hours not in (6, 12, 24, 48) or self.model not in ('lightgbm', 'logistic') or
                not all(np.isfinite(x) for x in (self.cost, self.stop_atr, self.gap_atr, self.hurdle)) or
                self.cost <= 0 or self.cost >= self.target or self.stop_atr <= 0 or
                self.gap_atr < 0 or self.hurdle < 0 or self.min_trades < 1 or not self.symbol or
                not isinstance(self.macro_enabled, bool) or not np.isfinite(self.macro_max_age_hours) or self.macro_max_age_hours <= 0):
            raise ValueError('Invalid configuration')

    @property
    def horizon(self):
        return self.horizon_hours * 60 // self.minutes


def validate_bars(df, c):
    """UTC bar OPEN timestamps, standard OHLC; gaps retained, never forward-filled."""
    d = df.copy().reset_index(drop=True)
    cols = ['open', 'high', 'low', 'close']
    if not {'time', *cols}.issubset(d):
        raise ValueError('CSV needs time,open,high,low,close (UTC bar opens)')
    if not isinstance(d.time.dtype, pd.DatetimeTZDtype) and not d.time.astype(str).str.contains(r'(?:Z|[+-]\d{2}:?\d{2})$', regex=True).all():
        raise ValueError('Explicit UTC offset or Z required on timestamps')
    d['time'] = pd.to_datetime(d.time, utc=True, errors='raise').dt.as_unit('ns')
    for k in cols:
        d[k] = pd.to_numeric(d[k], errors='raise')
    if d.empty or d.time.isna().any() or not d.time.is_monotonic_increasing or d.time.duplicated().any():
        raise ValueError('Empty, duplicate, or unordered timestamps')
    if not np.isfinite(d[cols].to_numpy()).all() or (d[cols] <= 0).any().any():
        raise ValueError('Non-finite or non-positive OHLC')
    if ((d.high < d[['open', 'close', 'low']].max(axis=1)) | (d.low > d[['open', 'close']].min(axis=1))).any():
        raise ValueError('Invalid candle geometry')
    sec = d.time.astype('int64') // 10**9
    if (sec % (60 * c.minutes) != 0).any():
        raise ValueError('Timestamps do not align to chosen bar interval')
    return d


def closed_bars(d, c, now=None):
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    return d.loc[d.time + pd.Timedelta(minutes=c.minutes) <= now].reset_index(drop=True)


def features(d, c, macro=None):
    """Features at bar close only. All rolling windows use observed bars, not future rows."""
    o, h, l, p = (d[k] for k in ('open', 'high', 'low', 'close'))
    tr = pd.concat([h-l, (h-p.shift()).abs(), (l-p.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().replace(0, np.nan)
    x = pd.DataFrame({'atr': atr, 'atr_pct': atr/p, 'body': (p-o)/atr,
                      'range': (h-l)/atr, 'close_location': (p-l)/(h-l).replace(0,np.nan)})
    for hours in (1, 4, 24):
        n = hours*60//c.minutes
        hi, lo = h.shift().rolling(n).max(), l.shift().rolling(n).min()
        x[f'ret_{hours}h'] = (p-p.shift(n))/atr
        x[f'width_{hours}h'] = (hi-lo)/atr
        x[f'from_high_{hours}h'] = (p-hi)/atr
        x[f'from_low_{hours}h'] = (p-lo)/atr
        x[f'sweep_low_{hours}h'] = ((l<lo)&(p>lo)).astype(float).where(lo.notna())
        x[f'sweep_high_{hours}h'] = ((h>hi)&(p<hi)).astype(float).where(hi.notna())
    n4=240//c.minutes
    x['efficiency_4h'] = (p-p.shift(n4)).abs()/p.diff().abs().rolling(n4).sum().replace(0,np.nan)
    x['volatility_ratio'] = atr/atr.rolling(60*4//c.minutes).mean()
    t = d.time + pd.Timedelta(minutes=c.minutes)
    london, ny = t.dt.tz_convert('Europe/London'), t.dt.tz_convert('America/New_York')
    x['london'] = ((london.dt.hour>=8)&(london.dt.hour<11)).astype(float)
    x['new_york'] = ((ny.dt.hour>=8)&(ny.dt.hour<12)).astype(float)
    x['gap_minutes'] = d.time.diff().dt.total_seconds()/60/c.minutes
    x = pd.concat([x, higher_features(d,c.minutes)], axis=1)
    if c.macro_enabled:
        x = pd.concat([x, macro_features(d,c.minutes,macro,c.macro_max_age_hours)],axis=1)
    return x.replace([np.inf,-np.inf],np.nan)


def outcomes(d, x, c, side, target):
    """Next-open entry, fixed ATR distance, stop-first ambiguous OHLC, gap-aware stops.
    Labels condition on a qualified next open. Expiry uses horizon observed bars.
    Cost is a constant round-trip deduction, not historical executable bid/ask.
    """
    n, H = len(d), c.horizon
    a = np.arange(max(0,n-H))
    risk = x.atr.to_numpy()[a]*c.stop_atr
    o,h,l,p = (d[k].to_numpy(float) for k in ('open','high','low','close'))
    entry = o[a+1]
    gap = (d.time.diff().dt.total_seconds()/60).to_numpy()[a+1]
    accepted = (np.isfinite(risk)&(risk>0)&(gap==c.minutes)&
                (np.abs(entry-p[a])<=c.gap_atr*x.atr.to_numpy()[a]))
    active = accepted.copy()
    ret = np.full(len(a),np.nan); hit = np.zeros(len(a),int); end = np.full(len(a),-1,int)
    for j in range(1,H+1):
        k = np.flatnonzero(active)
        if not len(k): break
        idx = a[k]+j
        opening = side*(o[idx]-entry[k])
        favorable = side*((h if side==1 else l)[idx]-entry[k])
        adverse = side*((l if side==1 else h)[idx]-entry[k])
        stop_gap = opening <= -risk[k]
        target_gap = opening >= target
        stop = stop_gap | (~target_gap & (adverse<=-risk[k]))
        win = ~stop & (target_gap | (favorable>=target))
        done = stop | win | (j==H)
        move = np.where(stop,np.where(stop_gap,opening,-risk[k]),np.where(win,target,side*(p[idx]-entry[k])))
        q = k[done]
        ret[q] = (move[done]-c.cost)/(risk[q]+c.cost)
        hit[q] = win[done].astype(int); end[q] = idx[done]; active[q] = False
    result = pd.DataFrame({'hit':hit,'net_r':ret,'end':end,'accepted':accepted},index=a)
    return result.reindex(range(n))


def fit_models(x, labels, c, train_end, cal_start, cal_end):
    """Training and sigmoid calibration sets are disjoint and purged by caller."""
    models = {}
    good = x.notna().all(axis=1)
    for key,y in labels.items():
        tr = good & y.net_r.notna() & (x.index<train_end)
        ca = good & y.net_r.notna() & (x.index>=cal_start) & (x.index<cal_end)
        if min(tr.sum(),ca.sum())<100 or min(y.loc[tr,'hit'].nunique(),y.loc[ca,'hit'].nunique())<2:
            continue
        if c.model=='lightgbm':
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(n_estimators=100,num_leaves=15,max_depth=4,min_child_samples=100,
                                   learning_rate=.05,random_state=42,n_jobs=2,verbosity=-1)
        else:
            model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        model.fit(x.loc[tr],y.loc[tr,'hit'].astype(int))
        raw = model.predict_proba(x.loc[ca])[:,1]
        cal = LogisticRegression().fit(logit(raw),y.loc[ca,'hit'].astype(int))
        models[key] = (model,cal,float(y.loc[ca,'hit'].mean()))
    return models


def logit(p):
    p=np.clip(np.asarray(p),1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)


def predict(models, x):
    return {k:cal.predict_proba(logit(model.predict_proba(x)[:,1]))[:,1]
            for k,(model,cal,_) in models.items()}


def scores(prob, risk, c):
    # Conservative binary-payoff screening heuristic, NOT learned expected return.
    # Expiries and gap losses differ; realized net R is assessed separately.
    return prob*(c.target-c.cost)/(risk+c.cost)-(1-prob)


def evaluate(x, labels, models, c, start, end):
    idx=x.index[(x.index>=start)&(x.index<end-c.horizon)&x.notna().all(axis=1)]
    if not len(idx) or any((s,c.target) not in models for s in SIDES):
        return [],[],{},0
    preds=predict(models,x.loc[idx]); risk=x.loc[idx,'atr'].to_numpy()*c.stop_atr
    quality={}
    for key,prob in preds.items():
        y=labels[key].loc[idx]; ok=y.net_r.notna().to_numpy()
        if ok.any():
            quality[str(key)]={'n':int(ok.sum()),'brier':float(brier_score_loss(y.hit.to_numpy()[ok],prob[ok])),
                               'constant_brier':float(np.mean((y.hit.to_numpy()[ok]-models[key][2])**2))}
    sc=np.column_stack([scores(preds[s,c.target],risk,c) for s in SIDES])
    choice=np.argmax(sc,axis=1); best=sc[np.arange(len(idx)),choice]
    trades=[]; baseline=[]; skipped=0; busy=-1; base_busy=-1
    for j,i in enumerate(idx):
        # Baseline: 4h direction, same fills/stops/target/cost, no ML gate.
        bs=1 if x.at[i,'ret_4h']>=0 else -1
        b=labels[bs,c.target].loc[i]
        if i>base_busy and pd.notna(b.net_r):
            baseline.append(float(b.net_r)); base_busy=int(b.end)
        if i<=busy or best[j]<c.hurdle: continue
        s=SIDES[choice[j]]; r=labels[s,c.target].loc[i]
        if pd.isna(r.net_r): skipped+=1; continue
        busy=int(r.end)
        trades.append({'signal_index':int(i),'exit_index':busy,'side':int(s),
                       'target_usd_oz':c.target,'stop_distance_usd_oz':float(risk[j]),
                       'probability':float(preds[s,c.target][j]),'score':float(best[j]),
                       'target_hit':int(r.hit),'net_r':float(r.net_r)})
    return trades,baseline,quality,skipped


def metrics(trades):
    r=np.asarray(trades,float); n=len(r)
    if not n: return {'n':0,'mean_r':None,'profit_factor':None,'max_dd_r':None,'lower_mean_r':None,'stress_mean_r':None}
    curve=np.r_[0,np.cumsum(r)]; losses=-r[r<0].sum()
    # Moving-block bootstrap (10 sequential trades); diagnostic, not a guarantee.
    rng=np.random.default_rng(42); block=min(n,10)
    starts=rng.integers(0,n-block+1,size=(500,int(np.ceil(n/block))))
    samples=r[(starts[:,:,None]+np.arange(block)).reshape(500,-1)[:,:n]]
    return {'n':n,'mean_r':float(r.mean()),'profit_factor':float(r[r>0].sum()/losses) if losses else None,
            'max_dd_r':float(np.max(np.maximum.accumulate(curve)-curve)),
            'lower_mean_r':float(np.quantile(samples.mean(axis=1),.05)),
            'stress_mean_r':float(r.mean()-.25)}


def passes(m,c):
    return (m['n']>=c.min_trades and m['mean_r']>0 and m['lower_mean_r']>0 and
            m['stress_mean_r']>0 and m['max_dd_r']<=20 and
            m['profit_factor'] is not None and m['profit_factor']>=1.25)


def research(d,c,out,macro=None):
    x=features(d,c,macro); n=len(d); H=c.horizon
    cuts=[int(n*f) for f in (.45,.60,.75)]+[n]
    if cuts[0]<max(1000,5*H) or min(np.diff(cuts))<3*H:
        raise ValueError('Insufficient history; use months or years of M5/M15 data')
    labels={(s,t):outcomes(d,x,c,s,t) for s in SIDES for t in TARGETS}
    dev=[]; records=[]; report={'version':VERSION,'config':asdict(c),'folds':[],'rows':n,
                    'data_sha256':hashlib.sha256(d.to_csv(index=False).encode()).hexdigest(),
                    'validated_until':(d.time.iloc[-1]+pd.Timedelta(minutes=c.minutes)).isoformat()}
    report['complete_feature_rows']=int(x.notna().all(axis=1).sum())
    report['feature_columns']=list(x.columns)
    if c.macro_enabled:
        m=validate_macro(macro)
        m=m.loc[m.available_at <= d.time.iloc[-1]+pd.Timedelta(minutes=c.minutes)]
        report['macro_sha256']=hashlib.sha256(m.to_csv(index=False).encode()).hexdigest()
    for start,end in zip(cuts[:-1],cuts[1:]):
        ca=start-int(n*.15)
        models=fit_models(x,labels,c,ca-H,ca,start-H)
        trades,base,quality,skips=evaluate(x,labels,models,c,start,end)
        m=metrics([r['net_r'] for r in trades])
        for r in trades:
            i=r['signal_index']; k=r['exit_index']; r['signal_close']=(d.time.iloc[i]+pd.Timedelta(minutes=c.minutes)).isoformat()
            r['entry_bar']=d.time.iloc[i+1].isoformat(); r['exit_bar']=d.time.iloc[k].isoformat()
            r['reference_fill']=float(d.open.iloc[i+1]); r['fold']=len(report['folds'])+1
            records.append(r)
        report['folds'].append({'test_start':d.time.iloc[start].isoformat(),'test_end':d.time.iloc[end-1].isoformat(),
                                'kind':'holdout' if end==n else 'walk_forward','strategy':m,'baseline':metrics(base),
                                'calibration':quality,'skipped_opens':skips})
        if end!=n: dev.extend(r['net_r'] for r in trades)
    report['development']=metrics(dev)
    report['holdout_calibration_ok']=all(str((s,c.target)) in quality and quality[str((s,c.target))]['brier']<=quality[str((s,c.target))]['constant_brier'] for s in SIDES)
    report['paper_eligible']=bool(passes(report['development'],c) and passes(m,c) and report['holdout_calibration_ok'])
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    columns=['fold','signal_close','entry_bar','exit_bar','side','reference_fill','target_usd_oz','stop_distance_usd_oz','probability','score','target_hit','net_r','signal_index','exit_index']
    pd.DataFrame(records,columns=columns).to_csv(out/'observations.csv',index=False)
    joblib.dump({'report':report,'models':models,'columns':list(x.columns)},out/'model.joblib')
    return report


def scan(d,bundle,now=None,macro=None):
    """One paper observation per latest closed bar; no broker orders."""
    report=bundle['report']; c=Config(**report['config'])
    now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    d=closed_bars(validate_bars(d,c),c,now)
    result={'mode':'PAPER_ONLY','decision':'WAIT','symbol':c.symbol,'version':VERSION}
    if report['version']!=VERSION or not report['paper_eligible']:
        return dict(result,reason='Historical evidence gate failed')
    if d.empty: return dict(result,reason='No completed bars')
    t=d.time.iloc[-1]+pd.Timedelta(minutes=c.minutes)
    if t<=pd.Timestamp(report['validated_until']) or now-t>pd.Timedelta(minutes=2*c.minutes):
        return dict(result,reason='Stale feed or bar is not after research sample')
    if c.macro_enabled and macro is None:
        return dict(result,reason='Required macro feed unavailable')
    try:
        x=features(d,c,macro).iloc[[-1]]
    except ValueError as exc:
        return dict(result,reason='Context data rejected: '+str(exc))
    if list(x.columns)!=bundle['columns'] or x.isna().any().any():
        return dict(result,reason='Feature history or fresh complete H1/H4/macro context unavailable')
    prob=predict(bundle['models'],x); risk=float(x.atr.iloc[0])*c.stop_atr
    result['probabilities']={f'{"long" if s==1 else "short"}_{v}':float(p[0]) for (s,v),p in prob.items()}
    if any((s,c.target) not in prob for s in SIDES): return dict(result,reason='Required model unavailable')
    side=max(SIDES,key=lambda s:scores(prob[s,c.target][0],risk,c))
    score=float(scores(prob[side,c.target][0],risk,c))
    if score<c.hurdle: return dict(result,reason='Probability hurdle not met')
    p=float(d.close.iloc[-1]); gap=float(x.atr.iloc[0])*c.gap_atr
    return dict(result,decision='WATCH_LONG' if side==1 else 'WATCH_SHORT',bar_close=t.isoformat(),
                reference=p,stop_distance=risk,target_distance=c.target,cost=c.cost,screening_score=score,
                next_open_min=p-gap,next_open_max=p+gap,expires=(t+pd.Timedelta(minutes=c.minutes)).isoformat(),
                observation_id=f'{c.symbol}:{c.minutes}:{t.isoformat()}',
                note='Hypothetical next-open fill only; no order, portfolio or broker validation')


def mt5_bars(c,start,with_quote=False):
    import MetaTrader5 as mt5
    if not mt5.initialize(): raise RuntimeError('MT5 initialize failed: '+str(mt5.last_error()))
    try:
        if not mt5.symbol_select(c.symbol,True): raise RuntimeError('Symbol unavailable')
        tf=mt5.TIMEFRAME_M5 if c.minutes==5 else mt5.TIMEFRAME_M15
        rates=mt5.copy_rates_range(c.symbol,tf,pd.Timestamp(start,tz='UTC').to_pydatetime(),pd.Timestamp.now(tz='UTC').to_pydatetime())
        if rates is None or not len(rates): raise RuntimeError('No MT5 history: '+str(mt5.last_error()))
        d=pd.DataFrame(rates); d['time']=pd.to_datetime(d.time,unit='s',utc=True)
        d=closed_bars(validate_bars(d,c),c)
        if not with_quote: return d
        tick=mt5.symbol_info_tick(c.symbol)
        return d, None if tick is None else (float(tick.bid),float(tick.ask),pd.Timestamp(tick.time,unit='s',tz='UTC'))
    finally: mt5.shutdown()


def quote_guard(result,quote,c,now=None):
    now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    if quote is None or not all(np.isfinite(v) for v in quote[:2]) or quote[0]<=0 or quote[1]<quote[0]:
        return {'mode':'PAPER_ONLY','decision':'WAIT','reason':'Missing or invalid live quote'}
    bid,ask,t=quote
    if not 0<=(now-t).total_seconds()<=120 or ask-bid>c.cost:
        return {'mode':'PAPER_ONLY','decision':'WAIT','reason':'Stale quote or spread exceeds entire modeled round-trip cost'}
    return dict(result,live_spread_usd_oz=ask-bid)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    r=sub.add_parser('research'); r.add_argument('--csv',required=True); r.add_argument('--out',required=True)
    r.add_argument('--minutes',type=int,default=15); r.add_argument('--cost',type=float,required=True)
    r.add_argument('--target',type=int,default=50); r.add_argument('--horizon-hours',type=int,default=24)
    r.add_argument('--model',choices=['lightgbm','logistic'],default='lightgbm'); r.add_argument('--symbol',default='XAUUSD')
    r.add_argument('--cutoff',required=True,help='Exclusive UTC cutoff for research bars; freeze before testing')
    r.add_argument('--macro-csv',help='Optional point-in-time DXY/US10Y history')
    r.add_argument('--macro-max-age-hours',type=float,default=6.0)
    s=sub.add_parser('scan'); s.add_argument('--csv',required=True); s.add_argument('--bundle',required=True)
    m=sub.add_parser('export-mt5'); m.add_argument('--symbol',default='XAUUSD'); m.add_argument('--minutes',type=int,default=15)
    m.add_argument('--start',required=True,help='UTC date YYYY-MM-DD'); m.add_argument('--out',required=True)
    w=sub.add_parser('monitor'); w.add_argument('--bundle',required=True); w.add_argument('--poll',type=int,default=15)
    s.add_argument('--macro-csv'); w.add_argument('--macro-csv')
    a=p.parse_args()
    if a.cmd=='research':
        c=Config(minutes=a.minutes,cost=a.cost,target=a.target,horizon_hours=a.horizon_hours,model=a.model,symbol=a.symbol,macro_enabled=a.macro_csv is not None,macro_max_age_hours=a.macro_max_age_hours)
        d=closed_bars(validate_bars(pd.read_csv(a.csv),c),c)
        cutoff=pd.Timestamp(a.cutoff,tz='UTC'); d=d.loc[d.time+pd.Timedelta(minutes=c.minutes)<cutoff].reset_index(drop=True)
        result=research(d,c,a.out,pd.read_csv(a.macro_csv) if a.macro_csv else None)
    elif a.cmd=='export-mt5':
        d=mt5_bars(Config(minutes=a.minutes,symbol=a.symbol),a.start); d.to_csv(a.out,index=False); result={'rows':len(d),'path':a.out}
    else:
        bundle=joblib.load(a.bundle) # load only your own trusted local research artifact
        if a.cmd=='scan': result=scan(pd.read_csv(a.csv),bundle,macro=pd.read_csv(a.macro_csv) if a.macro_csv else None)
        else:
            c=Config(**bundle['report']['config']); last=None
            if a.poll<5: raise ValueError('Poll must be >=5 seconds')
            while True:
                try:
                    d,quote=mt5_bars(c,(pd.Timestamp.now(tz='UTC')-pd.Timedelta(days=30)).strftime('%Y-%m-%d'),with_quote=True)
                    macro=pd.read_csv(a.macro_csv) if a.macro_csv else None
                    result=quote_guard(scan(d,bundle,macro=macro),quote,c); key=(d.time.iloc[-1],result['decision'],result.get('reason'))
                    if key!=last: print(json.dumps(result,allow_nan=False),flush=True); last=key
                except Exception as exc:
                    print(json.dumps({'decision':'WAIT','reason':str(exc)}),flush=True)
                time.sleep(a.poll)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__': main()
