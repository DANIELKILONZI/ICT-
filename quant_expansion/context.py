"""Point-in-time higher-timeframe and optional cross-market features.

Inputs use UTC bar-open timestamps; macro records use explicit availability times.
No network fetch, order placement, revision backfill, or synthetic candle filling.
"""
import numpy as np
import pandas as pd

SERIES = ('DXY', 'US10Y')
MACRO_COLUMNS = ('series', 'observed_at', 'available_at', 'value')


def completed_candles(d, minutes, hours):
    """Aggregate only full UTC-aligned intervals; timestamp is the interval close."""
    if minutes not in (5, 15) or hours not in (1, 4):
        raise ValueError('Unsupported aggregation interval')
    expected = hours * 60 // minutes
    src = d.set_index('time')
    g = src.resample(f'{hours}h', closed='left', label='right', origin='epoch')
    candles = g.agg({'open':'first', 'high':'max', 'low':'min', 'close':'last'})
    candles = candles.loc[g.size().eq(expected)].dropna()
    return candles.rename_axis('known_at').reset_index()


def finite_ema(p, span):
    """Normalized finite exponential weights; identical given the same recent bars."""
    weights = (1 - 2/(span+1)) ** np.arange(span-1,-1,-1)
    weights = weights / weights.sum()
    return p.rolling(span).apply(lambda v: np.dot(v,weights),raw=True)


def higher_features(d, minutes):
    """Join fully formed H1/H4 features to the decision bar CLOSE, never its open."""
    times = pd.DataFrame({'decision_at':d.time + pd.Timedelta(minutes=minutes)})
    result = pd.DataFrame(index=d.index)
    for hours in (1, 4):
        b = completed_candles(d, minutes, hours)
        p = b.close
        tr = pd.concat([b.high-b.low, (b.high-p.shift()).abs(), (b.low-p.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().replace(0,np.nan)
        fast = finite_ema(p,20)
        slow = finite_ema(p,50)
        prefix = f'h{hours}_'
        f = pd.DataFrame({'known_at':b.known_at,
                          prefix+'atr_pct':atr/p,
                          prefix+'trend':(fast-slow)/atr,
                          prefix+'slope':fast.diff(3)/atr,
                          prefix+'location':(p-fast)/atr,
                          prefix+'width':(b.high.rolling(6).max()-b.low.rolling(6).min())/atr})
        joined = pd.merge_asof(times, f, left_on='decision_at', right_on='known_at',
                               direction='backward', tolerance=pd.Timedelta(hours=hours), allow_exact_matches=True)
        for col in f.columns[1:]:
            result[col] = joined[col].to_numpy()
        result[prefix+'age_minutes'] = (joined.decision_at-joined.known_at).dt.total_seconds().to_numpy()/60
    return result.replace([np.inf,-np.inf],np.nan)


def _utc(s):
    if not isinstance(s.dtype, pd.DatetimeTZDtype) and not s.astype(str).str.contains(r'(?:Z|[+-]\d{2}:?\d{2})$', regex=True).all():
        raise ValueError('Macro timestamps need explicit UTC offset or Z')
    t = pd.to_datetime(s, utc=True, errors='raise').dt.as_unit('ns')
    if t.isna().any():
        raise ValueError('Missing macro timestamp')
    return t


def validate_macro(raw):
    """Strict no-revision feed contract: one increasing observation stream per series."""
    if raw is None or not set(MACRO_COLUMNS).issubset(raw):
        raise ValueError('Macro CSV needs series,observed_at,available_at,value')
    m = raw.loc[:, list(MACRO_COLUMNS)].copy()
    if set(m.series.unique()) != set(SERIES):
        raise ValueError('Macro CSV must contain DXY and US10Y only')
    for k in ('observed_at','available_at'):
        m[k] = _utc(m[k])
    m['value'] = pd.to_numeric(m.value, errors='raise').astype(float)
    if not np.isfinite(m.value).all() or (m.loc[m.series.eq('DXY'),'value'] <= 0).any():
        raise ValueError('Invalid macro value')
    if (m.available_at < m.observed_at).any():
        raise ValueError('Macro value cannot be available before observation')
    m = m.sort_values(['series','available_at']).reset_index(drop=True)
    for _, g in m.groupby('series'):
        if g.available_at.duplicated().any() or g.observed_at.duplicated().any() or not g.observed_at.is_monotonic_increasing:
            raise ValueError('Duplicate/revised/out-of-order macro observations')
    return m


def macro_features(d, minutes, raw, max_age_hours):
    """Use latest available release only. US10Y is in percentage points; changes in bp."""
    m = validate_macro(raw)
    times = pd.DataFrame({'decision_at':d.time + pd.Timedelta(minutes=minutes)})
    result = pd.DataFrame(index=d.index)
    for series in SERIES:
        g = m.loc[m.series.eq(series)].copy()
        g['change'] = g.value.pct_change(fill_method=None)*100 if series == 'DXY' else g.value.diff()*100
        joined = pd.merge_asof(times, g[['available_at','observed_at','change']], left_on='decision_at', right_on='available_at', direction='backward', allow_exact_matches=True)
        age = (joined.decision_at-joined.observed_at).dt.total_seconds()/3600
        valid = age.between(0, max_age_hours)
        prefix = series.lower()
        result[prefix+'_change'] = joined.change.where(valid).to_numpy()
        result[prefix+'_age_hours'] = age.where(valid).to_numpy()
    return result.replace([np.inf,-np.inf],np.nan)
