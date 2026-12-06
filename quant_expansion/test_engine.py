import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from quant_expansion.engine import Config, validate_bars, closed_bars, features, outcomes, metrics, passes, research, scan, quote_guard, fit_models, predict


def bars(n=400,seed=12):
    rng=np.random.default_rng(seed); p=3700+np.cumsum(rng.normal(0,9,n))
    o=np.r_[p[0],p[:-1]]; h=np.maximum(o,p)+rng.uniform(.1,3,n); l=np.minimum(o,p)-rng.uniform(.1,3,n)
    return pd.DataFrame({'time':pd.date_range('2024-01-01',periods=n,freq='15min',tz='UTC'),
                         'open':o,'high':h,'low':l,'close':p})


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.c=Config(horizon_hours=6,model='logistic')

    def test_duplicate_and_bad_ohlc(self):
        d=bars(); d.loc[1,'time']=d.loc[0,'time']
        with self.assertRaises(ValueError): validate_bars(d,self.c)
        d=bars(); d.loc[1,'high']=1
        with self.assertRaises(ValueError): validate_bars(d,self.c)

    def test_closed_only(self):
        d=bars(); t=d.time.iloc[-1]+pd.Timedelta(minutes=14)
        self.assertEqual(len(closed_bars(d,self.c,t)),len(d)-1)

    def test_causal_features(self):
        d=validate_bars(bars(),self.c)
        assert_frame_equal(features(d,self.c).iloc[:250],features(d.iloc[:250],self.c))

    def fixture(self):
        d=bars(100); d[['open','high','low','close']]=3700.
        return d,pd.DataFrame({'atr':np.full(len(d),5.)})

    def test_same_bar_stop_first_both_sides(self):
        d,x=self.fixture(); d.loc[1,['high','low']]=[3760.,3640.]
        for side in (1,-1):
            r=outcomes(d,x,self.c,side,50).iloc[0]
            self.assertEqual(r.hit,0); self.assertAlmostEqual(r.net_r,-1)

    def test_target_both_sides(self):
        for side in (1,-1):
            d,x=self.fixture(); d.loc[1,'high' if side==1 else 'low']=3700+side*55
            r=outcomes(d,x,self.c,side,50).iloc[0]
            self.assertEqual(r.hit,1); self.assertAlmostEqual(r.net_r,(50-1.25)/(10+1.25))

    def test_gap_stop_worse_than_one_r(self):
        for side in (1,-1):
            d,x=self.fixture(); d.loc[2,['open','high','low','close']]=3700-side*20
            r=outcomes(d,x,self.c,side,50).iloc[0]
            self.assertLess(r.net_r,-1); self.assertEqual(r.end,2)

    def test_open_gap_rejected(self):
        d,x=self.fixture(); d.loc[1,['open','high','low','close']]=3703.
        self.assertTrue(np.isnan(outcomes(d,x,self.c,1,50).iloc[0].net_r))

    def test_missing_next_bar_rejected(self):
        d,x=self.fixture(); d.loc[1:,'time']+=pd.Timedelta(minutes=15)
        self.assertTrue(np.isnan(outcomes(d,x,self.c,1,50).iloc[0].net_r))

    def test_expiry_cost_and_tail(self):
        d,x=self.fixture(); r=outcomes(d,x,self.c,1,50)
        self.assertAlmostEqual(r.iloc[0].net_r,-1.25/11.25)
        self.assertEqual(r.iloc[0].end,self.c.horizon)
        self.assertTrue(r.tail(self.c.horizon).net_r.isna().all())

    def test_outcomes_no_lookahead_past_horizon(self):
        d,x=self.fixture(); r=outcomes(d,x,self.c,1,50)
        d.loc[self.c.horizon+1:,'high']=3900
        self.assertEqual(r.iloc[0].net_r,outcomes(d,x,self.c,1,50).iloc[0].net_r)

    def test_metrics_and_fail_closed(self):
        m=metrics([2,-1,-1,2]); self.assertAlmostEqual(m['mean_r'],.5)
        self.assertEqual(m['max_dd_r'],2); self.assertFalse(passes(m,self.c)); self.assertFalse(passes(metrics([]),self.c))
        result=scan(bars(),{'report':{'config':self.c.__dict__,'version':'0.1.0','paper_eligible':False}})
        self.assertEqual(result['decision'],'WAIT')

    def test_naive_timestamp_rejected(self):
        d=bars(); d['time']=d.time.dt.tz_localize(None)
        with self.assertRaises(ValueError): validate_bars(d,self.c)

    def test_quote_guard(self):
        now=pd.Timestamp('2024-01-01T00:00:00Z'); result={'decision':'WATCH_LONG'}
        self.assertEqual(quote_guard(result,(3700,3702,now),self.c,now)['decision'],'WAIT')
        self.assertEqual(quote_guard(result,(3700,3701,now-pd.Timedelta(minutes=3)),self.c,now)['decision'],'WAIT')
        self.assertEqual(quote_guard(result,(3700,3701,now),self.c,now)['decision'],'WATCH_LONG')

    def test_lightgbm_calibration(self):
        c=Config(horizon_hours=6,model='lightgbm'); d=validate_bars(bars(2200),c); x=features(d,c)
        labels={(1,30):outcomes(d,x,c,1,30)}
        models=fit_models(x,labels,c,1100,1124,1700)
        self.assertIn((1,30),models)
        p=predict(models,x.iloc[1800:1810])[(1,30)]
        self.assertTrue(((p>=0)&(p<=1)).all())

    def test_synthetic_research_pipeline(self):
        d=validate_bars(bars(4400),self.c)
        with tempfile.TemporaryDirectory() as td:
            r=research(d,self.c,td)
            self.assertEqual(len(r['folds']),3)
            self.assertEqual(r['folds'][-1]['kind'],'holdout')
            self.assertTrue(Path(td,'report.json').exists())
            self.assertTrue(Path(td,'observations.csv').exists())
            self.assertTrue(joblib.load(Path(td,'model.joblib'))['models'])


if __name__=='__main__': unittest.main()
