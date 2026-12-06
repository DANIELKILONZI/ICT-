import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from quant_expansion.context import completed_candles, higher_features, validate_macro, macro_features
from quant_expansion.engine import Config, features, research, scan, validate_bars
from quant_expansion.test_engine import bars


def macro_fixture(d, delay_minutes=10):
    times = pd.date_range(d.time.iloc[0]-pd.Timedelta(hours=4), d.time.iloc[-1]+pd.Timedelta(hours=4), freq='1h')
    return pd.concat([pd.DataFrame({'series':s,'observed_at':times,
                                   'available_at':times+pd.Timedelta(minutes=delay_minutes),
                                   'value':base+np.arange(len(times))*.01})
                      for s,base in [('DXY',100.),('US10Y',4.)]],ignore_index=True)


class ContextTests(unittest.TestCase):
    def test_exact_candle_ohlc_and_close_time(self):
        d=bars(20); h=completed_candles(d,15,1)
        self.assertEqual(len(h),5)
        self.assertEqual(h.known_at.iloc[0],d.time.iloc[0]+pd.Timedelta(hours=1))
        self.assertEqual(h.open.iloc[0],d.open.iloc[0])
        self.assertEqual(h.close.iloc[0],d.close.iloc[3])
        self.assertEqual(h.high.iloc[0],d.high.iloc[:4].max())
        self.assertEqual(h.low.iloc[0],d.low.iloc[:4].min())

    def test_partial_and_gapped_candles_excluded(self):
        d=bars(35).drop(index=2)
        h=completed_candles(d,15,4)
        self.assertEqual(len(h),1)
        self.assertEqual(h.known_at.iloc[0],pd.Timestamp('2024-01-01T08:00:00Z'))

    def test_five_minute_aggregation(self):
        d=bars(49); d['time']=pd.date_range('2024-01-01',periods=len(d),freq='5min',tz='UTC')
        self.assertEqual(len(completed_candles(d,5,4)),1)
        self.assertEqual(len(completed_candles(d,5,1)),4)

    def test_htf_prefix_invariance_after_warmup(self):
        d=bars(1500)
        full=higher_features(d,15)
        self.assertTrue(full.h4_trend.notna().any())
        for n in (999,1000,1001,1203):
            assert_frame_equal(full.iloc[:n],higher_features(d.iloc[:n],15))

    def test_live_history_window_parity(self):
        d=bars(2400)
        full=higher_features(d,15).iloc[-1]
        short=higher_features(d.iloc[-1000:].reset_index(drop=True),15).iloc[-1]
        np.testing.assert_allclose(full.to_numpy(),short.to_numpy(),rtol=1e-10,atol=1e-10)

    def test_htf_freshness_and_completed_boundary(self):
        d=bars(1000)
        x=higher_features(d,15)
        self.assertEqual(x.h4_age_minutes.iloc[15],0)
        self.assertEqual(x.h4_age_minutes.iloc[16],15)
        # Missing an entire four-hour bucket, then incomplete new bucket.
        g=pd.concat([d.iloc[:960],d.iloc[995:]]).reset_index(drop=True)
        self.assertTrue(np.isnan(higher_features(g,15).h4_age_minutes.iloc[-1]))

    def test_macro_availability_not_observation(self):
        d=bars(16); m=macro_fixture(d,delay_minutes=30)
        x=macro_features(d,15,m,6)
        # At 00:15, the 00:00 observation has not been released.
        self.assertAlmostEqual(x.dxy_age_hours.iloc[0],1.25)
        self.assertAlmostEqual(x.dxy_age_hours.iloc[1],.5)
        self.assertAlmostEqual(x.us10y_change.iloc[1],1.)

    def test_macro_future_change_invariance(self):
        d=bars(100); m=macro_fixture(d)
        x=macro_features(d,15,m,6)
        cutoff=d.time.iloc[40]+pd.Timedelta(minutes=15)
        m.loc[m.available_at>cutoff,'value'] *= 2
        assert_frame_equal(x.iloc[:41],macro_features(d.iloc[:41],15,m,6))

    def test_macro_staleness(self):
        d=bars(100); m=macro_fixture(d)
        m=m.loc[m.available_at<=d.time.iloc[1]]
        x=macro_features(d,15,m,2)
        self.assertTrue(x.iloc[-1].isna().all())

    def test_reject_revision_and_impossible_timestamp(self):
        m=macro_fixture(bars(30))
        bad=m.copy(); bad.loc[0,'available_at']=bad.observed_at.iloc[0]-pd.Timedelta(seconds=1)
        with self.assertRaises(ValueError): validate_macro(bad)
        bad=pd.concat([m,m.iloc[[0]].assign(available_at=m.available_at.max()+pd.Timedelta(hours=1))])
        with self.assertRaises(ValueError): validate_macro(bad)
        with self.assertRaises(ValueError): validate_macro(m.loc[m.series.eq('DXY')])

    def test_reject_naive_and_bad_values(self):
        m=macro_fixture(bars(30)); m['observed_at']=m.observed_at.dt.tz_localize(None)
        with self.assertRaises(ValueError): validate_macro(m)
        m=macro_fixture(bars(30)); m.loc[0,'value']=np.inf
        with self.assertRaises(ValueError): validate_macro(m)

    def test_macro_required_scan_fails_closed(self):
        d=bars(1200); c=Config(macro_enabled=True)
        now=d.time.iloc[-1]+pd.Timedelta(minutes=15)
        bundle={'report':{'config':c.__dict__,'version':'0.2.0','paper_eligible':True,'validated_until':'2023-12-31T00:00:00Z'}}
        self.assertIn('macro feed',scan(d,bundle,now)['reason'])
        m=macro_fixture(d); m=m.loc[m.available_at<d.time.iloc[10]]
        bundle['columns']=list(features(d,c,m).columns)
        result=scan(d,bundle,now,macro=m)
        self.assertEqual(result['decision'],'WAIT')
        self.assertIn('fresh',result['reason'])

    def test_macro_research_pipeline(self):
        c=Config(macro_enabled=True,horizon_hours=6,model='logistic')
        d=validate_bars(bars(4400),c); m=macro_fixture(d)
        with tempfile.TemporaryDirectory() as td:
            report=research(d,c,td,macro=m)
            self.assertIn('macro_sha256',report)
            self.assertGreater(report['complete_feature_rows'],2000)
            self.assertIn('h4_trend',report['feature_columns'])
            self.assertIn('us10y_change',report['feature_columns'])
            self.assertEqual(len(report['folds']),3)
            bundle=joblib.load(Path(td,'model.joblib'))
            self.assertTrue(bundle['models'])
            self.assertTrue(bundle['report']['config']['macro_enabled'])


if __name__=='__main__': unittest.main()
