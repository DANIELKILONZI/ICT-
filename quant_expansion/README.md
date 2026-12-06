# XAUUSD Quantitative Expansion Engine v0.1

Paper research only. This standalone directory does not import the existing ICT signal publisher, alter EA configuration, or place orders. Not a profitable strategy until independently established; no model or financial data is checked in.

## Installation

From the ICT repository root, use Python 3.10-3.13 and a dedicated environment:

```bash
python3 -m venv .venv-quant
source .venv-quant/bin/activate
pip install -r quant_expansion/requirements.txt
python -m unittest quant_expansion.test_engine -v
```

Windows uses `.venv-quant\Scripts\activate`. Install `MetaTrader5` separately only on a supported host with a running MT5 terminal connected to a demo account. Linux/CSV mode needs no MT5 installation.

## Data contract

CSV columns: `time,open,high,low,close`. `time` is the bar OPEN timestamp with explicit UTC offset or Z; use standard, consistently sourced XAUUSD USD-per-troy-ounce candles, not Heikin Ashi. M5 or M15 only. Sorted unique timestamps; no fabricated bars. The scanner removes unfinished bars. Gaps are retained; missing bars during an observation can hide intragap extremes. Audit broker symbol, quote basis and data completeness before trusting any results. Additional CSV columns are ignored by features. Data and model files stay local. Avoid committing account credentials, exports or model artifacts.

Optional read-only MT5 export (check terminal maximum bars/history; broker symbol may have suffix):

```bash
python -m quant_expansion.engine export-mt5 --symbol XAUUSD --minutes 15 --start 2022-01-01 --out gold.csv
```

## Research and chronological validation

Freeze the date cutoff, target and cost model BEFORE examining results. Use several years, not a few days. Example cost below is illustrative, not a broker quote. Target and cost are USD/oz, not points or account dollars.

```bash
python -m quant_expansion.engine research --csv gold.csv --minutes 15 --cost 1.25 --target 50 --horizon-hours 24 --cutoff 2026-12-01 --out ./quant_run
```

- Features use information available at the close: ATR, rolling 1/4/24 trading-hour ranges/returns, sweep flags, trend efficiency, volatility ratio, session clocks (DST aware). These are rolling trading-bar windows, not actual H1/H4 candles.
- Separate binary classifiers for long and short and $30/$50/$100 targets. A success is target before a 2 ATR stop and horizon, conditional on an acceptable next-bar open. A gap greater than 0.5 ATR or a missing next interval rejects the hypothetical fill. Stops gap to the observed open, targets fill at target, simultaneous intrabar touches count as stop first. Expiry uses the close after the chosen number of observed bars, so weekends can extend elapsed wall time. Round-trip cost is a constant cash-price deduction. No tick order, actual bid/ask execution, financing or margin model.
- LightGBM default, `--model logistic` provides a linear comparator. Calibrate with sigmoid regression on a separate chronological calibration set. Purge full horizon at every boundary; expanding fit, two development test windows, final 25% holdout. No hyperparameter search. Missing classes mean unavailable models; probabilities from independent target models need not be monotonic. Do not read the holdout repeatedly to tune thresholds.
- Select one direction for a predeclared target via a binary payoff SCREENING heuristic (not a learned expectancy or bound on gap loss); no overlapping observations. Compare realized cost-adjusted net R to simple 4h direction baseline. R normalizes by planned stop distance plus cost, not actual account P&L. Report Brier score vs constant calibration prevalence, net R, drawdown in R and block-bootstrap lower mean. Stress deducts 0.25R per observation. Bootstraps are diagnostic, not risk-of-ruin estimates.
- Paper evidence gate requires >=100 observations in pooled development and final holdout separately, positive mean and 5th-percentile bootstrap mean, positive stressed mean, PF >=1.25, max drawdown <=20R; selected-target classifiers must beat or equal constant Brier on holdout. These are predeclared hypotheses, not optimized or sufficient proof. No paper watch if the gate fails. A rare all-win sample has undefined PF and fails conservatively.

Output files: `report.json` (folds, metrics, configuration, data hash), `observations.csv` (audit of nonoverlapping hypothetical trades), `model.joblib` (local trusted model). Never load untrusted joblib files: deserialization can execute code. Use a new output directory for every frozen experiment.

## Paper monitoring

After a passing research run, use fresh bars from the same symbol and feed. Scanner checks last completed bar is after the validation dataset and no more than two intervals old. A watch is conditional on the following bar's open, not an executed trade. It includes a reference price, next-open bounds, distances, cost and deterministic ID. No position sizing or portfolio risk checks; do not use as an executable signal.

```bash
python -m quant_expansion.engine scan --csv latest_gold.csv --bundle quant_run/model.joblib
python -m quant_expansion.engine monitor --bundle quant_run/model.joblib --poll 15
```

Monitor uses MT5 read-only, one JSON record per new bar/state, with stale quote and spread checks. It never calls order_send or writes EA signal files. Stop with Ctrl+C. MT5 availability and server history are platform-dependent; broker integration must be validated on demo. CSV scan has no independent quote check.

## Deliberate limitations / next research milestones

No real XAUUSD results are claimed. Tests use synthetic fixtures only. DXY/yield/news data, true higher-timeframe candles, adverse-excursion prediction, tick-level replay, variable cost/financing, portfolio risk sizing, and Pine/EA integration are not implemented. Pine cannot directly retrieve arbitrary Python model outputs. Establish performance with broker data first; then design a paper-only bridge with explicit approval. Do not optimize against the same holdout or infer profitability from numerical tests.
