# Next-session direction: a follow-up to the candlestick project

**Question:** From information through today's close, is the *next US trading session's* adjusted close higher? A flat close counts as not up. This is not tomorrow's opening gap, a price-level error, or a trading-profit test.

**Original checkpoint, checked against next-day outcomes:** the saved chart CNN got 1,088 of 2,000 right (54.40%). Always predicting up got 1,095 right (54.75%). The CNN itself predicted up on 94.45% of these charts. The recomputed five-day direction also matched the archived label on all 2,000 rows, verifying the ticker/date alignment.

## Daily test results

Across 25,420 held-out stock-days (32 stocks, 795 trading sessions), the full chart CNN called **50.22%** correctly. Always calling up scored **52.29%**. The paired accuracy difference was -2.07 percentage points (95% block-bootstrap interval -3.48 to -0.63). LightGBM called up on 93.94% of days: its higher hit rate than the CNN did not translate into better-than-baseline accuracy.

| Method | Calls | Accuracy | Always up on those calls | ROC-AUC |
|---|---:|---:|---:|---:|
| Always up | 25,420 | 52.29% | 52.29% | 0.500 |
| LightGBM · numeric | 25,420 | 52.17% | 52.29% | 0.501 |
| Logistic regression · numeric | 25,420 | 50.63% | 52.29% | 0.492 |
| ResNet-18 · candles only | 25,420 | 50.52% | 52.29% | 0.503 |
| ResNet-18 · candles + volume + indicator lines | 25,420 | 50.22% | 52.29% | 0.502 |
| Repeat the last candle’s direction | 25,420 | 48.81% | 52.29% | 0.487 |
| Textbook OHLC rules (signal days only) | 1,506 | 47.81% | 53.52% | 0.481 |
| Image pattern classifier (signal days only) | 3,556 | 50.48% | 52.95% | 0.506 |

The pattern methods abstain on different days; their last two rows are not a paired comparison with each other. ROC-AUC of 0.500 means chance-level ranking. These tests measure direction, not profitability.

## Two different tests

1. **The model in the submitted report.** The saved chart CNN and numerical models were trained for **five sessions**, not one. `rescore.py` leaves their 2,000 exported test predictions unchanged and matches each ticker and chart-end date to the next session's Yahoo Finance adjusted close. The original prices and labels excluded five-day moves of 1% or less in either direction. This retrospective sample therefore cannot estimate accuracy across *all* trading days. A score above 0.5 is an up call; the exported probabilities have four-decimal precision.
2. **Training for one session.** `benchmark.py` selects 32 names with a fixed seed (5554) from the 476 project symbols represented in the export, without using next-day labels to choose stocks. It uses every eligible test window, including small and flat returns. It samples up to 30,000 training windows ending from 2010 through June 2021; validation is July 2021–December 20, 2022, and the test uses 2023 through March 6, 2026. A label must resolve within its split. The SPY trading calendar is used throughout: a missing stock quote is not replaced with a later quote. This is a later-period test on the same stocks, not a test on unseen companies or a point-in-time index membership study.

### What is compared on the daily panel?

- **Computer vision:** Two ImageNet-pretrained ResNet-18s, both trained end to end on the one-session label. The project's renderer draws either 20 days of candles alone (**C**) or candles, volume, three moving averages and Bollinger bands (**CVI**). This smaller local run uses 112×112 inputs, three epochs, AdamW (peak learning rate 0.0003) and the original ImageNet normalization. The checkpoint is chosen by validation AUC, not test accuracy.
- **Numerical models:** Logistic regression and LightGBM see the same ticker-dates, training windows and past bars/indicators as CVI, but as numbers. Features are 20 values for each of OHLC, relative volume, MA5/60/120 and both Bollinger bands. Numeric price features are scaled by the last close; logistic regression's standardization is fitted on training data only. LightGBM's tree count is selected on validation AUC. Neither model receives ticker, date or future returns as features.
- **Trading rules:** A last-green-candle rule calls up if today's close exceeds its open. The project's named bullish/bearish rules trade less often: both the OHLC rule detector and the original 224×224 pattern-recognition CNN abstain for `none` and `doji`. Their accuracies are measured only on their own call dates, against the always-up accuracy on those same dates.
- **Uncertainty:** Intervals for differences in accuracy use 2,000 paired bootstraps of 20 consecutive trading sessions, keeping all tickers from each date together. They describe uncertainty over dates in this particular panel, not over all stocks, training seeds or market regimes.

## Reproduce or audit

From this directory, using Python with NumPy, pandas, scikit-learn, PyTorch, torchvision and LightGBM:

```text
python prices.py
python rescore.py
python benchmark.py
python check_results.py
python plot.py
```

`NEXT_DAY_CACHE` can point to a persistent quote-cache directory. No credentials or cloud instance are required. The daily CNN training is faster with a local CUDA GPU. This run used NumPy 1.21.6, pandas 1.3.5, scikit-learn 1.0.2, LightGBM 3.3.5, torch 1.13.1 and torchvision 0.14.1. Yahoo Finance can revise history. The per-row returns, scores and test dates used for the results are included below.

- [Original forecasts rescored on next-session outcomes](results/archived_scores.json) · [per-row CSV](results/archived_predictions_next_day.csv)
- [Daily-panel metrics and intervals](results/daily_panel.json) · [all held-out calls and outcomes, gzip CSV](results/daily_panel_predictions.csv.gz)
- The five-day results are in the final report (`final_report/index.html`). Its 96.6% result is **pattern recognition**, not return direction.
- [Summary figure](results/next_day.png), also shown in the report's supplementary one-day section.

**Comparison with published chart methods.** [Kusuma et al., §§5.1–5.2](https://arxiv.org/html/1903.12258v1) report 92.2% on their Taiwan sample and 92.1% on their Indonesia sample with chart CNNs. Those are author-reported best configurations on different stocks, periods and rendered inputs, not measurements on our US holdout. Other results measure a different target entirely: [Duong et al., Tables III–IV](https://arxiv.org/pdf/2501.12239) report 70.1% for VGG16 on Apple *strong vs. weak trend* labels, not *next close up vs. not up*. [Jiang, Kelly and Xiu](https://economics.yale.edu/research/re-imagining-price-trends) study chart-based return forecasts and portfolios; portfolio performance is not a next-session hit rate.

**Provenance:** AI-assisted follow-up requested after the original report and described in the report's generative-AI statement. The figures are calculated from archived model outputs or fresh local model runs; the five-day experiments were not re-run or changed.
