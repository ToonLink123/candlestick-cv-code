import json, os, sys, html

RES = sys.argv[1] if len(sys.argv) > 1 else 'results'
DST = sys.argv[2] if len(sys.argv) > 2 else 'report'
S = json.load(open(os.path.join(RES, 'summary.json')))
P = lambda x, d=1: f'{100 * x:.{d}f}%'
F3 = lambda x: f'{x:.3f}'
mt = {r['model']: r for r in S['matched_test']}
runs = {r['name']: r for r in S['runs']}
pc, ps, pn = S['pattern_cnn'], S['pattern_strategy'], S.get('pattern_natural', {})
PAT = ['none', 'doji', 'hammer', 'shooting_star', 'bullish_engulfing', 'bearish_engulfing', 'morning_star', 'evening_star']
cnn, lg, lr, au, mlp = mt['sp500_up'], mt['lgbm'], mt['logreg'], mt['always_up'], mt.get('mlp_300k')
ci = S.get('auc_ci', {}); dci = S.get('auc_diff_vs_cnn_ci', {})
sp = S['sp500_up']; s6 = S.get('sp500_6cls', {})
gc = S.get('gradcam', {})
ntest = cnn['n']


def cite(*n):
    return '[' + ', '.join(f'<a href="#ref{i}">{i}</a>' for i in n) + ']'


NOTES = []


def fn(text):
    NOTES.append(text)
    i = len(NOTES)
    return f'<sup class="fn"><a href="#fn{i}" id="fnref{i}">{i}</a></sup>'


def fig(src, cap, w='100%'):
    return f'<figure><img src="figs/{src}" style="max-width:{w}" alt="{html.escape(cap[:120])}"><figcaption>{cap}</figcaption></figure>'


def table(head, rows, cls=''):
    h = ''.join(f'<th>{c}</th>' for c in head)
    b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def ci_txt(k):
    return f' (95% CI {ci[k][0]:.3f}&ndash;{ci[k][1]:.3f})' if k in ci else ''


rule_rows = {r['pattern']: r for r in ps['rules_all_rows']}
cnn_rows = {r['pattern']: r for r in ps['cnn_test_rows']}
base_all = ps['base_all']
rs_all, rs_te, cs_te = ps['rules_signal_all'], ps['rules_signal_test'], ps['cnn_signal_test']
bull_pats = ['hammer', 'bullish_engulfing', 'morning_star']; bear_pats = ['shooting_star', 'bearish_engulfing', 'evening_star']
n_rule_signals = sum(rule_rows[p]['n'] for p in bull_pats + bear_pats)
abl = {k: runs[k] for k in runs if k.startswith('abl_')}
cnn_vs_lgbm = dci.get('lgbm')
if cnn_vs_lgbm and cnn_vs_lgbm[1] <= 0 <= cnn_vs_lgbm[2]:
    cmp_txt = (f'The difference in AUC between the image CNN and LightGBM is {cnn_vs_lgbm[0]:+.3f} with a 95% date-block-bootstrap '
               f'interval of [{cnn_vs_lgbm[1]:+.3f}, {cnn_vs_lgbm[2]:+.3f}], which includes zero, so the two approaches are statistically indistinguishable.')
elif cnn_vs_lgbm:
    better = 'higher' if cnn_vs_lgbm[0] > 0 else 'lower'
    cmp_txt = (f'The image CNN\'s AUC is {better} than LightGBM\'s by {abs(cnn_vs_lgbm[0]):.3f} (95% date-block-bootstrap interval '
               f'[{cnn_vs_lgbm[1]:+.3f}, {cnn_vs_lgbm[2]:+.3f}]); the difference is statistically detectable but tiny in absolute terms.')
else:
    cmp_txt = ''
best_val = max(h['val_sel'] for h in sp['history'])
if 'scratch_100000' in runs and 'size_100000' in runs:
    a_, b_ = runs['size_100000'], runs['scratch_100000']
    scratch_txt = (f"With 100k training charts, ImageNet initialisation gave validation/test AUC {a_['val_auc']:.3f}/{a_['test_auc']:.3f} and random initialisation {b_['val_auc']:.3f}/{b_['test_auc']:.3f}: "
                   'pre-trained features do not make a difference when there is little signal to find.')
else:
    scratch_txt = ''
best_ep = [h['epoch'] for h in sp['history'] if h['val_sel'] == best_val][0]
last_tr = sp['history'][-1]['train_loss']

css = """
*{box-sizing:border-box} body{margin:0;background:#fff;color:#333;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;line-height:1.65;font-size:16px}
main{max-width:960px;margin:0 auto;padding:48px 28px 64px}
header{border-bottom:1px solid #eee;padding-bottom:24px;margin-bottom:32px}
.kicker{font-size:14px;font-weight:500;color:#666;margin:0 0 12px}
h1{font-size:44px;line-height:1.15;font-weight:600;letter-spacing:-.02em;margin:0}
.authors{font-size:18px;font-weight:600;margin:20px 0 2px}.affil{color:#666;margin:0}
h2{font-size:26px;font-weight:600;border-bottom:1px solid #eee;padding-bottom:8px;margin:44px 0 14px}
h3{font-size:19px;font-weight:600;margin:28px 0 8px}
a{color:#003399}
figure{margin:26px 0;text-align:center} figure img{width:100%;height:auto;border:1px solid #f0f0f0;border-radius:4px}
figcaption{font-size:14px;color:#666;margin-top:10px;line-height:1.55;text-align:left}
.tw{overflow-x:auto;margin:18px 0} table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border-bottom:1px solid #e6e6e6;padding:6px 9px;text-align:left;vertical-align:top} th{background:#fafafa;font-weight:600}
td.n,th.n{text-align:right}
.abstract{background:#f8f9fb;border-left:4px solid #003399;padding:16px 20px;border-radius:4px}
.fn{font-size:11px;vertical-align:super;line-height:0}.fn a{text-decoration:none}
.footnotes{border-top:1px solid #eee;margin-top:32px;padding-top:8px;font-size:13.5px;color:#444}
.footnotes ol{padding-left:22px}.footnotes li{margin-bottom:6px}
.small{font-size:14px;color:#555} code{background:#f4f4f4;padding:1px 5px;border-radius:3px;font-size:14px}
pre{background:#f6f8fa;padding:12px 14px;border-radius:4px;overflow-x:auto;font-size:13px;line-height:1.45}
ol.refs li{margin-bottom:6px;font-size:14.5px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px} @media(max-width:720px){.grid2{grid-template-columns:1fr} h1{font-size:32px}}
"""

pat_tab = table(['Pattern (last candle)', 'Rule (simplified from Nison ' + cite(5) + ')', 'Textbook meaning', 'Test F1'],
    [['none', 'none of the rules below fire', '&ndash;', F3(pc['f1'][0])],
     ['doji', 'body &le; 10% of the day\'s high&ndash;low range', 'indecision', F3(pc['f1'][1])],
     ['hammer', 'prior 5-day downtrend; small body (10&ndash;35% of range); lower shadow &ge; 2&times; body; upper shadow &le; 10% of range', 'bullish reversal', F3(pc['f1'][2])],
     ['shooting star', 'prior 5-day uptrend; small body; upper shadow &ge; 2&times; body; lower shadow &le; 10% of range', 'bearish reversal', F3(pc['f1'][3])],
     ['bullish engulfing', 'downtrend; red candle followed by a larger green body that engulfs it', 'bullish reversal', F3(pc['f1'][4])],
     ['bearish engulfing', 'uptrend; green candle followed by a larger red body that engulfs it', 'bearish reversal', F3(pc['f1'][5])],
     ['morning star', 'downtrend; long red candle, small-bodied candle, green candle closing above the first body\'s midpoint', 'bullish reversal', F3(pc['f1'][6])],
     ['evening star', 'uptrend; long green candle, small-bodied candle, red candle closing below the first body\'s midpoint', 'bearish reversal', F3(pc['f1'][7])]])

strat_rows = []
for p in bull_pats + bear_pats:
    r, c = rule_rows[p], cnn_rows.get(p)
    strat_rows.append([p.replace('_', ' '), 'up' if p in bull_pats else 'down', f"{r['n']:,}", P(r['p_up']), f"{r['mean_ret']:+.2f}%",
                       f"{c['n']:,}" if c else '&ndash;', P(c['p_up']) if c else '&ndash;'])
strat_rows.append(['<i>all windows (base rate)</i>', '&ndash;', f"{sum(r['n'] for r in ps['rules_all_rows']):,}", P(base_all),
                   f"{sum(r['n']*r['mean_ret'] for r in ps['rules_all_rows'])/sum(r['n'] for r in ps['rules_all_rows']):+.2f}%", '&ndash;', P(rs_te['base_p_up'])])
strat_tab = table(['Pattern', 'Textbook call', 'n (rules, 2010&ndash;26)', 'P(up in 5 days)', 'Mean 5-day return', 'n (CNN, test)', 'P(up) (CNN, test)'], strat_rows)

main_rows = []
for r in S['matched_test']:
    k = r['model']
    main_rows.append([r['label'], P(r['acc']), F3(r['auc']) + (f"<br><span class='small'>[{ci[k][0]:.3f}, {ci[k][1]:.3f}]</span>" if k in ci else ''),
                      F3(r['macro_f1']), P(r['up_rate'])])
main_tab = table(['Model (input)', 'Accuracy', 'ROC-AUC [95% CI]', 'Macro-F1', 'Predicted "up" rate'], main_rows)

cm = sp['test']['confusion']
prf_tab = table(['', 'Precision', 'Recall', 'F1', 'Support'],
    [['down', F3(sp['test']['precision'][0]), F3(sp['test']['recall'][0]), F3(sp['test']['f1'][0]), f'{cm[0][0]+cm[0][1]:,}'],
     ['up', F3(sp['test']['precision'][1]), F3(sp['test']['recall'][1]), F3(sp['test']['f1'][1]), f'{cm[1][0]+cm[1][1]:,}']])

run_rows = []
order = ['sp500_up', 'size_300000', 'size_100000', 'size_30000', 'size_10000', 'lr_1e-4', 'lr_1e-3', 'scratch_100000', 'sp500_6cls',
         'abl_C_20', 'abl_CV_20', 'abl_CVI_20', 'abl_CVI_5', 'abl_CVI_60']
desc = {'sp500_up': 'dataset images, all 923,919 train charts, lr 3e-4', 'size_300000': 'dataset images, 300k charts', 'size_100000': 'dataset images, 100k charts (reference for lr / init)',
        'size_30000': 'dataset images, 30k charts', 'size_10000': 'dataset images, 10k charts', 'lr_1e-4': '100k charts, lr 1e-4', 'lr_1e-3': '100k charts, lr 1e-3',
        'scratch_100000': '100k charts, random init (no ImageNet)', 'sp500_6cls': 'dataset images, 6-class target, 300k (AUC = up vs down from summed probabilities)',
        'abl_C_20': 'our charts: candles only, 20 days', 'abl_CV_20': 'our charts: candles + volume, 20 days', 'abl_CVI_20': 'our charts: candles + volume + MA5/60/120 + Bollinger, 20 days',
        'abl_CVI_5': 'our charts: CVI, 5-day window', 'abl_CVI_60': 'our charts: CVI, 60-day window'}
for k in order:
    if k in runs:
        r = runs[k]
        run_rows.append([k, desc[k], F3(r['val_auc']), F3(r['test_auc']), P(r['test_acc']), P(r['test_majority']), f"{r['time_min']:.0f}"])
run_tab = table(['Run', 'Setting', 'Val AUC', 'Test AUC', 'Test acc.', 'Majority acc.', 'Minutes'], run_rows)

gain = S.get('top_gain_lgbm') or {}
top_feats = ', '.join(f'<code>{k}</code>' for k in list(gain)[:6])
last3 = gc.get('pattern_cam_last3_frac', {})
last3_mean = sum(last3.values()) / len(last3) if last3 else None
l25 = gc.get('sp500_up_cam_last25pct_frac')
cvi25 = gc.get('abl_CVI_20_cam_last25pct_frac')

ND_DIR = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'next_day', 'results')
nd = na = None
if os.path.exists(os.path.join(ND_DIR, 'daily_panel.json')):
    nd = json.load(open(os.path.join(ND_DIR, 'daily_panel.json')))
    na = json.load(open(os.path.join(ND_DIR, 'archived_scores.json')))


def next_day_section():
    if nd is None:
        return ''
    m, o = nd['metrics'], na['methods']
    d1 = nd['cnn_minus_always_up']
    aucs = [m[k]['auc'] for k in ('logistic', 'lightgbm', 'resnet18_C', 'resnet18_CVI')]
    n_orig = o['original_cnn']['n']
    return f"""
<h3>Supplementary experiment &mdash; a one-day horizon</h3>
<p>A smaller side test was whether the next trading session is easier to predict. The target is to determine if the session adjusted close is higher than today's with no filtering of small moves. The test used {nd['stocks_scored']} random stocks with data from 2010 to 2021, validation from July 2021 to December 2022, and test stock days from January 2023 to March 2026. Every label resolves inside its own split and all models see the same windows and labels.</p>
<p>The answer is the same as with the models that predicted five days. The full-chart CNN was right on {P(m['resnet18_CVI']['accuracy'])} of test days and the candles-only CNN on {P(m['resnet18_C']['accuracy'])}, below the {P(m['always_up']['accuracy'])} of always guessing up. The full chart CNN had a paired difference of {d1['difference_pp']:+.2f} and logistic regression reached {P(m['logistic']['accuracy'])} and LightGBM {P(m['lightgbm']['accuracy'])}. LightGBM's lead over the CNN comes from predicting up on {P(m['lightgbm']['predicted_up'])} of days. All four learned models have test AUCs between {min(aucs):.3f} and {max(aucs):.3f}. The pattern signals were right on {P(m['rule_patterns']['accuracy'])} (rules, {m['rule_patterns']['n']:,} signal days) and {P(m['image_patterns']['accuracy'])} (CNN-detected, {m['image_patterns']['n']:,} signal days) of the days they fired, versus {P(m['rule_patterns']['always_up_same_rows'])} and {P(m['image_patterns']['always_up_same_rows'])} for guessing &ldquo;up&rdquo; on the same days. The report's five-day CNN was 0.4% behind always guessing up. For comparison, Kusuma et al. {cite(20)}{fn('Kusuma, R. M. I., Ho, T.-T., Kao, W.-C., Ou, Y.-Y., Hua, K.-L. “Using Deep Learning Neural Networks and Candlestick Chart Representation to Predict Stock Market.” arXiv:1903.12258, 2019.')} report up to 92% next-day accuracy with chart CNNs on Taiwanese and Indonesian stocks; their market, period and evaluation protocol differ from the US so no further research was explored.</p>
{fig('next_day.png', f'Left: accuracy of every method trained and tested on the next-session target. Right: the report&rsquo;s five-day models scored against the next session on their {n_orig:,} exported test charts.')}
"""
cvi25_txt = f' ({P(cvi25)} of the horizontal attention on the last quarter of the window, against 25% for uniform attention)' if cvi25 is not None else ''

body = f"""
<header>
<p class="kicker">Fall 2026 &middot; ECE 4554/5554 Computer Vision &middot; Final Project Report</p>
<h1>Can Candlestick Charts Predict Stock Price Movements?</h1>
<p class="authors">Eshan Agarwal</p>
<p class="affil">Virginia Tech &middot; ECE 4554/5554 Computer Vision</p>
</header>

<section><h2>Abstract</h2><div class="abstract">
<p>Many traders believe that candlestick charts contain visual patterns that predict where a stock price will go next. I fine tuned an ImageNet-pretrained ResNet-18 to recognise eight classic candlestick patterns, convert the patterns into trading signals, and predict a stock's 5-day movement directly from S&amp;P 500 chart images and compare it with logistic regression. The CNN recognises patterns at {P(pc['acc'])} accuracy, but neither the patterns nor the CNN's direct predictions forecast the future as the CNN reached a ROC-AUC of {F3(cnn['auc'])} and {P(cnn['acc'])} accuracy.</p></div></section>

<section><h2>Teaser Figure</h2>
<figure><img src="figs/teaser.png" style="max-width:100%" alt="Teaser figure: Grad-CAM heat maps of the pattern CNN and of the up/down CNN, and test accuracy of the pattern classifier and the 5-day direction classifiers against their naive baselines"></figure>
</section>

<section><h2>Introduction</h2>
<p>Candlestick charts show each trading day with four prices: open, high, low and close. Green shows when the price rises and red is when they dip. Chart reading is a skill that is acquired over the course of reading thousands of graphs and experience. It is speculative if it has any value in predicting prices, but experienced traders have custom shapes such as hammers, dojis, engulfing patterns, morning and evening stars that show reversals. The use of Candlestick in AI is the automate chart screening and help others understand if they are an accurate predictor at all.</p>
<p>The efficient market hypothesis should support that publicly visible price patterns should not predict future returns{fn('Fama, E. F. “Efficient Capital Markets: A Review of Theory and Empirical Work.” Journal of Finance 25(2), 1970.')}. Studies on candlestick trading on US stocks had no value after accounting for risk and costs {cite(15)}{fn('Marshall, B. R., Young, M. R., Rose, L. C. “Candlestick Technical Trading Strategies: Can They Create Value for Investors?” Journal of Banking and Finance 30(8), 2006.')}. Lo Mamaysky and Wang found detected chart patterns from candlesticks had some information {cite(10)}{fn('Lo, A. W., Mamaysky, H., Wang, J. “Foundations of Technical Analysis.” Journal of Finance 55(4), 2000.')} and CNNs trained on price chart images can predict returns {cite(11, 4)}{fn('Sezer, O. B., Ozbayoglu, A. M. “Algorithmic Financial Trading with Deep CNNs.” Applied Soft Computing 70, 2018; Jiang, J., Kelly, B., Xiu, D. “(Re-)Imag(in)ing Price Trends.” Journal of Finance 78(6), 2023.')}.</p>
<p><b>What is new in my project:</b> Previously it was common to use pattern rules to train a CNN end to end on returns. However, I compare the image model and numerical models on the same samples, labels, and splits. I also compare visual information and window length the CNN uses with Grad-CAM {cite(3)}.</p>
</section>

<section><h2>Approach</h2>
{fig('pipeline.png', 'Overview of our pipeline. Yahoo Finance prices feed our own chart renderer, our rule-based pattern labeller and our numerical feature extractor.')}

<h3>Data</h3>
<p><b>SP500-Chart-Dataset</b> {cite(1)}{fn('Ahn, J. SP500-Chart-Dataset: A Large-Scale Candlestick Chart Image Dataset for Financial Image Classification. Yonsei University, 2025. CC BY 4.0.')}. Each of the images show over 20 trading days of one of 501 S&amp;P&nbsp;500 stocks. Each image is composed of candlesticks, a volume panel, 5/60/120 day moving averages and 20 day Bollinger band. The prices are normalised to the first close of the window. For the main binary task I merged the bins into <i>down</i> and <i>up</i>. The final validation set out of the end of the training period, so no model ever sees the future during training or model selection:</p>
{table(['Split', 'Window end dates', 'Charts', 'Fraction "up"'], [['train', '2010-07 &ndash; 2021-06', '923,919', '57.6%'], ['validation', '2021-07 &ndash; 2022-12-20', '146,543', '51.6%'], ['test', '2023-01 &ndash; 2026-03', '301,890', '54.8%']])}
<p><b>Prices.</b> I downloaded split and dividend adjusted daily OHLCV data for the same stocks with yfinance {cite(12)}. 490 of the 501 tickers were available for use. I used the charts to match the dataset by ticker and date and the 5 day predictions agree with the dataset label on 99.99% of the samples which shows the numbers and images are representing the same windows.</p>

<h3>Our candlestick renderer and pattern labels</h3>
<p>To control what is shown the project uses a custom NumPy renderer (<code>render.py</code>). <code>render.py</code> draws a 224&times;224 chart into the array, this was needed to be quick enough to render each training image on the fly inside the PyTorch data loader instead of PNGs that would take up too much storage. It can draw candles as <b>C</b>, candles with a volume panel or <b>CV</b>, or the 5/60/120 day moving averages as <b>CVI</b>. This covers seven textbook patterns that are the basics of candlestick pattern detection that are simplified from Nison's descriptions {cite(5)}{fn('Nison, S. Japanese Candlestick Charting Techniques, 2nd ed. New York Institute of Finance, 2001.')}. A chart's label is the pattern that completes on its last candle:</p>
{pat_tab}
<p>The initial plan was to use labelled pattern images from Kaggle, Roboflow and FinVQA {cite(14)}. Instead I decided to generate charts from real data with these rules to give more exact results that are reproducible and can be more updated as the market continues and fluctuates (the market for technology in particular is very volatile). FinVQA labels patterns with algorithmic detectors similar to how I decided to go about producing the charts.</p>

<h3>CNN</h3>
<p>The models are ResNet-18 {cite(2)}, which are pretrained on ImageNet {cite(13)}. The final layer is replaced by a 2/6/8 way classifier and fine-tuned end to end in PyTorch {cite(7)}. The inputs as mentioned earlier are resized to 224&times;224 and normalised with ImageNet statistics. There is no data augmentation as color jitter cuts off recent candles and messes up the green red code that is needed. AdamW {cite(17)} was used for training with a weight decay of 0.01 and a one cycle learning rate schedule {cite(18)} with a batch size 256 and bfloat16 mixed precision. These values were set from common fine tuning practice and then checked with the learning-rate, data-size and initialisation sweeps reported below.</p>

<h3>Numerical baselines</h3>
<p>Each matched chart has 112 features. From the window the chart shows 20 opens, highs, lows, and closes relative to the last close, 20 log volume ratios, and 12 indicators. I trained logistic regression, two layer MLP, scikit learn {cite(8)} and LightGBM {cite(6)}{fn('Ke, G. et al. “LightGBM: A Highly Efficient Gradient Boosting Decision Tree.” NeurIPS 2017.')} for grid tree size, minimum leaf size and column subsampling with early stopping on validation AUC. There are also four baselines: random guessing, predicting up, 20 day, 5 day reversal.</p>

<h3>Grad-CAM</h3>
<p>Grad-CAM {cite(3)}{fn('Selvaraju, R. R. et al. “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.” ICCV 2017.')} is in the file <code>gradcam.py</code> with forward and backwards hooks on ResNet-18 last convolutional stage. The feature maps are weighted by their spatially averaged gradients with respect to the predicted class score and passed through a ReLU and upscaled to the input resolution. The Grad-CAM is averaged over and compared to a horizontal profile to see how much attention each day of the window receives.</p>

<h3>Implementation and attribution</h3>
<p>I used the chart images and labels from the SP-500 dataset {cite(1)}, torchvision's ResNet-18 and ImageNet weights {cite(2,7,13)}, yfinance {cite(12)}, and scikit-learn and LightGBM for the numerical models {cite(8,6)}. NumPy, pandas, PyArrow and Matplotlib handled rendering, data preparation and plotting. The chart images were rendered with mplfinance {cite(19)} and my pattern thresholds follow the conventions of TA-Lib's <code>CDL</code> functions {cite(16)}.</p>

<h3>Obstacles and judgment calls</h3>
<p><b>Scale.</b> The dataset is 27&nbsp;GB of PNGs. I unpacked the parquet shards once into a single memory-mapped byte blob per split so that 44 loader processes could decode images in parallel; one epoch over all 924k training charts takes about {sp['train_time_s']/60/3:.0f} minutes including validation.</p>
<p><b>Distribution shift.</b> 57.6% of training windows go up but only 51.6% of validation windows (the 2022 bear market) and 54.8% of test windows. Accuracy is therefore dominated by how often a model says &ldquo;up&rdquo;, so I treat <b>ROC-AUC</b>, which does not depend on a threshold or on the base rate, as the main metric and always show the majority-class baseline next to accuracy.</p>
<p><b>Overlapping windows.</b> Consecutive charts share 19 of 20 candles and their 5-day labels overlap, so the effective number of independent samples is much smaller than the raw count; I compute confidence intervals with a bootstrap that resamples whole trading days. For the same reason, the labels of the last few training windows reach into the first days of the validation period; this can only make validation scores slightly optimistic, while the test period is separated from both by the 10-day embargo.</p>
<p><b>Rare patterns.</b> 83% of windows contain no pattern and morning/evening stars occur in about 0.3% of windows, so I trained the pattern CNN on a balanced set (up to 6,000 per class) and then also evaluated it on the natural, unbalanced distribution.</p>
<p><b>Missing data.</b> Eleven tickers had no Yahoo data; I dropped them for the experiments that need prices.</p>
</section>

<section><h2>Experiments and Results</h2>
{fig('dataset_samples.png', 'One SP500-Chart-Dataset test chart from each return class. The label is the return over the five trading days after the last candle, which the chart does not show.')}
{fig('render_variants.png', 'The same 20-day AAPL window in each input representation I tested: the dataset&rsquo;s mplfinance chart and my renderer with candles only (C), + volume (CV), + moving averages and Bollinger band (CVI), and CVI with 5- and 60-day windows.')}

<h3>Experiment 1 &mdash; Can a CNN recognise candlestick patterns?</h3>
<p>The balanced pattern dataset contains 44,869 training, 4,800 validation and 11,612 test charts. The training data is from July 2021 and before while the testing data uses 2023-2026. The CNN reaches {P(pc['acc'])} test accuracy after six epochs and macro-F1 {F3(pc['macro_f1'])} against a chance level of 12.5%. The hardest class is none when the CNN will start to make mistakes. Most commonly it would call a last candle one of the advanced shapes more experienced professionals will use such as a doji, hammer or shooting star, which happens when that candle is close to one of the rule thresholds. Grad-CAM charts show that the network solves the task on average {P(last3_mean)} of the horizontal attention falls on the last three candles which only make up for 15% of the image. The heat maps sit on the right edge of the chart which defines the patterns.</p>
{fig('pattern_confusion.png', f"Left: confusion matrix on the balanced test set (rows = true class, row-normalised). Right: the same model on every chart of the test period ({sum(r['n'] for r in ps['cnn_test_rows']):,} charts, natural class frequencies).")}
{fig('gradcam_patterns.png', 'Grad-CAM for correctly classified test charts, two per class. The dashed line marks the last three candles.')}

<h3>Experiment 2 &mdash; Do recognised patterns predict the next five days?</h3>
<p>Using traditional or textbook trading rules, a bullish pattern predicts up and bearish predicts down. This was applied when predicting the next 5 days. The rule detection patterns on 1.8+ million windows was scored from 2010-2026 and the CNN detected patterns on every chart of the 2023-2026 test period. The stocks consistently rose after {P(rs_all['bull_hit'])} bullish and {P(1 - rs_all['bear_hit'])} bearish patterns which is the same as the base rate of {P(base_all)}. The patterns were only right {P(rs_all['dir_acc'])} using the rules and {P(cs_te['dir_acc'])} when using the CNN. This is worse than a coin flip because bearish calls are wrong as the market rises more than it falls.</p>
{fig('pattern_strategy.png', 'Probability that the price is higher five trading days after each pattern (95% confidence intervals; they are optimistic because neighbouring windows overlap). Green bars should be above the dashed base rate and red bars below it if the patterns worked; they are not.')}
{strat_tab}

<h3>Experiment 3 &mdash; Predicting the 5-day direction directly from chart images</h3>
<p>The CNN learns from visual features by training it end to end on binary up/down label using all the training charts over 3 epochs. The training loss falls to {last_tr:.3f} but validation AUC peaks at {F3(best_val)} after {best_ep:.1f} epochs and then declines. The network is memorizing previous years instead of finding patterns or generalizing rules. The model hit {P(sp['test']['acc'])} accuracy and ROC-AUC {F3(sp['test']['auc'])} when testing with data from 2023 to 2026. The 6-class version of the task behaves the same way: {P(s6['acc'])} accuracy versus {P(s6['majority_acc'])} for the majority class and a direction AUC of {F3(s6['dir_auc'])}.</p>
{fig('sp500_curves.png', 'Training loss keeps decreasing while validation loss rises and validation AUC stays near 0.5 (left, middle). Right: row-normalised test confusion matrix.')}
{prf_tab}
{fig('sp500_6cls_confusion.png', 'Six-class confusion matrix on the test set.', '62%')}

<h3>Experiment 4 &mdash; Images versus numbers on identical samples</h3>
<p>All the models are close to chance. The best numerical model, LightGBM, reaches AUC {F3(lg['auc'])}. The image CNN reaches {F3(cnn['auc'])}. The difference in the AUC is 0.004 which is statistically indistinguishable. On the validation years or 2021-2022 the models did better, AUC {F3(S['numeric_val']['logreg']['auc'])} for logistic regression, {F3(S['numeric_val']['lgbm']['auc'])} for LightGBM and {F3(sp['val']['auc'])} for the image CNN. It did not perform as well into the test period and LightGBM's early stopping kept only {S.get('lgbm_best_iter', '?')} trees which implied that nothing in the features was a signal or generalized by the model. The most used features were {top_feats}. No model beat always predicting up and any model that predicted down lost accuracy because the market is always rising.</p>
{fig('main_comparison.png', 'Accuracy and ROC-AUC of every model on identical test samples. Dashed lines: always-up accuracy (left) and chance AUC (right).')}
{main_tab}
{fig('deciles_monthly.png', 'Left: mean realised 5-day return in each decile of predicted P(up). Right: monthly test accuracy follows the fraction of up moves in each month almost exactly.')}

<h3>Which visual information matters? Parameters and ablations</h3>
<p>The CNNs were trained on 300k training charts and 2 epochs: candles only (C), + volume (CV), + indicators (CVI), and CVI with 5/60 day windows. The number of training charts and learning rate and initialisation of ImageNet versus random was all varied. Using real data to make real signals allows access to more data as time passes. However, test AUC stays between {min(r['test_auc'] for r in runs.values()):.3f} and {max(r['test_auc'] for r in runs.values()):.3f} in all of the CNN runs and never exceeds {max(r['val_auc'] for r in runs.values()):.3f}. This shows that more data and longer windows do not help as much as initially thought. ImageNet initialisation gave validation/test AUC 0.530/0.503 and random initialisation 0.522/0.506: pre-trained features do not make a difference when there is little signal to find.</p>
{fig('param_sweeps.png', 'Validation (2021&ndash;22) and test (2023&ndash;26) AUC as a function of training-set size (left), learning rate and initialisation (middle), and the visual information and window length given to the CNN (right).')}
{run_tab}
{next_day_section()}
<h3>Discussion of trends</h3>
<p>The pattern label is a deterministic function of the pixels on the right side of the chart, the CNN learns it quickly and generalises to new stocks and years. The biggest issue how the five day returns of large US stocks are better determined by news and any simple, visible regularity would be traded away, as the efficient market hypothesis {cite(9)}{fn('Fama, E. F. “Efficient Capital Markets: A Review of Theory and Empirical Work.” Journal of Finance 25(2), 1970.')} predicts. Previous studies found that predictability {cite(4)}{cite(10)} used earlier periods and aggregate statistics instead of per chart classification on a recent test period as I have done so the difference or CNN not predicting correctly is to be somewhat expected. The large gap between falling training loss and flat validation AUC and sensitivity of accuracy to the base rate shows why careful temporal splits are important as they prevent overlapping windows when making the train/test split from the data.</p>
</section>

<section><h2>Qualitative Results</h2>
<p>Below are examples of successes and failures. For pattern recognition, most mistakes involve the none class and the single candle patterns, where a last candle sits close to a rule threshold. For direction prediction, correct and incorrect high confidence calls look alike. For confident down calls the heat map usually sits on large recent candles and volume spikes, so the network seems to associate recent changes with a coming decrease. For up calls it often highlights the left edge of the chart, where the window starts relative to the moving averages. The accuracy of these calls is only as right as a coin flip.</p>
{fig('pattern_examples.png', 'Pattern CNN on test charts. Top row: correct predictions. Bottom row: errors (title in red).')}
{fig('qualitative_sp500_up.png', 'Up/down CNN on SP500-Chart-Dataset test charts with Grad-CAM: Correct (green) and incorrect (red) calls look alike.')}
{fig('gradcam_mean_sp500_up.png', 'Average Grad-CAM over 2,048 test charts for the up/down CNN trained on dataset images.')}
{fig('gradcam_mean_abl_CVI_20.png', 'The same analysis for the CNN trained on our own CVI renders of the same windows. This network looks mostly at the volume panel at the bottom of the chart and at the most recent days yet its test AUC is just as close to 0.5.')}
</section>

<section><h2>Conclusion</h2>
<p>The computer vision project to determine candlestick charts can predict stock price movements proved to be unsatisfying. A fine tuned ResNet-18 learned to recognise eight classic candlestick patterns with {P(pc['acc'])} accuracy, and Grad-CAM showed it only paid attention to the last few candles where each pattern was predominately defined. However, the patterns did not predict the next five days by either rules or the CNN. Training the CNN to predict direction directly from 1.37 million charts gave a test AUC of {F3(cnn['auc'])}, no better than always guessing up in accuracy and comparable to logistic regression, an MLP and LightGBM trained on the same windows as numbers. Adding volume and indicator lines, changing the window length, the amount of data, the learning rate or the initialisation did not change this conclusion, and neither did shortening the horizon to one day. Candlestick charts are easy for a CNN to read but show it is difficult for the model to analyze and make an accurate prediction from it.</p>
<p>Ideas for improvement include predicting cross-sectional rankings (which stocks will do better than others) instead of absolute direction, longer horizons such as 20 or 60 days (also studied by Jiang et al. {cite(4)}), intraday charts, regularisation that discourages memorising overlapping windows (for example, sampling non-overlapping windows), and combining chart images with news or fundamental data.</p>
</section>

<section><h2>Code and Data</h2>
<p>All source code is available in the public repository <a href="https://github.com/ToonLink123/candlestick-cv-code">github.com/ToonLink123/candlestick-cv-code</a>, which holds the experiment code, the one-day supplementary analysis and the trained model weights. The main entry points are listed below; <code>run_all.sh</code> reproduces every CNN experiment.</p>
<pre>fetch_prices.py        download adjusted OHLCV for the dataset's tickers (yfinance)
sp500_data.py          pack SP500-Chart-Dataset parquet shards into memory-mapped blobs; PyTorch Dataset
render.py              our NumPy candlestick renderer (C / CV / CVI, any window length)
patterns.py            rule-based labeller for 7 candlestick patterns
rendered_data.py       sample tables, on-the-fly rendered Dataset, matching to the SP500 dataset
build_pattern_set.py   balanced pattern-recognition dataset
train.py               ResNet-18 fine-tuning and evaluation (all CNN experiments)
run_all.sh             queue of every CNN experiment in this report
numeric_baseline.py    112 numerical features; logistic regression, MLP, LightGBM, naive baselines
pattern_strategy.py    Experiment 2 (patterns as trading signals)
gradcam.py             Grad-CAM implementation and visualisations
make_figures.py        all figures and summary.json;  build_report.py  this page;  make_video.py  the video
queue_a.sh, queue_b.sh the last runs of run_all.sh, split into two queues so two jobs could share the GPU
next_day/              one-day supplementary experiment: prices.py, rescore.py, benchmark.py, check_results.py, plot.py</pre>
</section>

<section><h2>References</h2><ol class="refs">
<li id="ref1">J. Ahn, &ldquo;SP500-Chart-Dataset: A Large-Scale Candlestick Chart Image Dataset for Financial Image Classification,&rdquo; Yonsei University, 2025. <a href="https://github.com/JaehyunAhn/SP500-Chart-Dataset">GitHub</a>, <a href="https://huggingface.co/datasets/sogosonnet/SP500-Chart-Dataset">Hugging Face</a>. CC BY 4.0.</li>
<li id="ref2">K. He, X. Zhang, S. Ren, J. Sun, &ldquo;Deep Residual Learning for Image Recognition,&rdquo; CVPR 2016. <a href="https://arxiv.org/abs/1512.03385">arXiv:1512.03385</a></li>
<li id="ref3">R. R. Selvaraju et al., &ldquo;Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,&rdquo; ICCV 2017. <a href="https://arxiv.org/abs/1610.02391">arXiv:1610.02391</a></li>
<li id="ref4">J. Jiang, B. Kelly, D. Xiu, &ldquo;(Re-)Imag(in)ing Price Trends,&rdquo; <i>The Journal of Finance</i>, 78(6), 2023.</li>
<li id="ref5">S. Nison, <i>Japanese Candlestick Charting Techniques</i>, 2nd ed., New York Institute of Finance, 2001.</li>
<li id="ref6">G. Ke et al., &ldquo;LightGBM: A Highly Efficient Gradient Boosting Decision Tree,&rdquo; NeurIPS 2017.</li>
<li id="ref7">A. Paszke et al., &ldquo;PyTorch: An Imperative Style, High-Performance Deep Learning Library,&rdquo; NeurIPS 2019. torchvision: <a href="https://github.com/pytorch/vision">github.com/pytorch/vision</a></li>
<li id="ref8">F. Pedregosa et al., &ldquo;Scikit-learn: Machine Learning in Python,&rdquo; <i>JMLR</i> 12, 2011.</li>
<li id="ref9">E. F. Fama, &ldquo;Efficient Capital Markets: A Review of Theory and Empirical Work,&rdquo; <i>The Journal of Finance</i>, 25(2), 1970.</li>
<li id="ref10">A. W. Lo, H. Mamaysky, J. Wang, &ldquo;Foundations of Technical Analysis: Computational Algorithms, Statistical Inference, and Empirical Implementation,&rdquo; <i>The Journal of Finance</i>, 55(4), 2000.</li>
<li id="ref11">O. B. Sezer, A. M. Ozbayoglu, &ldquo;Algorithmic Financial Trading with Deep Convolutional Neural Networks: Time Series to Image Conversion Approach,&rdquo; <i>Applied Soft Computing</i>, 70, 2018.</li>
<li id="ref12">R. Aroussi, yfinance. <a href="https://github.com/ranaroussi/yfinance">github.com/ranaroussi/yfinance</a></li>
<li id="ref13">J. Deng et al., &ldquo;ImageNet: A Large-Scale Hierarchical Image Database,&rdquo; CVPR 2009.</li>
<li id="ref14">FinVQA-Chart. <a href="https://github.com/LPOSP/FinVQA-Chart">github.com/LPOSP/FinVQA-Chart</a></li>
<li id="ref15">B. R. Marshall, M. R. Young, L. C. Rose, &ldquo;Candlestick Technical Trading Strategies: Can They Create Value for Investors?&rdquo; <i>Journal of Banking &amp; Finance</i>, 30(8), 2006.</li>
<li id="ref16">TA-Lib: Technical Analysis Library. <a href="https://ta-lib.org/">ta-lib.org</a></li>
<li id="ref17">I. Loshchilov, F. Hutter, &ldquo;Decoupled Weight Decay Regularization,&rdquo; ICLR 2019.</li>
<li id="ref18">L. N. Smith, N. Topin, &ldquo;Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates,&rdquo; 2019. <a href="https://arxiv.org/abs/1708.07120">arXiv:1708.07120</a></li>
<li id="ref19">mplfinance. <a href="https://github.com/matplotlib/mplfinance">github.com/matplotlib/mplfinance</a></li>
<li id="ref20">R. M. I. Kusuma, T.-T. Ho, W.-C. Kao, Y.-Y. Ou, K.-L. Hua, &ldquo;Using Deep Learning Neural Networks and Candlestick Chart Representation to Predict Stock Market,&rdquo; 2019. <a href="https://arxiv.org/abs/1903.12258">arXiv:1903.12258</a></li>
</ol></section>

<section><h2>AI Usage</h2>
<p>AI was used to help format and code this website. It also provided help during the research process to find papers and check that what I was writing was correct and accurate, and it helped to tune the models as I trained and modified them.</p>
</section>

<!--NOTES-->

"""

notes_items = ''.join(f'<li id="fn{i}">{t} <a href="#fnref{i}">&#8617;</a></li>' for i, t in enumerate(NOTES, 1))
notes_html = f'<section class="footnotes"><h2>Footnotes</h2><ol>{notes_items}</ol></section>' if NOTES else ''
body = body.replace('<!--NOTES-->', notes_html)

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can Candlestick Charts Predict Stock Price Movements? &mdash; ECE 5554 Final Report</title>
<style>{css}</style></head><body><main>{body}</main></body></html>"""
os.makedirs(DST, exist_ok=True)
open(os.path.join(DST, 'index.html'), 'w', encoding='utf-8').write(page)
print('wrote', os.path.join(DST, 'index.html'), len(page), 'bytes')
