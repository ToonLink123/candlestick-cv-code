import json, os, re, shutil, sys

SRC = sys.argv[1] if len(sys.argv) > 1 else 'final_report'
DST = sys.argv[2] if len(sys.argv) > 2 else 'final_report_latex'
S = json.load(open(os.path.join(SRC, 'results', 'summary.json')))
ND = os.path.join(SRC, 'results', 'next_day')
nd = json.load(open(os.path.join(ND, 'daily_panel.json'))) if os.path.exists(os.path.join(ND, 'daily_panel.json')) else None
na = json.load(open(os.path.join(ND, 'archived_scores.json'))) if nd else None
Q = "``up''"


def esc(s):
    rep = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
           '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return re.sub(r'"([^"]*)"', r"``\1''", ''.join(rep.get(c, c) for c in str(s)))


P = lambda x, d=1: f'{100 * x:.{d}f}\\%'
F3 = lambda x: f'{x:.3f}'
N = lambda x: f'{x:,}'
SG = lambda x, f='.3f': '$' + format(x, '+' + f) + '$'
mt = {r['model']: r for r in S['matched_test']}
runs = {r['name']: r for r in S['runs']}
pc, ps, pn = S['pattern_cnn'], S['pattern_strategy'], S.get('pattern_natural')
cnn, lg, au = mt['sp500_up'], mt['lgbm'], mt['always_up']
ci, dci = S.get('auc_ci', {}), S.get('auc_diff_vs_cnn_ci', {})
sp, s6, gc = S['sp500_up'], S['sp500_6cls'], S.get('gradcam', {})
rule_rows = {r['pattern']: r for r in ps['rules_all_rows']}
cnn_rows = {r['pattern']: r for r in ps['cnn_test_rows']}
rs_all, rs_te, cs_te = ps['rules_signal_all'], ps['rules_signal_test'], ps['cnn_signal_test']
bull, bear = ['hammer', 'bullish_engulfing', 'morning_star'], ['shooting_star', 'bearish_engulfing', 'evening_star']
n_all = sum(r['n'] for r in ps['rules_all_rows'])
mean_all = sum(r['n'] * r['mean_ret'] for r in ps['rules_all_rows']) / n_all
best_val = max(h['val_sel'] for h in sp['history'])
best_ep = [h['epoch'] for h in sp['history'] if h['val_sel'] == best_val][0]
last3 = gc.get('pattern_cam_last3_frac', {})
last3_mean = sum(last3.values()) / len(last3) if last3 else None
l25, cvi25 = gc.get('sp500_up_cam_last25pct_frac'), gc.get('abl_CVI_20_cam_last25pct_frac')


def ci_txt(k):
    return f' (95\\% CI {ci[k][0]:.3f}--{ci[k][1]:.3f})' if k in ci else ''


def table(spec, head, rows, caption, label, size=r'\small', full=True):
    body = ' \\\\\n'.join(' & '.join(r) for r in rows)
    env_open = '\\begin{tabularx}{\\linewidth}{' + spec + '}' if full else '\\begin{tabular}{' + spec + '}'
    env_close = '\\end{tabularx}' if full else '\\end{tabular}'
    return ('\\begin{table}[!htbp]\n\\centering\n' + size + '\n\\caption{' + caption + '}\\label{' + label + '}\n' +
            env_open + '\n\\toprule\n' + ' & '.join(head) + ' \\\\\n\\midrule\n' + body +
            ' \\\\\n\\bottomrule\n' + env_close + '\n\\end{table}\n')


def fig(name, caption, label, width=r'\linewidth'):
    return ('\\begin{figure}[!htbp]\n\\centering\n\\includegraphics[width=' + width + ']{figs/' + name + '}\n'
            '\\caption{' + caption + '}\\label{' + label + '}\n\\end{figure}\n')


splits_tab = table('l l r r', ['Split', 'Window end dates', 'Charts', 'Fraction ' + Q],
                   [['train', '2010-07 -- 2021-06', '923,919', '57.6\\%'], ['validation', '2021-07 -- 2022-12-20', '146,543', '51.6\\%'],
                    ['test', '2023-01 -- 2026-03', '301,890', '54.8\\%']],
                   'Temporal splits of the SP500-Chart-Dataset used in all experiments.', 'tab:splits', full=False)

rules = [('none', 'none of the rules below fire', '--'),
         ('doji', "body $\\le$ 10\\% of the day's high--low range", 'indecision'),
         ('hammer', 'prior 5-day downtrend; small body (10--35\\% of range); lower shadow $\\ge 2\\times$ body; upper shadow $\\le$ 10\\% of range', 'bullish reversal'),
         ('shooting star', 'prior 5-day uptrend; small body; upper shadow $\\ge 2\\times$ body; lower shadow $\\le$ 10\\% of range', 'bearish reversal'),
         ('bullish engulfing', 'downtrend; red candle followed by a larger green body that engulfs it', 'bullish reversal'),
         ('bearish engulfing', 'uptrend; green candle followed by a larger red body that engulfs it', 'bearish reversal'),
         ('morning star', "downtrend; long red candle, small-bodied candle, green candle closing above the first body's midpoint", 'bullish reversal'),
         ('evening star', "uptrend; long green candle, small-bodied candle, red candle closing below the first body's midpoint", 'bearish reversal')]
pat_tab = table('l Y l r', ['Pattern', 'Rule (simplified from Nison \\cite{nison})', 'Meaning', 'Test F1'],
                [[a, b, c, F3(pc['f1'][i])] for i, (a, b, c) in enumerate(rules)],
                "Rule-based pattern labels (the pattern that completes on a chart's last candle) and the pattern CNN's per-class F1 on the balanced test set.",
                'tab:patterns')

srows = []
for p in bull + bear:
    r, c = rule_rows[p], cnn_rows.get(p)
    srows.append([esc(p.replace('_', ' ')), 'up' if p in bull else 'down', N(r['n']), P(r['p_up']), SG(r['mean_ret'], '.2f') + '\\%',
                  N(c['n']) if c else '--', P(c['p_up']) if c else '--'])
srows.append(['\\emph{all windows (base rate)}', '--', N(n_all), P(ps['base_all']), SG(mean_all, '.2f') + '\\%', '--', P(rs_te['base_p_up'])])
strat_tab = table('Y l r r r r r', ['Pattern', 'Call', '$n$ (rules)', 'P(up)', 'Mean ret.', '$n$ (CNN)', 'P(up), CNN'], srows,
                  'Five-day outcomes after each pattern: rule-detected patterns on all windows from 2010--2026 and CNN-detected patterns '
                  'on the 2023--2026 test period.', 'tab:strategy')

mrows = []
for r in S['matched_test']:
    k = r['model']
    mrows.append([esc(r['label']), P(r['acc']), F3(r['auc']) + (f' [{ci[k][0]:.3f}, {ci[k][1]:.3f}]' if k in ci else ''),
                  F3(r['macro_f1']), P(r['up_rate'])])
main_tab = table('Y r r r r', ['Model (input)', 'Accuracy', 'ROC-AUC [95\\% CI]', 'Macro-F1', 'Predicted ' + Q], mrows,
                 f'Up/down prediction on identical test samples (2023--2026, $n={N(cnn["n"])}$).', 'tab:main', size=r'\footnotesize')

cm = sp['test']['confusion']
prf_tab = table('Y r r r r', ['', 'Precision', 'Recall', 'F1', 'Support'],
                [['down', F3(sp['test']['precision'][0]), F3(sp['test']['recall'][0]), F3(sp['test']['f1'][0]), N(cm[0][0] + cm[0][1])],
                 ['up', F3(sp['test']['precision'][1]), F3(sp['test']['recall'][1]), F3(sp['test']['f1'][1]), N(cm[1][0] + cm[1][1])]],
                'Per-class test metrics of the up/down CNN trained on all dataset images.', 'tab:prf')

desc = {'sp500_up': 'dataset images, all 923,919 charts, lr $3\\times10^{-4}$', 'size_300000': 'dataset images, 300k charts',
        'size_100000': 'dataset images, 100k charts (reference)', 'size_30000': 'dataset images, 30k charts',
        'size_10000': 'dataset images, 10k charts', 'lr_1e-4': '100k charts, lr $10^{-4}$', 'lr_1e-3': '100k charts, lr $10^{-3}$',
        'scratch_100000': '100k charts, random init (no ImageNet)', 'sp500_6cls': 'dataset images, 6-class target, 300k',
        'abl_C_20': 'our charts: candles only, 20 days', 'abl_CV_20': 'our charts: + volume, 20 days',
        'abl_CVI_20': 'our charts: + volume + MAs/BB, 20 days', 'abl_CVI_5': 'our charts: CVI, 5-day window',
        'abl_CVI_60': 'our charts: CVI, 60-day window'}
rrows = [['\\texttt{' + esc(k) + '}', desc[k], F3(runs[k]['val_auc']), F3(runs[k]['test_auc']), P(runs[k]['test_acc']),
          P(runs[k]['test_majority']), f"{runs[k]['time_min']:.0f}"] for k in desc if k in runs]
run_tab = table('l Y r r r r r', ['Run', 'Setting', 'Val AUC', 'Test AUC', 'Test acc.', 'Majority', 'Min.'], rrows,
                'All CNN runs for the up/down task. Validation AUC is the selection metric and therefore slightly optimistic.',
                'tab:runs', size=r'\footnotesize')

d = dci.get('lgbm')
if d and d[1] <= 0 <= d[2]:
    cmp_txt = (f'The AUC difference between the image CNN and LightGBM is {SG(d[0])} with a 95\\% date-block-bootstrap interval of '
               f'[{SG(d[1])}, {SG(d[2])}], which includes zero, so the two approaches are statistically indistinguishable.')
elif d:
    cmp_txt = (f"The image CNN's AUC differs from LightGBM's by {SG(d[0])} (95\\% interval [{SG(d[1])}, {SG(d[2])}]); "
               'the difference is detectable but tiny in absolute terms.')
else:
    cmp_txt = ''
a_, b_ = runs.get('size_100000'), runs.get('scratch_100000')
scratch_txt = (f"With 100k training charts, ImageNet initialisation gave validation/test AUC {a_['val_auc']:.3f}/{a_['test_auc']:.3f} and random "
               f"initialisation {b_['val_auc']:.3f}/{b_['test_auc']:.3f}: pre-trained features do not make a difference when there is "
               'little signal to find.' if a_ and b_ else '')
top_feats = ', '.join('\\texttt{' + esc(k) + '}' for k in list(S.get('top_gain_lgbm') or {})[:6])
taucs = [r['test_auc'] for r in runs.values()]


def next_day():
    if not nd:
        return ''
    m, o = nd['metrics'], na['methods']
    d1 = nd['cnn_minus_always_up']
    aucs = [m[k]['auc'] for k in ('logistic', 'lightgbm', 'resnet18_C', 'resnet18_CVI')]
    text = (
        "\\subsection{Supplementary experiment: a one-day horizon}\\label{sec:nextday}\n"
        "A smaller side test was whether the next trading session is easier to predict. The target is to determine if the session adjusted close is "
        "higher than today's with no filtering of small moves. The test used "
        f"{nd['stocks_scored']} random stocks with data from 2010 to 2021, validation from July 2021 to December 2022, and test stock days from "
        "January 2023 to March 2026. Every label resolves inside its own split and all models see the same windows and labels.\n\n"
        f"The answer is the same as with the models that predicted five days. The full-chart CNN was right on {P(m['resnet18_CVI']['accuracy'])} of "
        f"test days and the candles-only CNN on {P(m['resnet18_C']['accuracy'])}, below the {P(m['always_up']['accuracy'])} of always guessing up. "
        f"The full chart CNN had a paired difference of {SG(d1['difference_pp'], '.2f')} and logistic regression reached "
        f"{P(m['logistic']['accuracy'])} and LightGBM {P(m['lightgbm']['accuracy'])}. LightGBM's lead over the CNN comes from predicting up on "
        f"{P(m['lightgbm']['predicted_up'])} of days. All four learned models have test AUCs between {min(aucs):.3f} and {max(aucs):.3f}. The pattern "
        f"signals were right on {P(m['rule_patterns']['accuracy'])} (rules, {N(m['rule_patterns']['n'])} signal days) and "
        f"{P(m['image_patterns']['accuracy'])} (CNN-detected, {N(m['image_patterns']['n'])} signal days) of the days they fired, versus "
        f"{P(m['rule_patterns']['always_up_same_rows'])} and {P(m['image_patterns']['always_up_same_rows'])} for guessing {Q} on the same days. The "
        f"report's five-day CNN was 0.4\\% behind always guessing up. For comparison, Kusuma et al.~\\cite{{kusuma}}\footnote{{Kusuma, R. M. I., Ho, T.-T., Kao, W.-C., Ou, Y.-Y., Hua, K.-L. “Using Deep Learning Neural Networks and Candlestick Chart Representation to Predict Stock Market.” arXiv:1903.12258, 2019.}} report up to 92\\% next-day "
        "accuracy with chart CNNs on Taiwanese and Indonesian stocks; their market, period and evaluation protocol differ from the US so no further "
        "research was explored.\n\n")
    return text + fig('next_day.png', "Left: accuracy of every method trained and tested on the next-session target. Right: the report's five-day models "
                      f"scored against the next session on their {N(o['original_cnn']['n'])} exported test charts.", 'fig:nextday')


V = {
    'PCACC': P(pc['acc']), 'CNNAUC': F3(cnn['auc']), 'CNNACC': P(cnn['acc']), 'AUACC': P(au['acc']), 'LGAUC': F3(lg['auc']),
    'ND_ABS': ' A smaller follow-up with a one-day horizon reached the same conclusion.' if nd else '',
    'SPLITS': splits_tab, 'PATTAB': pat_tab, 'STRATTAB': strat_tab, 'MAINTAB': main_tab, 'PRFTAB': prf_tab, 'RUNTAB': run_tab,
    'EPOCHMIN': f"{sp['train_time_s'] / 60 / 3:.0f}", 'PCMIN': f"{pc['train_time_s'] / 60:.0f}", 'PCF1': F3(pc['macro_f1']),
    'NONEREC': P(pc['recall'][0]), 'LAST3': P(last3_mean) if last3_mean is not None else 'most',
    'NNAT': N(sum(r['n'] for r in ps['cnn_test_rows'])), 'MSPREC': P(pn['precision'][6]) if pn else 'n/a',
    'NALL': N(n_all), 'NSIG': N(sum(rule_rows[p]['n'] for p in bull + bear)), 'BULLHIT': P(rs_all['bull_hit']),
    'BEARUP': P(1 - rs_all['bear_hit']), 'BASEALL': P(ps['base_all']), 'RDIR': P(rs_all['dir_acc']), 'CDIR': P(cs_te['dir_acc']),
    'HAMRET': SG(rule_rows['hammer']['mean_ret'], '.2f') + '\\%', 'MEANALL': SG(mean_all, '.2f') + '\\%',
    'SPMIN': f"{sp['train_time_s'] / 60:.0f}", 'LASTTR': f"{sp['history'][-1]['train_loss']:.3f}", 'BESTVAL': F3(best_val),
    'BESTEP': f'{best_ep:.1f}', 'SPTAUC': F3(sp['test']['auc']), 'SPTACC': P(sp['test']['acc']), 'SPMAJ': P(sp['test']['majority_acc']),
    'S6ACC': P(s6['acc']), 'S6MAJ': P(s6['majority_acc']), 'S6AUC': F3(s6['dir_auc']), 'NTEST': N(cnn['n']),
    'LGCI': ci_txt('lgbm'), 'CNNCI': ci_txt('sp500_up'), 'CMPTXT': cmp_txt, 'VLR': F3(S['numeric_val']['logreg']['auc']),
    'VLG': F3(S['numeric_val']['lgbm']['auc']), 'VCNN': F3(sp['val']['auc']), 'LGITER': str(S.get('lgbm_best_iter', '?')),
    'TOPFEATS': top_feats, 'TAUCMIN': f'{min(taucs):.3f}', 'TAUCMAX': f'{max(taucs):.3f}', 'NRUNS': str(len(runs)),
    'VAUCMAX': f"{max(r['val_auc'] for r in runs.values()):.3f}", 'CIHALF': f"{(ci['sp500_up'][1] - ci['sp500_up'][0]) / 2:.3f}",
    'SCRATCH': scratch_txt, 'NEXTDAY': next_day(),
    'L25': f' (only {P(l25)} of the horizontal attention falls on the last quarter of the window)' if l25 is not None else '',
    'CVI25': f' ({P(cvi25)} of the horizontal attention on the last quarter of the window, against 25\\% for uniform attention)'
             if cvi25 is not None else '',
    'NDCONC': ', and neither did shortening the horizon to one day' if nd else '',
    'HORIZ': 'one to five days' if nd else 'five days',
}

TEX = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{amsmath}
\usepackage{caption}
\usepackage{placeins}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf}
\renewcommand{\arraystretch}{1.15}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\setlength{\parskip}{5pt}
\setlength{\parindent}{0pt}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.75}
\setcounter{topnumber}{3}
\setcounter{totalnumber}{5}
\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpsep}{14pt plus 1fil}
\setlength{\@fpbot}{0pt plus 1fil}
\makeatother

\title{\textbf{Can Candlestick Charts Predict Stock Price Movements?}}
\author{Eshan Agarwal\\[4pt] \small Virginia Tech $\cdot$ ECE 4554/5554 Computer Vision}
\date{\small Fall 2026 $\cdot$ Final Project Report}

\begin{document}
\maketitle

\begin{abstract}
Many traders believe that candlestick charts contain visual patterns that predict where a stock price will go next. I fine tuned an ImageNet-pretrained ResNet-18 to recognise eight classic candlestick patterns, convert the patterns into trading signals, and predict a stock's 5-day movement directly from S\&P 500 chart images and compare it with logistic regression. The CNN recognises patterns at @@PCACC@@ accuracy, but neither the patterns nor the CNN's direct predictions forecast the future as the CNN reached a ROC-AUC of @@CNNAUC@@ and @@CNNACC@@ accuracy.
\end{abstract}

\begin{figure}[h]
\centering
\includegraphics[width=\linewidth]{figs/teaser.png}
\end{figure}

\section{Introduction}
Candlestick charts show each trading day with four prices: open, high, low and close. Green shows when the price rises and red is when they dip. Chart reading is a skill that is acquired over the course of reading thousands of graphs and experience. It is speculative if it has any value in predicting prices, but experienced traders have custom shapes such as hammers, dojis, engulfing patterns, morning and evening stars that show reversals. The use of Candlestick in AI is the automate chart screening and help others understand if they are an accurate predictor at all.

The efficient market hypothesis should support that publicly visible price patterns should not predict future returns\footnote{Fama, E. F. “Efficient Capital Markets: A Review of Theory and Empirical Work.” Journal of Finance 25(2), 1970.}. Studies on candlestick trading on U.S. stocks had no value after accounting for risk and costs~\cite{marshall}\footnote{Marshall, B. R., Young, M. R., Rose, L. C. “Candlestick Technical Trading Strategies: Can They Create Value for Investors?” Journal of Banking and Finance 30(8), 2006.}. Lo Mamaysky and Wang found detected chart patterns from candlesticks had some information~\cite{lo}\footnote{Lo, A. W., Mamaysky, H., Wang, J. “Foundations of Technical Analysis.” Journal of Finance 55(4), 2000.} and CNNs trained on price chart images can predict returns~\cite{sezer,jiang}\footnote{Sezer, O. B., Ozbayoglu, A. M. “Algorithmic Financial Trading with Deep CNNs.” Applied Soft Computing 70, 2018; Jiang, J., Kelly, B., Xiu, D. “(Re-)Imag(in)ing Price Trends.” Journal of Finance 78(6), 2023.}.

\paragraph{What is new in my project:} Previously it was common to use pattern rules to train a CNN end to end on returns. However, I compare the image model and numerical models on the same samples, labels, and splits. I also compare visual information and window length the CNN uses with Grad-CAM~\cite{gradcam}.

\section{Approach}
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/pipeline.png}
\caption{Overview of our pipeline. Yahoo Finance prices feed our own chart renderer, our rule-based pattern labeller and our numerical
feature extractor.}
\label{fig:pipeline}
\end{figure}

\subsection{Data}
\textbf{SP500-Chart-Dataset}~\cite{ahn}\footnote{Ahn, J. SP500-Chart-Dataset: A Large-Scale Candlestick Chart Image Dataset for Financial Image Classification. Yonsei University, 2025. CC BY 4.0.}. Each of the images show over 20 trading days of one of 501 S\&P~500 stocks. Each image is composed of
candlesticks, a volume panel, 5/60/120 day moving averages and 20 day Bollinger band. The prices are normalised to the first close of the window. For
the main binary task I merged the bins into \emph{down} and \emph{up}. The final validation set out of the end of the training period, so no model ever
sees the future during training or model selection:

@@SPLITS@@
\textbf{Prices.} I downloaded split and dividend adjusted daily OHLCV data for the same stocks with yfinance~\cite{yfinance}. 490 of the 501
tickers were available for use. I used the charts to match the dataset by ticker and date and the 5 day predictions agree with the dataset label on
99.99\% of the samples which shows the numbers and images are representing the same windows.

\subsection{Our candlestick renderer and pattern labels}
To control what is shown the project uses a custom NumPy renderer (\texttt{render.py}). \texttt{render.py} draws a $224\times224$ chart into the
array, this was needed to be quick enough to render each training image on the fly inside the PyTorch data loader instead of PNGs that would take up too
much storage. It can draw candles as \textbf{C}, candles with a volume panel or \textbf{CV}, or the 5/60/120 day moving averages as \textbf{CVI}.
This covers seven textbook patterns that are the basics of candlestick pattern detection that are simplified from Nison's
descriptions~\cite{nison}\footnote{Nison, S. Japanese Candlestick Charting Techniques, 2nd ed. New York Institute of Finance, 2001.}. A chart's label is the pattern that completes on its last candle:

@@PATTAB@@
The initial plan was to use labelled pattern images from Kaggle, Roboflow and FinVQA~\cite{finvqa}. Instead I decided to generate charts from
real data with these rules to give more exact results that are reproducible and can be more updated as the market continues and fluctuates (the market
for technology in particular is very volatile). FinVQA labels patterns with algorithmic detectors similar to how I decided to go about producing the charts.

\subsection{CNN}
The models are ResNet-18~\cite{resnet}, which are pretrained on ImageNet~\cite{imagenet}. The final layer is replaced by a 2/6/8 way classifier and fine-tuned end to end in PyTorch~\cite{pytorch}. The inputs as mentioned earlier are resized to $224\times224$ and normalised with ImageNet statistics. There is no data augmentation as color jitter cuts off recent candles and messes up the green red code that is needed. AdamW~\cite{adamw} was used for training with a weight decay of 0.01 and a one cycle learning rate schedule~\cite{onecycle} with a batch size 256 and bfloat16 mixed precision. These values were set from common fine tuning practice and then checked with the learning-rate, data-size and initialisation sweeps reported below.

\subsection{Numerical baselines}
Each matched chart has 112 features. From the window the chart shows 20 opens, highs, lows, and closes relative to the last close, 20 log volume ratios, and 12 indicators. I trained logistic regression, two layer MLP, scikit learn ~\cite{sklearn} and LightGBM ~\cite{lightgbm} for grid tree size, minimum leaf size and column subsampling with early stopping on validation AUC. There are also four baselines: random guessing, predicting up, 20 day, 5 day reversal.

\subsection{Grad-CAM}
Grad-CAM ~\cite{gradcam}\footnote{Selvaraju, R. R. et al. “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.” ICCV 2017.} is in the file \texttt{gradcam.py} with forward and backwards hooks on ResNet-18 last convolutional stage. The feature maps are weighted by their spatially averaged gradients with respect to the predicted class score and passed through a ReLU and upscaled to the input resolution. The Grad-CAM is averaged over and compared to a horizontal profile to see how much attention each day of the window receives.

\subsection{Implementation and attribution}
I used the chart images and labels from the SP-500 dataset~\cite{ahn}, torchvision's ResNet-18 and ImageNet weights~\cite{resnet,pytorch,imagenet},
yfinance~\cite{yfinance}, and scikit-learn and LightGBM for the numerical models~\cite{sklearn,lightgbm}\footnote{Ke, G. et al. “LightGBM: A Highly Efficient Gradient Boosting Decision Tree.” NeurIPS 2017.}. NumPy, pandas, PyArrow and Matplotlib handled
rendering, data preparation and plotting. The chart images were rendered with mplfinance~\cite{mplfinance} and my pattern thresholds follow the conventions
of TA-Lib's \texttt{CDL} functions~\cite{talib}.


\subsection{Obstacles and judgment calls}
\textbf{Scale.} The dataset is 27\,GB of PNGs. I unpacked the parquet shards once into a single memory-mapped byte blob per split so that 44 loader
processes could decode images in parallel; one epoch over all 924k training charts takes about @@EPOCHMIN@@ minutes including validation.

\textbf{Distribution shift.} 57.6\% of training windows go up but only 51.6\% of validation windows (the 2022 bear market) and 54.8\% of test windows.
Accuracy is therefore dominated by how often a model says ``up'', so I treat \textbf{ROC-AUC}, which does not depend on a threshold or on the base rate,
as the main metric and always show the majority-class baseline next to accuracy.

\textbf{Overlapping windows.} Consecutive charts share 19 of 20 candles and their 5-day labels overlap, so the effective number of independent samples
is much smaller than the raw count; I compute confidence intervals with a bootstrap that resamples whole trading days. For the same reason, the labels
of the last few training windows reach into the first days of the validation period; this can only make validation scores slightly optimistic, while the
test period is separated from both by the 10-day embargo.

\textbf{Rare patterns.} 83\% of windows contain no pattern and morning/evening stars occur in about 0.3\% of windows, so I trained the pattern CNN on a
balanced set (up to 6,000 per class) and then also evaluated it on the natural, unbalanced distribution.

\textbf{Missing data.} Eleven tickers had no Yahoo data; I dropped them for the experiments that need prices.



\FloatBarrier
\section{Experiments and Results}
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/dataset_samples.png}\\[4pt]
\includegraphics[width=\linewidth]{figs/render_variants.png}
\caption{Top: one SP500-Chart-Dataset test chart from each return class; the label is the return over the five trading days after the last candle,
which the chart does not show. Bottom: the same 20-day AAPL window in each input representation I tested: the dataset's mplfinance chart and my renderer
with candles only (C), + volume (CV), + moving averages and Bollinger band (CVI), and CVI with 5- and 60-day windows.}
\label{fig:inputs}
\end{figure}

\subsection{Experiment 1: can a CNN recognise candlestick patterns?}
The balanced pattern dataset contains 44,869 training, 4,800 validation and 11,612 test charts. The training data is from July 2021 and before while the
testing data uses 2023-2026. The CNN reaches @@PCACC@@ test accuracy after six epochs and macro-F1 @@PCF1@@ against a chance level of 12.5\%. The hardest
class is none when the CNN will start to make mistakes. Most commonly it would call a last candle one of the advanced shapes more experienced professionals
will use such as a doji, hammer or shooting star, which happens when that candle is close to one of the rule thresholds. Grad-CAM charts show that the
network solves the task on average @@LAST3@@ of the horizontal attention falls on the last three candles which only make up for 15\% of the image. The heat
maps sit on the right edge of the chart which defines the patterns.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/pattern_confusion.png}
\caption{Left: confusion matrix on the balanced test set (rows = true class, row-normalised). Right: the same model on every chart of the test period
(@@NNAT@@ charts, natural class frequencies).}
\label{fig:patconf}
\end{figure}
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/gradcam_patterns.png}
\caption{Grad-CAM for correctly classified test charts, two per class. The dashed line marks the last three candles.}
\label{fig:gcpat}
\end{figure}

\subsection{Experiment 2: do recognised patterns predict the next five days?}
Using traditional or textbook trading rules, a bullish pattern predicts up and bearish predicts down. This was applied when predicting the next 5 days. The
rule detection patterns on 1.8+ million windows was scored from 2010-2026 and the CNN detected patterns on every chart of the 2023-2026 test period. The
stocks consistently rose after @@BULLHIT@@ bullish and @@BEARUP@@ bearish patterns which is the same as the base rate of @@BASEALL@@. The patterns were
only right @@RDIR@@ using the rules and @@CDIR@@ when using the CNN. This is worse than a coin flip because bearish calls are wrong as the market rises more
than it falls.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/pattern_strategy.png}
\caption{Probability that the price is higher five trading days after each pattern (95\% confidence intervals; they are optimistic because neighbouring
windows overlap). Green bars should be above the dashed base rate and red bars below it if the patterns worked; they are not.}
\label{fig:strategy}
\end{figure}
@@STRATTAB@@
\FloatBarrier
\subsection{Experiment 3: predicting the 5-day direction directly from chart images}
The CNN learns from visual features by training it end to end on binary up/down label using all the training charts over 3 epochs. The training loss falls
to @@LASTTR@@ but validation AUC peaks at @@BESTVAL@@ after @@BESTEP@@ epochs and then declines. The network is memorizing previous years instead of
finding patterns or generalizing rules. The model hit @@SPTACC@@ accuracy and ROC-AUC @@SPTAUC@@ when testing with data from 2023 to 2026. The 6-class
version of the task behaves the same way: @@S6ACC@@ accuracy versus @@S6MAJ@@ for the majority class and a direction AUC of @@S6AUC@@.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/sp500_curves.png}
\caption{Training loss keeps decreasing while validation loss rises and validation AUC stays near 0.5 (left, middle). Right: row-normalised test
confusion matrix.}
\label{fig:curves}
\end{figure}
@@PRFTAB@@
\begin{figure}[!htbp]
\centering
\includegraphics[width=0.55\linewidth]{figs/sp500_6cls_confusion.png}
\caption{Six-class confusion matrix on the test set.}
\label{fig:sixcls}
\end{figure}

\FloatBarrier
\subsection{Experiment 4: images versus numbers on identical samples}
All the models are close to chance. The best numerical model, LightGBM, reaches AUC @@LGAUC@@. The image CNN reaches @@CNNAUC@@. The difference in the AUC
is 0.004 which is statistically indistinguishable. On the validation years or 2021-2022 the models did better, AUC @@VLR@@ for logistic regression,
@@VLG@@ for LightGBM and @@VCNN@@ for the image CNN. It did not perform as well into the test period and LightGBM's early stopping kept only
@@LGITER@@ trees which implied that nothing in the features was a signal or generalized by the model. The most used features were @@TOPFEATS@@. No model
beat always predicting up and any model that predicted down lost accuracy because the market is always rising.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/main_comparison.png}
\caption{Accuracy and ROC-AUC of every model on identical test samples. Dashed lines: always-up accuracy (left) and chance AUC (right).}
\label{fig:main}
\end{figure}
@@MAINTAB@@
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/deciles_monthly.png}
\caption{Left: mean realised 5-day return in each decile of predicted P(up). Right: monthly test accuracy follows the fraction of up moves in each month
almost exactly.}
\label{fig:deciles}
\end{figure}

\FloatBarrier
\subsection{Which visual information matters? Parameters and ablations}
The CNNs were trained on 300k training charts and 2 epochs: candles only (C), + volume (CV), + indicators (CVI), and CVI with 5/60 day windows. The number
of training charts and learning rate and initialisation of ImageNet versus random was all varied. Using real data to make real signals allows access to more
data as time passes. However, test AUC stays between @@TAUCMIN@@ and @@TAUCMAX@@ in all of the CNN runs and never exceeds @@VAUCMAX@@. This shows that more
data and longer windows do not help as much as initially thought. ImageNet initialisation gave validation/test AUC 0.530/0.503 and random initialisation
0.522/0.506: pre-trained features do not make a difference when there is little signal to find.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/param_sweeps.png}
\caption{Validation (2021--22) and test (2023--26) AUC as a function of training-set size (left), learning rate and initialisation (middle), and the
visual information and window length given to the CNN (right).}
\label{fig:sweeps}
\end{figure}
@@RUNTAB@@
\FloatBarrier
@@NEXTDAY@@
\FloatBarrier
\subsection{Discussion of trends}
The pattern label is a deterministic function of the pixels on the right side of the chart, the CNN learns it quickly and generalises to new stocks and years. The biggest issue how the five day returns of large US stocks are better determined by news and any simple, visible regularity would be traded away, as the efficient market hypothesis~\cite{fama}\footnote{Fama, E. F. “Efficient Capital Markets: A Review of Theory and Empirical Work.” Journal of Finance 25(2), 1970.} predicts. Previous studies found that predictability~\cite{jiang,lo} used earlier periods and aggregate statistics instead of per chart classification on a recent test period as I have done so the difference or CNN not predicting correctly is to be somewhat expected. The large gap between falling training loss and flat validation AUC and sensitivity of accuracy to the base rate shows why careful temporal splits are important as they prevent overlapping windows when making the train/test split from the data.

\section{Qualitative Results}
Below are examples of successes and failures. For pattern recognition, most mistakes involve the none class and the single candle patterns, where a
last candle sits close to a rule threshold. For direction prediction, correct and incorrect high confidence calls look alike. For confident down calls the
heat map usually sits on large recent candles and volume spikes, so the network seems to associate recent changes with a coming decrease. For up calls it
often highlights the left edge of the chart, where the window starts relative to the moving averages. The accuracy of these calls is only as right as a coin
flip.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/pattern_examples.png}
\caption{Pattern CNN on test charts. Top row: correct predictions. Bottom row: errors (title in red).}
\label{fig:patex}
\end{figure}
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/qualitative_sp500_up.png}
\caption{Up/down CNN on SP500-Chart-Dataset test charts with Grad-CAM: Correct (green) and incorrect (red) calls look alike.}
\label{fig:qual}
\end{figure}
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/gradcam_mean_sp500_up.png}
\caption{Average Grad-CAM over 2,048 test charts for the up/down CNN trained on dataset images.}
\label{fig:gcmean}
\end{figure}
\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figs/gradcam_mean_abl_CVI_20.png}
\caption{The same analysis for the CNN trained on our own CVI renders of the same windows. This network looks mostly at the volume
panel at the bottom of the chart and at the most recent days yet its test AUC is just as close to 0.5.}
\label{fig:gcmean_cvi}
\end{figure}

\FloatBarrier
\section{Conclusion}
The computer vision project to determine candlestick charts can predict stock price movements proved to be unsatisfying. A fine tuned ResNet-18
learned to recognise eight classic candlestick patterns with @@PCACC@@ accuracy, and Grad-CAM showed it only paid attention to the last few candles where
each pattern was predominately defined. However, the patterns did not predict the next five days by either rules or the CNN. Training the CNN to predict
direction directly from 1.37 million charts gave a test AUC of @@CNNAUC@@, no better than always guessing up in accuracy and comparable to logistic
regression, an MLP and LightGBM trained on the same windows as numbers. Adding volume and indicator lines, changing the window length, the amount of data,
the learning rate or the initialisation did not change this conclusion, and neither did shortening the horizon to one day. Candlestick charts are easy for a
CNN to read but show it is difficult for the model to analyze and make an accurate prediction from it.

Ideas for improvement include predicting cross-sectional rankings (which stocks will do better than others) instead of absolute direction, longer
horizons such as 20 or 60 days (also studied by Jiang et al.~\cite{jiang}), intraday charts, regularisation that discourages memorising overlapping
windows (for example, sampling non-overlapping windows), and combining chart images with news or fundamental data.

\section*{Code and data}
All source code is available in the public repository \url{https://github.com/ToonLink123/candlestick-cv-code}, which holds the experiment code,
the one-day supplementary analysis and the trained model weights. \texttt{run\_all.sh} reproduces every CNN experiment.

\section*{AI Usage}
AI was used to help format and code this website. It also provided help during the research process to find papers and check that what I was writing was
correct and accurate, and it helped to tune the models as I trained and modified them.

\begin{thebibliography}{20}\small
\bibitem{ahn} J.~Ahn, ``SP500-Chart-Dataset: A Large-Scale Candlestick Chart Image Dataset for Financial Image Classification,'' Yonsei University, 2025. \url{https://github.com/JaehyunAhn/SP500-Chart-Dataset}. CC BY 4.0.
\bibitem{resnet} K.~He, X.~Zhang, S.~Ren, J.~Sun, ``Deep Residual Learning for Image Recognition,'' CVPR 2016. arXiv:1512.03385.
\bibitem{gradcam} R.~R.~Selvaraju et al., ``Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,'' ICCV 2017. arXiv:1610.02391.
\bibitem{jiang} J.~Jiang, B.~Kelly, D.~Xiu, ``(Re-)Imag(in)ing Price Trends,'' \emph{The Journal of Finance}, 78(6), 2023.
\bibitem{nison} S.~Nison, \emph{Japanese Candlestick Charting Techniques}, 2nd ed., New York Institute of Finance, 2001.
\bibitem{lightgbm} G.~Ke et al., ``LightGBM: A Highly Efficient Gradient Boosting Decision Tree,'' NeurIPS 2017.
\bibitem{pytorch} A.~Paszke et al., ``PyTorch: An Imperative Style, High-Performance Deep Learning Library,'' NeurIPS 2019. torchvision: \url{https://github.com/pytorch/vision}.
\bibitem{sklearn} F.~Pedregosa et al., ``Scikit-learn: Machine Learning in Python,'' \emph{JMLR} 12, 2011.
\bibitem{fama} E.~F.~Fama, ``Efficient Capital Markets: A Review of Theory and Empirical Work,'' \emph{The Journal of Finance}, 25(2), 1970.
\bibitem{lo} A.~W.~Lo, H.~Mamaysky, J.~Wang, ``Foundations of Technical Analysis: Computational Algorithms, Statistical Inference, and Empirical Implementation,'' \emph{The Journal of Finance}, 55(4), 2000.
\bibitem{sezer} O.~B.~Sezer, A.~M.~Ozbayoglu, ``Algorithmic Financial Trading with Deep Convolutional Neural Networks: Time Series to Image Conversion Approach,'' \emph{Applied Soft Computing}, 70, 2018.
\bibitem{yfinance} R.~Aroussi, yfinance. \url{https://github.com/ranaroussi/yfinance}.
\bibitem{imagenet} J.~Deng et al., ``ImageNet: A Large-Scale Hierarchical Image Database,'' CVPR 2009.
\bibitem{finvqa} FinVQA-Chart. \url{https://github.com/LPOSP/FinVQA-Chart}.
\bibitem{marshall} B.~R.~Marshall, M.~R.~Young, L.~C.~Rose, ``Candlestick Technical Trading Strategies: Can They Create Value for Investors?'' \emph{Journal of Banking \& Finance}, 30(8), 2006.
\bibitem{talib} TA-Lib: Technical Analysis Library. \url{https://ta-lib.org/}.
\bibitem{adamw} I.~Loshchilov, F.~Hutter, ``Decoupled Weight Decay Regularization,'' ICLR 2019.
\bibitem{onecycle} L.~N.~Smith, N.~Topin, ``Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates,'' 2019. arXiv:1708.07120.
\bibitem{mplfinance} mplfinance. \url{https://github.com/matplotlib/mplfinance}.
\bibitem{kusuma} R.~M.~I.~Kusuma, T.-T.~Ho, W.-C.~Kao, Y.-Y.~Ou, K.-L.~Hua, ``Using Deep Learning Neural Networks and Candlestick Chart Representation to Predict Stock Market,'' 2019. arXiv:1903.12258.
\end{thebibliography}

\end{document}

"""
tex = TEX
for k, v in V.items():
    tex = tex.replace('@@' + k + '@@', v)
left = re.findall(r'@@[A-Z0-9_]+@@', tex)
assert not left, f'unfilled placeholders: {left}'
used = sorted(set(re.findall(r'figs/([\w.-]+\.png)', tex)))
missing = [f for f in used if not os.path.exists(os.path.join(SRC, 'figs', f))]
assert not missing, f'missing figures: {missing}'
os.makedirs(os.path.join(DST, 'figs'), exist_ok=True)
for f in os.listdir(os.path.join(DST, 'figs')):
    if f not in used:
        os.remove(os.path.join(DST, 'figs', f))
for f in used:
    shutil.copy(os.path.join(SRC, 'figs', f), os.path.join(DST, 'figs', f))
open(os.path.join(DST, 'report.tex'), 'w', encoding='utf-8', newline='\n').write(tex)
print('wrote', os.path.join(DST, 'report.tex'), len(tex), 'chars;', len(used), 'figures')
