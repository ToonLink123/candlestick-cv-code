# Can Candlestick Charts Predict Stock Price Movements? (ECE 4554/5554, Fall 2026)

Eshan Agarwal. Virginia Tech.

## Setup
Python 3.10+ with a CUDA GPU. We used the `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` Docker image on one RTX 4080 SUPER.

    pip install pyarrow pandas scikit-learn lightgbm yfinance matplotlib huggingface_hub hf_transfer pillow edge-tts
    # data (27 GB): SP500-Chart-Dataset parquet shards -> $PROJ_ROOT/sp500/data
    HF_HUB_ENABLE_HF_TRANSFER=1 python -c "from huggingface_hub import snapshot_download; snapshot_download('sogosonnet/SP500-Chart-Dataset', repo_type='dataset', local_dir='$PROJ_ROOT/sp500', allow_patterns=['data/*'])"

`PROJ_ROOT` (default `/workspace`) holds `sp500/`, `prices/`, `cache/` and `results/`.

## Pipeline (run in this order)
| step | script | what it does |
|---|---|---|
| 1 | `fetch_prices.py` | adjusted daily OHLCV for the dataset's tickers (yfinance) |
| 2 | `sp500_data.py` | packs the parquet shards into memory-mapped PNG blobs + metadata |
| 3 | `rendered_data.py` | sample tables from prices, rule pattern labels, matching to the dataset |
| 4 | `build_pattern_set.py` | balanced 8-class pattern-recognition set |
| 5 | `run_all.sh` | every CNN experiment (calls `train.py`) |
| 6 | `numeric_baseline.py` | numerical features + logistic regression / MLP / LightGBM / naive baselines |
| 7 | `pattern_strategy.py` | patterns as trading signals (rules and CNN) |
| 8 | `gradcam.py` | Grad-CAM figures |
| 9 | `make_figures.py` | all other figures + `results/summary.json` |
| 10 | `export_samples.py`, `build_report.py`, `make_video.py` | sample I/O files, report web page, narrated video |
| 11 | `build_latex.py` | LaTeX version of the report (`report.tex`), built from the packaged results; compile with pdflatex or tectonic |

The last runs of `run_all.sh` were executed through `queue_a.sh` (rendered-chart ablations) and `queue_b.sh` (dataset-image runs), which contain the same commands split into two queues so two jobs could share one GPU.

The one-day supplementary experiment lives in `next_day/` (see its README); it needs only public Yahoo Finance data and a local GPU.

Library code written for this project: `render.py` (NumPy candlestick renderer), `patterns.py` (rule-based pattern labeller), `models.py`, `common.py`.
