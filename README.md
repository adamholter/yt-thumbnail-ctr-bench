# YouTube Thumbnail CTR Bench

> Benchmark vision models on whether they can rank real YouTube thumbnails by real YouTube Studio impressions click-through rate.

![Preview](assets/preview.png)

`yt-thumbnail-ctr-bench` is a local-first benchmark for a practical question:

Can a vision model look at a set of YouTube thumbnails and correctly predict which ones had the higher real-world CTR?

The repo uses Ken Jee's public YouTube analytics dataset, joins video-level CTR data to thumbnail URLs, downloads and hashes thumbnails, creates deterministic image-ranking tasks, calls vision models through OpenRouter, scores both ranking quality and CTR-estimation quality, and writes a local HTML report you can inspect run by run.

It ships with a small working snapshot of public data so you can inspect the task format, launch the local UI, and run tests without any private files or API keys.

## Why this is useful

- Compare multimodal models on a concrete operator task instead of a vague "vibes" prompt.
- Reuse the task generation and scoring pipeline for your own thumbnail datasets.
- Pressure-test whether models can reason about thumbnail appeal from visuals alone.
- Inspect failures task by task with saved contact sheets and structured predictions.

## Caveat

This is real YouTube Studio CTR by video, not same-video A/B thumbnail variants. Titles, topics, channel audience, publish timing, and recommendation context influence CTR. The default image-only setting measures thumbnail-visual predictive ability against real CTR, not causal thumbnail lift.

## What works without secrets

These paths work immediately after install:

- `pytest`
- `python -m yt_thumb_bench.cli ui --port 8765`
- reading the included sample benchmark CSV, task JSONL, thumbnails, and contact sheets

The first cost-incurring and key-requiring step is `run`, which sends tasks to OpenRouter.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
cp models.example.txt models.txt
```

Edit `.env` and set:

```sh
OPENROUTER_API_KEY=...
OPENROUTER_SITE_URL=https://your-site.example
OPENROUTER_APP_NAME=yt-thumbnail-ctr-bench
```

Then edit `models.txt`. Blank lines and `# comments` are ignored.

## Quick start

### Inspect the local UI

```sh
python -m yt_thumb_bench.cli ui --port 8765
```

Then open `http://127.0.0.1:8765`.

The UI shows:

- which public dataset snapshot is present
- how many prepared task files and run directories exist
- the recommended next step
- inline access to generated HTML reports

It masks OpenRouter configuration state and never displays API keys.

### Run the full benchmark

```sh
python -m yt_thumb_bench.cli all --models-file models.txt --set-size 6 --num-tasks 50 --seed 42 --min-impressions 1000
```

### Run the pipeline step by step

Prepare data:

```sh
python -m yt_thumb_bench.cli prepare --data-dir data --min-impressions 0
```

Generate deterministic tasks:

```sh
python -m yt_thumb_bench.cli make-tasks \
  --benchmark-csv data/processed/benchmark.csv \
  --out data/tasks/tasks_seed42_k6_n50.jsonl \
  --set-size 6 \
  --num-tasks 50 \
  --seed 42 \
  --min-impressions 1000 \
  --strategy stratified \
  --include-title false \
  --contact-sheets-dir data/contact_sheets
```

Run model calls through OpenRouter:

```sh
python -m yt_thumb_bench.cli run \
  --tasks data/tasks/tasks_seed42_k6_n50.jsonl \
  --models-file models.txt \
  --out-dir runs/run_YYYYMMDD_HHMMSS \
  --temperature 0 \
  --max-tokens 1500 \
  --image-mode base64 \
  --resume
```

Score a run:

```sh
python -m yt_thumb_bench.cli score --run-dir runs/run_YYYYMMDD_HHMMSS --tie-epsilon 0.10
```

Generate the report:

```sh
python -m yt_thumb_bench.cli report --run-dir runs/run_YYYYMMDD_HHMMSS
```

## Included sample snapshot

This repo intentionally includes a small public working snapshot:

- `data/raw/*.csv`: the public source CSVs used to build the sample
- `data/processed/benchmark.csv`: prepared benchmark rows
- `data/thumbnails/`: downloaded public thumbnail images used in the sample benchmark
- `data/tasks/tasks_seed42_k6_n50.jsonl`: deterministic sample tasks
- `data/contact_sheets/`: generated contact sheets for those tasks

That snapshot makes the repo easier to inspect and verify offline, but you can regenerate everything from the public source CSVs at any time.

## Metrics

Primary ranking metric:

- Pairwise ranking accuracy: for each task, compare all thumbnail pairs and ignore pairs whose actual CTR differs by `tie_epsilon` or less. A pair is correct when the higher-CTR thumbnail is ranked above the lower-CTR thumbnail.

Secondary ranking metrics:

- Spearman rank correlation
- Kendall tau
- Top-1 accuracy
- Mean absolute rank error
- NDCG using actual CTR as relevance

CTR-estimate metrics:

- MAE
- RMSE
- Bias
- Pearson correlation
- Spearman correlation

## Outputs

Each run writes:

- `config.json`
- `predictions.jsonl`
- `raw_responses.jsonl`
- `task_scores.csv`
- `model_scores.csv`
- `failures.jsonl`
- `report.html`

Raw responses are preserved even when parsing fails. Invalid structured responses are counted in failure rates. If a response includes all labels and numeric CTR estimates but invalid ranks, ranks are repaired by sorting estimated CTR descending.

## Verification

Verified locally on 2026-06-14:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
python -m yt_thumb_bench.cli ui --port 8765
```

The verification above does not require `OPENROUTER_API_KEY`. Model execution was not run as part of the public smoke test because that step incurs external API cost.

## Security and privacy

- No API keys, OAuth tokens, cookies, or browser/session files are included.
- No private machine paths are required by the shipped sample data.
- The included benchmark snapshot is based on public CSVs and public thumbnail URLs.
- OpenRouter usage stays server-side through its HTTPS API from your local machine.

## Reproducibility

Task generation is deterministic for a fixed benchmark CSV, `--seed`, `--set-size`, `--num-tasks`, `--min-impressions`, and strategy. Thumbnails are cached and hashed locally. Base64 image mode is the default so model inputs do not depend on remote image fetches at inference time.

## Exact quick start

```sh
cp .env.example .env
# edit .env and models.txt
python -m yt_thumb_bench.cli all --models-file models.txt --set-size 6 --num-tasks 50 --seed 42 --min-impressions 1000
```

## License

MIT
