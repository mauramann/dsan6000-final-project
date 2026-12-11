# DSAN 6000 Final Project

In this project, we look to explore creating an improved pipeline to help ACLED staff with efficiency and visualizing their data. Our goals were to help ACLED categorize an event based on the word summary they get of the event, create a way for ACLED to forecast the next month of events and event types, and develop a dashboard product to help ACLED staff visualize forecasted events and geographic event hotspots. We envisioned the pipeline to look like the image below.

![Project pipeline](pipeline.png)

## How to Set Up

Run these steps on your EC2 instance.

1. **Clone the repo**

   ```bash
   git clone https://github.com/mauramann/dsan6000-final-project.git
   cd dsan6000-final-project
   ```

2. **Create your `.env` file** from the template, then edit it:

   ```bash
   cp .env.example .env
   nano .env
   ```

   - `DATA_SOURCE`: `s3` to read dashboard data from S3, or `local` to read from `LOCAL_DATA_DIR`
   - `BUCKET_NAME`: the S3 bucket that contains the `dashboard/` folder
   - `LOCAL_DATA_DIR`: local folder mirroring `s3://<bucket>/dashboard/` (default `./data/dashboard`)
   - `AWS_PROFILE` / `AWS_DEFAULT_REGION`: optional; leave unset if the instance uses an IAM role

   `.env` is gitignored. Do not commit it.

3. **Install dependencies with uv**

   If uv isn't installed yet:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source ~/.bashrc
   ```

   Then create the virtual environment and install the locked dependencies:

   ```bash
   uv sync
   ```

   This creates `.venv/` using the Python version pinned in `.python-version`. uv downloads that version if the instance doesn't have it. Run commands with `uv run <command>`, or activate the environment with `source .venv/bin/activate`.

## NLP Steps

1. Connect your virtual environment kernel (`.venv`) to the Jupyter notebook for `models/spark.ipynb` or `models/nlp_comparison.ipynb`.
2. Create 3 worker nodes with 100 GiB of storage each before running.

## Forecasting Steps 

1. Run `models/spark.ipynb` and make sure `forecast_train_predictions.parquet` and `forecast_test_predictions.parquet` are saved in the project root. 
2. From the project root, run: 

   ```bash
   uv run python models/forecasting.py
   ```

3. Save the generated `monthly_forecast_data.parquet` and `final_forecasts.parquet` files to the dashboard S3 folder or `data/dashboard/` for local use.

## Spark Geographic Hotspots Job

The PySpark job (`src/dsan6000_final_project/spark_hotspots_job.py`) computes H3 Getis-Ord Gi* hotspots from ACLED event data and writes partitioned Parquet to the dashboard S3 bucket.

### Prerequisites

- Spark cluster running (master + 4 worker nodes, 30 GiB storage each)
- Worker venv at `/home/ubuntu/spark-venv/bin/python` with `h3`, `h3spark`, `pyspark` installed
- IAM role or AWS credentials with read access to `s3a://dsan6000-data/` and write access to your dashboard bucket

### Run on the Spark master node

```bash
# 1) Activate the project venv (has uv-locked deps)
source .venv/bin/activate

# 2) Run it from the master node, inside project folder
uv run python src/dsan6000_final_project/spark_hotspots_job.py
```

The script hard-codes:
- **Input**: `s3a://dsan6000-data/acled_events.parquet`
- **Output**: `s3a://dsan6000-eb1481/dashboard/hotspots_h3.parquet` (partitioned by `year`, `region`)
- **H3 resolution**: 6, **k-ring**: 1

To change input/output paths, edit the `INPUT_URI` / `OUTPUT_URI` constants in the `__main__` block.

## Running the Streamlit Dashboard

The dashboard (`src/dsan6000_final_project/app.py`) reads the hotspots, forecasts, and historical data from S3 (or a local mirror) and renders an interactive PyDeck map + forecast charts.

### Prerequisites

- `.env` configured (see **How to Set Up**)
- Hotspot Parquet already written by the Spark job to `s3://<bucket>/dashboard/hotspots_h3.parquet/`
- Forecast files present at `s3://<bucket>/dashboard/monthly_forecast_data.parquet` and `final_forecasts.parquet`

### Run locally or on EC2

```bash
# From the repo root with uv environment active
uv run streamlit run src/dsan6000_final_project/app.py
```

The app binds to `0.0.0.0:8501` by default. Open `http://<host>:8501` in a browser.

### Data source modes (via `.env`)

| Variable | Values | Purpose |
|----------|--------|---------|
| `DATA_SOURCE` | `s3` (default) or `local` | Read dashboard data from S3 or local filesystem |
| `BUCKET_NAME` | e.g. `dsan6000-eb1481` | S3 bucket containing the `dashboard/` folder |
| `LOCAL_DATA_DIR` | default `./data/dashboard` | Local mirror of `s3://<bucket>/dashboard/` (used when `DATA_SOURCE=local`) |

When `DATA_SOURCE=local`, ensure the directory structure mirrors the S3 layout:
```
data/dashboard/
├── hotspots_h3.parquet/
│   ├── year=2023/region=Western Africa/...
├── monthly_forecast_data.parquet
└── final_forecasts.parquet
```

## Project Structure

```
dsan6000-final-project/
├── EDA/
│   ├── EDA.ipynb                    # Exploratory data analysis of ACLED events
│   └── temporal_eda.ipynb           # Temporal trends and seasonality
├── models/
│   ├── spark.ipynb                  # Spark ML pipeline: TF-IDF + classifier for event types
│   ├── nlp_comparison.ipynb         # Comparison of NLP text-preprocessing variants
│   └── forecasting.py               # Monthly event-count forecasting from NLP predictions
├── src/dsan6000_final_project/
│   ├── __init__.py
│   ├── app.py                       # Streamlit + DuckDB + PyDeck dashboard
│   └── spark_hotspots_job.py        # PySpark job computing H3 Getis-Ord Gi* hotspots → S3 Parquet
├── data/
│   └── dashboard/                   # Local mirror of s3://<bucket>/dashboard/ (local mode)
├── site/                            # Quarto manuscript source (index.qmd, references, styles)
├── docs/                            # Rendered manuscript (HTML/PDF) for GitHub Pages
├── .env.example                     # Template for .env (data source, S3 bucket, AWS settings)
├── pipeline.png                     # Pipeline diagram shown at the top of this README
├── pyproject.toml                   # Project dependencies
├── uv.lock                          # Locked dependency versions (uv)
└── README.md
```

## Authors

- Ellie Byrd
- Katie DiPaolo
- Madison Williams
- Maura Mann
