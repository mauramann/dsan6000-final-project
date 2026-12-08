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

1. Connect your virtual environment kernel (`.venv`) to the Jupyter notebook.
2. Create 3 worker nodes with 100 GiB of storage each before running.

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
