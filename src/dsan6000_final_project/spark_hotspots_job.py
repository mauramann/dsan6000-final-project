"""
spark_hotspots_job.py

Distributed PySpark job to compute H3 spatial hotspots (Getis-Ord Gi* neighbor-smoothed z-scores)
over 30-day rolling windows from ACLED event data on S3, and export partitioned Parquet
to a shared cross-account S3 bucket for the Streamlit + DuckDB dashboard.
"""

import os
import subprocess
import h3spark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# Python used by the executors on every node (venv with h3 + h3spark installed).
# PySpark sends the *driver's* PYSPARK_PYTHON to the executors with each task, so it must be set
# here, before the SparkSession is created. (The spark.pyspark.python config has no effect
# when the driver is started with plain `python`.)
EXECUTOR_PYTHON = "/home/ubuntu/spark-venv/bin/python"
os.environ["PYSPARK_PYTHON"] = EXECUTOR_PYTHON


def get_master_private_ip() -> str:
    """Retrieve the private IP of the EC2 master node."""
    output = subprocess.check_output(["hostname", "-I"], text=True)
    return output.strip().split()[0]


def create_spark_session(app_name: str = "ACLED_Hotspots") -> SparkSession:
    master_ip = get_master_private_ip()
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(f"spark://{master_ip}:7077")
        .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.5.0")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", "16")
        # Keep date derivation (from_unixtime / to_date) consistent regardless of node time zone
        .config("spark.sql.session.timeZone", "UTC")
        # Sized for t3.large workers (2 vCPU / 8 GB RAM): ~5 GB per executor, rest for OS/worker daemon
        .config("spark.executor.memory", "4g")
        .config("spark.executor.memoryOverhead", "1g")
        .getOrCreate()
    )
    return spark


def compute_h3_hotspots(
    spark: SparkSession,
    input_s3_uri: str,
    output_s3_uri: str,
    target_res: int = 6,
    k_ring: int = 1,
) -> None:
    # 1. Load ACLED data from the read-only course S3 bucket
    acled_sdf = spark.read.option("header", "true").parquet(input_s3_uri)

    # 2. Filter valid coordinates/dates and apply precision weighting
    # geo_precision: 1 = exact town/village, 2 = vicinity, 3 = provincial centroid
    events_h3 = (
        acled_sdf
        .select("event_date", "region", "country", "latitude", "longitude", "geo_precision", "fatalities")
        .where(
            F.col("latitude").isNotNull()
            & F.col("longitude").isNotNull()
            & F.col("event_date").isNotNull()
        )
        .withColumn(
            "precision_weight",
            F.when(F.col("geo_precision") == 1, 1.0)
             .when(F.col("geo_precision") == 2, 0.5)
             .otherwise(0.1)
        )
        .withColumn("weighted_events", F.col("precision_weight"))
        .withColumn("weighted_fatalities", F.coalesce(F.col("fatalities"), F.lit(0)) * F.col("precision_weight"))
        .withColumn("h3_cell", h3spark.latlng_to_cell("latitude", "longitude", target_res))
        .withColumn("day_epoch", F.unix_date(F.to_date("event_date")) * 86400)
    )

    # 3. Pre-aggregate to (h3_cell, day_epoch) and retain region/country metadata
    daily_cell_sdf = (
        events_h3
        .groupBy("h3_cell", "day_epoch")
        .agg(
            F.first("region").alias("region"),
            F.first("country").alias("country"),
            F.sum("weighted_events").alias("daily_events"),
            F.sum("weighted_fatalities").alias("daily_fatalities"),
        )
        .repartition("h3_cell")
    )

    # 4. 30-day trailing rolling window (29 prior days + current day in seconds)
    win_30d = (
        Window
        .partitionBy("h3_cell")
        .orderBy("day_epoch")
        .rangeBetween(-29 * 86400, 0)
    )

    rolling_30d_sdf = (
        daily_cell_sdf
        .withColumn("events_30d", F.sum("daily_events").over(win_30d))
        .withColumn("fatalities_30d", F.sum("daily_fatalities").over(win_30d))
    )

    # 5. Build sparse k-ring neighbor adjacency lookup for active H3 cells
    distinct_cells = (
        rolling_30d_sdf
        .select("h3_cell")
        .distinct()
        .withColumn("neighbor_cell", F.explode(h3spark.grid_disk("h3_cell", k_ring)))
        .cache()
    )

    # 6. Join each cell with its k-ring neighborhood on the same date
    neighbor_joined = (
        rolling_30d_sdf.alias("center")
        .join(distinct_cells.alias("adj"), F.col("center.h3_cell") == F.col("adj.h3_cell"))
        .join(
            rolling_30d_sdf.alias("nbr"),
            (F.col("adj.neighbor_cell") == F.col("nbr.h3_cell"))
            & (F.col("center.day_epoch") == F.col("nbr.day_epoch")),
            how="left",
        )
        .groupBy("center.h3_cell", "center.day_epoch")
        .agg(
            F.first("center.region").alias("region"),
            F.first("center.country").alias("country"),
            F.first("center.events_30d").alias("events_30d"),
            F.first("center.fatalities_30d").alias("fatalities_30d"),
            F.sum(F.coalesce(F.col("nbr.events_30d"), F.lit(0.0))).alias("local_sum_events"),
            F.count("adj.neighbor_cell").alias("k_neighbors"),
        )
    )

    # 7. Compute Getis-Ord Gi* neighbor-smoothed z-score per day
    day_window = Window.partitionBy("day_epoch")

    hotspots_sdf = (
        neighbor_joined
        .withColumn("global_mean", F.avg("events_30d").over(day_window))
        .withColumn("global_std", F.stddev("events_30d").over(day_window))
        .withColumn("n_cells", F.count("h3_cell").over(day_window))
        # Variance term of the Gi* denominator: (n*k - k^2) / (n - 1).
        # try_divide returns NULL instead of raising under ANSI mode (default in Spark 4).
        .withColumn(
            "gi_variance_term",
            F.try_divide(
                (F.col("n_cells") * F.col("k_neighbors")) - (F.col("k_neighbors") ** 2),
                F.col("n_cells") - 1,
            ),
        )
        .withColumn(
            "gi_denominator",
            F.col("global_std") * F.sqrt(F.col("gi_variance_term")),
        )
        # Gi* is undefined when the denominator is 0, negative-rooted (NaN), or NULL
        # (e.g. a day with very few active cells, where n_cells <= k_neighbors): score it 0
        .withColumn(
            "gi_star_zscore",
            F.when(
                F.col("gi_denominator") > 0,
                F.try_divide(
                    F.col("local_sum_events") - (F.col("global_mean") * F.col("k_neighbors")),
                    F.col("gi_denominator"),
                ),
            ).otherwise(F.lit(0.0)),
        )
        .fillna({"gi_star_zscore": 0.0})
        .withColumn("is_hotspot", F.col("gi_star_zscore") >= 1.96)
    )

    # 8. Format for PyDeck (hex string H3 index) and write partitioned Parquet to S3
    dashboard_hotspots = (
        hotspots_sdf
        .withColumn("h3_hex", h3spark.int_to_str("h3_cell"))
        .withColumn("date", F.to_date(F.from_unixtime("day_epoch")))
        .withColumn("year", F.year("date"))
        .select(
            "h3_hex",
            "date",
            "year",
            "region",
            "country",
            "events_30d",
            "fatalities_30d",
            "gi_star_zscore",
            "is_hotspot",
        )
    )

    # repartition by the partition columns (adds a shuffle, so the Gi* computation stays
    # parallel) and yields roughly one file per year/region folder
    (
        dashboard_hotspots
        .repartition("year", "region")
        .write
        .mode("overwrite")
        .partitionBy("year", "region")
        .parquet(output_s3_uri)
    )

    distinct_cells.unpersist()


if __name__ == "__main__":

    INPUT_URI = "s3a://dsan6000-data/acled_events.parquet"
    OUTPUT_URI = "s3a://dsan6000-eb1481/dashboard/hotspots_h3.parquet"

    spark_session = create_spark_session()
    try:
        compute_h3_hotspots(spark_session, INPUT_URI, OUTPUT_URI, target_res=6, k_ring=1)
        print(f"Successfully wrote H3 hotspots to {OUTPUT_URI}")
    finally:
        spark_session.stop()