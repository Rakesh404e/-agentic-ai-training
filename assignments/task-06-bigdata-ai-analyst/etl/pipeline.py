"""
Spark ETL pipeline: raw dirty CSV -> cleaned, partitioned Parquet warehouse.

Run:
    python -m etl.pipeline
or:
    python etl/pipeline.py

Reads:  data/raw/orders.csv           (see etl/generate_data.py)
Writes: data/warehouse/orders/        (Parquet, partitioned by order_month)

Design notes (see README.md for the full write-up):
  - We use an EXPLICIT schema instead of inferSchema=True. inferSchema forces
    Spark to do a full extra pass over the file just to sniff types, and on a
    file with deliberately dirty data (negative numbers mixed with nulls,
    empty strings) type inference is unreliable — a column that is "mostly"
    integers but has a few malformed values can silently get inferred as
    string, breaking every downstream numeric operation. An explicit
    StructType is faster (single pass) and deterministic.
  - Nulls in city/category are DROPPED rather than filled. A synthetic filler
    like "Unknown" would silently corrupt groupby-based analytics (e.g. "which
    city has the highest return rate?") by inventing a fake city/category
    bucket. Since these are structural dimension columns (not measures), we'd
    rather lose ~1% of rows than lie about where an order came from.
  - Negative quantity/unit_price rows are DROPPED, not corrected (e.g. by
    taking abs()). We have no way to know whether a negative quantity was
    supposed to be positive or was a sign of a different upstream bug (e.g. a
    return/refund event that leaked into the orders feed); silently flipping
    the sign would fabricate a number. Dropping is the safe, honest choice.
  - Duplicate order_id rows are removed with dropDuplicates(["order_id"]),
    keeping an arbitrary one of the duplicate pair since our generator makes
    duplicates near-identical re-emissions of the same event.
"""

import os
import shutil

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType, TimestampType,
)

RAW_PATH = os.environ.get("RAW_DATA_PATH", "data/raw/orders.csv")
WAREHOUSE_PATH = os.environ.get("WAREHOUSE_PATH", "data/warehouse/orders")

ORDERS_SCHEMA = StructType([
    StructField("order_id", StringType(), True),
    StructField("order_ts", TimestampType(), True),
    StructField("customer_id", StringType(), True),
    StructField("city", StringType(), True),
    StructField("category", StringType(), True),
    StructField("product_name", StringType(), True),
    StructField("quantity", IntegerType(), True),
    StructField("unit_price", DoubleType(), True),
    StructField("discount_pct", DoubleType(), True),
    StructField("payment_method", StringType(), True),
    StructField("status", StringType(), True),
])


def get_spark() -> SparkSession:
    master = os.environ.get("SPARK_MASTER", "local[*]")
    driver_memory = os.environ.get("SPARK_DRIVER_MEMORY", "4g")
    return (
        SparkSession.builder
        .appName("orders-etl")
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def run(raw_path: str = RAW_PATH, warehouse_path: str = WAREHOUSE_PATH) -> dict:
    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")

    report = {}

    df = spark.read.csv(
        raw_path,
        header=True,
        schema=ORDERS_SCHEMA,
    )
    rows_in = df.count()
    report["rows_in"] = rows_in

    # --- Rule 1: drop exact duplicate order_ids (keep first occurrence) ---
    deduped = df.dropDuplicates(["order_id"])
    rows_after_dedup = deduped.count()
    report["dropped_duplicate_order_id"] = rows_in - rows_after_dedup

    # --- Rule 2: drop rows with non-positive quantity or unit_price ---
    valid_numeric = deduped.filter((F.col("quantity") > 0) & (F.col("unit_price") > 0))
    rows_after_numeric = valid_numeric.count()
    report["dropped_invalid_numeric"] = rows_after_dedup - rows_after_numeric

    # --- Rule 3: drop rows with null/empty city or category ---
    cleaned = valid_numeric.filter(
        F.col("city").isNotNull() & (F.trim(F.col("city")) != "") &
        F.col("category").isNotNull() & (F.trim(F.col("category")) != "")
    )
    rows_after_nulls = cleaned.count()
    report["dropped_null_city_or_category"] = rows_after_numeric - rows_after_nulls

    # --- Derive columns ---
    enriched = (
        cleaned
        .withColumn(
            "revenue",
            F.round(
                F.col("quantity") * F.col("unit_price") * (1 - F.col("discount_pct") / 100.0),
                2,
            ),
        )
        .withColumn("order_date", F.to_date("order_ts"))
        .withColumn("order_month", F.date_format("order_ts", "yyyy-MM"))
    )

    rows_out = enriched.count()
    report["rows_out"] = rows_out

    # --- Write partitioned, idempotent Parquet ---
    if os.path.exists(warehouse_path):
        shutil.rmtree(warehouse_path)
    (
        enriched.write
        .mode("overwrite")
        .partitionBy("order_month")
        .parquet(warehouse_path)
    )

    _print_report(report)
    spark.stop()
    return report


def _print_report(report: dict) -> None:
    print("=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)
    print(f"  rows in:                          {report['rows_in']:>10,}")
    print(f"  dropped (duplicate order_id):     {report['dropped_duplicate_order_id']:>10,}")
    print(f"  dropped (invalid quantity/price):  {report['dropped_invalid_numeric']:>10,}")
    print(f"  dropped (null city/category):      {report['dropped_null_city_or_category']:>10,}")
    print(f"  rows out:                          {report['rows_out']:>10,}")
    total_dropped = report['rows_in'] - report['rows_out']
    pct = (total_dropped / report['rows_in'] * 100) if report['rows_in'] else 0
    print(f"  total dropped:                     {total_dropped:>10,}  ({pct:.2f}%)")
    print("=" * 60)


if __name__ == "__main__":
    run()
