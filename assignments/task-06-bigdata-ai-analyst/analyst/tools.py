"""
Spark-backed tools the agent calls. This is the ONLY interface between the
LLM and the data — the agent never sees more than ~50 raw rows at a time,
and never sees the underlying Parquet files directly.

A single SparkSession is created once at import time and the cleaned Parquet
warehouse is registered as the `orders` temp view. All three tools query
through that view.
"""

import os

from langchain_core.tools import tool
from pyspark.sql import SparkSession
from pyspark.sql.utils import AnalysisException

from analyst.guardrails import validate_sql

WAREHOUSE_PATH = os.environ.get("WAREHOUSE_PATH", "data/warehouse/orders")

_spark = None


def get_spark() -> SparkSession:
    global _spark
    if _spark is None:
        master = os.environ.get("SPARK_MASTER", "local[*]")
        driver_memory = os.environ.get("SPARK_DRIVER_MEMORY", "4g")
        _spark = (
            SparkSession.builder
            .appName("orders-analyst")
            .master(master)
            .config("spark.driver.memory", driver_memory)
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate()
        )
        _spark.sparkContext.setLogLevel("WARN")
        df = _spark.read.parquet(WAREHOUSE_PATH)
        df.createOrReplaceTempView("orders")
    return _spark


def _df_to_markdown(pdf) -> str:
    """Render a pandas DataFrame (already limited to <=50 rows) as a markdown table."""
    if pdf.empty:
        return "(no rows returned)"
    cols = list(pdf.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in pdf.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


@tool
def get_schema() -> str:
    """Return the orders table name, its columns with types, and 3 sample rows as text.
    Call this first if you're unsure what columns exist before writing SQL."""
    spark = get_spark()
    df = spark.table("orders")
    schema_lines = [f"  - {f.name}: {f.dataType.simpleString()}" for f in df.schema.fields]
    sample = df.limit(3).toPandas()
    return (
        "Table: orders\n"
        "Columns:\n" + "\n".join(schema_lines) + "\n\n"
        "3 sample rows:\n" + _df_to_markdown(sample)
    )


@tool
def run_spark_sql(query: str) -> str:
    """Validate then execute a Spark SQL SELECT statement against the `orders` view.
    Returns at most 50 rows, formatted as a markdown table.
    On failure (invalid SQL, blocked statement, or a Spark execution error),
    returns the error message as a string instead of raising -- use the error
    to fix and retry your query."""
    is_valid, result = validate_sql(query)
    if not is_valid:
        return f"QUERY REJECTED: {result}"

    safe_query = result
    spark = get_spark()
    try:
        result_df = spark.sql(safe_query)
        pdf = result_df.limit(50).toPandas()
        return _df_to_markdown(pdf)
    except AnalysisException as e:
        return f"SPARK ERROR (analysis): {str(e).splitlines()[0]}"
    except Exception as e:  # noqa: BLE001 -- intentionally broad: never raise to the agent
        return f"SPARK ERROR: {str(e).splitlines()[0]}"


@tool
def get_column_stats(column: str) -> str:
    """Return summary statistics for one column of the orders table.
    For categorical (string) columns: distinct count + top 10 most frequent values.
    For numeric columns: min, max, mean, and standard deviation."""
    spark = get_spark()
    df = spark.table("orders")

    if column not in df.columns:
        return f"ERROR: '{column}' is not a column of orders. Columns are: {', '.join(df.columns)}"

    dtype = dict(df.dtypes)[column]
    try:
        if dtype in ("int", "bigint", "double", "float"):
            stats = df.selectExpr(
                f"min({column}) as min",
                f"max({column}) as max",
                f"mean({column}) as mean",
                f"stddev({column}) as stddev",
            ).toPandas().iloc[0]
            return (
                f"Column '{column}' ({dtype}) numeric stats:\n"
                f"  min:    {stats['min']}\n"
                f"  max:    {stats['max']}\n"
                f"  mean:   {stats['mean']:.2f}\n"
                f"  stddev: {stats['stddev']:.2f}"
            )
        else:
            distinct_count = df.select(column).distinct().count()
            top10 = (
                df.groupBy(column).count()
                .orderBy("count", ascending=False)
                .limit(10)
                .toPandas()
            )
            return (
                f"Column '{column}' ({dtype}) categorical stats:\n"
                f"  distinct values: {distinct_count}\n"
                f"  top 10 by frequency:\n" + _df_to_markdown(top10)
            )
    except Exception as e:  # noqa: BLE001
        return f"ERROR computing stats for '{column}': {str(e).splitlines()[0]}"
