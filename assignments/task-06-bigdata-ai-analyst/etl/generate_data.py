"""
Synthetic e-commerce orders dataset generator.

Generates >= 1,000,000 rows of raw, deliberately dirty order data as CSV in
data/raw/orders.csv. The Spark ETL pipeline (etl/pipeline.py) is responsible
for cleaning this before it becomes queryable.

Run:
    python -m etl.generate_data
    python -m etl.generate_data --rows 1500000 --seed 7

Dirty data injected on purpose (see README.md "Planted Anomaly" section):
  - ~1% duplicate order_id rows (same order re-emitted, simulating an
    upstream at-least-once delivery bug)
  - ~2% rows with a negative quantity or unit_price (simulates a sign bug in
    the source system)
  - ~1% rows with a null city or category (simulates missing dimension data)

Planted anomalies for the Insight Agent to find:
  1. VOLUME SPIKE: Bengaluru's order volume is boosted ~5x during one
     specific week (see BENGALURU_SPIKE_WEEK_OFFSET below), simulating a
     flash-sale / regional promo event.
  2. QUALITY ANOMALY: the "Furniture" category has an abnormally high return
     rate (~35%, vs. a baseline of ~5-8% for every other category),
     simulating a systemic product-quality issue.

Both anomalies are documented in README.md with the exact numbers a
reviewer should expect to see reproduced by `python main.py --insights`.
"""

import argparse
import csv
import os
import random
from datetime import datetime, timedelta

import numpy as np
from faker import Faker

fake = Faker()

CITIES = [
    "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata",
    "Pune", "Ahmedabad", "Jaipur", "Surat", "Lucknow", "Kanpur",
    "Nagpur", "Indore", "Bhopal", "Patna", "Vadodara", "Coimbatore",
]

CATEGORIES = [
    "Electronics", "Fashion", "Home & Kitchen", "Beauty", "Sports",
    "Books", "Toys", "Furniture", "Groceries", "Automotive",
]

PRODUCTS_BY_CATEGORY = {
    "Electronics": ["Wireless Earbuds", "Smartphone", "Laptop", "Smartwatch", "Bluetooth Speaker"],
    "Fashion": ["Cotton T-Shirt", "Denim Jeans", "Running Shoes", "Leather Wallet", "Handbag"],
    "Home & Kitchen": ["Non-Stick Pan", "Mixer Grinder", "Air Fryer", "Bedsheet Set", "Water Bottle"],
    "Beauty": ["Face Wash", "Lipstick", "Shampoo", "Sunscreen", "Perfume"],
    "Sports": ["Yoga Mat", "Cricket Bat", "Dumbbell Set", "Football", "Running Shorts"],
    "Books": ["Novel", "Cookbook", "Self-Help Book", "Comic Book", "Textbook"],
    "Toys": ["Building Blocks", "Remote Control Car", "Puzzle Set", "Action Figure", "Board Game"],
    "Furniture": ["Study Table", "Office Chair", "Bookshelf", "Sofa Set", "Bed Frame"],
    "Groceries": ["Rice 5kg", "Cooking Oil 1L", "Atta 5kg", "Tea Powder", "Spice Combo Pack"],
    "Automotive": ["Car Phone Mount", "Seat Cover Set", "Dash Cam", "Tyre Inflator", "Car Vacuum Cleaner"],
}

PAYMENT_METHODS = ["UPI", "Card", "COD", "Wallet"]

# Baseline probabilities for order status, per category. Furniture is
# deliberately given a much higher return probability -- this is the planted
# quality anomaly the Insight Agent must find.
BASE_STATUS_WEIGHTS = {"delivered": 0.86, "returned": 0.07, "cancelled": 0.07}
FURNITURE_STATUS_WEIGHTS = {"delivered": 0.55, "returned": 0.35, "cancelled": 0.10}

# The volume-spike anomaly: Bengaluru gets ~5x its normal order volume during
# one specific week, N weeks before the end of the 12-month window.
BENGALURU_SPIKE_WEEKS_BEFORE_END = 6
BENGALURU_SPIKE_MULTIPLIER = 5

DUPLICATE_RATE = 0.01
NEGATIVE_NUMERIC_RATE = 0.02
NULL_DIMENSION_RATE = 0.01


def _weighted_status(category: str) -> str:
    weights = FURNITURE_STATUS_WEIGHTS if category == "Furniture" else BASE_STATUS_WEIGHTS
    return random.choices(list(weights.keys()), weights=list(weights.values()), k=1)[0]


def _random_timestamp_in_window(start: datetime, end: datetime) -> datetime:
    delta_seconds = int((end - start).total_seconds())
    return start + timedelta(seconds=random.randint(0, delta_seconds))


def _spike_week_bounds(end: datetime) -> tuple:
    spike_start = end - timedelta(weeks=BENGALURU_SPIKE_WEEKS_BEFORE_END + 1)
    spike_end = spike_start + timedelta(weeks=1)
    return spike_start, spike_end


def _make_row(order_index: int, start: datetime, end: datetime, spike_bounds: tuple, customer_pool: list) -> dict:
    category = random.choice(CATEGORIES)
    product_name = random.choice(PRODUCTS_BY_CATEGORY[category])
    city = random.choice(CITIES)

    order_ts = _random_timestamp_in_window(start, end)

    quantity = random.randint(1, 5)
    unit_price = round(random.uniform(99, 45000), 2)
    discount_pct = round(random.uniform(0, 30), 2)
    payment_method = random.choice(PAYMENT_METHODS)
    status = _weighted_status(category)
    customer_id = random.choice(customer_pool)

    return {
        "order_id": f"ORD{order_index:09d}",
        "order_ts": order_ts.strftime("%Y-%m-%d %H:%M:%S"),
        "customer_id": customer_id,
        "city": city,
        "category": category,
        "product_name": product_name,
        "quantity": quantity,
        "unit_price": unit_price,
        "discount_pct": discount_pct,
        "payment_method": payment_method,
        "status": status,
    }


def _apply_negative_numeric(row: dict) -> dict:
    dirty = dict(row)
    if random.random() < 0.5:
        dirty["quantity"] = -dirty["quantity"] if dirty["quantity"] != 0 else -1
    else:
        dirty["unit_price"] = -dirty["unit_price"]
    return dirty


def _apply_null_dimension(row: dict) -> dict:
    dirty = dict(row)
    if random.random() < 0.5:
        dirty["city"] = ""
    else:
        dirty["category"] = ""
    return dirty


def generate(rows: int, out_path: str, seed: int = 42) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    Faker.seed(seed)

    end = datetime(2026, 7, 17)  # aligned with the assignment "issued" date
    start = end - timedelta(days=365)
    spike_bounds = _spike_week_bounds(end)

    n_customers = 50_000
    customer_pool = [f"CUST{i:07d}" for i in range(1, n_customers + 1)]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fieldnames = [
        "order_id", "order_ts", "customer_id", "city", "category",
        "product_name", "quantity", "unit_price", "discount_pct",
        "payment_method", "status",
    ]

    stats = {
        "rows_written": 0,
        "duplicates_injected": 0,
        "negative_numeric_injected": 0,
        "null_dimension_injected": 0,
        "bengaluru_spike_rows": 0,
    }

    # Reserve a slice of the row budget for the Bengaluru spike-week orders so
    # the total still lands at >= `rows`, on top of the normal random spread.
    spike_row_count = int(rows * 0.015) * BENGALURU_SPIKE_MULTIPLIER
    normal_row_count = rows - int(rows * 0.015)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        order_index = 1

        # --- Normal rows spread uniformly across the full 12-month window ---
        for _ in range(normal_row_count):
            row = _make_row(order_index, start, end, spike_bounds, customer_pool)
            order_index += 1

            roll = random.random()
            if roll < NEGATIVE_NUMERIC_RATE:
                row = _apply_negative_numeric(row)
                stats["negative_numeric_injected"] += 1
            elif roll < NEGATIVE_NUMERIC_RATE + NULL_DIMENSION_RATE:
                row = _apply_null_dimension(row)
                stats["null_dimension_injected"] += 1

            writer.writerow(row)
            stats["rows_written"] += 1

            if random.random() < DUPLICATE_RATE:
                writer.writerow(row)  # exact re-emission -> duplicate order_id
                stats["rows_written"] += 1
                stats["duplicates_injected"] += 1

        # --- Planted anomaly: Bengaluru volume spike in one specific week ---
        spike_start, spike_end = spike_bounds
        for _ in range(spike_row_count):
            row = _make_row(order_index, start, end, spike_bounds, customer_pool)
            order_index += 1
            row["city"] = "Bengaluru"
            row["order_ts"] = _random_timestamp_in_window(spike_start, spike_end).strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow(row)
            stats["rows_written"] += 1
            stats["bengaluru_spike_rows"] += 1

    stats["spike_week_start"] = spike_start.strftime("%Y-%m-%d")
    stats["spike_week_end"] = spike_end.strftime("%Y-%m-%d")
    return stats


def _print_summary(stats: dict, out_path: str) -> None:
    print("=" * 60)
    print("SYNTHETIC DATA GENERATION SUMMARY")
    print("=" * 60)
    print(f"  output file:                  {out_path}")
    print(f"  rows written:                 {stats['rows_written']:>10,}")
    print(f"  duplicate order_id rows:      {stats['duplicates_injected']:>10,}")
    print(f"  negative qty/price rows:      {stats['negative_numeric_injected']:>10,}")
    print(f"  null city/category rows:      {stats['null_dimension_injected']:>10,}")
    print(f"  Bengaluru spike-week rows:    {stats['bengaluru_spike_rows']:>10,}")
    print(f"  Bengaluru spike week:         {stats['spike_week_start']} to {stats['spike_week_end']}")
    print("  Furniture return-rate anomaly baked into per-row status weights")
    print("  (Furniture ~35% return rate vs. ~7% baseline for other categories).")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic e-commerce orders CSV.")
    parser.add_argument("--rows", type=int, default=1_050_000, help="Number of base rows to generate (duplicates add more).")
    parser.add_argument("--out", type=str, default="data/raw/orders.csv", help="Output CSV path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    stats = generate(rows=args.rows, out_path=args.out, seed=args.seed)
    _print_summary(stats, args.out)


if __name__ == "__main__":
    main()