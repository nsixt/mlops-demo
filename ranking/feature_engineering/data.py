"""Synthetic retailer-product interactions, written to UC.

Each query_id is one retailer browse session with ~20 product impressions and a graded
relevance label (0-4). Relevance is driven by category affinity, popularity, margin and
region match, so a ranker has real signal to learn.

Run as a job task, or locally:  python data.py --catalog <c> --schema <s>
"""
import argparse

import numpy as np
import pandas as pd

TABLE = "retailer_product_interactions"
CATEGORIES = ["home_decor", "apparel", "beauty", "food_drink", "jewelry", "stationery", "toys", "wellness"]
SEGMENTS = ["boutique", "gift_shop", "museum_store", "online_only", "multi_location"]
REGIONS = ["northeast", "southeast", "midwest", "west", "international"]


def generate_interactions(n_retailers=1000, n_products=3000, sessions_per_retailer=3,
                          items_per_session=20, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    retailers = pd.DataFrame({
        "retailer_id": [f"r_{i:05d}" for i in range(n_retailers)],
        "retailer_segment": rng.choice(SEGMENTS, n_retailers),
        "retailer_region": rng.choice(REGIONS, n_retailers),
        "retailer_store_count": rng.integers(1, 25, n_retailers),
        "preferred_category": rng.choice(CATEGORIES, n_retailers),
    })
    products = pd.DataFrame({
        "product_id": [f"p_{i:05d}" for i in range(n_products)],
        "product_category": rng.choice(CATEGORIES, n_products),
        "brand_region": rng.choice(REGIONS, n_products),
        "wholesale_price": np.round(rng.lognormal(3.0, 0.6, n_products), 2),
        "margin_pct": np.round(rng.uniform(0.3, 0.65, n_products), 3),
        "product_popularity": np.round(rng.beta(2, 5, n_products), 4),
        "days_since_launch": rng.integers(1, 720, n_products),
    })

    n_queries = n_retailers * sessions_per_retailer
    q_retailer = np.repeat(np.arange(n_retailers), sessions_per_retailer)
    rows_query = np.repeat(np.arange(n_queries), items_per_session)
    df = pd.concat([
        retailers.iloc[np.repeat(q_retailer, items_per_session)].reset_index(drop=True),
        products.iloc[rng.integers(0, n_products, n_queries * items_per_session)].reset_index(drop=True),
    ], axis=1)
    df.insert(0, "query_id", [f"q_{q:06d}" for q in rows_query])

    same_cat = (df["preferred_category"] == df["product_category"]).astype(float)
    df["retailer_category_affinity"] = np.round(np.clip(0.6 * same_cat + rng.normal(0.2, 0.15, len(df)), 0, 1), 4)
    df["is_same_region"] = (df["retailer_region"] == df["brand_region"]).astype(int)

    score = (2.2 * df["retailer_category_affinity"] + 1.5 * df["product_popularity"]
             + 1.0 * df["margin_pct"] + 0.4 * df["is_same_region"]
             - 0.0008 * df["days_since_launch"] + rng.normal(0, 0.35, len(df)))
    df["relevance"] = pd.cut(score, bins=[-np.inf, 0.9, 1.4, 1.9, 2.4, np.inf], labels=[0, 1, 2, 3, 4]).astype(int)
    df["event_date"] = (pd.Timestamp("2026-09-01") + pd.to_timedelta(rows_query % 90, unit="D")).date
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", required=True)
    p.add_argument("--schema", required=True)
    p.add_argument("--n-retailers", type=int, default=1000)
    a = p.parse_args()

    from pyspark.sql import SparkSession
    spark = SparkSession.builder.getOrCreate()
    table = f"{a.catalog}.{a.schema}.{TABLE}"
    pdf = generate_interactions(n_retailers=a.n_retailers)
    spark.createDataFrame(pdf).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
    spark.sql(f"COMMENT ON TABLE {table} IS 'Synthetic retailer-product impressions with graded "
              "relevance (0-4). One query_id = one retailer browse session.'")
    print(f"Wrote {len(pdf):,} rows to {table}")
