"""Train a LightGBM LambdaRank ranker and track everything in MLflow.

Runs the same way on external compute (laptop, container, Anyscale) and as a Databricks
job task. Externally, only three things touch Databricks: MLflow tracking, the UC model
registry, and reading the training table (via Databricks Connect).

External run:
  export DATABRICKS_CONFIG_PROFILE=<profile>
  export MLFLOW_TRACKING_URI=databricks MLFLOW_REGISTRY_URI=databricks-uc
  python train.py --table <catalog>.<schema>.retailer_product_interactions \
                  --model-name <catalog>.<schema>.ranker \
                  --experiment /Shared/mlops_ranking_experiment

What gets tracked (one parent run, one child run per config):
  params, NDCG@5/10/20, feature importance, training table + Delta version (lineage),
  the model with signature, and a UC model version with tags + description.
"""
import argparse
import os
import subprocess

import numpy as np
import pandas as pd

FEATURES = ["retailer_category_affinity", "product_popularity", "wholesale_price", "margin_pct",
            "days_since_launch", "retailer_store_count", "is_same_region"]
LABEL, GROUP = "relevance", "query_id"

SWEEP = [  # small grid so the MLflow run comparison has something to compare
    {"learning_rate": 0.05, "num_leaves": 31, "n_estimators": 200},
    {"learning_rate": 0.10, "num_leaves": 31, "n_estimators": 150},
    {"learning_rate": 0.05, "num_leaves": 63, "n_estimators": 250},
]
SAMPLE = [{"learning_rate": 0.1, "num_leaves": 15, "n_estimators": 30}]


# ---------- pure helpers (unit tested) ----------
def split_by_date(df, holdout_days=14):
    """Time-based split; whole queries stay on one side."""
    dates = pd.to_datetime(df["event_date"])
    cutoff = dates.max() - pd.Timedelta(days=holdout_days)
    return df[dates <= cutoff].sort_values(GROUP), df[dates > cutoff].sort_values(GROUP)


def _dcg(rels, k):
    rels = np.asarray(rels, dtype=float)[:k]
    return float(np.sum((2 ** rels - 1) / np.log2(np.arange(2, rels.size + 2)))) if rels.size else 0.0


def ndcg_at_k(df, score_col, k=10):
    """Mean NDCG@k over queries."""
    vals = []
    for _, g in df.groupby(GROUP, sort=False):
        ideal = _dcg(np.sort(g[LABEL].to_numpy())[::-1], k)
        if ideal > 0:
            vals.append(_dcg(g.sort_values(score_col, ascending=False)[LABEL].to_numpy(), k) / ideal)
    return float(np.mean(vals)) if vals else 0.0


# ---------- Databricks / MLflow ----------
def get_spark():
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:  # running as a job task
        from pyspark.sql import SparkSession
        return SparkSession.builder.getOrCreate()
    from databricks.connect import DatabricksSession  # external compute
    return DatabricksSession.builder.serverless().getOrCreate()


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return os.environ.get("GITHUB_SHA", "unknown")[:7]


def train_one(train, test, params):
    import lightgbm as lgb
    model = lgb.LGBMRanker(objective="lambdarank", verbose=-1, **params)
    model.fit(train[FEATURES], train[LABEL], group=train.groupby(GROUP, sort=False).size().to_numpy())
    scored = test.assign(score=model.predict(test[FEATURES]))
    return model, {f"ndcg_at_{k}": ndcg_at_k(scored, "score", k) for k in (5, 10, 20)}


def main(a):
    import mlflow
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(a.experiment)
    spark = get_spark()

    # Lineage: log the UC table (pinned to its Delta version) as the training input.
    version = spark.sql(f"DESCRIBE HISTORY {a.table} LIMIT 1").first()["version"]
    dataset = mlflow.data.load_delta(table_name=a.table, version=version, name="interactions")
    train, test = split_by_date(dataset.df.toPandas())
    compute = "databricks_job" if "DATABRICKS_RUNTIME_VERSION" in os.environ else "external"
    tags = {"training_compute": compute, "git_sha": git_sha(), "source_table": a.table,
            "source_table_version": str(version)}

    with mlflow.start_run(run_name="ranker-sweep", tags=tags):
        best = None
        for i, params in enumerate(SAMPLE if a.sample else SWEEP):
            with mlflow.start_run(run_name=f"lambdarank-{i}", nested=True, tags=tags) as run:
                mlflow.log_input(dataset, context="training")
                mlflow.log_params(params)
                model, metrics = train_one(train, test, params)
                mlflow.log_metrics(metrics)
                imp = pd.DataFrame({"feature": FEATURES, "gain": model.booster_.feature_importance("gain")})
                mlflow.log_table(imp.sort_values("gain", ascending=False), "feature_importance.json")
                info = mlflow.lightgbm.log_model(
                    model, name="model", input_example=test[FEATURES].head(5),
                    signature=infer_signature(test[FEATURES], model.predict(test[FEATURES].head(5))))
                print(f"config {i}: {params} -> {metrics}")
                if best is None or metrics["ndcg_at_10"] > best[1]["ndcg_at_10"]:
                    best = (info.model_uri, metrics, params)

        # Register only the best config. This triggers the deployment job.
        uri, metrics, params = best
        mv = mlflow.register_model(uri, a.model_name, tags={**tags, "ndcg_at_10": f"{metrics['ndcg_at_10']:.4f}"})
        client = MlflowClient()
        client.update_model_version(a.model_name, mv.version, description=(
            f"LambdaRank {params}. NDCG@10={metrics['ndcg_at_10']:.4f} on the 14-day holdout. "
            f"Trained on {compute} compute from {a.table}@v{version}, commit {tags['git_sha']}."))
        if a.pre_approve:  # CI only: let the sandbox test pass the approval gate unattended
            client.set_model_version_tag(a.model_name, mv.version, "Approval_Check", "Approved")
        print(f"Registered {a.model_name} v{mv.version} (NDCG@10={metrics['ndcg_at_10']:.4f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--table", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--sample", action="store_true", help="one small config (CI)")
    p.add_argument("--pre-approve", action="store_true", help="tag the version as approved (CI)")
    main(p.parse_args())
