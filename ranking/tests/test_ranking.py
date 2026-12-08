"""Fast checks that run on every PR before anything deploys. No Databricks needed."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for d in ("feature_engineering", "training", "deployment/model_deployment"):
    sys.path.insert(0, str(ROOT / d))
from data import generate_interactions  # noqa: E402
from deployment import passes_gate  # noqa: E402
from train import FEATURES, GROUP, LABEL, ndcg_at_k, split_by_date  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return generate_interactions(n_retailers=50, n_products=200)


def test_dataset_has_training_columns(df):
    assert set(FEATURES + [GROUP, LABEL, "event_date"]) <= set(df.columns)
    assert df[LABEL].between(0, 4).all()


def test_dataset_is_deterministic():
    assert generate_interactions(n_retailers=10).equals(generate_interactions(n_retailers=10))


def test_split_keeps_queries_whole(df):
    train, test = split_by_date(df)
    assert len(test) and not set(train[GROUP]) & set(test[GROUP])


def test_ndcg(df):
    assert ndcg_at_k(df.assign(s=df[LABEL]), "s") == pytest.approx(1.0)
    assert 0 < ndcg_at_k(df.assign(s=np.random.default_rng(0).random(len(df))), "s") < 1


def test_gate():
    assert passes_gate(0.70, None)          # first model always passes
    assert passes_gate(0.70, 0.702)         # within tolerance
    assert not passes_gate(0.60, 0.70)      # clearly worse
