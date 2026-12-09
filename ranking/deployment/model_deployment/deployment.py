"""Promotion gate for the UC model. One script, one --step per job task.

  evaluate  new version vs @champion on the holdout; fail if worse
  approve   fail until the version has tag Approval_Check=Approved (the Approve button in UC)
  deploy    first version -> @champion; later versions -> @challenger at rollout_pct
  promote   @challenger becomes @champion, rollout_pct=0 (rollout complete)
  rollback  drop @challenger, rollout_pct=0 (all traffic back on @champion)
  verify    CI check that a version is on @champion or @challenger
  link      connect the model to the deployment job (CI runs this after each deploy,
            because the bundle's registered_models resource cannot set it)

Anything that reads the model from UC (backend, external inference app) sees the same
alias + rollout_pct, so they all switch at the same moment.
"""
import argparse
import os
import sys

APPROVAL_TAG = "Approval_Check"  # must match the approval task's name in jobs.yml


def passes_gate(challenger, champion, tolerance=0.005):
    """Challenger may not be worse than champion by more than `tolerance`. No champion -> pass."""
    return champion is None or challenger >= champion - tolerance


def resolve_version(client, name, version):
    if version != "latest":
        return version
    return str(max(int(v.version) for v in client.search_model_versions(f"name='{name}'")))


def alias_version(client, name, alias):
    try:
        return client.get_model_version_by_alias(name, alias).version
    except Exception:
        return None


def evaluate(client, name, version, table, src_dir):
    import mlflow
    from pyspark.sql import SparkSession
    sys.path.insert(0, src_dir or os.path.dirname(os.path.abspath(sys.argv[0])))
    from train import FEATURES, ndcg_at_k, split_by_date

    _, holdout = split_by_date(SparkSession.builder.getOrCreate().table(table).toPandas())

    def score(v):
        preds = mlflow.pyfunc.load_model(f"models:/{name}/{v}").predict(holdout[FEATURES])
        return ndcg_at_k(holdout.assign(score=preds), "score", 10)

    new = score(version)
    champ_v = alias_version(client, name, "champion")
    champ = score(champ_v) if champ_v and champ_v != version else None
    client.set_model_version_tag(name, version, "eval_ndcg_at_10", f"{new:.4f}")
    if champ is not None:
        client.set_model_version_tag(name, version, "champion_ndcg_at_10", f"{champ:.4f}")
    print(f"v{version} NDCG@10={new:.4f} vs champion v{champ_v}={champ}")
    if not passes_gate(new, champ):
        raise SystemExit(f"Gate failed: v{version} {new:.4f} < champion {champ:.4f}")


def main(a):
    from mlflow import MlflowClient
    client = MlflowClient(registry_uri="databricks-uc")
    name = a.model_name
    version = resolve_version(client, name, a.model_version) if a.model_version else None

    if a.step == "evaluate":
        evaluate(client, name, version, a.table, a.src_dir)

    elif a.step == "approve":
        if client.get_model_version(name, version).tags.get(APPROVAL_TAG, "").lower() != "approved":
            raise SystemExit(f"{name} v{version} is not approved yet. Click Approve on the model version page.")
        print("Approved.")

    elif a.step == "deploy":
        if alias_version(client, name, "champion") is None:
            client.set_registered_model_alias(name, "champion", version)
            client.set_registered_model_tag(name, "rollout_pct", "0")
            print(f"No champion yet: v{version} -> @champion")
        else:
            client.set_registered_model_alias(name, "challenger", version)
            client.set_registered_model_tag(name, "rollout_pct", str(a.rollout_pct))
            print(f"v{version} -> @challenger at {a.rollout_pct}%")

    elif a.step == "promote":
        v = alias_version(client, name, "challenger")
        if not v:
            raise SystemExit(f"{name} has no @challenger to promote.")
        old = alias_version(client, name, "champion")
        if old:
            client.set_model_version_tag(name, old, "rollout_status", "retired")
            client.set_registered_model_tag(name, "previous_champion", old)
        client.set_registered_model_alias(name, "champion", v)
        client.delete_registered_model_alias(name, "challenger")
        client.set_registered_model_tag(name, "rollout_pct", "0")
        client.set_model_version_tag(name, v, "rollout_status", "champion")
        print(f"v{v} -> @champion (was v{old}); rollout complete")

    elif a.step == "rollback":
        client.set_registered_model_tag(name, "rollout_pct", "0")
        v = alias_version(client, name, "challenger")
        if v:
            client.delete_registered_model_alias(name, "challenger")
            client.set_model_version_tag(name, v, "rollout_status", "rolled_back")
        print(f"Rolled back {'v' + v if v else 'nothing'}; 100% traffic on @champion")

    elif a.step == "verify":
        aliases = set(client.get_model_version(name, version).aliases)
        assert aliases & {"champion", "challenger"}, f"v{version} has no rollout alias: {aliases}"
        assert "rollout_pct" in client.get_registered_model(name).tags, "rollout_pct tag missing"
        print(f"PASS: v{version} aliases={sorted(aliases)}")

    elif a.step == "link":
        client.update_registered_model(name, deployment_job_id=a.deployment_job_id)
        print(f"{name} -> deployment job {a.deployment_job_id}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--step", required=True, choices=["evaluate", "approve", "deploy", "promote", "rollback", "verify", "link"])
    p.add_argument("--model-name", required=True)
    p.add_argument("--model-version")
    p.add_argument("--table")
    p.add_argument("--rollout-pct", type=int, default=10)
    p.add_argument("--deployment-job-id")
    p.add_argument("--src-dir", help="folder containing training/train.py (job tasks)")
    main(p.parse_args())
