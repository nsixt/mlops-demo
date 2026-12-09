# Ranking MLOps: code promotion with Declarative Automation Bundles

One bundle-defined ML project, promoted from **staging** to **prod** across two Databricks
workspaces by GitHub Actions. Layout follows [databricks/mlops-stacks](https://github.com/databricks/mlops-stacks).
Training runs on external compute (laptop, container, Anyscale) and tracks to Databricks MLflow.
The bundle owns everything on the Databricks side.

- [1. What runs where](#1-what-runs-where)
- [2. How promotion works](#2-how-promotion-works)
- [3. Repo layout](#3-repo-layout)
- [4. Prerequisites](#4-prerequisites)
- [5. Setup, phase 1: staging](#5-setup-phase-1-staging)
- [6. Setup, phase 2: prod](#6-setup-phase-2-prod)
- [7. Day-to-day workflow](#7-day-to-day-workflow)
- [8. Demo script](#8-demo-script)
- [9. Swapping in real project code](#9-swapping-in-real-project-code)
- [10. Known limitations and gotchas](#10-known-limitations-and-gotchas)
- [11. Cleanup](#11-cleanup)

---

## 1. What runs where

```
 EXTERNAL                                  DATABRICKS (one workspace per environment)
 ┌──────────────────────────────┐          ┌───────────────────────────────────────────────┐
 │ GitHub                       │  deploy  │ Bundle "ranking" (same code in each workspace)│
 │  PR / main / release         │─────────▶│  UC schema  mlops_ranking                     │
 │  Actions: tests + bundle CLI │          │  UC model   mlops_ranking.ranker              │
 └──────────────────────────────┘          │  MLflow experiment /Shared/mlops_ranking_...  │
 ┌──────────────────────────────┐  MLflow  │  Jobs: data, deployment, promote, rollback,   │
 │ Training (laptop/Anyscale)   │─────────▶│        integration test                       │
 │  training/train.py           │  + UC    │                                               │
 │  MLFLOW_TRACKING_URI=databricks         │  New model version ──▶ deployment job:        │
 └──────────────────────────────┘          │   evaluate vs @champion ▶ approve ▶           │
                                           │   @challenger + rollout_pct                   │
                                           └───────────────────────────────────────────────┘
```

Anything that reads the model from UC (a backend, an external inference app) sees the same
`@champion` / `@challenger` aliases and `rollout_pct` tag, so all consumers switch together.

## 2. How promotion works

| Event | Workflow | What happens | Where |
|---|---|---|---|
| PR to `main` | `ranking-run-tests.yml` | unit tests, deploy bundle, **sandbox integration test** | staging |
| PR to `main` | `ranking-bundle-ci.yml` | validate bundle config | staging |
| merge to `main` | `ranking-bundle-cd-staging.yml` | deploy bundle | staging |
| merge `main` into `release` | `ranking-bundle-cd-prod.yml` | deploy bundle | prod |
| new model version in UC | (Databricks) | deployment job: evaluate, wait for approval, set `@challenger` at `rollout_pct` | that env |

**Code is promoted, not models.** Each environment gets the same reviewed code; models are
trained and gated inside each environment.

The **sandbox integration test** runs the real promotion path on a small sample: build dataset,
train, run the deployment job, verify an alias was set. It uses a separate model (`ranker_ci`)
so test versions never touch the real model's aliases.
With two targets, a PR deploys straight to staging; staging runs the PR's code until the
next merge to `main` redeploys it.

## 3. Repo layout

```
.github/workflows/
  ranking-run-tests.yml          PR: unit tests + sandbox integration test in staging
  ranking-bundle-ci.yml          PR: validate bundle for staging
  ranking-bundle-cd-staging.yml  push to main: deploy staging
  ranking-bundle-cd-prod.yml     push to release: deploy prod
ranking/
  databricks.yml                 bundle definition: variables + targets (staging, prod)
  resources/
    ml-artifacts-resource.yml    UC schema, UC registered model (description, grants), MLflow experiment
    model-workflow-resource.yml  data_job, deployment_job, promote_job, rollback_job, integration_test_job
  feature_engineering/data.py    synthetic retailer-product interactions -> UC table
  training/train.py              LightGBM LambdaRank + MLflow tracking; runs externally or as a job
  deployment/model_deployment/deployment.py
                                 promotion gate, one --step per task:
                                 evaluate | approve | deploy | promote | rollback | verify | link
  tests/test_ranking.py          unit tests, run on every PR (no Databricks needed)
  requirements.txt               deps for tests + external training
```

What `train.py` tracks: one parent run with a child run per config; params; NDCG@5/10/20;
feature importance table; the training table pinned to its Delta version as a dataset input;
the model with signature; a UC model version with description and tags
(`training_compute`, `git_sha`, `source_table`, `source_table_version`, `ndcg_at_10`).

## 4. Prerequisites

| Need | Why |
|---|---|
| Two Databricks workspaces with Unity Catalog and serverless jobs | staging and prod |
| Workspace admin in both | create service principals and grants |
| Databricks CLI (`databricks --version`) | deploy bundles, create SPs |
| `gh` CLI logged in, admin on this repo | GitHub environments, variables, secrets |
| Python 3.12 | unit tests and external training |
| macOS only: `brew install libomp` | LightGBM needs OpenMP |

Throughout: `R=<owner>/<repo>` (for example `R=your-org/mlops-demo`).

## 5. Setup, phase 1: staging

**Goal:** a PR deploys to staging and runs the sandbox test; a merge to `main` deploys staging.

**5.1 Log in to the staging workspace**
```bash
databricks auth login --host https://<staging-host> --profile mlops-staging
databricks catalogs list -p mlops-staging     # pick the catalog to use
```

**5.2 No config edits needed.** `databricks.yml` holds no workspace hosts or catalogs. CI reads
them from the GitHub environment (5.5). On a laptop, `-p <profile>` sets the host and
`--var catalog=<catalog>` sets the catalog.

**5.3 Create the staging CI service principal**
```bash
P=mlops-staging
databricks service-principals create --display-name mlops-ci -p $P -o json
#   save "id" as SP_ID and "applicationId" as APP_ID
databricks service-principal-secrets-proxy create <SP_ID> -p $P -o json
#   save "secret" (shown once)
```

**5.4 Give it permissions.** Add it to workspace admins (simplest for a demo) and grant catalog access:
```bash
ADMINS=$(databricks groups list -p $P --filter 'displayName eq "admins"' -o json | jq -r '.[0].id')
databricks groups patch $ADMINS -p $P --json '{"schemas":["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
  "Operations":[{"op":"add","path":"members","value":[{"value":"<SP_ID>"}]}]}'
databricks grants update catalog <catalog> -p $P --json '{"changes":[
  {"principal":"<APP_ID>","add":["USE_CATALOG","CREATE_SCHEMA"]}]}'
```
The SP will own everything CI deploys, and jobs run as the SP, not a person.

**5.5 Create the `staging` GitHub environment**
```bash
gh api -X PUT repos/$R/environments/staging
gh variable set DATABRICKS_HOST          --env staging -R $R --body https://<staging-host>
gh variable set DATABRICKS_CLIENT_ID     --env staging -R $R --body <APP_ID>
gh variable set DATABRICKS_CATALOG       --env staging -R $R --body <staging-catalog>
gh secret   set DATABRICKS_CLIENT_SECRET --env staging -R $R --body <secret>
```

**5.6 Turn on Actions and deploy staging for the first time**
```bash
gh api -X PUT repos/$R/actions/permissions -F enabled=true
gh workflow run ranking-bundle-cd-staging.yml -R $R --ref main
gh run watch -R $R
```

**5.7 Seed staging data (once)**
```bash
cd ranking && databricks bundle run data_job -t staging -p mlops-staging --var catalog=<staging-catalog>
```

**5.8 Test the PR flow**
```bash
git checkout -b test-pr
# make a small change, e.g. edit the model comment in resources/ml-artifacts-resource.yml
git commit -am "Test PR flow" && git push -u origin test-pr
gh pr create -R $R --base main --fill
gh pr checks --watch -R $R          # unit tests, validation, staging deploy, sandbox test
gh pr merge --squash -R $R          # merge -> ranking-bundle-cd-staging deploys staging
```
Staging is done when the PR checks are green and the merge deploy succeeds.

## 6. Setup, phase 2: prod

**Goal:** merging `main` into `release` deploys the same code to prod.

**6.1 Log in to the prod workspace**
```bash
databricks auth login --host https://<prod-host> --profile mlops-prod
```

**6.2 Remove any manual prod deployment.** If someone deployed prod from a laptop while testing,
destroy it first so the CI service principal can create and own everything:
```bash
cd ranking && databricks bundle destroy -t prod -p mlops-prod --var catalog=<prod-catalog>
```

**6.3 Create the prod CI service principal and permissions:** repeat 5.3 and 5.4 with `P=mlops-prod`.

**6.4 Create the `prod` GitHub environment:** repeat 5.5 with `--env prod` and the prod values.
Recommended: in **Settings > Environments > prod**, add yourself as a required reviewer so every
prod deploy waits for a click.

**6.5 Create the `release` branch and deploy prod for the first time**
```bash
git push origin main:release
gh workflow run ranking-bundle-cd-prod.yml -R $R --ref release
gh run watch -R $R
```
(Creating a branch doesn't count as a file change, so the first prod deploy is started manually.)

**6.6 Seed prod data (once)**
```bash
cd ranking && databricks bundle run data_job -t prod -p mlops-prod --var catalog=<prod-catalog>
```

**6.7 Protect `release` (recommended)**
```bash
gh api -X PUT repos/$R/branches/release/protection --input - <<'EOF'
{"required_status_checks":null,"enforce_admins":false,
 "required_pull_request_reviews":{"required_approving_review_count":0},"restrictions":null}
EOF
```

**6.8 Promote staging to prod**
```bash
gh pr create -R $R --base release --head main --title "Release" --body "Promote main to prod"
gh pr merge --merge -R $R           # -> ranking-bundle-cd-prod deploys prod
```

**Best practice beyond the demo:** replace each client secret with a GitHub OIDC federation
policy on the SP (needs Databricks account admin), then delete `DATABRICKS_CLIENT_SECRET`.
The workflows switch to `github-oidc` automatically and CI stores no credentials.

## 7. Day-to-day workflow

1. Branch from `main`, change code under `ranking/`, run `pytest -q ranking/tests`.
2. Open a PR to `main`: CI deploys to staging and runs the sandbox test. Merge when green.
3. Release: PR from `main` to `release`, merge. Prod deploys.

Never `bundle deploy` to staging or prod from a laptop: CI's service principal owns those
deployments. For personal experiments (or a coding agent), use the `dev` target. It deploys
with your own identity, and development mode prefixes every resource per user, so it never
collides with staging in the same catalog:
```bash
cd ranking
databricks bundle deploy -t dev -p <profile> --var catalog=<catalog>
databricks bundle run data_job -t dev -p <profile> --var catalog=<catalog>
# then link the dev model to the dev deployment job, as the CI workflows do (deployment.py --step link)
```

## 8. Demo script

1. **Code promotion.** Open a small PR (for example, change the model description). Show the
   checks: tests, validation, staging deploy, sandbox test. Merge; show the staging deploy.
   Then the `main` -> `release` PR; merge; show the prod deploy.
2. **Tracking from external compute** (stand-in for Anyscale):
   ```bash
   pip install -r ranking/requirements.txt
   export DATABRICKS_CONFIG_PROFILE=mlops-prod
   export MLFLOW_TRACKING_URI=databricks MLFLOW_REGISTRY_URI=databricks-uc
   C=<prod catalog>.mlops_ranking
   python ranking/training/train.py --table $C.retailer_product_interactions \
     --model-name $C.ranker --experiment /Shared/mlops_ranking_experiment
   ```
   In the experiment: parent run with 3 child runs, compare NDCG@k, artifacts, dataset input.
   In Catalog Explorer: the model version's description, tags, and source run.
3. **Promotion gate.** The new version starts `ranking-deployment` automatically. It stops at
   `Approval_Check`. Click **Approve** on the model version page; the run resumes and sets
   `@challenger` + `rollout_pct=10`. (The first version ever becomes `@champion`.)
4. **Promote or roll back.** Either finish the rollout or undo it:
   ```bash
   cd ranking; V="--var catalog=<prod catalog>"
   databricks bundle run promote_job  -t prod -p mlops-prod $V   # @challenger -> @champion, rollout_pct=0
   databricks bundle run rollback_job -t prod -p mlops-prod $V   # drop @challenger, rollout_pct=0
   ```
5. **Lineage.** Show the UC lineage tab on a version trained by a Databricks job (for example a
   `ranker_ci` version from the sandbox test). See the lineage note in section 10.

## 9. Swapping in real project code

| Slot | Replace | Keep this contract |
|---|---|---|
| Data | `ranking/feature_engineering/data.py` | args `--catalog --schema`; writes `retailer_product_interactions` |
| Training | `ranking/training/train.py` | args `--table --model-name --experiment`; registers a model version |

CI, the integration test, and the gate do not change. If the new code needs extra packages,
add them to `environments` in `model-workflow-resource.yml` and to `requirements.txt`.

## 10. Known limitations and gotchas

- **UC lineage from external training.** In testing, model versions trained in a Databricks job
  showed table-to-model lineage in UC; versions trained from a laptop did not. Laptop runs still
  log each table and its Delta version on the run (dataset input + tags).
- **OIDC on sandbox workspaces.** Federation policies need account admin; use the SP secret.
- **Workspaces with an IP access list** reject GitHub-hosted runners ("Source IP address ... is
  blocked by Databricks IP ACL"). Register a self-hosted runner on an allowed network and set the
  repo variable `RUNNER` to its label (`gh variable set RUNNER -R $R --body <label>`). Every
  workflow uses `runs-on: ${{ vars.RUNNER || 'ubuntu-latest' }}`. Only do this on a private repo,
  because a self-hosted runner on a public repo can run code from fork PRs. When `RUNNER` is set,
  the workflows skip `actions/setup-python`, because its prebuilt macOS Pythons only install under
  `/Users/runner`. Put a Python 3.12 environment first on the runner's PATH instead, for example
  `uv venv --python 3.12 --seed py312` in the runner folder, then prepend `py312/bin` to its `.path` file.
- **Deployment job link.** The bundle can't set a model's deployment job, so each deploy
  workflow runs `deployment.py --step link` afterwards.
- **Approval** is a job task named `Approval_Check` that fails until the version is approved;
  clicking **Approve** tags the version and repairs the run. Approvers need `APPLY TAG` on the
  model and `CAN MANAGE RUN` on the job (workspace admins have both). The platform retries
  `Approval_Check` once a few seconds after it first fails, so the run only stays waiting for
  approval after that retry fails too. If you approve from a script instead of the button, set
  the tag, then repair with `latest_repair_id` and the original `job_parameters`. A repair
  without them loses `model_name` and fails with "Bad model name".
- **`bundle validate --strict`** flags undeclared workspace folder permissions; CI runs `validate`.
- **Serverless Python tasks** don't define `__file__`; `deployment.py` receives `--src-dir`.

## 11. Cleanup
```bash
cd ranking
databricks bundle destroy -t staging -p mlops-staging --var catalog=<staging-catalog>
databricks bundle destroy -t prod    -p mlops-prod    --var catalog=<prod-catalog>
```
Then delete the service principals and the GitHub environments.
