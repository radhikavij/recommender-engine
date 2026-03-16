---
name: Recommender Engine Tutorial
overview: A 21-session (1 hour each) guided project building a production-grade hybrid recommender engine on Amazon Reviews 2023 (Books), covering EDA, collaborative filtering, content-based embeddings, LightFM hybrid model, GCP MLOps, FastAPI, Cloud SQL, and Cloud Run deployment.
todos:
  - id: day1-eda
    content: "Day 1: EDA notebook — distributions, sparsity, long-tail analysis"
    status: pending
  - id: day2-preprocessing
    content: "Day 2: preprocessing.py — deduplication, temporal train/val/test split"
    status: pending
  - id: day3-eval
    content: "Day 3: metrics.py — NDCG@10, Recall@10, MAP@10 + evaluation harness"
    status: pending
  - id: day4-baseline
    content: "Day 4: baseline.py — popularity recommender, establish benchmark"
    status: pending
  - id: day5-itemcf
    content: "Day 5: item-item collaborative filtering with cosine similarity"
    status: pending
  - id: day6-als
    content: "Day 6: als_model.py using implicit library with implicit feedback"
    status: pending
  - id: day7-tuning
    content: "Day 7: ALS hyperparameter grid search + JSON experiment logging"
    status: pending
  - id: day8-embeddings
    content: "Day 8: item_embeddings.py using sentence-transformers on metadata"
    status: pending
  - id: day9-lightfm
    content: "Day 9: lightfm_model.py — hybrid CF + content with WARP loss"
    status: pending
  - id: day10-selection
    content: "Day 10: model comparison table + joblib serialisation + model card"
    status: pending
  - id: day11-gcs
    content: "Day 11: gcs_utils.py + GCS buckets for data and model artefacts"
    status: pending
  - id: day12-vertex-exp
    content: "Day 12: migrate experiment logging to Vertex AI Experiments"
    status: pending
  - id: day13-training-job
    content: "Day 13: Dockerfile + train.py entrypoint + Vertex AI Custom Training Job"
    status: pending
  - id: day14-registry
    content: "Day 14: Vertex AI Model Registry + endpoint deployment"
    status: pending
  - id: day15-bq
    content: "Day 15: BigQuery tables for prediction and interaction logging"
    status: pending
  - id: day16-fastapi
    content: "Day 16: FastAPI scaffolding — schemas, health, recommend, interactions routes"
    status: pending
  - id: day17-cloudsql
    content: "Day 17: Cloud SQL + SQLAlchemy ORM + Alembic migrations + seed data"
    status: pending
  - id: day18-recommend-endpoint
    content: "Day 18: /recommend endpoint — model load, enrich with metadata, BQ background log"
    status: pending
  - id: day19-interactions
    content: "Day 19: /interactions endpoint — Cloud SQL write + BQ feedback loop"
    status: pending
  - id: day20-cicd
    content: "Day 20: cloudbuild.yaml + Cloud Run deployment + Secret Manager"
    status: pending
  - id: day21-integration
    content: "Day 21: CORS, monitoring dashboard, integration test, frontend hook-up"
    status: pending
isProject: false
---

# Recommender Engine — 21-Day Tutorial Plan

## Dataset

Sticking with `McAuley-Lab/Amazon-Reviews-2023` (Books). Already loaded in `[src/data/data_loader.py](src/data/data_loader.py)`. You'll also pull the metadata subset (`raw_meta_Books`) for the content-based component later.

## Architecture Overview

```mermaid
flowchart TD
    subgraph data [Data Layer]
        GCS[GCS Bucket]
        BQ[BigQuery]
        CSQL[Cloud SQL PostgreSQL]
    end

    subgraph models [Model Layer]
        ALS[ALS Matrix Factorisation]
        EMB[Item Embeddings]
        LFM[LightFM Hybrid]
    end

    subgraph mlops [MLOps]
        VAE[Vertex AI Experiments]
        VAR[Vertex AI Model Registry]
        VAT[Vertex AI Training Job]
    end

    subgraph api [API Layer]
        FAPI[FastAPI on Cloud Run]
        REC[/recommend endpoint]
        INT[/interactions endpoint]
    end

    GCS --> VAT
    VAT --> VAR
    VAR --> FAPI
    CSQL --> FAPI
    FAPI --> BQ
    REC --> FAPI
    INT --> FAPI
```



## Project File Structure (target end state)

```
recommender-engine/
├── src/
│   ├── data/
│   │   ├── data_loader.py         (exists)
│   │   ├── preprocessing.py
│   │   └── gcs_utils.py
│   ├── features/
│   │   └── item_embeddings.py
│   ├── models/
│   │   ├── baseline.py
│   │   ├── als_model.py
│   │   ├── lightfm_model.py
│   │   └── model_registry.py
│   ├── evaluation/
│   │   └── metrics.py
│   ├── training/
│   │   └── train.py
│   └── api/
│       ├── main.py
│       ├── schemas.py
│       ├── db.py
│       └── routes/
│           ├── recommendations.py
│           └── interactions.py
├── infra/
│   └── cloudbuild.yaml
├── notebooks/
│   └── eda.ipynb
├── tests/
├── Dockerfile
└── Makefile
```

---

## Week 1 — Data Foundation & Baselines

### Day 1: EDA (1 hr)

**Goal:** Understand the data before touching a model.

In a notebook (`notebooks/eda.ipynb`), explore:

- Distribution of ratings (how skewed toward 5 stars?)
- User activity histogram: how many users have only 1 interaction?
- Item popularity: what % of items account for 80% of interactions? (long-tail problem)
- Temporal coverage: what date range does the data span?
- Sparsity: `1 - (interactions / (users * items))`

Key concept to look up yourself: **the cold-start problem** — how does sparsity relate to it?

New dependency: `matplotlib`, `seaborn`

### Day 2: Preprocessing & Temporal Split (1 hr)

**Goal:** Build `src/data/preprocessing.py`.

Steps to implement:

- Parse `timestamp` column to datetime
- Deduplicate (keep most recent rating per user-item pair)
- Filter users with fewer than 5 interactions (cold-start filter)
- Implement a **temporal train/val/test split** — last interaction per user goes to test, second-to-last to val, rest to train

This is the single most important thing to get right in a recommender system. Random splits cause **data leakage** because you'd be training on future data. Figure out why this matters before implementing.

### Day 3: Evaluation Framework (1 hr)

**Goal:** Build `src/evaluation/metrics.py` before any model exists.

Implement from scratch (no libraries):

- `ndcg_at_k(recommended_items, relevant_items, k=10)`
- `recall_at_k(recommended_items, relevant_items, k=10)`
- `map_at_k(recommended_items, relevant_items, k=10)`

Then write a `evaluate_model(model, test_interactions, train_interactions, k=10)` harness that loops over all test users and averages the metrics. You'll use this same function for every model.

Hint: NDCG uses a logarithmic discount — look up the formula.

### Day 4: Popularity Baseline (1 hr)

**Goal:** Build `src/models/baseline.py` — your benchmark to beat.

A popularity recommender returns the globally most interacted-with items, filtered to exclude items the user has already seen.

Implement `PopularityRecommender` with `.fit(train_df)` and `.recommend(user_id, n=10)` methods. Run evaluation — expect NDCG@10 ≈ 0.03–0.05. This is your floor.

### Day 5: Item-Item Collaborative Filtering (1 hr)

**Goal:** First real model — understand user-item matrices.

Build a memory-based item-item CF model:

1. Construct a sparse user-item matrix (scipy CSR matrix)
2. Compute item-item cosine similarity
3. For a user, score candidate items by summing similarity to their history

New dependency: `scikit-learn`, `scipy`

Evaluate. It should beat the popularity baseline. If it doesn't, figure out why before moving on.

---

## Week 2 — Core Models

### Day 6: ALS Matrix Factorisation (1 hr)

**Goal:** Build `src/models/als_model.py` using the `implicit` library.

Key concept: your ratings are **implicit feedback** (a 4-star rating is still a positive signal — the user engaged). ALS with confidence weighting is the standard approach.

```python
import implicit
model = implicit.als.AlternatingLeastSquares(factors=64, iterations=20)
model.fit(user_item_matrix)  # expects item-user CSR matrix
```

New dependency: `implicit`

Evaluate. You should see NDCG@10 > 0.07.

### Day 7: Hyperparameter Tuning & Experiment Tracking (1 hr)

**Goal:** Introduce structured experiment tracking.

Tune ALS over a small grid: `factors` (32, 64, 128), `regularization` (0.01, 0.1), `iterations` (10, 20).

For now, log results to a JSON file (`experiments/als_results.json`). On Day 12 you'll migrate this to Vertex AI Experiments. Structure your logging so the function signature stays the same — only the backend changes.

### Day 8: Item Embeddings for Content-Based Component (1 hr)

**Goal:** Build `src/features/item_embeddings.py`.

Load the metadata subset:

```python
load_dataset("McAuley-Lab/Amazon-Reviews-2023", name="raw_meta_Books", ...)
```

For each item, concatenate `title + " " + categories` and generate a sentence embedding using `sentence-transformers` (`all-MiniLM-L6-v2` is fast and good).

Save embeddings as a numpy array + item ID index to disk. Build a content-based recommender: for a user, average their history's embeddings and find nearest neighbours by cosine similarity.

New dependency: `sentence-transformers`

### Day 9: LightFM Hybrid Model (1 hr)

**Goal:** Build `src/models/lightfm_model.py` — the main model.

LightFM natively combines interaction data (CF) with item feature vectors (content). Use WARP loss (optimises ranking directly).

```python
from lightfm import LightFM
from lightfm.data import Dataset
```

The `Dataset` class maps your user IDs and item IDs. Item features come from the embeddings you built on Day 8 (reduce dimensionality first with PCA to keep it manageable).

New dependency: `lightfm`

Target: NDCG@10 > 0.10.

### Day 10: Model Selection & Serialisation (1 hr)

**Goal:** Pick your champion model and serialise it properly.

Build a comparison table across all models. Write `src/models/model_registry.py` with `save_model(model, path)` and `load_model(path)` using `joblib`. Include a model card (metadata dict) saved alongside: training date, dataset version, hyperparameters, eval metrics.

This is the artefact you'll push to GCS on Day 11.

---

## Week 3 — GCP Infrastructure & MLOps

### Day 11: GCS Data & Artefact Store (1 hr)

**Goal:** Build `src/data/gcs_utils.py`.

Create two GCS buckets: `recommender-data-{project}` and `recommender-artefacts-{project}`.

Implement:

- `upload_to_gcs(local_path, bucket, blob_name)`
- `download_from_gcs(bucket, blob_name, local_path)`

Update `Makefile` with `make upload-data` and `make upload-model` targets. Upload your processed parquet and model artefact.

New dependency: `google-cloud-storage`

### Day 12: Vertex AI Experiments (1 hr)

**Goal:** Migrate your JSON experiment logger to Vertex AI.

Swap your Day 7 logging backend to use Vertex AI Experiments:

```python
from google.cloud import aiplatform
aiplatform.init(experiment="recommender-als")
```

Re-run the ALS grid search. View results in the Vertex AI UI. The key skill: instrumenting existing code with experiment tracking without rewriting logic.

New dependency: `google-cloud-aiplatform`

### Day 13: Containerise & Run a Vertex AI Training Job (1 hr)

**Goal:** Run training in the cloud, not just locally.

Write a `Dockerfile` for the training job and a `src/training/train.py` entrypoint that accepts CLI args (model type, hyperparameters). Push to Artifact Registry, then submit:

```bash
gcloud ai custom-jobs create --region=europe-west1 \
  --display-name=lightfm-train \
  --worker-pool-spec=machine-type=n1-standard-4,...
```

The model artefact should be uploaded to GCS at the end of the job.

### Day 14: Vertex AI Model Registry + Endpoint (1 hr)

**Goal:** Register your model and expose it as a managed endpoint.

Upload the model to Vertex AI Model Registry with a custom serving container (your Dockerfile will serve predictions). Deploy to a Vertex AI Endpoint.

Alternatively (simpler): skip managed endpoints and serve from Cloud Run on Day 20 — decide which fits your budget.

### Day 15: BigQuery Prediction & Interaction Logging (1 hr)

**Goal:** Build the analytics foundation for monitoring.

Create a BQ dataset with two tables:

- `predictions(user_id, recommended_items ARRAY, model_version, ts)`
- `interactions(user_id, item_id, event_type, ts)`

Write a `src/api/bq_logger.py` module. You'll wire it into the API on Days 18–19.

New dependency: `google-cloud-bigquery`

---

## Week 4 — Backend Engineering & Production

### Day 16: FastAPI Scaffolding (1 hr)

**Goal:** Build `src/api/main.py` with clean structure.

Endpoints to scaffold (no logic yet):

- `GET /health`
- `POST /recommend` → accepts `user_id`, `n_items`; returns `recommendations[]`
- `POST /interactions` → logs a user event

Define Pydantic schemas in `src/api/schemas.py`. Think carefully about what `RecommendResponse` should look like — include item metadata, not just IDs.

New dependency: `fastapi`, `uvicorn`

### Day 17: Cloud SQL + SQLAlchemy (1 hr)

**Goal:** Build `src/api/db.py` — the relational layer.

Create a Cloud SQL PostgreSQL instance. Tables: `users`, `items`, `interactions`. Use SQLAlchemy ORM + Alembic for migrations.

Seed `items` with book metadata from the parquet file. The API will join against this table to return item titles/metadata alongside recommendations.

New dependency: `sqlalchemy`, `alembic`, `psycopg2-binary`, `cloud-sql-python-connector`

### Day 18: Recommendation Endpoint (1 hr)

**Goal:** Wire everything together in `/recommend`.

Logic flow:

1. Look up user's interaction history from Cloud SQL
2. Load model artefact from GCS (cache in memory on startup)
3. Run `model.recommend(user_id, exclude_seen=True, n=10)`
4. Enrich results with item metadata from Cloud SQL
5. Log prediction to BigQuery (background task)

Use FastAPI's `BackgroundTasks` for the BQ logging so it doesn't block the response.

### Day 19: Interactions Endpoint & Feedback Loop (1 hr)

**Goal:** Close the loop — user behaviour feeds back into the system.

`POST /interactions` should:

1. Write to Cloud SQL `interactions` table (synchronous — source of truth)
2. Write to BigQuery `interactions` table (background task — analytics)

Think about what this enables: future model retraining can pull fresh interaction data from BQ. This is the core of an online learning pipeline.

### Day 20: CI/CD with Cloud Build + Cloud Run (1 hr)

**Goal:** Build `infra/cloudbuild.yaml` and deploy.

Pipeline steps:

1. Run tests (`pytest`)
2. Build Docker image
3. Push to Artifact Registry
4. Deploy to Cloud Run

Set env vars via Secret Manager (DB connection string, GCS bucket name). `make deploy` should trigger a Cloud Build submit.

### Day 21: Integration, Monitoring & Frontend Hook-up (1 hr)

**Goal:** Everything live, observable, and connected.

- Add CORS middleware to FastAPI for your frontend
- Set up a Cloud Monitoring dashboard: request latency, error rate, recommendation coverage (from BQ)
- Write one end-to-end integration test: POST an interaction → GET recommendations → verify the interacted item is excluded
- Document the API (FastAPI auto-generates `/docs` — add descriptions to your Pydantic fields)

---

## Key Libraries (full list)

- `implicit` — ALS matrix factorisation
- `lightfm` — hybrid CF + content model
- `sentence-transformers` — item embeddings
- `scikit-learn`, `scipy` — preprocessing, cosine similarity
- `fastapi`, `uvicorn` — API
- `sqlalchemy`, `alembic` — ORM + migrations
- `psycopg2-binary`, `cloud-sql-python-connector` — Cloud SQL
- `google-cloud-storage`, `google-cloud-bigquery`, `google-cloud-aiplatform` — GCP
- `joblib` — model serialisation
- `pytest` — testing

## Tutorial Style Notes

Each day gives you the **what** and the key **concepts to look up** — the implementation is yours to figure out. The evaluation harness from Day 3 is deliberately left open-ended. NDCG is non-trivial to implement correctly and understanding it deeply will pay dividends for the rest of the project.